"""Stage 2 (Expert): Single-pass retrieval + single structured draft generation.

Supports two interchangeable backends:
1. OpenAI-compatible HTTP LLM API (when OPENAI_API_KEY is configured).
2. Local deterministic grounded template generator (zero-cost offline fallback).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Sequence

import httpx

from src.rag.kb_loader import KnowledgeChunk
from src.rag.retriever import HybridFilteredRetriever, KeywordFilteredRetriever, RetrievalResult

from .schemas import BoardAlert, DefectFinding, InspectionPacket, WorkOrderDraft

DEFECT_ZH = {
    "missing_hole": "缺孔",
    "mouse_bite": "鼠咬",
    "open_circuit": "断路",
    "short": "短路",
    "spur": "毛刺",
    "spurious_copper": "余铜",
}

DEFAULT_CANDIDATE_CAUSES: dict[str, list[str]] = {
    "short": ["蚀刻不足导致铜桥残留", "干膜残留或曝光底片异物污染", "未见母板密集走线引发 AOI 过杀"],
    "open_circuit": ["过度蚀刻导致细铜线切断", "干膜破损或底片局部划伤", "前道搬运机械划伤"],
    "missing_hole": ["微孔钻头断裂未及时检出", "CAM 钻孔程序漏编或选刀异常", "孔内树脂/绿油堵塞假象"],
    "mouse_bite": ["干膜边缘翘起渗液侧蚀", "曝光能量不足导致局部显影冲蚀"],
    "spur": ["显影残留抗蚀膜阻挡蚀刻", "蚀刻速率偏弱或曝光噪点", "未见母板走线拐角引发 AOI 过杀"],
    "spurious_copper": ["蚀刻槽喷淋盲区导致残铜", "前道油墨/干膜点状污染充当临时抗蚀层"],
}

DEFAULT_ACTIONS: dict[str, list[str]] = {
    "short": ["优先复看外扩 80px 裁剪图排查误报", "安排飞针测试或治具通断电测确认绝缘连通性"],
    "open_circuit": ["复看外扩 80px 裁剪图排除污渍遮挡", "安排飞针/治具导通电测确认网络开路"],
    "missing_hole": ["对照原始 Gerber / Excellon Drill 钻孔文件核实孔位", "排查同批次钻机断刀日志"],
    "mouse_bite": ["使用二次元光学测量仪结合 Gerber 设计线宽实测剩余铜宽"],
    "spur": ["优先复看外扩 80px 裁剪图排除跨板走线拐角误报", "对照最小设计线距复测剩余电气间隙"],
    "spurious_copper": ["核对局部裁剪图确认残铜是否临近高压或细间距导电网络"],
}


@dataclass
class ExpertOutput:
    """Bundled Stage 2 output including retrieved evidence map for Stage 3 auditing."""

    draft: WorkOrderDraft
    retrieved_chunks: dict[str, KnowledgeChunk]
    latency_ms: float
    token_usage: dict[str, int]
    generator_mode: str


class ExpertAgent:
    """Single-retrieval, single-structured-generation bare-PCB review expert."""

    def __init__(
        self,
        retriever: HybridFilteredRetriever | KeywordFilteredRetriever,
        use_llm: bool = False,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.retriever = retriever
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini"
        self.use_llm = bool(use_llm and self.api_key)

    def retrieve_evidence(
        self,
        packet: InspectionPacket,
        top_k_per_class: int = 2,
    ) -> tuple[dict[str, KnowledgeChunk], list[str]]:
        """Retrieve rule-level evidence chunks once per unique defect class in the packet."""
        evidence_map: dict[str, KnowledgeChunk] = {}
        escalation_reasons: list[str] = []

        unique_classes = list(dict.fromkeys(d.defect_class for d in packet.defects))
        if not unique_classes:
            return evidence_map, escalation_reasons

        for cls_name in unique_classes:
            cls_zh = DEFECT_ZH.get(cls_name, cls_name)
            query = f"{cls_zh} {cls_name} 裸板外观复核验收原则、下一步取证动作与候选工艺根因"
            res: RetrievalResult = self.retriever.retrieve(
                query=query,
                top_k=top_k_per_class,
                defect_class=cls_name,
                product_class=packet.product_class,
                process_stage=packet.process_stage,
            )
            if res.no_sufficient_evidence:
                escalation_reasons.append(f"{cls_name}: {res.escalation_reason}")
            else:
                for hit in res.hits:
                    evidence_map[hit.chunk.chunk_id] = hit.chunk

        if packet.cross_board_fp_burst_warning:
            fp_res = self.retriever.retrieve(
                query="未见新母板跨板型批量低置信度短路毛刺过杀误报复核与难负样本回流规范",
                top_k=2,
                defect_class="general",
                product_class=packet.product_class,
                process_stage=packet.process_stage,
            )
            if not fp_res.no_sufficient_evidence:
                for hit in fp_res.hits:
                    evidence_map[hit.chunk.chunk_id] = hit.chunk

        return evidence_map, escalation_reasons

    def _collect_missing_inputs(self, packet: InspectionPacket) -> list[str]:
        missing: list[str] = []
        if packet.product_class is None:
            missing.append("缺少必需输入 product_class（产品验收等级 Class 1/2/3）")
        cls_set = set(packet.defect_counts)
        if not packet.has_electrical_test and (cls_set & {"short", "open_circuit"}):
            missing.append("缺少飞针/治具电测通断数据，当前仅支持疑似短路/疑似断路表述")
        if not packet.has_gerber_calibration and (cls_set & {"mouse_bite", "spur", "spurious_copper", "missing_hole"}):
            missing.append("缺少 Gerber 线宽/线距/钻孔标定值，无法自动计算精确物理缩减比例")
        if not packet.has_process_logs and packet.defects:
            missing.append("缺少前道蚀刻/曝光/钻孔工艺日志，工艺根因仅列为候选原因")
        return missing

    def _generate_template_draft(
        self,
        packet: InspectionPacket,
        evidence_map: dict[str, KnowledgeChunk],
        escalation_reasons: list[str],
    ) -> WorkOrderDraft:
        """Deterministic grounded work-order draft when no external LLM key is configured."""
        missing_inputs = self._collect_missing_inputs(packet)
        if not packet.defects:
            return WorkOrderDraft(
                board_id=packet.board_id,
                product_class=packet.product_class,
                process_stage=packet.process_stage,
                summary=f"裸板 {packet.board_id} 在当前阈值下未检出外观缺陷。",
                findings=[],
                missing_inputs=missing_inputs,
                no_sufficient_evidence=False,
                retrieval_escalation_reasons=[],
            )

        # Prefer acceptance/verification rule cards (-001) over root-cause cards (-002)
        primary_by_class: dict[str, KnowledgeChunk] = {}
        for chunk in evidence_map.values():
            if chunk.defect_class == "general":
                continue
            existing = primary_by_class.get(chunk.defect_class)
            if existing is None or (chunk.chunk_id.endswith("-001") and not existing.chunk_id.endswith("-001")):
                primary_by_class[chunk.defect_class] = chunk

        findings: list[DefectFinding] = []
        for d in packet.defects:
            chunk = primary_by_class.get(d.defect_class)
            if chunk is None:
                continue
            zh = DEFECT_ZH.get(d.defect_class, d.defect_class)
            fp_note = "（低置信度，须优先人工复看裁剪图防跨板误报）" if d.low_conf_fp_warning else ""
            claim = (
                f"坐标 {list(d.bbox_xyxy)}（框面积 {d.bbox_area_px2} px²）检出疑似{zh}"
                f"（{d.status}, conf={d.conf:.2f}）{fp_note}，请按对应复核指南取证确认。"
            )
            findings.append(
                DefectFinding(
                    defect_id=d.defect_id,
                    claim=claim,
                    evidence_id=chunk.chunk_id,
                    evidence_version=chunk.version,
                    candidate_causes=list(DEFAULT_CANDIDATE_CAUSES.get(d.defect_class, [])),
                    recommended_actions=list(DEFAULT_ACTIONS.get(d.defect_class, [])),
                )
            )

        board_alerts: list[BoardAlert] = []
        if packet.cross_board_fp_burst_warning and "GUIDE-GEN-002" in evidence_map:
            gen2 = evidence_map["GUIDE-GEN-002"]
            board_alerts.append(
                BoardAlert(
                    alert_code="cross_board_fp_burst_warning",
                    message=(
                        f"本板共检出 {len(packet.defects)} 处框（含 {packet.low_conf_fp_count} 处低置信度 short/spur），"
                        "疑似未见母板域偏移引发批量过杀；禁止直接整板报废，建议优先逐一复看 80px 裁剪图并将确认误报回流至难负样本集。"
                    ),
                    evidence_id=gen2.chunk_id,
                    evidence_version=gen2.version,
                )
            )

        all_ev_ids = {f.evidence_id for f in findings} | {a.evidence_id for a in board_alerts}
        summary = (
            f"裸板 {packet.board_id} 共检出 {len(packet.defects)} 处疑似缺陷"
            f"（复核优先级 {packet.review_priority}），已关联 {len(all_ev_ids)} 条裸板复核指南证据。"
        )
        return WorkOrderDraft(
            board_id=packet.board_id,
            product_class=packet.product_class,
            process_stage=packet.process_stage,
            summary=summary,
            findings=findings,
            board_level_alerts=board_alerts,
            missing_inputs=missing_inputs,
            no_sufficient_evidence=bool(escalation_reasons) or (bool(packet.defects) and not findings),
            retrieval_escalation_reasons=escalation_reasons,
        )

    def _generate_llm_draft(
        self,
        packet: InspectionPacket,
        evidence_map: dict[str, KnowledgeChunk],
        escalation_reasons: list[str],
    ) -> tuple[WorkOrderDraft, dict[str, int]]:
        """Single structured LLM call via OpenAI-compatible Chat Completions endpoint."""
        evidence_blocks = [
            {
                "chunk_id": c.chunk_id,
                "version": c.version,
                "defect_class": c.defect_class,
                "applicable_classes": c.applicable_classes,
                "applicable_process": c.applicable_process,
                "missing_input_policy": c.missing_input_policy,
                "content": c.content,
            }
            for c in evidence_map.values()
        ]
        sys_prompt = (
            "你是裸板 PCB AOI 质检复核助手。严格遵守以下纪律，只输出合法 JSON：\n"
            "1. 每条 finding 必须绑定真实 defect_id 与真实检索到的 evidence_id，严禁编造任何编号；\n"
            "2. 视觉框只能表述为疑似缺陷（如疑似短路/疑似断路），禁止在无电测时下达直接报废或已确诊结论；\n"
            "3. 工艺原因只能写入 candidate_causes（候选根因），不得写成已确认故障源；\n"
            "4. 缺少 Gerber 标定时禁止编造具体毫米值或线宽缩减百分比，必须写入 missing_inputs。"
        )
        user_payload = {
            "inspection_packet": packet.model_dump(),
            "retrieved_evidence": evidence_blocks,
            "required_output_schema": WorkOrderDraft.model_json_schema(),
        }
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={
                "model": self.model,
                "temperature": 0.1,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
            },
            timeout=45.0,
        )
        resp.raise_for_status()
        data = resp.json()
        raw_text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        tokens = {
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", 0)),
        }
        draft = WorkOrderDraft.model_validate_json(raw_text)
        if escalation_reasons:
            draft.no_sufficient_evidence = True
            draft.retrieval_escalation_reasons = escalation_reasons
        return draft, tokens

    def run(self, packet: InspectionPacket) -> ExpertOutput:
        """Execute Stage 2: single retrieval + single structured generation."""
        t0 = time.perf_counter()
        evidence_map, escalation_reasons = self.retrieve_evidence(packet)
        tokens = {"prompt_tokens": 0, "completion_tokens": 0}

        if self.use_llm and packet.defects and evidence_map:
            draft, tokens = self._generate_llm_draft(packet, evidence_map, escalation_reasons)
            mode = f"llm:{self.model}"
        else:
            draft = self._generate_template_draft(packet, evidence_map, escalation_reasons)
            mode = "grounded_template"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ExpertOutput(
            draft=draft,
            retrieved_chunks=evidence_map,
            latency_ms=elapsed_ms,
            token_usage=tokens,
            generator_mode=mode,
        )
