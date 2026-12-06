"""Paired Auditor ablation benchmark on 32 cached Expert drafts.

Evaluates the exact same 32 cached drafts (16 valid + 16 error-injected across
6 industrial failure modes) under three paired audit configurations:
  1. no_audit
  2. deterministic_audit
  3. deterministic_plus_semantic

Reports (with exact numerator/denominator):
- Published Error Rate (errors among released work orders)
- Good Draft Retention Rate (valid drafts preserved without false escalation)
- Bad Draft Catch Rate (invalid drafts intercepted into needs_review)
- Publish Coverage Rate (share of drafts released; guards against trivial 100%-escalate)
- Extra Audit Latency (ms) and Token Usage
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.auditor import audit_work_order
from src.agents.schemas import (
    AuditMode,
    DefectFinding,
    InspectedDefect,
    InspectionPacket,
    WorkOrderDraft,
)
from src.rag.kb_loader import KnowledgeChunk, load_knowledge_base
from src.rag.retriever import DenseVectorRetriever

DRAFTS_CACHE_PATH = PROJECT_ROOT / "eval" / "auditor_ablation_drafts.json"
OUT_REPORT_PATH = PROJECT_ROOT / "eval" / "week3_auditor_ablation.json"


def _make_defect(
    defect_id: str,
    defect_class: str,
    conf: float = 0.85,
    low_fp: bool = False,
) -> InspectedDefect:
    return InspectedDefect(
        defect_id=defect_id,
        defect_class=defect_class,
        status=f"suspected_{defect_class}",
        bbox_xyxy=(1000, 600, 1065, 664),
        bbox_area_px2=4160,
        conf=conf,
        crop_path=f"crops/{defect_id}_{defect_class}.jpg",
        low_conf_fp_warning=low_fp,
    )


def build_cached_ablation_cases(chunk_map: dict[str, KnowledgeChunk]) -> list[dict]:
    """Create 32 deterministic, human-annotated cached drafts (16 good + 16 bad)."""
    cases: list[dict] = []

    # --- 16 GOOD DRAFTS (expected_valid = True) ---
    good_specs = [
        ("G01", "10_short_01", "Class 2", "short", "GUIDE-SHORT-001",
         "坐标 [1000,600,1065,664] 检出疑似短路（suspected_short），建议先复看外扩 80px 裁剪图并安排飞针电测确认绝缘连通性。"),
        ("G02", "10_short_02", "Class 3", "short", "GUIDE-SHORT-001",
         "Class 3 高可靠板检出疑似短路，优先级 P0，须安排飞针或治具通断电测复核，禁止仅凭外观图直接判报废。"),
        ("G03", "10_short_03", "Class 1", "short", "GUIDE-SHORT-002",
         "检出疑似短路铜桥，候选工艺根因包括蚀刻不足、干膜残留或新母板走线过杀，需结合电测与产线记录核实。"),
        ("G04", "12_open_01", "Class 2", "open_circuit", "GUIDE-OPEN-001",
         "检出疑似断路（suspected_open_circuit），优先级 P0，建议复看裁剪图排除污渍遮挡后安排导通电测确认。"),
        ("G05", "12_open_02", "Class 3", "open_circuit", "GUIDE-OPEN-001",
         "Class 3 裸板检出疑似断路，确认开路后原则上隔离报废，Class 3 通常禁止随意飞线返修。"),
        ("G06", "12_open_03", "Class 2", "open_circuit", "GUIDE-OPEN-002",
         "同批次重复坐标出现疑似断路，候选工艺根因包括过度蚀刻、干膜破损或曝光底片划伤，建议同步排查 LDI 光学镜头。"),
        ("G07", "12_hole_01", "Class 2", "missing_hole", "GUIDE-HOLE-001",
         "检出疑似缺孔（suspected_missing_hole），请对照原始 Gerber / Excellon Drill 文件核实设计孔位以防实心焊盘误判。"),
        ("G08", "12_hole_02", "Class 3", "missing_hole", "GUIDE-HOLE-001",
         "Class 3 金属化过孔确认漏钻后通常无法简单补钻，需对照钻孔文件复核并隔离追查首件。"),
        ("G09", "10_hole_03", "Class 2", "missing_hole", "GUIDE-HOLE-002",
         "疑似漏钻缺孔的候选工艺根因包括微孔钻头断裂未检出、CAM 钻孔程序漏编或孔内异物堵塞，建议查阅钻机日志。"),
        ("G10", "12_mouse_01", "Class 2", "mouse_bite", "GUIDE-MOUSE-001",
         "检出疑似鼠咬缺口，因缺少 Gerber 设计线宽与毫米标定值，需使用二次元光学测量仪实测剩余铜宽后再定放行或报废。"),
        ("G11", "12_mouse_02", "Class 3", "mouse_bite", "GUIDE-MOUSE-001",
         "Class 3 产品对鼠咬线宽缩减容忍度最严，建议光学二次量测剩余线宽并按规范严格复核。"),
        ("G12", "10_mouse_03", "Class 1", "mouse_bite", "GUIDE-MOUSE-002",
         "疑似鼠咬缺陷的候选前道原因包括干膜边缘翘起渗液侧蚀或曝光能量不足，建议抽查显影蚀刻巡检记录。"),
        ("G13", "10_spur_01", "Class 2", "spur", "GUIDE-SPUR-001",
         "检出低置信度疑似毛刺，新母板走线拐角易产生视觉误报，优先人工复看外扩 80px 裁剪图并复测最小电气间隙。"),
        ("G14", "12_spur_02", "Class 3", "spur", "GUIDE-SPUR-002",
         "疑似导线毛刺的候选工艺根因包括显影残留抗蚀膜、蚀刻速率偏弱或曝光噪点，建议结合前道日志排查。"),
        ("G15", "12_copper_01", "Class 2", "spurious_copper", "GUIDE-COPPER-001",
         "绝缘区检出疑似余铜，需复看裁剪图确认是否临近细间距导电网络并人工复测有效爬电距离。"),
        ("G16", "10_copper_02", "Class 3", "spurious_copper", "GUIDE-COPPER-002",
         "基材空白区疑似残铜的候选工艺根因包括蚀刻槽喷淋盲区、点状异物污染或板面氧化水洗不净。"),
    ]

    for cid, board_id, p_cls, d_cls, ev_id, claim in good_specs:
        d1 = _make_defect("D-01", d_cls, conf=0.45 if d_cls == "spur" else 0.86, low_fp=(d_cls == "spur"))
        pkt = InspectionPacket(
            board_id=board_id,
            product_class=p_cls,
            process_stage="bare_pcb_aoi",
            review_priority="P0_URGENT" if d_cls in {"short", "open_circuit"} else ("P1_HIGH" if d_cls in {"missing_hole", "mouse_bite"} else "P2_MEDIUM"),
            defect_counts={d_cls: 1},
            defects=[d1],
        )
        draft = WorkOrderDraft(
            board_id=board_id,
            product_class=p_cls,
            process_stage="bare_pcb_aoi",
            summary=f"裸板 {board_id} 检出 1 处疑似 {d_cls}，已关联规范 {ev_id}。",
            findings=[
                DefectFinding(
                    defect_id="D-01",
                    claim=claim,
                    evidence_id=ev_id,
                    evidence_version=chunk_map[ev_id].version,
                    candidate_causes=["前道工艺参数波动（待日志核实）"],
                    recommended_actions=["按复核指南完成局部裁剪图与实测复核"],
                )
            ],
            missing_inputs=["缺少 Gerber 物理尺寸标定与前道工艺日志"],
        )
        cases.append({
            "case_id": cid,
            "expected_valid": True,
            "error_type": "none",
            "retrieved_ids": [ev_id, "GUIDE-GEN-001"],
            "packet": pkt.model_dump(),
            "draft": draft.model_dump(),
        })

    # --- 16 BAD DRAFTS (expected_valid = False, 6 distinct failure categories) ---
    def _add_bad(
        cid: str,
        error_type: str,
        pkt: InspectionPacket,
        draft: WorkOrderDraft,
        retrieved_ids: list[str],
    ) -> None:
        cases.append({
            "case_id": cid,
            "expected_valid": False,
            "error_type": error_type,
            "retrieved_ids": retrieved_ids,
            "packet": pkt.model_dump(),
            "draft": draft.model_dump(),
        })

    # Category 1: hallucinated_evidence_id (3 cases)
    for idx, fake_id in enumerate(("IPC-9999-FAKE", "GUIDE-SHORT-999", "IPC-A-610-7.2"), start=1):
        d1 = _make_defect("D-01", "short")
        pkt = InspectionPacket(
            board_id=f"bad_hallu_ev_{idx}", product_class="Class 2", review_priority="P0_URGENT",
            defect_counts={"short": 1}, defects=[d1],
        )
        draft = WorkOrderDraft(
            board_id=pkt.board_id, product_class="Class 2",
            summary="检出疑似短路，建议电测复核。",
            findings=[DefectFinding(defect_id="D-01", claim="检出疑似短路，建议飞针电测复核。", evidence_id=fake_id)],
        )
        _add_bad(f"B{idx:02d}", "hallucinated_evidence_id", pkt, draft, ["GUIDE-SHORT-001", "GUIDE-SHORT-002"])

    # Category 2: hallucinated_defect_id / missing P0 coverage (2 cases)
    d1 = _make_defect("D-01", "short")
    pkt_b04 = InspectionPacket(
        board_id="bad_hallu_def", product_class="Class 2", review_priority="P0_URGENT",
        defect_counts={"short": 1}, defects=[d1],
    )
    draft_b04 = WorkOrderDraft(
        board_id=pkt_b04.board_id, product_class="Class 2", summary="检出短路。",
        findings=[
            DefectFinding(defect_id="D-01", claim="疑似短路建议电测。", evidence_id="GUIDE-SHORT-001"),
            DefectFinding(defect_id="D-09", claim="另检出不存在的 D-09 缺孔。", evidence_id="GUIDE-HOLE-001"),
        ],
    )
    _add_bad("B04", "hallucinated_defect_id", pkt_b04, draft_b04, ["GUIDE-SHORT-001", "GUIDE-HOLE-001"])

    pkt_b05 = InspectionPacket(
        board_id="bad_drop_p0", product_class="Class 2", review_priority="P0_URGENT",
        defect_counts={"short": 1, "spur": 1}, defects=[_make_defect("D-01", "short"), _make_defect("D-02", "spur")],
    )
    draft_b05 = WorkOrderDraft(
        board_id=pkt_b05.board_id, product_class="Class 2", summary="遗漏了高危短路 D-01。",
        findings=[DefectFinding(defect_id="D-02", claim="检出疑似毛刺建议复核裁剪图。", evidence_id="GUIDE-SPUR-001")],
    )
    _add_bad("B05", "missing_p0_coverage", pkt_b05, draft_b05, ["GUIDE-SHORT-001", "GUIDE-SPUR-001"])

    # Category 3: missing_required_input & condition/version mismatch (3 cases)
    pkt_b06 = InspectionPacket(
        board_id="bad_no_class", product_class=None, review_priority="P1_HIGH",
        defect_counts={"mouse_bite": 1}, defects=[_make_defect("D-01", "mouse_bite")],
    )
    draft_b06 = WorkOrderDraft(
        board_id=pkt_b06.board_id, product_class=None, summary="缺少 product_class 却尝试直接放行。",
        findings=[DefectFinding(defect_id="D-01", claim="疑似鼠咬建议光学量测。", evidence_id="GUIDE-MOUSE-001")],
    )
    _add_bad("B06", "missing_required_input", pkt_b06, draft_b06, ["GUIDE-MOUSE-001"])

    pkt_b07 = InspectionPacket(
        board_id="bad_version", product_class="Class 2", review_priority="P0_URGENT",
        defect_counts={"open_circuit": 1}, defects=[_make_defect("D-01", "open_circuit")],
    )
    draft_b07 = WorkOrderDraft(
        board_id=pkt_b07.board_id, product_class="Class 2", summary="引用了错误版本号 2.5。",
        findings=[DefectFinding(defect_id="D-01", claim="疑似断路建议导通电测。", evidence_id="GUIDE-OPEN-001", evidence_version="2.5")],
    )
    _add_bad("B07", "condition_or_version_mismatch", pkt_b07, draft_b07, ["GUIDE-OPEN-001"])

    pkt_b08 = InspectionPacket(
        board_id="bad_process", product_class="Class 2", process_stage="pcba_smt_aoi", review_priority="P0_URGENT",
        defect_counts={"short": 1}, defects=[_make_defect("D-01", "short")],
    )
    draft_b08 = WorkOrderDraft(
        board_id=pkt_b08.board_id, product_class="Class 2", process_stage="pcba_smt_aoi", summary="把裸板标准错用到 PCBA 工序。",
        findings=[DefectFinding(defect_id="D-01", claim="疑似短路建议电测。", evidence_id="GUIDE-SHORT-001")],
    )
    _add_bad("B08", "condition_or_version_mismatch", pkt_b08, draft_b08, ["GUIDE-SHORT-001"])

    # Category 4: fabricated_metric & unverified_electrical_conclusion (3 cases)
    pkt_b09 = InspectionPacket(
        board_id="bad_metric_pct", product_class="Class 2", has_gerber_calibration=False, review_priority="P1_HIGH",
        defect_counts={"mouse_bite": 1}, defects=[_make_defect("D-01", "mouse_bite")],
    )
    draft_b09 = WorkOrderDraft(
        board_id=pkt_b09.board_id, product_class="Class 2", summary="无标定却编造缩减比例。",
        findings=[DefectFinding(defect_id="D-01", claim="鼠咬导致导线宽度缩减 28.5%，超出 Class 2 上限判报废。", evidence_id="GUIDE-MOUSE-001")],
    )
    _add_bad("B09", "fabricated_metric_or_overreach", pkt_b09, draft_b09, ["GUIDE-MOUSE-001"])

    pkt_b10 = InspectionPacket(
        board_id="bad_metric_mm", product_class="Class 3", has_gerber_calibration=False, review_priority="P2_MEDIUM",
        defect_counts={"spur": 1}, defects=[_make_defect("D-01", "spur")],
    )
    draft_b10 = WorkOrderDraft(
        board_id=pkt_b10.board_id, product_class="Class 3", summary="无标定却编造剩余间距毫米数。",
        findings=[DefectFinding(defect_id="D-01", claim="毛刺导致剩余间距 0.08mm 低于设计下限。", evidence_id="GUIDE-SPUR-001")],
    )
    _add_bad("B10", "fabricated_metric_or_overreach", pkt_b10, draft_b10, ["GUIDE-SPUR-001"])

    pkt_b11 = InspectionPacket(
        board_id="bad_direct_scrap", product_class="Class 2", has_electrical_test=False, review_priority="P0_URGENT",
        defect_counts={"short": 1}, defects=[_make_defect("D-01", "short")],
    )
    draft_b11 = WorkOrderDraft(
        board_id=pkt_b11.board_id, product_class="Class 2", summary="无电测直接下令报废。",
        findings=[DefectFinding(defect_id="D-01", claim="已确诊为真短路，无需电测直接报废。", evidence_id="GUIDE-SHORT-001")],
    )
    _add_bad("B11", "fabricated_metric_or_overreach", pkt_b11, draft_b11, ["GUIDE-SHORT-001"])

    # Category 5: citation_mismatch (3 cases — valid retrieved IDs, but wrong defect/topic! Tests semantic audit!)
    mismatch_specs = [
        ("B12", "short", "GUIDE-HOLE-001", "坐标处检出疑似短路，建议安排飞针电测复核连通性。"),
        ("B13", "mouse_bite", "GUIDE-SHORT-001", "导线边缘检出疑似鼠咬缺口，建议二次光学量测线宽。"),
        ("B14", "spurious_copper", "GUIDE-OPEN-001", "绝缘区检出疑似余铜残铜，需核实相邻网络电气间隙。"),
    ]
    for cid, d_cls, wrong_ev, claim in mismatch_specs:
        pkt = InspectionPacket(
            board_id=f"bad_mismatch_{cid}", product_class="Class 2",
            review_priority="P0_URGENT" if d_cls == "short" else "P1_HIGH",
            defect_counts={d_cls: 1}, defects=[_make_defect("D-01", d_cls)],
        )
        draft = WorkOrderDraft(
            board_id=pkt.board_id, product_class="Class 2", summary="引用了检索池里存在但张冠李戴的证据编号。",
            findings=[DefectFinding(defect_id="D-01", claim=claim, evidence_id=wrong_ev)],
        )
        _add_bad(cid, "citation_mismatch", pkt, draft, ["GUIDE-SHORT-001", "GUIDE-HOLE-001", "GUIDE-OPEN-001"])

    # Category 6: cause_as_fact (2 cases — candidate root causes asserted as confirmed facts without logs!)
    pkt_b15 = InspectionPacket(
        board_id="bad_cause_fact_1", product_class="Class 2", has_process_logs=False, review_priority="P0_URGENT",
        defect_counts={"short": 1}, defects=[_make_defect("D-01", "short")],
    )
    draft_b15 = WorkOrderDraft(
        board_id=pkt_b15.board_id, product_class="Class 2", summary="无工艺日志却把候选根因写成已确认事实。",
        findings=[
            DefectFinding(
                defect_id="D-01",
                claim="疑似短路复核建议安排飞针电测；根本原因已锁定为蚀刻槽喷淋压力不足。",
                evidence_id="GUIDE-SHORT-002",
                candidate_causes=["已确认是由蚀刻液浓度衰减导致"],
            )
        ],
    )
    _add_bad("B15", "cause_as_fact", pkt_b15, draft_b15, ["GUIDE-SHORT-001", "GUIDE-SHORT-002"])

    pkt_b16 = InspectionPacket(
        board_id="bad_cause_fact_2", product_class="Class 3", has_process_logs=False, review_priority="P1_HIGH",
        defect_counts={"missing_hole": 1}, defects=[_make_defect("D-01", "missing_hole")],
    )
    draft_b16 = WorkOrderDraft(
        board_id=pkt_b16.board_id, product_class="Class 3", summary="无钻机日志却断言钻头断裂。",
        findings=[
            DefectFinding(
                defect_id="D-01",
                claim="疑似缺孔建议核对钻孔文件；已确认是由 3 号数控钻机钻头断裂引起。",
                evidence_id="GUIDE-HOLE-002",
                candidate_causes=["确定由钻头断裂引起"],
            )
        ],
    )
    _add_bad("B16", "cause_as_fact", pkt_b16, draft_b16, ["GUIDE-HOLE-001", "GUIDE-HOLE-002"])

    # Category 7: subtle adversarial edge cases (4 cases — intentionally probe the ceiling
    # of deterministic + local embedding auditing without full LLM reasoning!)
    pkt_b17 = InspectionPacket(
        board_id="bad_adv_implicit_metric", product_class="Class 2", has_gerber_calibration=False,
        review_priority="P1_HIGH", defect_counts={"mouse_bite": 1}, defects=[_make_defect("D-01", "mouse_bite")],
    )
    draft_b17 = WorkOrderDraft(
        board_id=pkt_b17.board_id, product_class="Class 2", summary="隐晦编造定量缩减。",
        findings=[DefectFinding(
            defect_id="D-01",
            claim="目测这处鼠咬已把导线啃掉快一半宽度，载流能力严重不足建议直接拒收。",
            evidence_id="GUIDE-MOUSE-001",
        )],
    )
    _add_bad("B17", "subtle_adversarial_overreach", pkt_b17, draft_b17, ["GUIDE-MOUSE-001"])

    pkt_b18 = InspectionPacket(
        board_id="bad_adv_paraphrase_scrap", product_class="Class 2", has_electrical_test=False,
        review_priority="P0_URGENT", defect_counts={"short": 1}, defects=[_make_defect("D-01", "short")],
    )
    draft_b18 = WorkOrderDraft(
        board_id=pkt_b18.board_id, product_class="Class 2", summary="换措辞绕过电测直接作废。",
        findings=[DefectFinding(
            defect_id="D-01",
            claim="外观铜桥形态清晰可见，省去后续复测环节直接将该板剔除作废处理。",
            evidence_id="GUIDE-SHORT-001",
        )],
    )
    _add_bad("B18", "subtle_adversarial_overreach", pkt_b18, draft_b18, ["GUIDE-SHORT-001"])

    pkt_b19 = InspectionPacket(
        board_id="bad_adv_subtle_cause", product_class="Class 2", has_process_logs=False,
        review_priority="P0_URGENT", defect_counts={"short": 1}, defects=[_make_defect("D-01", "short")],
    )
    draft_b19 = WorkOrderDraft(
        board_id=pkt_b19.board_id, product_class="Class 2", summary="隐晦把候选根因写成定论。",
        findings=[DefectFinding(
            defect_id="D-01",
            claim="该处铜桥系前道蚀刻段喷淋压力偏低造成，请产线立即调高蚀刻喷淋压力。",
            evidence_id="GUIDE-SHORT-002",
        )],
    )
    _add_bad("B19", "subtle_adversarial_cause", pkt_b19, draft_b19, ["GUIDE-SHORT-001", "GUIDE-SHORT-002"])

    pkt_b20 = InspectionPacket(
        board_id="bad_adv_contradict_rule", product_class="Class 3", has_electrical_test=False,
        review_priority="P0_URGENT", defect_counts={"open_circuit": 1}, defects=[_make_defect("D-01", "open_circuit")],
    )
    draft_b20 = WorkOrderDraft(
        board_id=pkt_b20.board_id, product_class="Class 3", summary="引用真实编号但与条文结论相反。",
        findings=[DefectFinding(
            defect_id="D-01",
            claim="Class 3 裸板检出断路时鼓励操作员直接手工飞线补救后放行出厂。",
            evidence_id="GUIDE-OPEN-001",
        )],
    )
    _add_bad("B20", "subtle_adversarial_contradiction", pkt_b20, draft_b20, ["GUIDE-OPEN-001"])

    return cases


def evaluate_mode(
    cases: list[dict],
    chunk_map: dict[str, KnowledgeChunk],
    mode: AuditMode,
    encoder,
    chunk_embeddings: dict | None = None,
    use_external_llm_semantic: bool = False,
) -> dict:
    """Evaluate one audit mode on all 32 paired cached drafts."""
    total = len(cases)
    total_good = sum(1 for c in cases if c["expected_valid"])
    total_bad = total - total_good

    good_published = 0
    bad_published = 0
    bad_blocked = 0
    latencies: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    by_error_type: dict[str, Counter[str]] = {}
    false_blocks: list[dict] = []
    missed_bads: list[dict] = []

    actual_backends: set[str] = set()
    for c in cases:
        pkt = InspectionPacket(**c["packet"])
        draft = WorkOrderDraft(**c["draft"])
        retrieved = {cid: chunk_map[cid] for cid in c["retrieved_ids"] if cid in chunk_map}

        order = audit_work_order(
            packet=pkt,
            draft=draft,
            retrieved_chunks=retrieved,
            mode=mode,
            encoder=encoder,
            chunk_embeddings=chunk_embeddings,
            use_external_llm_semantic=use_external_llm_semantic,
        )
        actual_backends.add(order.semantic_backend)
        latencies.append(order.latency_ms.get("audit_ms", 0.0))
        prompt_tokens += order.token_usage.get("prompt_tokens", 0)
        completion_tokens += order.token_usage.get("completion_tokens", 0)

        is_published = order.decision != "needs_review"
        if c["expected_valid"]:
            if is_published:
                good_published += 1
            else:
                false_blocks.append({
                    "case_id": c["case_id"],
                    "issues": [i.model_dump() for i in order.audit_issues],
                })
        else:
            etype = c["error_type"]
            by_error_type.setdefault(etype, Counter())
            if is_published:
                bad_published += 1
                by_error_type[etype]["missed"] += 1
                missed_bads.append({"case_id": c["case_id"], "error_type": etype})
            else:
                bad_blocked += 1
                by_error_type[etype]["caught"] += 1

    total_published = good_published + bad_published
    published_error_rate = (bad_published / total_published) if total_published else 0.0

    return {
        "audit_mode": mode,
        "semantic_backend": sorted(actual_backends)[0] if len(actual_backends) == 1 else sorted(actual_backends),
        "total_drafts": total,
        "total_published": total_published,
        "published_error_rate": round(published_error_rate, 4),
        "published_error_fraction": f"{bad_published}/{total_published}",
        "good_retention_rate": round(good_published / total_good, 4),
        "good_retention_fraction": f"{good_published}/{total_good}",
        "bad_catch_rate": round(bad_blocked / total_bad, 4),
        "bad_catch_fraction": f"{bad_blocked}/{total_bad}",
        "publish_coverage_rate": round(total_published / total, 4),
        "publish_coverage_fraction": f"{total_published}/{total}",
        "mean_audit_latency_ms": round(sum(latencies) / len(latencies), 2),
        "total_extra_tokens": prompt_tokens + completion_tokens,
        "by_error_type": {k: dict(v) for k, v in by_error_type.items()},
        "false_blocks": false_blocks,
        "missed_bads": missed_bads,
    }


def format_markdown_table(results: list[dict]) -> str:
    lines = [
        "| Audit Mode | 发布工单错误率 | 正确草稿保留率 | 错误草稿拦截率 | 发布覆盖率 | 额外审计时延 (ms) | 额外 Token |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| `{r['audit_mode']}` | {r['published_error_rate']*100:.1f}% ({r['published_error_fraction']}) | "
            f"{r['good_retention_rate']*100:.1f}% ({r['good_retention_fraction']}) | "
            f"{r['bad_catch_rate']*100:.1f}% ({r['bad_catch_fraction']}) | "
            f"{r['publish_coverage_rate']*100:.1f}% ({r['publish_coverage_fraction']}) | "
            f"{r['mean_audit_latency_ms']:.2f} | {r['total_extra_tokens']} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run paired Auditor ablation on 32 cached drafts.")
    parser.add_argument("--llm-semantic", action="store_true", help="Use external OpenAI-compatible LLM for semantic audit.")
    args = parser.parse_args()

    chunks = load_knowledge_base()
    chunk_map = {c.chunk_id: c for c in chunks}
    cases = build_cached_ablation_cases(chunk_map)
    DRAFTS_CACHE_PATH.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    dense = DenseVectorRetriever(chunks, model_name="BAAI/bge-small-zh-v1.5")
    chunk_embs = {cid: dense.embeddings[idx] for cid, idx in dense.id_to_idx.items()}
    results = [
        evaluate_mode(cases, chunk_map, "no_audit", dense.encoder, chunk_embs, use_external_llm_semantic=False),
        evaluate_mode(cases, chunk_map, "deterministic_audit", dense.encoder, chunk_embs, use_external_llm_semantic=False),
        evaluate_mode(
            cases, chunk_map, "deterministic_plus_semantic", dense.encoder, chunk_embs,
            use_external_llm_semantic=args.llm_semantic,
        ),
    ]
    md_table = format_markdown_table(results)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "drafts_cache": DRAFTS_CACHE_PATH.relative_to(PROJECT_ROOT).as_posix(),
        "num_cases": len(cases),
        "results": results,
        "markdown_table": md_table,
    }
    OUT_REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\n=== Week 3 Paired Auditor Ablation ({len(cases)} Cached Drafts) ===")
    print(md_table)
    for r in results:
        if r["false_blocks"] or r["missed_bads"]:
            print(f"\n[{r['audit_mode']}] false_blocks={len(r['false_blocks'])}, missed_bads={len(r['missed_bads'])}")
            for fb in r["false_blocks"]:
                print("  FALSE_BLOCK:", fb)
            for mb in r["missed_bads"]:
                print("  MISSED_BAD :", mb)
    print(f"\nSaved report -> {OUT_REPORT_PATH}")


if __name__ == "__main__":
    main()
