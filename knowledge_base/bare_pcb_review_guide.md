---
chunk_id: GUIDE-SHORT-001
defect_class: short
title: 疑似短路（铜桥）外观复核与电测确认规范
source: "PCB-Vision-Agent Bare-Board AOI Review Guide (Ref: IPC-A-600 / IPC-6012)"
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 若缺少飞针/治具电测结果，仅可标注为“疑似短路（suspected_short）”并建议电测复核，禁止仅凭单张外观图判定最终报废。
keywords:
  - short
  - 短路
  - 铜桥
  - 连线
  - 飞针测试
  - 电测复核
  - 连通性
---
### 判定边界与复核动作
1. **缺陷性质**：两条独立电气网络之间的多余铜连接（铜桥/短路）在 Class 1、Class 2、Class 3 均属于**致命电性缺陷**，不允许放行出厂。
2. **外观证据局限**：AOI 光学图像仅能反映表面反光异常，可能受氧化痕迹、异物灰尘或未见板型走线干扰，因此视觉检出框只能表述为**“疑似短路（suspected_short）”**。
3. **强制下一步取证**：优先级设为最高（P0），建议先对照外扩 80px 局部高清裁剪图进行人工目视初筛，并安排**飞针测试（Flying Probe）或治具通断电测**确认相邻网络绝缘阻抗。

---
chunk_id: GUIDE-SHORT-002
defect_class: short
title: 裸板短路（铜桥）常见前道工艺候选根因与排查方向
source: "PCB-Vision-Agent Bare-Board AOI Process Manual (Ref: IPC-6012)"
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 缺少前道蚀刻/曝光工艺参数记录时，只能输出“候选工艺根因（candidate_causes）”，不得写成已确认故障源。
keywords:
  - short
  - 短路
  - 蚀刻不足
  - 干膜残留
  - 曝光污染
  - 候选根因
  - 工艺排查
---
### 候选工艺根因（需结合产线记录核实）
1. **蚀刻不足（Under-etching）**：蚀刻液浓度衰减、喷淋压力不均或传送速度过快，导致细密走线间隙的底铜未能完全蚀除。
2. **曝光/显影异常**：曝光底片附着灰尘异物、干膜贴合起泡或显影不彻底，造成非线路区残留抗蚀膜。
3. **跨板型 AOI 过杀排查**：对于从未训练过的新母板版型（如高密度布线板），密集平行走线或特定拐角易触发高误报，若电测导通正常则应归类为 AOI 视觉过杀并回流难负样本。

---
chunk_id: GUIDE-OPEN-001
defect_class: open_circuit
title: 疑似断路（导线断裂）外观复核与电测确认规范
source: "PCB-Vision-Agent Bare-Board AOI Review Guide (Ref: IPC-A-600 / IPC-6012)"
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 若缺少电测通断数据或放大显微复检结果，应保持“疑似断路（suspected_open_circuit）”表述并安排电测复核。
keywords:
  - open_circuit
  - 断路
  - 断线
  - 开路
  - 电测
  - 导通测试
  - 高危缺陷
---
### 判定边界与复核动作
1. **缺陷性质**：导电图形完全断开导致信号或供电路径中断，在 Class 1、Class 2、Class 3 均属于**致命功能性缺陷**，不允许未经批准的放行。
2. **外观复核要点**：高危优先级（P0）。建议优先查看外扩 80px 局部裁剪图区分“真铜线断裂”与“表面阻焊/污渍遮挡”，并安排**飞针/治具导通电测**验证网络开路。
3. **处置原则**：确认开路后，原则上隔离判报废；仅在客户明确书面允许且符合对应 Class 返修协议时，方可评估合规补线方案（Class 3 通常禁止随意飞线返修）。

---
chunk_id: GUIDE-OPEN-002
defect_class: open_circuit
title: 裸板断路常见前道工艺候选根因与排查方向
source: "PCB-Vision-Agent Bare-Board AOI Process Manual (Ref: IPC-6012)"
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 无前道工艺日志时仅列为候选根因，建议同步核查同批次板是否存在重复坐标开路。
keywords:
  - open_circuit
  - 断路
  - 过蚀刻
  - 划伤
  - 干膜破损
  - 曝光划痕
  - 候选根因
---
### 候选工艺根因（需结合同批次数据排查）
1. **过度蚀刻（Over-etching）**：蚀刻时间过长或药水活性过高，导致细导线被侧蚀切断。
2. **干膜破损或底片划伤**：贴膜前板面清洁不良导致干膜附着力不足脱落，或曝光底片局部划痕引起局部未曝光。
3. **机械划伤**：前道搬运、叠板或刷板工序中的硬物擦伤细铜线。若同批次多块板在**相同坐标**重复出现断路，应优先排查曝光底片或 LDI 光学镜头污染。

---
chunk_id: GUIDE-HOLE-001
defect_class: missing_hole
title: 缺孔（漏钻过孔/安装孔）外观复核与钻孔文件核对规范
source: "PCB-Vision-Agent Bare-Board AOI Review Guide (Ref: IPC-A-600 / IPC-6012)"
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 若缺少原始 Drill（钻孔）或 Gerber 文件对照，需转人工核对设计孔位图，避免将设计无孔实心焊盘误判为缺孔。
keywords:
  - missing_hole
  - 缺孔
  - 漏钻
  - 过孔
  - 安装孔
  - Gerber
  - Drill
  - 钻孔核对
---
### 判定边界与复核动作
1. **缺陷性质**：导通孔（Via）或插件安装孔漏钻会直接导致多层板层间断路或后续装配干涉，在 Class 1/2/3 均属高危结构缺陷（复核优先级 P1）。
2. **必要交叉取证**：对照原始 **Excellon Drill / Gerber 钻孔层文件** 核实该焊盘坐标是否确为设计孔位，排除测试点（Test Pad）或盲埋孔表面封铜造成的视觉误判。
3. **处置原则**：经钻孔文件确认漏钻后，涉及金属化过孔（PTH）的漏钻板通常无法简单补钻（缺少孔壁沉铜），应隔离报废并追查整批首件。

---
chunk_id: GUIDE-HOLE-002
defect_class: missing_hole
title: 裸板缺孔常见钻孔工序候选根因与排查方向
source: "PCB-Vision-Agent Bare-Board AOI Process Manual (Ref: IPC-6012)"
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 缺少钻机断刀日志与 CAM 程序版本时，仅作为候选根因记录并提示核查数控钻机日志。
keywords:
  - missing_hole
  - 缺孔
  - 断钻
  - 钻头断裂
  - 钻孔堵塞
  - CAM程序
  - 候选根因
---
### 候选工艺根因
1. **钻头断裂未及时检出（Broken Drill Bit）**：微孔钻咀磨损超寿命断裂，且钻机断刀检测传感器未触发停机，导致后续孔位连续漏钻。
2. **CAM 钻孔程序漏编或选刀错误**：工程资料转换时遗漏部分孔径分组，导致整批同位置系统性缺孔。
3. **孔内异物/树脂塞孔异常**：叠板钻孔排屑不良或后道绿油误堵孔导致外观呈现“实心无孔”假象，建议结合背光透射检查确认。

---
chunk_id: GUIDE-MOUSE-001
defect_class: mouse_bite
title: 鼠咬（导线边缘缺口）Class 1/2/3 分级复核与线宽缩减原则
source: "PCB-Vision-Agent Bare-Board AOI Review Guide (Ref: IPC-A-600 / IPC-6012)"
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 仅凭像素框无法计算精确物理线宽缩减比例；缺少 Gerber 设计线宽与像素-毫米标定值时，必须记录 missing_inputs 并建议二次光学量测，禁止编造具体缩减百分比。
keywords:
  - mouse_bite
  - 鼠咬
  - 边缘缺口
  - 线宽缩减
  - 载流能力
  - Class 1
  - Class 2
  - Class 3
---
### 分级复核原则（参考 IPC-A-600 / IPC-6012 导线缺口逻辑）
1. **核心卡控指标**：鼠咬本质是导线边缘铜箔局部缺失，风险在于**局部线宽变窄导致阻抗异常或大电流发热烧断**。验收核心是衡量“缺口造成的导线宽度缩减比例”以及“剩余最小线宽是否低于设计底线”。
2. **分级宽严差异**：
   - **Class 1（消费类）**：在满足最小电性载流且不引发断线风险前提下，允许较宽的局部线宽缩减容忍度；
   - **Class 2（工业/通信）**：对线宽缩减比例与缺口长度有明确上限，超标需隔离评估或报废；
   - **Class 3（车规/医疗/航空高可靠）**：对线宽缩减要求最严格，轻微深缺口即可能判不合格，且通常需严格限制返修。
3. **取证要求**：需使用二次元光学测量仪结合 Gerber 设计线宽实测剩余铜宽后方可给出最终放行/报废结论。

---
chunk_id: GUIDE-MOUSE-002
defect_class: mouse_bite
title: 鼠咬缺陷常见前道工艺候选根因与排查方向
source: "PCB-Vision-Agent Bare-Board AOI Process Manual (Ref: IPC-6012)"
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 缺少显影/蚀刻巡检记录时仅输出候选根因。
keywords:
  - mouse_bite
  - 鼠咬
  - 侧蚀
  - 抗蚀膜破损
  - 显影不良
  - 候选根因
---
### 候选工艺根因
1. **干膜边缘翘起或局部破损**：前处理微蚀不均或贴膜温度/压力不足，导致铜线边缘干膜渗液被蚀刻液啃出缺口。
2. **曝光能量不足或底片局部脏污**：线路边缘光刻胶固化不充分，在显影阶段被冲掉一小块。
3. **蚀刻喷嘴局部冲击过强**：造成导线单侧局部过度侧蚀。

---
chunk_id: GUIDE-SPUR-001
defect_class: spur
title: 毛刺（导线边缘尖刺）电气间隙复核与跨板误报排查规范
source: "PCB-Vision-Agent Bare-Board AOI Review Guide (Ref: IPC-A-600 / IPC-6012)"
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 缺少 Gerber 最小设计线距与像素-毫米标定值时，无法自动算出精确剩余电气间隙，须记录 missing_inputs 并建议人工二次量测。
keywords:
  - spur
  - 毛刺
  - 尖刺
  - 电气间隙
  - 线距缩减
  - 跨板误报
  - 裁剪图复核
---
### 判定边界与复核动作
1. **核心风险**：导线边缘伸出的多余铜尖刺会**缩小相邻导线间的最小电气间隙（Conductor Spacing）**，在高压下易产生尖端放电、迁移短路或后续焊接连锡。
2. **分级复核原则**：Class 3 对最小电气间隙缩减容忍度最严，Class 2 次之，Class 1 最宽；若毛刺未导致剩余间距低于该 Class 对应设计最小值且无脱落风险，可按规范评估是否允许或谨慎修整（Class 3 严控机械刮除修整）。
3. **跨板视觉误报提醒**：在未见新母板版型上，常规 45°/90° 密集走线拐角或焊盘泪滴过渡处易被视觉模型误判为毛刺（尤其低置信度框），**必须优先人工复看外扩 80px 裁剪图确认是否为真毛刺**。

---
chunk_id: GUIDE-SPUR-002
defect_class: spur
title: 毛刺缺陷常见前道工艺候选根因与排查方向
source: "PCB-Vision-Agent Bare-Board AOI Process Manual (Ref: IPC-6012)"
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 缺少蚀刻/显影记录时仅作候选根因记录。
keywords:
  - spur
  - 毛刺
  - 蚀刻不净
  - 显影残留
  - 曝光噪点
  - 候选根因
---
### 候选工艺根因
1. **显影不彻底或抗蚀膜残留**：线路边缘残留微小未溶干膜，阻挡蚀刻液形成尖刺。
2. **蚀刻参数偏弱或药水铜离子偏高**：蚀刻速率下降，导线边沿铜箔清理不干净。
3. **底片局部针孔/异物或 LDI 曝光噪点**：在走线边缘引入额外曝光点。

---
chunk_id: GUIDE-COPPER-001
defect_class: spurious_copper
title: 余铜（绝缘区残留铜箔）电气间隙与孤立铜点复核规范
source: "PCB-Vision-Agent Bare-Board AOI Review Guide (Ref: IPC-A-600 / IPC-6012)"
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 缺少 Gerber 线距标定时，无法自动判定孤立余铜到最近导线的精确物理间距，须标注 missing_inputs 并建议人工测量。
keywords:
  - spurious_copper
  - 余铜
  - 残铜
  - 孤立铜
  - 绝缘区
  - 爬电距离
  - 电气间隙
---
### 判定边界与复核动作
1. **核心风险**：空白基材绝缘区残留的多余铜斑或铜点可能缩短两条独立网络之间的**最小电气间隙/爬电距离**，或在后续 SMT 焊接中成为焊锡桥接跳板。
2. **分级复核原则**：
   - 若余铜位于两条导线之间且明显缩减了有效绝缘间距，在 Class 2/3 下通常判为不合格，需隔离或按受控工艺评估；
   - 若为大面积空白区的微小孤立残铜且远离所有导电网络，需结合产品等级（Class 1/2/3）与客户外观协议决定是否允许或修除（Class 3 对基材区残铜容忍度极低）。
3. **取证动作**：优先核对局部裁剪图确认余铜是否附着于阻焊下方或处于高压/细间距关键网络区域。

---
chunk_id: GUIDE-COPPER-002
defect_class: spurious_copper
title: 余铜缺陷常见前道工艺候选根因与排查方向
source: "PCB-Vision-Agent Bare-Board AOI Process Manual (Ref: IPC-6012)"
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 缺少蚀刻线与前处理记录时仅列为候选根因。
keywords:
  - spurious_copper
  - 余铜
  - 残铜
  - 蚀刻不充分
  - 退膜不净
  - 抗蚀膜污染
  - 候选根因
---
### 候选工艺根因
1. **蚀刻槽喷淋盲区或药水失衡**：造成板面局部空白区铜箔未被完全蚀除。
2. **前道异物附着或油墨/干膜点状污染**：污染物充当“临时抗蚀层”保护了下方本应被蚀除的铜箔。
3. **板面氧化或水洗不净**：导致蚀刻液难以均匀润湿铜面，留下点状残铜。

---
chunk_id: GUIDE-GEN-001
defect_class: general
title: 必需输入缺失（缺产品等级 Class 或缺物理尺寸标定）强制转人工策略
source: PCB-Vision-Agent Quality Governance Policy
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 当 product_class 缺失时强制阻断自动放行并输出 needs_review；当缺少 Gerber/物理标定时允许输出复核建议但必须显式列出 missing_inputs。
keywords:
  - product_class
  - Class 1
  - Class 2
  - Class 3
  - 缺少产品等级
  - 缺失输入
  - 转人工
  - needs_review
  - 标定
---
### 治理规则（防越权判定）
1. **产品等级（Class 1/2/3）必须由外部工单给定**：相机图像本身不包含产品用途信息，绝不允许模型从外观图猜测产品等级。若 `product_class` 为空，Auditor 必须拦截并输出 `decision = needs_review`。
2. **缺少物理尺寸标定与图纸时的边界**：纯像素框面积（`bbox_area_px2`）不能替代物理毫米测量值。涉及线宽缩减（鼠咬）或最小线距（毛刺/余铜）定量判定时，必须在工单 `missing_inputs` 中诚实声明缺少 Gerber 标定，并给出人工量测建议。

---
chunk_id: GUIDE-GEN-002
defect_class: general
title: 视觉跨板型误报（过杀）复核与难负样本回流规范
source: PCB-Vision-Agent Quality Governance Policy
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 遇到低置信度或密集重复告警时，优先提示人工复看外扩 80px 裁剪图，不直接下达整板报废指令。
keywords:
  - 误报
  - 过杀
  - 跨板
  - 域偏移
  - 低置信度
  - 裁剪图
  - 难负样本
  - Board 10
---
### 跨母板域偏移处置规范
1. **典型现象**：当 AOI 模型首次面对全新 PCB 母板版型时，密集走线拐角或特殊铜箔图案容易在 `short` 与 `spur` 类别上产生批量误报（过杀）。
2. **复核流程**：对置信度接近阈值（如 `0.35 ~ 0.55`）或单板密集告警的 `short`/`spur` 框，工单应引导质检员优先逐一复核外扩 80px 裁剪图，高危短路配合飞针电测二次确认。
3. **持续闭环**：经人工确认的误报图应收集为难负样本（Hard Negatives），用于后续模型增量微调以降低产线过杀率。

---
chunk_id: GUIDE-GEN-003
defect_class: general
title: 知识库适用范围声明（刚性裸板 vs PCBA 装联/挠性板边界）
source: PCB-Vision-Agent Quality Governance Policy
version: "1.0"
applicable_classes:
  - Class 1
  - Class 2
  - Class 3
applicable_process: bare_pcb_aoi
missing_input_policy: 若用户查询涉及 PCBA 焊接装联（IPC-A-610）、挠性板 FPC（IPC-6013）或非本库覆盖的测试标准，必须拒绝强行作答并转人工（needs_review）。
keywords:
  - 适用范围
  - 边界
  - 裸板
  - IPC-A-600
  - IPC-6012
  - IPC-A-610
  - PCBA
  - 装联
  - 拒答
---
### 标准边界声明
1. **本库覆盖**：刚性裸板 PCB 蚀刻后外观 AOI 复核（`missing_hole`、`mouse_bite`、`open_circuit`、`short`、`spur`、`spurious_copper`），验收体系对应 **IPC-A-600** 与 **IPC-6012**。
2. **本库不覆盖**：
   - 元器件贴片与焊接缺陷（如虚焊、连锡、立碑、锡球、极性反装 —— 属 **IPC-A-610** PCBA 装联标准）；
   - 挠性印制板 FPC 弯折裂纹与覆盖膜剥离（属 **IPC-6013**）；
   - 高频板材介电常数、热冲击/切片金相实验室测试。
3. **越界处理**：遇到不覆盖的场景时，检索与审计模块应明确返回“无适用证据（`no_sufficient_evidence`）”并转交对应工艺工程师人工处理。
