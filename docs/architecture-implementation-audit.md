# HoloAgent 架构与论文功能实现差距

审计日期：2026-11-20

## 范围与结论

本清单对照当前工作区源码、[HoloAgent-0 论文](https://arxiv.org/abs/2606.23565)、[FSR-VLN 论文](https://arxiv.org/abs/2509.13733) 和 [HoloAgent 官方项目页](https://horizonrobotics.github.io/robot_lab/holoagent/)。判断“当前仿真已实现”专指 `bash holoagent.sh start` 启动的 3D 工作台；源码中存在其他硬件/离线管线，不代表它们已经接入这个工作台或在当前设备运行。

**主要结论：**当前工作台已能规划和执行单机器人任务，并从 `sim/flyfield-scanner.ply` 生成 Gazebo 碰撞投影、Nav2 占据图、网页预览和合成 RGB-D。统一模型设置同时用于 AgentOS 规划与视觉 grounding；一个共用模型服务的执行夹具已真实走通“检测 → RGB-D 投影 → 持久 HMSG → AgentOS → Nav2 → 新帧复核”，但真实模型凭据尚未配置，夹具不代表识别精度。PLY 感知前沿 v2 会按历史视角、0.5° 占据图射线遮挡、路径与转向代价选择动态观察位姿，失败目标排除或取消后重排，负视角跨重启参与去重。实例关联支持类别、空间和受限 CLIP 外观证据；用户区域纠正持久保存且明确不冒充视觉确认。2026-11-20 又完成了官方管线小规模接入：32 帧合成 RGB-D → OVO → 官方 HMSG（1 层、1 房间、8 视角、14 对象）→ `FsrVlnClient` 查询 → 工作台只读对象 → 真实 Nav2 接近导航；官方 `sh_3f` 的 343 对象查询也通过回归。它仍不是 Gazebo 真实相机成像、论文完整主动探索或正式数据集评测，也不等于长期时空记忆、可靠动态实例跟踪、通用失败恢复、HoloBrain/HoloMotion 和多机器人协作。真实 Agent 视觉模型的开放词汇检测与到达复核仍需配置后验证。[HoloAgent-0 §2–4](https://arxiv.org/html/2606.23565) [FSR-VLN §III](https://arxiv.org/html/2509.13733)

## 功能对照

| 能力 | 仓库状态 | 当前 3D 工作台状态与依据 |
|---|---|---|
| 自然语言任务拆解、技能 DAG、前置依赖校验和状态记录 | **基础能力已实现**。AgentOS runner 生成和校验 DAG，按依赖并发调度，记录节点状态和执行结果。[源码](../agentic_robot/agentOS/sandbox_test/long_horizon_text_runner.py#L331) | **范围受限**。网页 worker 只接受机器人 11、最多 20 个节点，以及导航/模拟手臂技能；导航目标映射到 PLY 场景中自动生成的四个区域。[worker](../sim/agentic_worker.py#L82) |
| 运行时反馈、失败后的澄清/重规划与恢复 | **部分实现**。任务执行会等待桥接到点反馈并记录失败；Nav2 有自身恢复行为树。 | **受限实现，动态探索失败恢复已做确定性测试**。语义目标无唯一标签时 worker 会在网页请求用户补充；只有观测到对应 Nav2 `ABORTED` 结果时才会触发一次 LLM 恢复规划，并把已完成节点排除。动态探索中的 Nav2 中止会在本次搜索内排除目标、选择新观察位姿并继续原查询，该路径已由 worker 测试覆盖；真实 LLM 重规划和全技能泛化恢复仍未做端到端验证。[worker](../sim/agentic_worker.py) [澄清 API](../sim/agentic_web.py) [恢复测试](../sim/tests/test_agentic_worker.py) |
| 真实 3D 空间记忆、开放词汇实例和坐标定位 | **离线/硬件代码存在，部署依赖未随仓库提供**。FSR-VLN 有 `FsrVlnClient`，能加载配置的 scene graph、检索对象并转换坐标；建图说明要求 RGB-D 序列、OVO 输出和 HMSG 产物，模型/数据需要另行准备。[API](../agentic_robot/fsr_vln/api.py#L44) [数据流](../agentic_robot/fsr_vln/README.md#L47) | **轻量持久记忆与官方 OVO/HMSG 小规模链路均已接通**。虚拟 RGB-D 检测可反投影并保存对象/视角/CLIP；worker 也直接加载持久图。官方管线已从 flyfield 合成 32 帧 RGB-D，构建 1 层、1 房间、8 视角、14 对象的 HMSG，并以只读 `official_ovo_hmsg` 对象接入工作台；历史标签仍要求新视角复核。原始 PLY 仍无类别标签，合成序列不是实机采集，完整在线 OVO 更新和动态几何更新未实现。[OVO 导出](../sim/export_ovo_dataset.py) [构建脚本](../sim/run_flyfield_ovo.sh) [HMSG 导入](../sim/hmsg_scene_graph.py) |
| FSR-VLN 的 HMSG 层级和 fast-to-slow 检索 | **真实实现代码存在**。硬件语义目标节点订阅 `/chat_loc_pub`，调用 FSR-VLN 查询客户端，发布地图坐标目标。[节点](../agentic_robot/core/src/navigation/semantic_goal/semantic_goal/semantic_goal_node.py#L24) | **轻量 OpenCLIP fast matching 与官方 `FsrVlnClient` 均已运行验证**。本机 512 维向量可对视角建索引并跨重启检索；官方 flyfield 图对 `plants` 命中 `0_0_5` 并还原 map 坐标，工作台对 `fsr_0_0_5` 的真实 Nav2 接近导航已成功。官方 `sh_3f` 对 `counter` 命中 `0_0_118`。网页 fast-retrieve 仍与官方查询服务分离，1152 维 OVO 特征未混入本机索引；真实 Agent VLM 的 slow refinement、正式数据集协议和指标未验证。[官方构建](../sim/run_flyfield_ovo.sh) [查询 API](../agentic_robot/fsr_vln/api.py) [轻量检索](../sim/agentic_web.py) |
| 目标视角选择、相机确认及找不到时主动探索 | **没有看到完整的 AgentOS 运行链路接入**。仓库有 perception、FAST-LIVO 和 FSR-VLN 构图组件，但没有 frontier 信息增益探索和基于视觉特征的跨时刻目标关联。 | **PLY 遮挡感知前沿与动态 Nav2 闭环已实现并验证**。当前视角无命中时最多原地转向三个 90° 方向，再由 `active_explorer.py` 根据历史视角覆盖，从 Nav2 当前可达自由空间选择 0.5 m 网格位置和 8 个朝向；v2 使用 0.5° 占据图射线近似排除墙后点，结合路径/转向代价和区域线索排序。动态目标失败会排除，超时先取消再重排；到达后校验新帧与位姿并写回 HMSG。跨视角实例默认按类别/空间近邻关联，超出时要求 1.5 m 内高 CLIP 相似且无并列候选。它仍是有限预览和二维遮挡近似，不是 OVO 语义信息增益或可靠的长期动态跟踪。[规划器](../sim/active_explorer.py) [探索 API](../sim/agentic_web.py) [对象关联](../sim/hmsg_scene_graph.py) |
| 任务历史与空间记忆更新 | **部分实现**。G1 多机器人 chatbot 会写 `task_memory` 下的 session progress、summary、DAG 记录和 history index；它的规划 prompt 只包含当前系统提示与当前用户指令，没有读取历史任务作为规划上下文。[写入位置](../agentic_robot/chatbot/g1/g1chat_demo_multirobot_dag.py#L139) [历史索引](../agentic_robot/chatbot/g1/g1chat_demo_multirobot_dag.py#L352) [规划输入](../agentic_robot/chatbot/g1/g1chat_demo_multirobot_dag.py#L459) | **工作台新接入基础 episodic memory**：每个终态任务写入 `memory/episodes.jsonl`，下一任务最多把最近 4 条历史经验加入 planner prompt；场景图观测跨服务重启保存。到达后的正/负视觉复核会关联相机视角和对象节点；后续检出可把“上次未找到”更新为“再次观测到”。这不能可靠判断目标已移动/消失，不能恢复中断 DAG；用户纠正已可通过 `/api/scene-graph/correction` 持久写入区域关系和历史证据，但明确 `visual_confirmation=false`，不直接改写视觉状态或伪造坐标。[记忆实现](../sim/agent_memory.py) [任务监督](../sim/agentic_web.py) [HMSG](../sim/hmsg_scene_graph.py) 论文要求保存执行/恢复轨迹、结果摘要，并由新观测和技能结果更新相关子图。[论文 §4.4–4.5](https://arxiv.org/html/2606.23565#S4)
| 语音交互和运行时视觉感知 | **仓库有单独组件**：G1 chatbot 的 ASR/TTS/LLM 代码和 perception 启动脚本存在，需相应设备、服务和模型。[介绍与依赖](../docs/user_guide/Intruduction.md#L41) [语音代码](../agentic_robot/chatbot/g1/README.md) | **当前工作台只有文本输入**，没有麦克风、ASR、实时检测或视觉验证接入。FSR-VLN 的硬件入口支持文本/语音链路，但不能据此认为网页仿真已具备语音能力。[仿真 UI](../sim/web/index.html#L1) |
| 抓取、放置等具身操作（HoloBrain） | **存在机器人专用动作与技能接口；完整模型后端不在当前仿真里**。项目文档把 HoloBrain 指向外部 RoboOrchardLab 实现。[相关组件](../docs/user_guide/Intruduction.md#L251) | **未实现真实操作**。TurtleBot3 没有机械臂；arm 接口只模拟技能完成，不会抓取、放置、开门或验证物体状态。[仿真说明](../sim/README.md#L116) |
| 人形全身动作/移动控制（HoloMotion） | **有 Unitree 机器人专用控制脚本；基础模型/完整训练部署工作流是外部项目**。[相关组件](../docs/user_guide/Intruduction.md#L259) | **未接入**。当前机器人是 TurtleBot3 Waffle，挥手只是模拟 ACK，没有人形关节控制、平衡反馈或全身动作。[场景说明](../sim/README.md#L396) |
| 多机器人/跨本体任务调度 | **基础多机器人 DAG 与 HTTP 桥接代码存在**，runner 的 robot URL 配置支持 11–16，仓库有多机器人规划示例。[runner](../agentic_robot/agentOS/sandbox_test/long_horizon_text_runner.py#L107) [示例](../agentic_robot/agentOS/sandbox_test/test_multi_robot_long_instruction.py) | **网页仿真仅单机器人 11**；worker 会拒绝其他机器人。没有共享空间记忆、按能力/安全状态分配本体或在机器人受阻时转交任务。[worker](../sim/agentic_worker.py#L82) 论文描述了这类跨本体能力和示范。[论文 §3.6](https://arxiv.org/html/2606.23565#S3.SS6) |
| 论文里的量化评测与真实机器人闭环 | **评测脚本/真实平台部署不能由本地仿真替代**。论文报告 HM3D-ObjNav 的 SR/SPL、实机 Top-1/Top-5 目标到达与真实机器人演示。[论文 §5](https://arxiv.org/html/2606.23565#S5) | **未复现论文评测**。PLY 场景已重载到 Gazebo/Nav2 并确认导航就绪，但没有运行 HM3D-ObjNav、FSR-VLN 四数据集检索评测或实机结果。 |

## HoloAgent-1 路线图

当前仓库 README 将 HoloAgent-1 的 HoloBrain 通用灵巧操作、HoloMotion 全身移动操作、主动探索 Agent-Loop、纯视觉自主建图/定位/导航/避障列为未完成项；见 [README 发布状态](../README.md#L122)。这与 HoloAgent-0 论文中已有外部/专用后端的演示不矛盾：前者是当前仓库的后续发行清单，后者是论文报告的系统级研究能力。

## 建议实施顺序

1. **配置真实统一模型并校准视觉闭环**：使用同一支持图像的模型完成真实目标检出、对象级 CLIP 精化、对象导航、到达复核与恢复，记录准确率和阈值；现有统一配置和执行夹具不能替代该步骤。
2. **从离线 OVO 接入扩展到持续在线更新**：增加更多轨迹与真实传感器输入，校准实例标签和房间关系，把新观测持续合并到官方图，并运行 FSR-VLN/HM3D 的正式检索与导航指标。当前 32 帧 smoke 只证明管线可运行。
3. **再扩展硬件技能与协作**：接入 HoloBrain/HoloMotion 的具体模型和机器人执行器，增加多机器人共享记忆/能力调度，最后进行实机目标到达和跨本体评测。

## 一手资料

- [HoloAgent-0 论文（arXiv HTML）](https://arxiv.org/html/2606.23565)
- [FSR-VLN 论文（arXiv HTML）](https://arxiv.org/html/2509.13733)
- [HoloAgent-0 官方项目页](https://horizonrobotics.github.io/robot_lab/holoagent/)
- [HoloAgent 官方仓库](https://github.com/HorizonRobotics/HoloAgent)
- [FSR-VLN 仓库内官方实现说明](../agentic_robot/fsr_vln/README.md)
