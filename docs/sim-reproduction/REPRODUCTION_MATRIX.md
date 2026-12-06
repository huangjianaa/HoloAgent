# 论文与 Flyfield 复现范围

| 论文能力 | Scylla 实现 | 差异 |
|---|---|---|
| AgentOS 技能图、执行监控、反馈重规划 | 复用 AgentOS DAG 验证与执行，真实 Nav2 与 Gazebo 反馈，浏览器事件和视觉证据 | ObjectNav 的观察、检索、重试为 Worker 状态与事件，运动为 DAG 节点 |
| 视觉语义 grounding | 本机 Qwen3-VL、配准 RGB-D、接近与新帧复核 | 开放词汇 bbox 和局部深度，模型与论文不同 |
| 主动探索 | 观测激光占据图、frontier 选点、Nav2 关闭未知格规划，另有全几何对照模式 | 仿真使用 Gazebo 真值生成图像与地图观测坐标，保留 AMCL 参考地图 |
| 快慢视觉检索 | OpenCLIP View/Object 索引、历史帧 VLM 交叠复核、在线再确认 | Flyfield 使用局部 HMSG，没有完整 Room/Floor 自动建图 |
| 论文 §4.2 的实例融合 | 自动生成对象和视角关系、位置及可用时的图文特征关联 | SAM2 mask、三路 SigLIP 融合、三维投影 IoU 本次未实现 |
| 论文 Table 1 | Flyfield 单场景的实跑轨迹、证据和独立标注评分 | HM3D-ObjNav 82.6% SR 与 42.8% SPL 为论文结果。数据、split、MSGNav 协议及同配置模型本次未接入 |
| 真机和操作 | 仿真内 ROS 2 + Gazebo TurtleBot3 | 真机导航数值、HoloBrain、HoloMotion 与全身控制不在本次验收范围 |
