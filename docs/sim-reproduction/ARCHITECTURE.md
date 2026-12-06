# Scylla 仿真数据流

```text
Flyfield PLY
  ├─ 原始 PLY HTTP → Spark WebGL2 自由相机与视图相关 LOD
  ├─ 原始 PLY → gsplat CUDA → Unix socket → 离屏光轴 RGB-D
  └─ scene.py → 二维地图和 Gazebo 静态碰撞体
Gazebo ModelStates → ply_camera.py → 配对帧和 K/T → Web / VLM
Gazebo LaserScan → ObservedMap → /observed_map → Nav2 全局代价地图
任务 → 当前帧 / CLIP 历史候选 → VLM → 深度定位 → AgentOS DAG
AgentOS → 仿真导航适配 → Nav2 → Gazebo → 新帧和距离复核 → 终态
```

- 原始 PLY 与 ZeroAgent 2.0 的 Flyfield 文件 SHA-256 一致。网页使用 Spark 2.4.0 直接载入完整资产。后端可启动同一 CUDA 12.1 镜像中的 gsplat 1.5.3。ROS 2 进程通过独立实例的 Unix socket 提交一次相机位姿并接收一对 RGB 和深度。
- `prebuilt_geometry` 使用由扫描生成的全部可通行几何。该模式保留原部署的 Nav2 地图和 AMCL。
- `online_unknown` 从全未知栅格起步。初始配置共享地图分辨率与边界标定。真实仿真激光射线更新 free、occupied 和 unknown。探索和接近点计算只使用这一观测图。Nav2 全局静态图订阅 `/observed_map`，关闭未知格规划。Gazebo 完整碰撞几何与 AMCL 的参考地图留在仿真侧。局部代价地图继续使用实时激光。
- `sim/agentic_web.py` 从带版本号的同帧 RGB-D 反投影 3D 候选。Qwen 先给候选框，再独立描述裁剪的物体类别，最后比较描述和任务目标。失败回复和裁剪证据加到任务 trace。
- `sim/hmsg_scene_graph.py` 记录来自实际观察的 View 和 Object，由位置、类别以及可用时的 CLIP 特征关联。旧或异源扫描记忆按源 SHA 和坐标变换失效。ObjectNav 启动关闭外部官方 HMSG 挂载加载以及旧区域导航。
- `sim/agentic_worker.py` 使用既有 AgentOS DAG 验证器和执行器。当前场景 ObjectNav 由已定位候选生成单目标接近技能，观察、CLIP 检索、历史慢速复核、发现、运动和到达验证出现在事件里。未知模式下较远目标先走到已知的可达观察点。
- `sim/evaluation/score.py` 在宿主机上读取结束后的轨迹及独立评审清单。清单在 `.artifacts/holoagent-repro/`，该目录不属于仿真容器的 `sim/` 挂载。
