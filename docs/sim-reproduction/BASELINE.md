# Scylla 仿真复现基线

2026-11-25（北京时间）。计划指定的 Scylla 是主仓库的独立 Git 工作树。开始时分支为 `reproduce-webui-vlm-sim`，提交 `1ea0c398336de316c00cf52dae4a3b773bba0f8b`，工作树干净。主工作树的未跟踪 `plan.md` 在原位置保留。官方 `main` 为 [ef14d31](https://github.com/HorizonRobotics/HoloAgent/tree/ef14d3152ca6246d8ae64920694c6c74581d246c)，也是本地仿真提交的父提交。

| 项目 | 现场证据 |
|---|---|
| Flyfield | 193,292,819 B，SHA-256 `0671723e5fa8a421f58cab497c698df4ee14e7b4c8fbf6893b6106713f857866` |
| PLY | binary little endian，3,451,651 顶点，14 个 float 字段，无面、纹理或高阶 SH。位置、wxyz 四元数、三个对数尺度、opacity logit、三个 DC SH 系数。扫描所有字段均有限 |
| 边界 | x [-22.793,19.106]，y [-11.203,12.997]，z [-1.996,5.358]。源码按 Z-up、米和单层地面使用，PLY 无标定元数据 |
| 主机 | Ubuntu 24.04.5 x86_64，i5-12400F，31 GiB RAM，RTX 3060 Ti 8 GiB，NVIDIA 595.99.02，Docker 29.1.3 |
| ROS | 主机无 /opt/ros。现有镜像内为 Humble、Gazebo Classic、CycloneDDS，GPU 设备可见，Gazebo 设置软件 OpenGL |
| 运行实例 | Scylla 原服务 ROS 42、Web 8080、桥接 8000、Gazebo 11345。主工作树 ROS 52 在独立端口运行，保留 |
| 权限 | 当前进程 no-new-privileges，sudo 提权失败。用户已属 docker 组，原入口可由普通用户执行 |
| 启动基线 | `bash -n holoagent.sh`、`bash holoagent.sh status` 成功。现有 42 的 Web、Nav2、桥接就绪。模型无凭据，CLIP 未安装 |
| 历史任务 | 原 ROS 42 已存储区域 1 → 模拟挥手 → 区域 4 的完成 trace。复制原截图并采集运行状态和相机到 `sim/runtime/reproduction-baseline/` |
| 回归 | 修改前 `cd sim && runtime/test-venv/bin/python -m unittest discover -s tests -p 'test_*.py'`，65 项通过 |

入口 `holoagent.sh` 启动 `sim/run_agentic.sh`，容器挂载 sim 源码，再由 `agentic_simulation.sh` 运行场景生成、Nav2、ROS 适配器、PLY 相机、桥接和 Uvicorn。场景转换在 `sim/scene.py:generate` 生成 Gazebo 碰撞柱、PGM 地图和浏览器点云。旧渲染只保留采样中心、RGB、单一尺寸及透明度，着色忽略椭圆旋转与深度排序。旧相机在 `ply_projection.py` 里使用圆点 z-buffer，在 `ply_camera.py` 根据 Gazebo 真值位姿发布配对 RGB/Depth。

区域链路源自 `scene.py:_select_waypoints`，经旧 Web 点位按钮、HMSG 别名和 Worker 提示到 `chat_signal_pub`、`sim_nav_adapter.py` 与 Nav2。移动由 Gazebo/Nav2 实际执行。视觉逻辑位于 `agentic_web.py:ground_scene_graph_target`，已具备发送机器人相机 PNG、深度反投影、HMSG 记录的接口。Worker 已具备环视、移动探索、到点复核和重试，但任务入口存在区域回退，探索用完整 PLY 点覆盖及完整几何计算。
