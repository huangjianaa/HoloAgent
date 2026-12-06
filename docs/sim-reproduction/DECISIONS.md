# 复现设置

| 项目 | 决策 |
|---|---|
| 原始资产 | Flyfield 的 PLY 是 degree-0 SH 3DGS，wxyz、log scale 和 opacity logit。世界为 PLY 原坐标的 Z-up、米 |
| 渲染 | Spark 从原始 3,451,651 个高斯构建视图相关 LOD。原先的 50 万高斯预览用于旧运行实例兼容。离屏 CPU 或 gsplat CUDA 读取完整资产，使用相同 SH 颜色解码、光学坐标与视锥保护带 |
| 派生哈希 | 完整高斯 `4264b9b9e464fb31421e710ac798f093b2991322db542a683ecbb8b86e80b670`，浏览器 LOD `5e579ad85b1ae9e8c7033b753b87f0597895f8a918504cf22908f328c92e78fc` |
| 深度 | 光轴 z 米。CPU 使用累积不透明度首次越过 0.5 的高斯中心深度。CUDA 使用 gsplat 的 opacity 加权期望深度，alpha 小于 0.5 时无效。无效值在 NPZ 为 NaN，PNG16 以 0 表示无效，其余为毫米。注册到同一 RGB 光学坐标系，x 右、y 下、z 前 |
| 相机 | 640×480、水平 60°，近远面 0.15–18 m，虚拟传感器距 base 地面约 0.52 m，向上抬 0.14 rad。ROS TF 使用 `sim_rgbd_optical_frame`，图像使用 Gazebo 真值，AMCL 仍驱动 Nav2 |
| 接近位姿 | 根据可达性、约 1.8 m 观察距离、移动距离及原观测方向排序。到点后等待新 RGB，再检查实例身份和 ≤ 2.35 m 水平距离 |
| VLM | 本地 `Qwen3-VL-2B-Instruct-Q4_K_M` 和 Q8_0 视觉投影器，模型 revision `52d6c8ffea26cc873ac5ad116f8631268d7eb503`。llama.cpp `b12726`，实跑包括 CPU 和 RTX 3060 Ti Vulkan |
| 快速检索 | OpenCLIP `xlm-roberta-base-ViT-B-32:laion5b_s13b_b90k`，512 维。权重 revision `506d40eb551f4801a1c27fc20a31c7b8f590deda`。本机 CPU 运行 |
| 兼容性 | `holoagent.sh` 保留原入口。旧非 Agentic 场景生成工具及其 fixture 保留几何点位样本，ObjectNav 的默认生成与运行路径无旧点位 |
| 安装位置 | 推理二进制、权重、浏览器测试环境和证据保存在被 Git 忽略的仿真运行目录。运行镜像继续使用本机准备的 `holoagent-sim:latest`，C++17 和 OpenMP 在启动时编译渲染模块 |
