# Flyfield 实跑与独立评估

测试日期为 2026-11-25（北京时间）。代码基线是 `1ea0c398`，测试运行包含 Scylla 工作树内的本次改动。仿真镜像 ID 为 `sha256:389bc88b3ba44d878ce9b40cabb8f2e4f44ddfd76eee505e9d57ba97e8ba9648`。

| 用例 | 结果与证据 |
|---|---|
| 假山可见起点，预建几何 | PASS。原点相机框出目标，Nav2 行驶 5.95 m，终点 2.05 m 内可见目标，采样机器人足迹无占据格重叠。证据在 `sim/runtime/reproduction-e2e/visible64/` |
| 假山不可见起点，在线地图冷记忆 | PASS。ROS 68，初始 CLIP 索引为空并且首帧无检测，真实转向后发现。Gazebo 行驶 6.05 m，新帧和基于扫描的独立标注均通过，采样足迹无占据格重叠。开始和结束后的已知格数 16,023 → 23,064。证据在 `sim/runtime/reproduction-e2e/online68/` |
| 同目标热记忆 | PASS。ROS 66 背向目标开始，CLIP 相似度 0.2122，历史 VLM 框复核后再次转向并以新帧确认。两次当前观察和一次历史查验。证据在 `sim/runtime/reproduction-e2e/warm66/` |
| 黑色办公椅 | PASS。ROS 67，两个候选出自图像，选定一张椅子，行驶 1.76 m 后新帧确认。参考点与最近标注表面距离分别记录在评分文件。证据在 `sim/runtime/reproduction-e2e/chair67/` |
| 黄色垫子从 Web 提交 | FAIL。实际 Web 表单提交 202，检测到多处黄色表面，三次接近后未通过同一实例复核。证据在 `sim/runtime/reproduction-e2e/ui-alternative.log` |
| 不存在的紫色长颈鹿 | 无误报成功。ROS 66 实际探索两个 frontier，首个到达后记录真实机器人视角，第二个发生约 1.27 m 的 Nav2 目标与相机真值位置误差，任务返回失败。修复后遇到偏差会按到达后的实际位姿重观测，这项恢复尚缺第二次实跑证据。证据在 `sim/runtime/reproduction-e2e/absent66/` |
| 中途取消 | PASS。真实转向中调用 stop，任务 cancelled，Nav2 目标清空，等待稳定后再测两秒位移小于 1 mm。证据在 `sim/runtime/reproduction-e2e/cancel67/result.json` |
| 浏览器 | Chrome 158 / SwiftShader，以真实运行服务检查 RGB、点云、Robot View、占据地图并切换 20 次，未出现 JS 错误。证据在 `sim/runtime/reproduction-browser/delivery66/` 和 `delivery68/` |
| 原区域目标 | PASS。仿真入口旧目标文本返回 422，`POST /trigger/one_point_1` 返回 410。其他旧部署历史数据保留 |

独立评估器在宿主运行。标注选取原始 RGB 中的目标表面像素和配对深度。记录最近标注表面距离，同时保留单参考点距离以供比较。当前距离阈值 2.35 m。最短路取同一占据图上有实景证据的有限参考视点集合，允许八邻域且禁止切角，足迹半径为 0.22 m。执行路径从采集的 Gazebo 轨迹计算，并按 0.033 m 以内间隔检查占据格重叠。这个稀疏集合和评估器与标准 HM3D 协议不同。

- 预建几何假山单例 SR 100%，SPL 100%。在线假山单例 SR 100%，SPL 99.5%。无目标样本一次，假成功 0。
- ROS 68 成功任务的 3 次主图 grounding 耗时为 411、765、858 ms。另有 4 次裁剪及匹配模型调用。原色相机在本机随 3D 场景复杂度约 0.3–1.0 s 每帧。浏览器脚本测 WebGL CPU 提交耗时，暂缺可比的硬件交互 FPS 和长时显存 p95。
- 早期已保存的失败包括过近导致目标裁切、并发负载下视觉请求超时、Vulkan 首次冷编译超时、将蓝色设备误认作目标以及早期裁剪 PNG 尺寸错误。修复后的 ROS 68 再次完成假山冷启动闭环。当前小模型裁剪描述仍有类别用词漂移，评估采用独立的最终画面与物理距离检查。

运行检查

```bash
PYTHONDONTWRITEBYTECODE=1 sim/runtime/test-venv/bin/python \
  -m unittest discover -s sim/tests -p 'test_*.py'
git diff --check
bash -n holoagent.sh sim/agentic_simulation.sh sim/run_agentic.sh sim/publish_initial_pose.sh
node --check sim/web/app.js
node --check sim/web/scene3d.js
node --check sim/web/gaussians.js
```

已有回归与新增针对性测试共 74 项，包含原生渲染、PNG 裁剪、遮挡深度、坐标往返、已观测栅格与 frontier、最短路和启动就绪。独立指标 JSON 在 `.artifacts/holoagent-repro/evaluation/`。未执行完整论文 benchmark、重复种子统计和每组预算完全匹配的消融。

## ZeroAgent 2.0 渲染对照复测

ZeroAgent 2.0 与本次 Flyfield 的完整原始 PLY 哈希一致。借用了 Spark 直接载入完整扫描的做法和已有 CUDA gsplat 镜像。ROS 相机保持 Scylla 的 K/T、米制光轴深度和配对帧接口。

- 同一张 RTX 3060 Ti，640×480，八个相机朝向各渲染三次。预热后，CPU 中位 389.54 ms、p95 463.16 ms。CUDA 通过 Unix socket 往返的中位耗时为 10.77 ms、p95 14.90 ms。此处不包含随后 ROS 发布和 PNG 编码。
- 四个相同位姿的 CPU/CUDA RGB 平均像素差为 0.19–0.25（8 位通道）。期望深度与原 CPU 中值深度的像素绝对差中位数为 1.9–5.8 cm，分别按各自的深度语义使用。
- 实例 69 使用 CUDA 重新执行冷启动假山任务，首帧未检出，原地转向后确认目标，并实际行驶和使用新的 CUDA RGB-D 帧复核。原 PLY 路由的 Range 请求返回 HTTP 206，浏览器实际解码了 3,451,651 个高斯。证据位于 `sim/runtime/gsplat-probe/`。
- 原工作台 8168 已切换至 CUDA 侧车。ROS 发布使用类型匹配的字节数组以避免 Python 逐字节校验。在 12.05 秒内观测到 95 个成对 RGB-D 帧，实际间隔对应 7.8 FPS。完整帧处理的中位耗时为 115.4 ms、p95 为 187.74 ms，包含 ROS 发布、图像编码和落盘。
- 含配对传输与截断帧拒绝的回归共 76 项通过。Spark 首次解码和排序耗时单列，浏览器帧率与相机 FPS 独立。
- CUDA 导航独立评分记录实际轨迹 6.08 m、最近标注目标表面距离 1.96 m。采样足迹与占据格重叠计数为 0。详见 `.artifacts/holoagent-repro/evaluation/gsplat69-metrics.json`。

## 默认 8080 的 Chrome 兼容修复

旧 ROS 42 后端的场景只公开 `point_cloud`，更新后的挂载前端直接读取可选的 `gaussians.url`，在 Chrome 中重现 TypeError。修复后旧后端的点云、机器人 RGB 和导航地图正常显示，并通过 20 次视图切换。无法初始化 WebGL2 时才提示浏览器硬件加速。

默认 ROS 42 已重启到最新场景协议。启动后验证完整 PLY Range 响应、相机和导航就绪、已有任务 ID 保留，机器人出生点沿用先前坐标与朝向。旧服务由 sudo 启动时创建的只读锁与日志通过同一把锁和原子日志写入兼容。回归测试共 77 项通过。证据位于 `sim/runtime/port8080-fix/`。
