# Flyfield 启动与复测

从 `/home/hj/orca/workspaces/HoloAgent/scylla` 执行。原启动入口是 `sudo bash holoagent.sh start`。在当前环境 Codex 进程无法提权，已用 docker 组权限运行同一脚本。

原始扫描需放在 `sim/flyfield-scanner.ply`。仿真镜像 `holoagent-sim:latest` 已安装 ROS 2 Humble、Gazebo、Nav2、NumPy、SciPy、Pillow、C++ 编译器和 OpenMP。以下设置避开已有的 ROS 42、52 和其它端口。

```bash
export ROS_DOMAIN_ID=68
export CONTROL_CENTER_PORT=8168 ROBOT_BRIDGE_PORT=8068
export GAZEBO_MASTER_URI=http://127.0.0.1:11368
export SIM_GEOMETRY_MODE=online_unknown
export SIM_RENDER_BACKEND=gsplat
export SIM_GSPLAT_IMAGE=sha256:6c357bc89ed821e130229b5002ab2410f2172169cbf6a04a763c67ba292c07ad
export OPENAI_BASE_URL=http://127.0.0.1:18966/v1
export OPENAI_MODEL=qwen3-vl-2b OPENAI_API_KEY=local-reproduction
export CLIP_RETRIEVER_URL=http://127.0.0.1:18964

bash holoagent.sh start
bash holoagent.sh status
```

本机的 CUDA 镜像沿用 ZeroAgent 2.0 的 torch 2.3.1、CUDA 12.1 和 gsplat 1.5.3。启动器按 ROS 域管理独立渲染容器，正常停止会保留 `sim/runtime/<domain>/gsplat.log`。在无 CUDA 主机上设置 `SIM_RENDER_BACKEND=cpu`，保留同一 PLY 场景的 CPU RGB-D。
浏览器先展示扫描预览，并在后台下载原始 193 MB PLY、构建细节层级和绘制首帧。完整 3DGS 就绪后自动切换。处理超过 20 秒时，工作台会继续显示可交互的预览，可随时切到机器人视角或导航地图。

默认地址 [8080](http://127.0.0.1:8080/) 的 ROS 42 实例也已升级到 Spark，机器人相机使用 CPU。接入旧服务时界面可根据场景元数据展示扫描点云预览。

CUDA 复现实例使用 [8168](http://127.0.0.1:8168/)。模型服务与仿真桥接均使用本机回环地址。API Key 字符串仅用于兼容本地 llama.cpp 客户端。若需要重新启动本地 VLM，可从同一目录执行下列命令。首次 Vulkan 图像调用需要编译所用管线，启动 HF 权重后应预热一次视觉请求。

```bash
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
sim/runtime/reproduction-model/vulkan/llama-b12726/llama-server \
  -m sim/runtime/reproduction-model/Qwen3VL-2B-Instruct-Q4_K_M.gguf \
  --mmproj sim/runtime/reproduction-model/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf \
  --alias qwen3-vl-2b --host 127.0.0.1 --port 18966 -ngl 99 -t 4 -np 1 -c 4096 --no-ui
```

OpenCLIP 可沿用 `sim/setup_clip_retriever.sh` 部署。在本机验证时复用了已有镜像中的 CPU PyTorch 2.3.1，权重与 tokenizer 在 `sim/runtime/reproduction-clip/`，通过 `CLIP_RETRIEVER_URL` 接入。

复测不同起点时，使用空的独立 ROS 域和新的 Web、桥接、Gazebo 端口。起点支持 `SIM_START_XY=x,y`、`SIM_START_YAW` 弧度。新的 `sim/runtime/<domain>` 为冷记忆，使用已有域中的历史观测可做 warm 复测。将 `SIM_GEOMETRY_MODE` 设为 `prebuilt_geometry` 可做几何先验对照。使用新域可保留既有记录。

```bash
python3 sim/tests/reproduction_smoke.py http://127.0.0.1:8168 \
  '导航到黑色假山' sim/runtime/reproduction-e2e/new-run
sim/runtime/test-venv/bin/python sim/tests/reproduction_browser.py \
  http://127.0.0.1:8168 sim/runtime/reproduction-browser/new-run
sim/runtime/test-venv/bin/python sim/evaluation/score.py \
  .artifacts/holoagent-repro/evaluation/visible64.json \
  .artifacts/holoagent-repro/evaluation/visible64-metrics.json
bash holoagent.sh stop-task
bash holoagent.sh logs
bash holoagent.sh stop
```

启动超时先检查所有端口和域号，再查看容器日志、相机 K/T、`/api/sim/state` 和 VLM 健康接口。冷启动 Vulkan 模型超时时，确认服务已完成首次推理后再从新 episode 重试。需要回滚时停止复现实例，并用原提交 `1ea0c398` 的独立工作树和隔离端口启动。已保存的任务、日志及原始扫描文件保留。
