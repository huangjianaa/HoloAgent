# HoloAgent 3D 仿真部署

[项目首页（English）](../README.md) | [项目首页（简体中文）](../README_zh.md)

启动、停止、重启、日志和状态查询的日常操作见[中文首页操作说明](../README_zh.md#simulation-operations)。本文件补充仿真部署、模型环境变量和多实例配置。

日常操作统一使用项目根目录的 `holoagent.sh`：

```bash
cd /path/to/HoloAgent
bash holoagent.sh            # 交互菜单
bash holoagent.sh start      # 后台启动，等待导航就绪
bash holoagent.sh status     # 查看容器和各项服务状态
bash holoagent.sh logs       # 实时日志，Ctrl+C 只退出查看
bash holoagent.sh stop-task  # 仅停止当前任务
bash holoagent.sh stop       # 保存日志并关闭项目
bash holoagent.sh restart    # 重新启动
```

以上命令按需选用，不需要依次执行。默认启动等待 90 秒，可用 `HOLOAGENT_START_TIMEOUT=120 bash holoagent.sh start` 调整。停止前的日志保存在 `sim/runtime/<ROS_DOMAIN_ID>/container.log`，停机后 `logs` 仍可查看此快照。以下直接调用 `run.sh` 或 `run_agentic.sh` 的步骤用于基础仿真、闭环验证和高级配置。

## 1. 交付内容

- 最终镜像：`holoagent-sim:latest`
- 仿真：ROS 2 Humble、Gazebo Classic 11、Nav2、TurtleBot3
- Python：镜像内 `${IMAGE_ROOT}/HoloAgent-venv`（`IMAGE_ROOT` 默认 `/home/hj/hj`）
- 项目源码：镜像内 `${IMAGE_ROOT}/HoloAgent`
- SAM2：镜像内 `${IMAGE_ROOT}/segment-anything-2`
- 仿真脚本：镜像内 `/opt/holoagent`

`run.sh` 使用镜像内的基础仿真；`run_agentic.sh` 将本目录只读挂载到 `/opt/holoagent`，提供网页工作台和 AgentOS 导航闭环，无需重新构建镜像。核心项目源码与 venv 仍使用镜像内版本。任务记录可写挂载到 `sim/runtime/<ROS_DOMAIN_ID>/`。

## 2. 直接运行

```bash
cd sim   # 在仓库根目录执行
./run.sh
```

默认运行 240 秒后自动清理。需要持续运行、不自动退出时：

```bash
SIM_TIMEOUT=0 ./run.sh
```

缩短验证时间：

```bash
SIM_TIMEOUT=60 ./run.sh
```

正常日志包括：

```text
SpawnEntity: Successfully spawned entity [turtlebot3_waffle]
Managed nodes are active
```

脚本会自动发布 AMCL 初始位姿。`Creating bond timer...` 是 Nav2 初始化完成后的常规日志，不代表卡死；此时 `bt_navigator` 应处于 `active [3]`，仿真会继续运行但通常不再持续输出日志。`timeout` 的退出码 124 被视为测试正常结束。

## 3. 在仿真中使用 AgentOS

### 3.1 调用链

```text
8080 网页自然语言指令 → AgentOS DAG Runner
  → multi_robot_ctl
  → robot_bridge
  → sim_nav_adapter
  → Nav2 NavigateToPose
  → waypoint_reached → multi_robot_ctl
```

当前场景由 `flyfield-scanner.ply` 生成。启动时从最大可通行连通区域选取四个点位，并映射到 AgentOS 已有的 `one_point_1`–`one_point_4` 导航技能：

| 信号 | 地点 | 仿真坐标（map） |
|---|---|---|
| `one_point_1` | 区域 1 | `(-2.45, 1.15)` |
| `one_point_2` | 区域 2 | `(1.15, 0.65)` |
| `one_point_3` | 区域 3 | `(10.35, -1.35)` |
| `one_point_4` | 区域 4 | `(5.05, 1.25)` |

### 3.2 不依赖 LLM 的闭环验证

```bash
cd sim   # 在仓库根目录执行
DEMO_NAVIGATION=1 DEMO_EXIT_AFTER_NAV=1 ./run_agentic.sh
```

成功时输出：

```text
Navigation closed-loop verified: one_point_1 reached by robot 11
```

持续启动全部仿真与 AgentOS 服务：

```bash
./run_agentic.sh
```

服务地址：

- robot bridge：`http://127.0.0.1:8000`
- control center：`http://127.0.0.1:8080`

浏览器直接打开 **http://127.0.0.1:8080/**，即可使用导航工作台：

1. 点击「模型设置」，填写提供方、模型名称、API Key；兼容接口填写包含 `/v1` 的服务地址，Azure 填写 Endpoint 与部署名。支持 Responses API 和 Chat Completions API：优先调用 Responses；服务返回 404/405/501 时自动使用 Chat Completions。认证、限流和服务端错误会直接显示，不会被当成接口兼容问题。模型名称应填写服务 `/v1/models` 公布的模型 ID，而不是部署描述（如 BF16、4卡）。
2. 等待页面显示「导航已就绪」，输入例如「先去点位1，再回到点位4」。
3. 点击「发送指令」，查看规划步骤、执行状态与实时三维场景。机器人显示 Gazebo 实际位姿，金色线显示 Nav2 的 `/plan`，可勾选真实激光扫描点。
4. 「停止任务」会先结束 AgentOS 执行进程，再向机器人发送导航取消请求，阻止后续步骤继续执行。

同一时间仅接受一个网页任务；刷新页面可恢复历史与进度。任务记录保存在 `sim/runtime/<ROS_DOMAIN_ID>/`，重启后未完成任务显示为中断，不会自动继续。页面输入的 API Key 仅保存在服务内存，重启后需要重新填写；也可使用下面的环境变量在启动时配置。未配置模型时不会进行自然语言规划，也没有规则匹配的伪 Agent 回退。

当前网页仅控制仿真机器人 11，支持 PLY 场景中自动生成的区域点位 1–4 和模拟臂部动作。工作台可打开由 PLY 预览点云投影生成的虚拟相机画面；同一节点发布 RGB、对齐深度和 CameraInfo topic。它不是 Gazebo 相机的光线渲染，也不自带对象类别标签。配置支持图像输入的模型后，Agent 会检查当前视野；未命中时可通过 Nav2 原地转向 90°，最多补采三个方向，并用每个新视角的配对深度转换目标坐标。随后会进入 PLY 信息增益探索：规划器根据历史 HMSG 视角估计预览点覆盖，在 Nav2 当前可达且带机器人安全余量的自由空间中，以 0.5 m 采样观察位置、8 个离散朝向，按预计新增可见点、测地路径代价、转向代价、用户指定区域和 CLIP 区域线索排序。每个动态目标都通过真实 Nav2 执行；无命中视角同样写回 HMSG，影响下一位姿。默认每次搜索最多执行 4 个动态目标，可用 `ACTIVE_EXPLORATION_MAX_GOALS=1–8` 调整。模型不支持图像、环视和动态探索仍无可靠命中或目标有歧义时会请求补充说明。控制中心网页监听 `127.0.0.1`，无需使用 `/docs`。

容器命名为 `holoagent-sim-<ROS_DOMAIN_ID>`，默认 `holoagent-sim-42`。同一 domain 重复启动会被 Docker 拒绝。重新启动前先在原终端 Ctrl+C，或运行 `docker stop --timeout 15 holoagent-sim-42`，再执行 `./run_agentic.sh`。不要同时启动默认配置的 `run.sh`。

### 3.3 自然语言 DAG 执行

OpenAI 兼容接口示例：

```bash
export GPT_PROVIDER=openai
export OPENAI_API_KEY='你的密钥'
export OPENAI_MODEL='gpt-4o'
# 如使用自建兼容服务，再设置 OPENAI_BASE_URL。

cd sim   # 在仓库根目录执行
AGENT_INSTRUCTION='11机器先去点位1，到了以后高挥手打招呼，然后去点位2和用户击掌，最后回到点位3并转身挥手再见' \
  ./run_agentic.sh
```

Azure OpenAI 使用 `GPT_PROVIDER=azure`，并提供：

- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_API_VERSION`
- `AZURE_OPENAI_DEPLOYMENT`

`AGENT_INSTRUCTION` 会提交到同一网页任务队列，执行进度可在首页查看。执行记录写入宿主机 `sim/runtime/<ROS_DOMAIN_ID>/<task_id>/`。TurtleBot3 没有机械臂，臂部技能只返回模拟完成确认，用于验证 DAG 流程。

### 3.4 隔离多个仿真实例

```bash
ROS_DOMAIN_ID=50 \
GAZEBO_MASTER_URI=http://127.0.0.1:11350 \
ROBOT_BRIDGE_PORT=8050 \
CONTROL_CENTER_PORT=8051 \
bash ../holoagent.sh start

ROS_DOMAIN_ID=50 bash ../holoagent.sh status
ROS_DOMAIN_ID=50 bash ../holoagent.sh stop
```

以上命令在 `sim/` 目录执行。状态查看会从容器读取实际端口；重新创建自定义实例时仍需提供完整的启动环境变量。

当前适配固定点位导航、动态信息增益观察位姿、空间图检索与坐标映射、PLY 派生的虚拟 RGB-D 观察，以及模拟臂部技能。物体级在线检索需要配置图像模型；检测到的物体会基于配对深度反投影到 map，并写入 `sim/runtime/<ROS_DOMAIN_ID>/memory/hmsg.json`。记录包含最多 32 次带时间、机器人位姿、检测框和图像指纹的对象观测；每次视觉查询（包括未检出目标的视角）也会保存带查询历史的视角节点及 PNG 到 `memory/views/`。安装本机 OpenCLIP 后，动态物体 crop 和视角图像会额外保存归一化图文向量；`/api/scene-graph/fast-retrieve` 先按余弦相似度排序历史候选，再交给 VLM grounding 和到达后新帧复核。此分数只用于检索排序，不构成目标已找到的证据；默认阈值 `CLIP_FAST_MATCH_MIN_SCORE=0.20` 可调，需按场景校准。HMSG 以楼层、扫描区域、视角和物体组织可见关系。重启后只恢复场景、坐标变换和向量模型 ID 相容的记录；grounding API 将当前帧检测与历史匹配分开，导航到历史对象后仍必须用新 RGB-D 帧复核同一实例。复核的正结果或“上次位置未找到”会写回对象节点并连接对应视角；后续视觉观测可将未找到状态更新为再次观测到。单次漏检不代表目标已移动或消失。每个终态任务写入 `memory/episodes.jsonl`，后续规划最多读取最近 4 条作为经验；这不是完整 FSR-VLN，也不会恢复中断 DAG 或更新 PLY 几何。

主动探索由 `/api/scene-graph/exploration-plan` 只读排序、`/api/scene-graph/explore` 动态派发和 `sim/active_explorer.py` 实现。覆盖按最多 500,000 个预览高斯中心是否进入历史虚拟相机视锥估计，v2 规划器额外沿 0.5° 方向在二维占据图上做近似射线遮挡，先遇到障碍的墙后点不再贡献增益，墙表面保留 1.5 格容差。它不是完整 3DGS 光线渲染，因此“新增信息”只是几何观察机会，不是目标存在概率或语义建图质量。规划器将未知占据格、障碍和机器人不可达区域排除，动态目标由 `sim_nav_adapter.py` 再次做边界与碰撞检查。导航失败的目标会在本次搜索中排除并重新排序，超时目标先取消再继续；成功到达后的 grounding 会校验实际相机位姿与派发目标一致，并把预计新增点数、路径代价和探索目标 ID 关联到持久 HMSG 视角。跨视角实例默认按类别和空间近邻关联；超出近邻范围时，只有在 1.5 m 内、CLIP 外观相似度达到 `CLIP_INSTANCE_MIN_SCORE`（默认 0.85）且没有近似并列候选时才合并。原始 3DGS PLY 仍不含对象标签；真实传感器成像、可靠动态对象状态估计和跨机器人共享记忆仍未实现。官方 OVO/HMSG 的接入见下一节。

首次启用本机 GPU CLIP 向量检索时，在仓库根目录安装隔离环境和权重（需要访问 PyTorch 与 Hugging Face 模型源）：

```bash
export http_proxy=http://127.0.0.1:7890
export https_proxy=http://127.0.0.1:7890
HF_HUB_DISABLE_XET=1 bash sim/setup_clip_retriever.sh
bash holoagent.sh restart
bash holoagent.sh status
```

安装器把环境、模型权重和经过实际 tokenize 验证的多语言 tokenizer 放在 `~/.cache/holoagent-clip/`；启动脚本为当前 ROS domain 自动启动本机检索服务，停止项目时一并关闭。日常启动默认使用离线 Hugging Face 缓存，不重复访问模型源；新增或更新模型时重新运行安装器。若使用不同缓存目录，可为安装与运行命令设置相同的 `HOLOAGENT_CLIP_HOME`。如果不安装该服务，导航与慢速视觉检索仍可运行；未配置图像模型时，视觉语义 grounding 本身不可用。

澄清时如果用户明确指定某个扫描区域，Agent 会提高该区域附近安全观察位姿的排序优先级，再评估其他有新增覆盖的可达位置。

## 4. 从零部署

### 4.1 前置条件

- Linux x86_64
- Docker
- NVIDIA 驱动及 NVIDIA Container Toolkit
- 可用的 7890 HTTP 代理

验证：

```bash
docker version
docker info --format '{{json .Runtimes}}'
nvidia-smi
```

### 4.2 配置 Docker 代理

```bash
sudo mkdir -p /etc/systemd/system/docker.service.d
sudo tee /etc/systemd/system/docker.service.d/proxy.conf <<'EOF'
[Service]
Environment="HTTP_PROXY=http://127.0.0.1:7890"
Environment="HTTPS_PROXY=http://127.0.0.1:7890"
Environment="NO_PROXY=localhost,127.0.0.1,::1"
EOF
sudo systemctl daemon-reload
sudo systemctl restart docker
```

### 4.3 拉取基础镜像并启动构建容器

```bash
docker pull ghcr.io/zhaoyu199201/holoagent:latest

docker run -d \
  --name holoagent-sim-builder \
  --init \
  --user 1000:1000 \
  --gpus all \
  --network host \
  --ipc host \
  --entrypoint /bin/bash \
  -e HTTP_PROXY=http://127.0.0.1:7890 \
  -e HTTPS_PROXY=http://127.0.0.1:7890 \
  -e NO_PROXY=localhost,127.0.0.1,::1 \
  ghcr.io/zhaoyu199201/holoagent:latest \
  -lc 'sleep infinity'
```

### 4.4 安装 ROS 和仿真组件

```bash
docker exec -u 0 holoagent-sim-builder /bin/bash -lc '
apt-get update &&
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
  python3-venv python3-pip python3-dev \
  ros-humble-rmw-cyclonedds-cpp \
  ros-humble-nav2-bringup \
  ros-humble-turtlebot3-gazebo \
  python3-fastapi python3-uvicorn python3-requests python3-yaml \
  git curl ca-certificates &&
rm -rf /var/lib/apt/lists/*
'
```

```bash
docker exec -u 0 holoagent-sim-builder /bin/bash -lc '
python3 -m pip install fastapi==0.115.6 uvicorn==0.34.0 pydantic==2.10.6
'
```

### 4.5 在镜像内准备源码

以下命令在仓库根目录执行；`HOST_REPO` 是宿主机 checkout 的绝对路径，`IMAGE_ROOT` 是镜像内的安装根目录（默认 `/home/hj/hj`）。

```bash
HOST_REPO="$(pwd)"          # 在 HoloAgent 仓库根目录执行
IMAGE_ROOT=/home/hj/hj      # 镜像内路径，scripts 会读取同名环境变量

docker exec holoagent-sim-builder mkdir -p "${IMAGE_ROOT}/HoloAgent"
docker cp "${HOST_REPO}/." holoagent-sim-builder:"${IMAGE_ROOT}/HoloAgent"

docker exec holoagent-sim-builder /bin/bash -lc "
git clone --depth 1 https://github.com/facebookresearch/segment-anything-2.git \
  ${IMAGE_ROOT}/segment-anything-2
"
```

### 4.6 在镜像内创建 venv

```bash
HOST_REPO="$(pwd)"          # 在 HoloAgent 仓库根目录执行
IMAGE_ROOT=/home/hj/hj

docker cp "${HOST_REPO}/sim/requirements.txt" \
  holoagent-sim-builder:/tmp/requirements.txt

docker exec holoagent-sim-builder /bin/bash -lc "
python3 -m venv --copies ${IMAGE_ROOT}/HoloAgent-venv &&
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple &&
export PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu121 &&
export PIP_DISABLE_PIP_VERSION_CHECK=1 &&
${IMAGE_ROOT}/HoloAgent-venv/bin/python -m pip install \
  --upgrade pip setuptools wheel &&
${IMAGE_ROOT}/HoloAgent-venv/bin/python -m pip install \
  \"https://download.pytorch.org/whl/cu121/torch-2.5.0%2Bcu121-cp310-cp310-linux_x86_64.whl\" &&
${IMAGE_ROOT}/HoloAgent-venv/bin/python -m pip install \
  -r /tmp/requirements.txt &&
SAM2_BUILD_CUDA=0 ${IMAGE_ROOT}/HoloAgent-venv/bin/python -m pip install \
  -e ${IMAGE_ROOT}/segment-anything-2 --no-build-isolation --no-deps &&
${IMAGE_ROOT}/HoloAgent-venv/bin/python -m pip install \
  -e ${IMAGE_ROOT}/HoloAgent/agentic_robot/fsr_vln --no-deps
"
```

### 4.7 加入最小仿真脚本

```bash
docker exec -u 0 holoagent-sim-builder /bin/bash -c '
groupadd --gid 1000 hj &&
useradd --uid 1000 --gid 1000 --home-dir /tmp/holoagent-home --shell /bin/bash hj
'

docker exec -u 0 holoagent-sim-builder mkdir -p /opt/holoagent

HOST_REPO="$(pwd)"          # 在 HoloAgent 仓库根目录执行
IMAGE_ROOT=/home/hj/hj

for file in launch_simulation.sh publish_initial_pose.sh \
            sim_nav_adapter.py agentic_simulation.sh; do
  docker cp "${HOST_REPO}/sim/${file}" "holoagent-sim-builder:/opt/holoagent/${file}"
done

docker exec -u 0 holoagent-sim-builder /bin/bash -c "
chmod +x /opt/holoagent/*.sh &&
chown -R 1000:1000 ${IMAGE_ROOT} /opt/holoagent
"
```

### 4.8 提交最终镜像

```bash
IMAGE_ROOT=/home/hj/hj

docker commit \
  --change 'USER 1000:1000' \
  --change 'ENV HOME=/tmp/holoagent-home' \
  --change 'ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp' \
  --change 'ENV ROS_DOMAIN_ID=42' \
  --change 'ENV ROS_LOCALHOST_ONLY=1' \
  --change 'ENV TURTLEBOT3_MODEL=waffle' \
  --change "WORKDIR ${IMAGE_ROOT}/HoloAgent" \
  holoagent-sim-builder holoagent-sim:latest

docker rm -f holoagent-sim-builder
```

### 4.9 验证镜像

```bash
IMAGE_ROOT=/home/hj/hj

docker run --rm --gpus all \
  --user 1000:1000 \
  --entrypoint "${IMAGE_ROOT}/HoloAgent-venv/bin/python" \
  holoagent-sim:latest \
  -c "import torch; print(torch.__version__, torch.cuda.is_available())"

cd sim   # 在仓库根目录执行
SIM_TIMEOUT=60 ./run.sh
```

## 5. 最小目录

```text
HoloAgent/sim/
├── README.md
├── requirements.txt
├── run.sh
├── run_agentic.sh
├── launch_simulation.sh
├── agentic_simulation.sh
├── sim_nav_adapter.py
├── agentic_web.py
├── agentic_worker.py
├── active_explorer.py
├── export_ovo_dataset.py
├── run_flyfield_ovo.sh
├── ply_projection.py
├── ply_utils.py
├── hmsg_scene_graph.py
├── agent_memory.py
├── clip_retriever.py
├── image_codec.py
├── planner_client.py
├── flyfield-scanner.ply     # 未纳入 Git，需自行放置
├── web/
├── tests/
├── runtime/                 # 本地任务记录，不提交 Git
└── publish_initial_pose.sh
```

`requirements.txt` 仅用于重新构建镜像；日常运行网页工作台需要保留整个 `sim/` 目录和本地 `holoagent-sim:latest` 镜像。网页相关文件为 `agentic_web.py`、`agentic_worker.py`、`planner_client.py`、`web/`；它们随目录挂载生效。修改后端 Python 文件后需重启容器。

后端回归检查（宿主机需有 FastAPI、httpx、requests）：

```bash
python3 -m unittest discover -s sim/tests -v
```

`sim/tests/browser_smoke.py` 是可选的实机浏览器联调脚本，需 Playwright 和 Chrome，以及一个可丢弃的运行中仿真实例。它会将模型配置切换为本地测试夹具，实际驱动仿真机器人验证两点导航、取消与非法计划拒绝；不调用外部 LLM。执行后需重启仿真以清除测试模型配置。不要对正在运行用户任务的实例执行此脚本。


<a id="ply-scan"></a>

## PLY 扫描场景与交互式 3D

![Flyfield Scanner PLY 点云与 Nav2 地图](docs/flyfield-preview.png)

> **扫描文件不在 Git 仓库中。** `flyfield-scanner.ply` 约 185 MB，超过 GitHub 单文件限制，已列入 `sim/.gitignore`。请放到 `sim/flyfield-scanner.ply`，或用 `SIM_SCENE_PLY` 指向其他扫描；缺少该文件时 `scene.py` 会报错退出。

仿真直接读取 `flyfield-scanner.ply`：binary little-endian 3D Gaussian Splatting PLY，包含 3,451,651 个高斯。启动脚本在容器内将其转换到 `$HOME/flyfield-scene/`，生成 `flyfield.world`、`flyfield.pgm/.yaml`、`scene.json` 和网页预览二进制。浏览器加载 PLY 派生的 500,000 点以内彩色高斯中心预览；这是便于交互的近似点云显示，不是完整的 3DGS 椭球排序与辐射渲染。

Nav2 与 Gazebo 共用 PLY 原始 `x/y/z`，到 `map` 的 4×4 变换为单位阵。场景生成器把 `z=0.20–2.10 m`、不透明度 logit 大于 `-2.5` 的高斯中心投影到 `10 cm` 网格；每个至少包含 3 个高斯中心的网格记为障碍。网格占据同时输出为 Nav2 地图和 Gazebo 中 2 m 高的简化静态碰撞柱，当前扫描生成 1,237 个合并碰撞矩形。该投影可驱动二维导航，但不是对高斯表面的精确物理重建。

四个导航点位从带机器人安全余量的最大可达自由空间自动采样。工作台展示 PLY 点云、Gazebo 机器人位姿、Nav2 路径与激光扫描；点击点位只填入指令，仍需点击发送才会执行。启动时 `ply_camera.py` 将最多 500,000 个预览高斯中心按 Gazebo 位姿投影为 640×480 RGB 和 z-buffer 深度，以 5 Hz 发布 `/camera/color/image_raw`、`/camera/depth/image_raw` 及各自的 CameraInfo。工作台的「相机画面」按钮可查看这幅扫描派生图像。

### 空间图查询、坐标转换与语义边界

场景图包含 `building → floor → waypoint` 空间层级，支持检索“区域 1”并返回其 PLY/map 坐标。通过 `/api/scene-graph/search` 可以只读查询：

```bash
curl -s http://127.0.0.1:8080/api/scene-graph/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"区域 1"}'
```

这个 PLY 存储高斯的位置、颜色、尺度、旋转和不透明度，但不含对象类别、房间划分、物体 ID 或预先计算的 CLIP 特征。虚拟 RGB-D 是对最多 500,000 个预览点的几何投影，不是传感器或完整 3DGS 光线渲染。配置图像模型后，Agent 可在单帧中尝试识别目标，再用配对深度把检测框里的近端点投影到 `map`；目标点位于可达地图附近时，导航转换器会搜索距物体 0.35–1.25 m 的自由格并沿连通自由空间验证可达性。本机 OpenCLIP 服务可为 grounding 产生的对象 crop 和视角图像建立增量特征索引，并把文本查询和这些历史特征做快速相似度检索；CLIP 只能提出候选，VLM grounding 与导航后的新帧仍负责确认。检出的实例、最多 32 次定位观测、带位姿的视角节点、扫描派生图像和兼容模型的向量会持久保存在 `sim/runtime/<ROS_DOMAIN_ID>/memory/`。已有记录可作为最后已知候选，不能冒充当前帧命中；到达后必须采集新帧并复核同一实例。若复核失败，Agent 会请求补充目标区域并尝试一次受限重规划；也可选择已生成的导航区域，此时只执行导航，不声称已找到原物体。当前未配置真实 Agent 视觉模型，真实模型的开放词汇识别精度、对象到达和视觉复核仍未端到端验证；本地空检测夹具只验证接口与持久化。

完整 FSR-VLN 论文评测仍需要各数据集、查询协议和真值，不能把一次 flyfield smoke 当成论文指标。当前已经实际生成 OVO 特征、官方层级图并调用 `FsrVlnClient`，但网页的增量 fast-retrieve 仍使用轻量 HMSG/OpenCLIP，不是完整的官方 query parser 服务。VLM grounding 使用扫描投影 RGB-D，并非 Gazebo 传感器成像。主动探索使用带近似占据图射线遮挡的 PLY 感知前沿；跨视角关联使用类别、空间与受限 CLIP 外观证据，仍不能据此宣称可靠的长期动态实例跟踪。

### 官方 OVO / FSR-VLN 后端

工作台现在也可以跑通官方语义建图与检索链，而不仅是轻量 HMSG：

```text
flyfield-scanner.ply
  → 共享 PLY 投影器生成 32 帧带位姿的合成 RGB-D
  → 官方 OVO（SAM2 + SigLIP）
  → 官方 HMSG（1 层、1 房间、8 视角、14 对象）
  → FsrVlnClient fast query
  → 工作台只读语义对象 → 可达接近点 → Nav2
```

在 PLY 仿真运行、`HOLOAGENT_DATA_ROOT` 指向包含 SAM2/SigLIP 模型的数据目录时，执行：

```bash
bash sim/run_flyfield_ovo.sh
```

脚本复用已验证的 CUDA/OpenCLIP 环境和镜像中的 SAM2 源码，安装其他轻量依赖时不会替换 PyTorch。输入写入 `sim/runtime/<ROS_DOMAIN_ID>/ovo_input/flyfield_virtual/`，其中 `metadata.json` 明确标记 `synthetic_scan_derived_virtual_rgbd` 和 `physical_sensor_capture=false`。输出位于 `$HOLOAGENT_DATA_ROOT/VLN/instance_tracking/data/output/Flyfield/holoagent_mapping-flyfield-smoke32/flyfield_virtual/`。已有 checkpoint 默认复用；需要重新建图时显式执行 `OVO_OVERWRITE=1 bash sim/run_flyfield_ovo.sh`，也可用 `OVO_EXPERIMENT` 指定新实验名。

脚本最后会输出官方图路径，用它启动只读后端：

```bash
FSR_HMSG_PATH=/path/to/graph_YYYYmmddHHMMSS bash holoagent.sh restart
```

`run_agentic.sh` 会把 `$HOLOAGENT_DATA_ROOT` 只读挂载进容器；`HMSGSceneGraph` 直接解析官方对象 PLY 的 AABB 中心，不要求网页系统 Python 安装 Open3D。官方图以 Y 为高度，桥接配置 `hmsg_bridge_flyfield.yaml` 显式应用 `(x,y,z) → (x,z,-y)`，查询时再逆变换回 ROS map。官方对象使用 `official_ovo_hmsg` 来源和 `fsr_` ID 前缀，不会冒充当前帧检测或参与本机 512 维 OpenCLIP 索引；它们仍需新视角复核，不能用历史标签替代到达确认。当前只读导入支持文本检索与对象导航，完整官方 `FsrVlnClient` 查询也已单独验证，但网页 fast-retrieve 仍使用轻量 HMSG/OpenCLIP，并非把官方 1152 维特征混入不兼容索引。

### 方案选择

本次比较了可用的开源仿真集成方案：

| 方案 | 官方能力与接入考量 |
|---|---|
| [Gazebo Harmonic](https://gazebosim.org/docs/harmonic/ros_installation/) | 官方推荐配合 ROS 2 Jazzy；与本项目 Humble 的组合需要额外处理。迁移还涉及现有 Classic 插件与机器人模型。 |
| [Webots](https://raw.githubusercontent.com/cyberbotics/webots/master/docs/guide/web-streaming.md) | 支持交互式网页 3D 流；需要另接 ROS 驱动、机器人和世界模型。 |
| [Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html) | 可作为后续高保真路线，需另行安装运行环境并适配模型与 ROS 链路；本次未安装或验证。 |
| 现有 Gazebo 物理 + PLY 派生占据/碰撞几何 + [Three.js](https://threejs.org/docs/) | 保留已接通的 Humble/Nav2 执行链；从 PLY 投影构造二维导航地图/简化碰撞体，浏览器显示有颜色的高斯中心点。 |

使用现有 Gazebo Classic，不改变物理引擎。机器人为 TurtleBot3 Waffle；碰撞体是由 PLY 占据单元挤出的静态柱，网页点云预览也不等同于完整 Gaussian Splatting 渲染。原始扫描没有语义标签；开放词汇查询来自后续 OVO/HMSG 构建或在线视觉 grounding 与验证，不能直接从未标注 PLY 读出。

### 数据与实现

- `flyfield-scanner.ply` 是环境几何唯一输入；`scene.py` 每次启动读取 3DGS 顶点，生成米制坐标下的 Nav2 PGM/YAML 地图、Gazebo SDF 碰撞柱、四个安全点位和限量点云预览。生成物写入容器 `$HOME/flyfield-scene/`，修改 PLY 后重启仿真生效。
- `sim_nav_adapter.py` 从 `/gazebo/model_states` 读取实际位姿、速度，从 `/plan` 读取地图坐标系路径，从 `/scan` 读取激光。以 10 Hz 原子写入遥测文件。
- `agentic_web.py` 通过 `/api/sim/live` WebSocket 推送，原有 `/api/sim/state` HTTP 查询仍作为 1 Hz 回退。数据过期时隐藏机器人和路径、禁用发送，避免显示虚假的实时运动。
- `web/scene3d.js` 使用相同 ROS 坐标（z 向上）呈现场景；插值仅平滑收到的物理位姿，不生成导航动作。跟随相机只改变观察位置，不改变机器人状态。
- Web 目的地区域由模型映射到原有 `one_point_*` 技能；执行仍经过 AgentOS → 控制中心 → 桥接 → Nav2 → 到点反馈。
- 地图由高斯中心投影生成，机器人安全余量用于选择起点和区域点位；Nav2 自身仍使用 costmap inflation 和 `/scan` 实时障碍层。
- Three.js **0.170.0** 和 OrbitControls 保存在 `web/vendor/`，MIT 许可证随附于 `THREE-LICENSE.txt`。运行时没有 CDN 请求。

### 当前验证状态

2026-11-17 已在重启后的仿真容器中验证 PLY 场景和新增探索链路：读取 3,451,651 个 vertex，生成 `267 × 165`、10 cm 分辨率地图、8,466 个占据单元、1,237 个碰撞矩形和 4 个可达区域；`/api/sim/state` 返回有效位姿和相机帧，ROS 图中包含 RGB、深度和 CameraInfo topic。真实 `/api/scene-graph/explore` 将动态目标 `explore__9a28d4160c7b` 交给 Nav2，返回 `STATUS_SUCCEEDED`，实测位置误差约 0.243 m、朝向误差约 0.274 rad。随后使用只返回空检测的本地模型夹具处理真实相机帧，确认无命中视角、探索目标和 PNG 证据写入 HMSG；再次重启后恢复 1 个历史视角，覆盖估计为 58,832 / 500,000 个预览点，下一候选不再重复已访问目标。该夹具验证不代表真实 VLM 识别能力。

`python3 -m unittest discover -s sim/tests -v` 的 61 项离线检查全部通过，覆盖真实 PLY 生成、地图/碰撞对齐、点位连通、遮挡感知信息增益、动态目标排除与超时取消、统一模型配置、模拟 VLM 的 RGB-D grounding、CLIP 外观关联、用户纠正、官方 PLY 导入、OVO 数据导出和 worker 持久图恢复。`sim/tests/live_nav_smoke.py` 已迁移到 PLY，并实测依次到达区域 1–4；物理位置误差分别约 0.00、0.05、0.47、0.13 m。`sim/tests/browser_smoke.py` 也已通过：PLY 3D 渲染、Gazebo 位姿、区域按钮、本地规划夹具到两个真实 Nav2 目标、停止后不再执行下一步、非法机器人拒绝、移动端布局和无 JavaScript 错误。

2026-11-20 进一步验证了统一规划/视觉配置：`sim/tests/semantic_smoke.py` 用同一本地模型服务完成 1 次 DAG 规划与 3 次视觉调用，真实执行“检测 → RGB-D 投影 → 持久 HMSG → AgentOS → Nav2 → 新帧复核”，对象状态为 `verified`。这只是执行链夹具验证，不是模型识别精度结果。遮挡感知 v2 在完整 PLY 上恢复 21 个历史视角并评估 870 个可达位姿，单次规划约 19.5 秒。

官方管线也已实测：32 帧合成 RGB-D 的 OVO 建图约 13.8 秒，HMSG 构建约 21.6 秒，生成 1 层、1 房间、8 视角、14 对象；`plants` 经 `FsrVlnClient` 命中 `0_0_5`，map 坐标约 `[7.85, 2.78, 1.30]`。工作台导入同一官方对象后，真实 Nav2 接近导航返回 `STATUS_SUCCEEDED`，位置误差约 0.483 m。官方 `sh_3f` 的 1 层、3 房间、107 视角、343 对象图也重新加载并对 `counter` 命中 `0_0_118`，证明兼容性修改没有破坏原数据查询。尚未运行论文规定的完整数据集指标。

OpenCLIP 权重已下载并按 SHA-256 `a5412f19…78` 校验，多语言 tokenizer 保存到本地目录，日常检索服务使用离线缓存启动。`/embed` 已实测中文、英文和真实相机 PNG，输出 512 维有限向量且模长约为 1；中英文“盆栽”文本余弦相似度约 0.804。一个真实相机负视角经本地空检测夹具写入 CLIP/HMSG 后，`fast-retrieve` 能找回该视角，重启后仍保持；该次“盆栽”视角分数约 0.153，低于默认 0.20 阈值，因此不会作为 worker 的高置信区域建议。真实 Agent 视觉模型仍未配置，开放词汇检测、对象级 CLIP 精化、对象到达后的视觉复核和论文基准仍不能标记为已验证。HoloBrain 操作、HoloMotion 全身控制、多机器人共享记忆与调度及论文完整数据集评测仍未在本工作台复现；上述官方 OVO/HMSG 结果是小规模合成序列接入验证，不替代这些能力或指标。
