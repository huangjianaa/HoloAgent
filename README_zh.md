<div align="center">
<img src="docs/assets/holoagent_logo_text.png" alt="HoloAgent 标志" width="420"/>

[![Project](https://img.shields.io/badge/📖-Project-blue)](https://horizonrobotics.github.io/robot_lab/holoagent/)
[![📄 arXiv](https://img.shields.io/badge/📄-arXiv-b31b1b)](https://arxiv.org/abs/2606.23565)
[![🤗 Dataset](https://img.shields.io/badge/🤗-Dataset-yellow)](https://huggingface.co/datasets/HorizonRobotics/fsrvln_datasets)
[![Docker](https://img.shields.io/badge/Docker-Image-2496ED?logo=docker&logoColor=white)](https://github.com/users/zhaoyu199201/packages/container/package/holoagent)
</div>

[English](README.md) | **简体中文**

HoloAgent 是面向通用机器人的统一具身智能体框架，整合闭环执行、三维空间记忆和机器人技能，用于完成真实环境中的任务。

<a id="simulation-operations"></a>

## 🖥️ 本地仿真：一个脚本管理项目

日常操作统一使用 **[`holoagent.sh`](holoagent.sh)**。前置条件：Linux、Bash、Python 3、`flock`（util-linux）、已配置 NVIDIA Container Toolkit 的 Docker，以及本地已准备好的 **`holoagent-sim:latest`** 镜像。镜像准备方法见 [`sim/README.md`](sim/README.md)。

在项目根目录打开交互菜单：

```bash
cd /path/to/HoloAgent
bash holoagent.sh
```

输入 **1** 启动、**2** 停止、**3** 重启、**4** 查看状态、**5** 查看日志、**6** 只停止当前任务，输入 **0** 退出菜单。退出菜单不会停止正在运行的项目。

也可以直接使用命令：

| 命令 | 功能 |
|---|---|
| `bash holoagent.sh start` | 后台启动并等待导航就绪；已有运行实例时直接复用 |
| `bash holoagent.sh stop` | 保存日志快照，然后停止项目全部服务 |
| `bash holoagent.sh restart` | 停止后重新启动，并等待就绪 |
| `bash holoagent.sh status` | 查看容器、网页地址、导航、桥接、模型配置和任务状态 |
| `bash holoagent.sh logs` | 实时查看日志；项目停止后查看已保存的日志快照 |
| `bash holoagent.sh stop-task` | 停止当前 Agent 任务并请求取消导航，保留项目运行 |
| `bash holoagent.sh help` | 查看命令帮助 |

脚本会按自身位置定位项目，从其他目录使用绝对路径调用也能运行。日常操作不需要再手动使用 `nohup`、查找 Docker 容器 ID 或拼接 HTTP 状态查询命令。

### 启动并使用导航工作台

```bash
bash holoagent.sh start
```

启动通常需要几十秒。脚本默认最多等待 **90 秒**，确认仿真状态有更新、导航器已激活、机器人桥接服务正常响应后，打印网页地址和服务状态。可通过 `HOLOAGENT_START_TIMEOUT` 修改等待秒数。超时会返回错误，但保留容器，方便用 `status` 和 `logs` 排查。

在运行 Docker 的这台机器上打开 **[http://127.0.0.1:8080/](http://127.0.0.1:8080/)**：

1. 点击 **模型设置**，选择提供方，填写模型 ID 和 API Key。OpenAI 兼容服务的地址格式例如 `http://<model-host>:8000/v1`；模型名称填写实际 ID，不要填写“BF16 / 4卡”等描述。
2. 等待页面显示 **导航已就绪**。
3. 输入 `先去区域 1，到了以后挥手打招呼，再回到区域 4`，点击 **发送指令**。
4. 查看实时三维场景、执行步骤和任务历史；点击 **停止任务** 或运行 `bash holoagent.sh stop-task` 取消任务。

规划器支持 Responses 和 Chat Completions API，Responses 返回 HTTP 404、405 或 501 时会自动切换。页面填写的模型密钥仅保存在服务内存，停止或重启后需重新填写。也可在启动前使用环境变量配置，具体变量见 [`sim/README.md`](sim/README.md)。

### 查看状态和日志

```bash
bash holoagent.sh status
bash holoagent.sh logs
```

`status` 会区分“容器运行中”和“导航已就绪”。“模型已配置”只表示必需配置存在，并不代表已经验证模型接口或密钥有效。仍在初始化时，输出会如实提示。实时查看日志时按 `Ctrl+C` 退出查看，不会停止项目。

### 交互式 3D 仿真

![Flyfield Scanner PLY 场景和 Nav2 占据图](sim/docs/flyfield-preview.png)

默认仿真直接使用 `sim/flyfield-scanner.ply`，这是包含 345 万个顶点的 3D Gaussian Splatting 扫描。该文件约 185 MB，未纳入 Git；启动前请放到该路径，或用 `SIM_SCENE_PLY` 指向其他扫描。启动时，[scene.py](sim/scene.py) 保留 PLY 原始坐标作为 ROS `map` 坐标系，生成 10 厘米分辨率的 Nav2 占据图和 Gazebo 静态碰撞体，并为网页导出有颜色的点云预览。网页最多绘制 50 万个高斯中心点，是轻量点云近似，不是完整的 3DGS 辐射渲染。虚拟相机根据 Gazebo 机器人位姿投影这份点云预览，发布 RGB、深度和 CameraInfo topic；这是扫描点云生成的画面，不是 Gazebo 相机渲染。配置支持图像输入的模型后，物体检索会检查当前视野、原地旋转三个 90° 方向；仍未命中时，`active_explorer.py` 会根据历史视角的 PLY 预览覆盖估计，从 Nav2 当前可达自由空间选择新的观察位姿和朝向，按预计新增可见点与导航代价排序并实际执行。无命中视角也会参与后续覆盖去重。检测到与未检测到目标的带图像视角、导航后的视觉复核状态以及任务结果，会持久保存在 `sim/runtime/<ROS_DOMAIN_ID>/memory/`；历史目标只是候选，导航到达后仍需新视角复核同一实例。复核未找到目标时会记录“上次位置未找到”，并先请求新的区域线索，不再自动前往该旧坐标；之后的新观测可将它更新为“再次观测到”。单次漏检不代表目标已移动或消失。PLY 本身没有对象类别标签；模型不支持图像、探索后仍未检出目标或检索有歧义时，Agent 会请求补充信息。除轻量记忆外，`sim/run_flyfield_ovo.sh` 已实测 32 帧合成 RGB-D → 官方 OVO → 官方 HMSG（1 层、1 房间、8 视角、14 对象）→ `FsrVlnClient` 查询；`plants` 命中的官方对象已导入工作台并完成真实 Nav2 接近导航。该结果证明官方管线可在此 PLY 上运行，但输入仍是合成视图，不是实机 RGB-D 或论文评测。真实动态探索目标与四个固定区域的 Nav2 导航已经实测；本地空检测夹具也验证了负视角持久化及重启后的覆盖恢复。真实 Agent 视觉模型尚未配置，因此开放词汇识别、CLIP 候选精化和对象到达复核的模型效果仍需端到端验证。

如果澄清时指定了某个扫描区域，下一轮主动搜索会给该区域附近的安全观察位姿增加排序优先级，再探索其他有新增覆盖的位置。

- 左键拖动旋转、右键拖动平移、滚轮缩放；支持总览、俯视、跟随和全屏。
- 勾选「激光雷达」显示真实扫描点；点击地点标签或下方按钮填入导航指令。
- 可以输入 `先去区域 1，再去区域 2 打招呼，最后回到区域 4`；四个自动生成区域对应原有点位 1–4 导航技能。
- 四个区域都是导航目的地；TurtleBot3 没有机械臂，挥手等动作仅模拟完成。

只需原来的一个容器，无需下载新镜像或运行前端构建。Three.js 已固定版本并保存在本地，打开页面无需访问 CDN。浏览器需要支持 WebGL2；若仍显示旧页面，请强制刷新。坐标转换、场景生成和感知能力边界见 [PLY 场景说明](sim/README.md#ply-scan)。

### 停止与重启

```bash
bash holoagent.sh stop
bash holoagent.sh restart
```

这是两个独立操作：`stop` 关闭整个项目；`restart` 会重新启动，项目原本已停止时也可以使用。停止之前，脚本将当前 Docker 日志保存到 **`sim/runtime/42/container.log`**；停止后运行 `logs` 可查看快照最后 100 行。下次停止时会覆盖此文件，需要长期保留时请自行归档。

启动器使用 `--rm`，容器退出后由 Docker 自动删除，镜像及 **`sim/runtime/42/`** 中的任务记录保留。未完成任务不会自动继续。请保留完整的 `sim/` 目录，因为其中的脚本和网页资源会挂载到容器中。

### 默认配置与常见问题

默认实例使用 ROS domain **42**、容器 **`holoagent-sim-42`**、网页端口 **8080**、机器人桥接端口 **8000**。Gazebo、Nav2、桥接服务、控制中心和 AgentOS 任务都在一个容器中运行。当前工作台控制仿真机器人 **11**，使用 `sim/flyfield-scanner.ply`，支持从 PLY 场景生成的四个导航区域和模拟臂部动作。场景图索引扫描区域；物体类别检索需要配置视觉语义 grounding，当前 PLY 本身不包含这类标签。可选的本机 GPU OpenCLIP 服务会为 HMSG 视角和 grounding 目标建立向量索引；首次启用请运行 `bash sim/setup_clip_retriever.sh`，再运行 `bash holoagent.sh restart`。完整能力边界见 [`sim/README.md`](sim/README.md) 与[架构复现审计](docs/architecture-implementation-audit.md)。

| 现象 | 处理方法 |
|---|---|
| 启动时提示 Docker 或镜像不可用 | 启动 Docker、检查当前用户权限，并按仿真说明准备 `holoagent-sim:latest` 镜像 |
| 项目已经运行 | `start` 会复用现有实例；需要重新创建时才使用 `restart` |
| 等待启动超时 | 执行 `status` 和 `logs`，容器会保留以便排查 |
| DDS participant index 耗尽或 Nav2 重复状态切换 | 检查是否有旧仿真共用同一 ROS domain；不要同时启动默认配置的 `sim/run.sh` |
| 启动时提示缺少 `map` 坐标系 | 等待初始位姿发布和 AMCL 初始化，若持续出现则查看日志 |
| 规划时报 404 | 检查模型服务地址和实际模型 ID，使用已支持 Chat Completions 回退的当前脚本 |
| 网页无法访问 | 查看 `status` 和初始化进度，并在运行 Docker 的机器上访问 `127.0.0.1` |

统一脚本也能管理通过原有 `sim/run_agentic.sh` 创建的容器。原启动器仍可用于前台运行，并支持 `--detach`；`sim/run.sh` 则是独立的基础仿真，不包含网页 Agent。基础仿真使用随机容器名，需要在原终端停止，或指定其 Docker 容器 ID。

多实例运行时，分别设置 `ROS_DOMAIN_ID`、`GAZEBO_MASTER_URI`、`ROBOT_BRIDGE_PORT` 和 `CONTROL_CENTER_PORT`，示例见 [`sim/README.md`](sim/README.md)。后续管理命令使用相同的 `ROS_DOMAIN_ID`；`status` 会从运行中的容器读取端口。重新创建使用自定义端口的实例时，需再次提供这些启动环境变量。

## 🔥 项目动态

- **[预计 2026.12]** HoloAgent-1 计划于年底推出。
- **[2026.06]** HoloAgent-0 发布，代码正在整理并将陆续开放。
- **[2025.09]** FSR-VLN 发布，提供快慢推理视觉语言导航。

## ✅ 发布状态

- [ ] HoloAgent-1 代码更新
  - [ ] 面向通用灵巧操作的 HoloBrain
  - [ ] 面向全身移动操作的 HoloMotion
  - [ ] 主动探索 Agent-Loop
  - [ ] 基于纯视觉的自主建图、定位、导航与避障
- [x] HoloAgent-0 代码更新
  - [x] 使用 OVO-Mapping 替换 HOV-SG，加速 FSR-VLN 语义建图
  - [x] Chatbot 语音交互升级为豆包大模型
  - [x] AgentOS Harness 适配 OpenClaw
  - [x] 借鉴 dimos 的 Skill/Blueprint 机制，结合 Harness 实现后台进程与技能触发的安全隔离
- [x] HoloAgent-0 项目主页与论文
- [x] FSR-VLN 代码

## 🧩 核心组成

- **具身 AgentOS：** 协调高层任务规划、运行时反馈和机器人闭环执行。
- **三维空间记忆：** 为长时程任务提供物理世界的空间表示，支撑机器人推理。
- **具身技能：** 将智能体决策连接到可执行的导航与操作技能。
- **FSR-VLN：** 结合分层多模态场景图，实现快慢推理视觉语言导航。

## 🧠 机器人闭环执行框架

AgentOS 将语言指令转换为可监控的技能图，并在空间检索、执行、记忆更新和恢复之间形成闭环。

<img src="docs/assets/holoagent_framework.png" alt="HoloAgent-0 框架概览" width="900"/>

## 🤖 真实机器人演示

以下为真实硬件部署的压缩预览，完整分辨率视频见项目主页。

| 导航与舞蹈协同 | 长时程移动操作 |
|:---:|:---:|
| <img src="docs/assets/demos/navigation_dance.gif" alt="导航与舞蹈协同" width="420"/> | <img src="docs/assets/demos/mobile_manipulation.gif" alt="长时程移动操作" width="420"/> |
| 协调多个机器人的导航与人形动作。 | 将长时程操作分解为导航、抓取、放置和恢复。 |

| 新环境中的主动探索 | 人形机器人交互式指令执行 |
|:---:|:---:|
| <img src="docs/assets/demos/active_exploration.gif" alt="新环境中的主动探索" width="420"/> | <img src="docs/assets/demos/humanoid_command.gif" alt="人形机器人交互式指令执行" width="420"/> |
| 探索新空间并在线更新三维记忆。 | 通过导航和具身动作执行开放式指令。 |

| 机器人伙伴的一天 | 机器人向导的一天 |
|:---:|:---:|
| <img src="docs/assets/demos/robot_companion.gif" alt="机器人伙伴的一天" width="420"/> | <img src="docs/assets/demos/robot_guide.gif" alt="机器人向导的一天" width="420"/> |
| 融合语言、三维推理、导航、交互和行动。 | 利用空间记忆规划路线，引导用户穿行工作空间。 |

## 🤖 FSR-VLN

[![Project](https://img.shields.io/badge/📖-Project-blue)](https://horizonrobotics.github.io/robot_lab/fsr-vln)
[![📄 arXiv](https://img.shields.io/badge/📄-arXiv-b31b1b)](https://arxiv.org/abs/2509.13733)
[![中文介绍](https://img.shields.io/badge/中文介绍-07C160?logo=wechat&logoColor=white)](https://mp.weixin.qq.com/s/HqnBlTNqOL3Z4Kg8tLHCSw)

> **FSR-VLN** 是 HoloAgent 的导航组件，将分层多模态场景图与由快到慢的导航推理相结合，实现高效的长距离空间推理。

<img src="docs/assets/FSR_VLN_framework.png" alt="FSR-VLN 整体框架" width="700"/>

## 🏗 部署与入门

系统介绍、仓库布局、依赖准备、分层构建、运行配置和部署说明见：

- [`docs/user_guide/Intruduction.md`](docs/user_guide/Intruduction.md)
- [本地仿真详细部署与使用说明](sim/README.md)

## 📚 论文与引用

如果本项目对你的研究有帮助，欢迎引用：

```bibtex
@misc{holoagent2026holoagent0,
      title={HoloAgent-0: A Unified Embodied Agent Framework with 3D Spatial Memory},
      year={2026},
      eprint={2606.23565},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2606.23565},
}
```

```bibtex
@misc{zhou2025fsrvlnfastslowreasoning,
      title={FSR-VLN: Fast and Slow Reasoning for Vision-Language Navigation with Hierarchical Multi-modal Scene Graph}, 
      author={Xiaolin Zhou and Tingyang Xiao and Liu Liu and Yucheng Wang and Maiyue Chen and Xinrui Meng and Xinjie Wang and Wei Feng and Wei Sui and Zhizhong Su},
      year={2025},
      eprint={2509.13733},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2509.13733}, 
}
```

## 🙏 致谢

本项目基于并受到以下优秀开源项目的启发：[OVO](https://github.com/tberriel/OVO)、[HOV-SG](https://github.com/hovsg/HOV-SG)、[rerun](https://github.com/rerun-io/rerun)、[dimos](https://github.com/dimensionalOS/dimos.git)、[openclaw](https://github.com/openclaw/openclaw)。

---

## ⚖️ 许可证

本项目采用 [Apache License 2.0](LICENSE)，详见 `LICENSE` 文件。
