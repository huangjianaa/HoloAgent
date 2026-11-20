<div align="center">
<img src="docs/assets/holoagent_logo_text.png" alt="HoloAgent Logo" width="420"/>

[![Project](https://img.shields.io/badge/📖-Project-blue)](https://horizonrobotics.github.io/robot_lab/holoagent/)
[![📄 arXiv](https://img.shields.io/badge/📄-arXiv-b31b1b)](https://arxiv.org/abs/2606.23565)
[![🤗 Dataset](https://img.shields.io/badge/🤗-Dataset-yellow)](https://huggingface.co/datasets/HorizonRobotics/fsrvln_datasets)
[![Docker](https://img.shields.io/badge/Docker-Image-2496ED?logo=docker&logoColor=white)](https://github.com/users/zhaoyu199201/packages/container/package/holoagent)
<!-- [![Code](https://img.shields.io/badge/Code-Coming%20Soon-lightgrey)](#release-status) -->
</div>

**English** | [简体中文](README_zh.md)

HoloAgent is a unified embodied-agent framework for general-purpose robots, integrating closed-loop execution, 3D spatial memory, and robot skills for real-world tasks.

<a id="simulation-operations"></a>

## 🖥️ Local Simulation: One-Script Management

Use **[`holoagent.sh`](holoagent.sh)** for everyday operations. Prerequisites: Linux, Bash, Python 3, `flock` (util-linux), Docker with NVIDIA Container Toolkit, and the locally prepared **`holoagent-sim:latest`** image. For image setup, see [`sim/README.md`](sim/README.md).

From the repository root, open the interactive menu:

```bash
cd /path/to/HoloAgent
bash holoagent.sh
```

Choose **1** to start, **2** to stop, **3** to restart, **4** to check status, **5** to view logs, **6** to stop only the current task, or **0** to exit the menu. Exiting the menu does not stop a running project.

You can also use commands directly:

| Command | Action |
|---|---|
| `bash holoagent.sh start` | Start in the background and wait for navigation readiness; reuse an existing running instance |
| `bash holoagent.sh stop` | Save a log snapshot and stop all project services |
| `bash holoagent.sh restart` | Stop, then start again and wait for readiness |
| `bash holoagent.sh status` | Show container, web URL, navigation, bridge, model configuration, and task status |
| `bash holoagent.sh logs` | Follow live logs; after shutdown, show the saved log snapshot |
| `bash holoagent.sh stop-task` | Stop the current Agent task and request navigation cancellation, keeping the project running |
| `bash holoagent.sh help` | Show command help |

The script resolves paths relative to itself, so it also works from another directory when invoked by its absolute path. No separate `nohup`, Docker container ID, or manual HTTP status command is needed for routine use.

### Start and Use the Navigation Workbench

```bash
bash holoagent.sh start
```

Startup normally takes tens of seconds. The script waits up to **90 seconds** for fresh simulation telemetry, an active navigator, and a responding robot bridge, then prints the web URL and service status. Set `HOLOAGENT_START_TIMEOUT` to change the wait duration. A timeout returns an error while leaving the container available for inspection with `status` and `logs`.

Open **[http://127.0.0.1:8080/](http://127.0.0.1:8080/)** on the machine running Docker:

1. Open **模型设置** (model settings), select a provider, and enter the model ID and API Key. For an OpenAI-compatible server, use a base URL such as `http://<model-host>:8000/v1`; enter the actual model ID, not a description such as “BF16 / 4 GPUs”.
2. Wait for **导航已就绪** (navigation ready).
3. Enter `先去区域 1，到了以后挥手打招呼，再回到区域 4` and click **发送指令** (send).
4. Follow the live 3D scene, execution steps, and task history. Click **停止任务** or run `bash holoagent.sh stop-task` to cancel a task.

The planner supports Responses and Chat Completions APIs, automatically falling back when Responses returns HTTP 404, 405, or 501. Page-entered model credentials stay in server memory and must be entered again after stopping or restarting. To configure credentials at startup, use the environment variables documented in [`sim/README.md`](sim/README.md).

### Check Status and Logs

```bash
bash holoagent.sh status
bash holoagent.sh logs
```

`status` distinguishes a running container from a ready navigator. “Model configured” only means required settings exist, not that the model service or key has been validated. If initialization is still in progress, the output says so. Press `Ctrl+C` to leave the live log viewer; this does not stop the project.

### Interactive 3D simulation

![Flyfield Scanner PLY scene and Nav2 occupancy map](sim/docs/flyfield-preview.png)

The default simulation uses `sim/flyfield-scanner.ply`, a 3D Gaussian Splatting scan with 3.45 million vertices. The scan is about 185 MB and is not stored in Git; place it at that path (or point `SIM_SCENE_PLY` at another scan) before starting the simulation. At startup, [scene.py](sim/scene.py) keeps the PLY coordinates as the ROS `map` frame, derives a 10 cm Nav2 occupancy map and static Gazebo collision boxes, and exports a bounded color point preview for the browser. The preview samples up to 500,000 Gaussian centers; it is a lightweight point-splat view rather than a full 3DGS radiance renderer. A virtual camera projects this preview from the Gazebo robot pose and publishes RGB, depth, and CameraInfo topics; it is scan-derived, not a Gazebo camera render. When an image-capable model is configured, object search can check the current view, rotate through three additional headings, then use `active_explorer.py` to select new camera poses and headings from Nav2-reachable free space. The perceptual-frontier planner ranks estimated, previously unobserved PLY preview coverage against navigation cost; negative views also suppress redundant observations. Detections, positive and negative image-backed views, post-navigation verification state, and task outcome summaries persist under `sim/runtime/<ROS_DOMAIN_ID>/memory/`; historical targets are treated as candidates and must be verified from a fresh view after navigation. A failed check marks a last-known target as not found at that pose; the agent asks for a new area clue instead of automatically navigating to that stale coordinate. Later detections can mark it observed again. A single miss does not establish that an object moved or disappeared. The scan itself contains no object-category labels; an unsupported model, missing target, or ambiguous result prompts for clarification. In addition to the lightweight memory, `sim/run_flyfield_ovo.sh` has verified the official pipeline: 32 synthetic RGB-D frames → OVO → official HMSG (1 floor, 1 room, 8 views, 14 objects) → `FsrVlnClient` query. The retrieved plant object was imported into the workbench and reached through real Nav2 navigation. This validates the official pipeline on the PLY, but the frames are synthetic views rather than physical RGB-D capture or a paper benchmark. Real Nav2 execution has been verified for a dynamic exploration goal and all four fixed regions. A local empty-detection fixture also verified negative-view persistence and coverage restoration after restart. A real Agent vision model is not configured, so open-vocabulary detection, CLIP refinement, and post-arrival object verification still require end-to-end model evaluation.

If a clarification names a specific scan region, the next active search boosts safe observation poses near that region before considering other unexplored coverage.

- Drag to orbit, right-drag to pan, scroll to zoom; overview, top, follow and fullscreen views are available.
- Enable the lidar overlay to see real scan points. Click a landmark to fill the instruction box.
- Try `先去区域 1，再去区域 2 打招呼，最后回到区域 4`. The four generated scan regions map to the existing numbered navigation skills.
- The four regions are navigation destinations. TurtleBot3 has no arm; arm skills are simulated acknowledgements.

This uses the existing single container, with no new image or frontend build. Pinned Three.js assets are served locally without a CDN dependency. A WebGL2 browser is required; hard-refresh an already open page. See the [PLY scene, coordinate projection, and remaining perception limits](sim/README.md#ply-scan).

### Stop and Restart

```bash
bash holoagent.sh stop
bash holoagent.sh restart
```

These are separate operations: `stop` shuts down the entire project; `restart` starts it again even when it is already stopped. Before shutdown, the script saves current Docker logs to **`sim/runtime/42/container.log`**. Afterwards, `logs` displays the last 100 lines of that snapshot. It is overwritten on the next stop; archive it yourself if needed.

The launcher uses `--rm`, so Docker removes the container after shutdown. The image and task records in **`sim/runtime/42/`** remain. Interrupted tasks do not automatically resume. Keep the complete `sim/` directory, since its scripts and web assets are mounted into the container.

### Defaults and Troubleshooting

The default instance uses ROS domain **42**, container **`holoagent-sim-42`**, web port **8080**, and robot bridge port **8000**. It runs Gazebo, Nav2, the bridge, the control center, and AgentOS tasks in one container. The workbench controls simulated robot **11**, uses `sim/flyfield-scanner.ply`, and supports four PLY-derived navigation regions and simulated arm actions. Its spatial graph indexes scan regions; object-category retrieval requires configured visual semantic grounding, which this PLY does not provide by itself. An optional local GPU OpenCLIP service adds vector retrieval over HMSG views and grounded object crops. To enable it for the first time, run `bash sim/setup_clip_retriever.sh`, then `bash holoagent.sh restart`. See [`sim/README.md`](sim/README.md) and the [implementation audit](docs/architecture-implementation-audit.md) for capability boundaries.

| Symptom | Action |
|---|---|
| Startup reports Docker or image unavailable | Start Docker, check user access, and prepare `holoagent-sim:latest` using the simulation guide |
| The project is already running | `start` reuses the instance; use `restart` only if you want to recreate it |
| Startup times out | Run `status` and `logs`; the container is retained for diagnosis |
| `Failed to find a free participant index` or repeated lifecycle transitions | Check for old simulations sharing the same ROS domain; do not run default `sim/run.sh` alongside the workbench |
| Missing `map` frame during startup | Wait for initial-pose publication and AMCL initialization; inspect logs if it persists |
| Planning returns 404 | Check the model base URL and served model ID; use the current scripts with Chat Completions fallback |
| Web page cannot be reached | Check `status` and initialization; open `127.0.0.1` on the machine running Docker |

The script also manages containers created by the existing `sim/run_agentic.sh`. That launcher remains available for foreground runs and supports `--detach`; `sim/run.sh` is the separate basic simulation without the web Agent. Automatically named basic-simulation containers must be stopped in their original terminal or by their specific Docker ID.

For multiple instances, set distinct `ROS_DOMAIN_ID`, `GAZEBO_MASTER_URI`, `ROBOT_BRIDGE_PORT`, and `CONTROL_CENTER_PORT` as described in [`sim/README.md`](sim/README.md). Use the same `ROS_DOMAIN_ID` for subsequent management commands; `status` reads ports from the running container. When recreating an instance with custom ports, supply the startup environment variables again.

## 🔥 News
- **[2026.12 (expected)]** HoloAgent-1 is expected by the end of the year.
- **[2026.06]** HoloAgent-0 is released. Code is under preparation and will be released soon.
- **[2025.09]** FSR-VLN is released for fast-and-slow vision-language navigation.

<!-- ## 🚀 HoloAgent-0
> ***HoloAgent-0*** connects Embodied AgentOS, 3D spatial memory, and embodied skills for real-world robot deployment.

It targets long-horizon navigation, object search, cross-robot coordination, mobile manipulation, and runtime-feedback-driven recovery. Code will be released in this repository after it is ready. -->

## ✅ Release Status
- [ ] HoloAgent-1 code update
  - [ ] HoloBrain for general-purpose dexterous manipulation
  - [ ] HoloMotion for whole-body mobile manipulation
  - [ ] Active exploration Agent-Loop
  - [ ] Vision-only autonomy for mapping, localization, navigation, and obstacle avoidance
- [x] HoloAgent-0 code update
  - [x] FSR-VLN semantic mapping acceleration with OVO-Mapping replacing HOV-SG
  - [x] Chatbot speech interaction upgraded with Doubao LLM
  - [x] AgentOS Harness adapted to OpenClaw
  - [x] Secure isolation for background processes and skill triggering via dimos-inspired Skill/Blueprint mechanisms with Harness
- [x] HoloAgent-0 project page & paper
- [x] FSR-VLN code

## 🧩 Components
- **Embodied AgentOS:** Coordinates high-level task planning, runtime feedback, and closed-loop robot execution.
- **3D Spatial Memory:** Grounds robot reasoning in physical-world spatial representations for long-horizon tasks.
- **Embodied Skills:** Connects agent decisions to executable robot navigation and manipulation skills.
- **FSR-VLN:** Provides fast-and-slow vision-language navigation with a hierarchical multi-modal scene graph.

## 🧠 Framework for Closed-Loop Robot Execution

AgentOS turns language instructions into monitored skill graphs and closes the loop across spatial retrieval, execution, memory updates, and recovery.

<img src="docs/assets/holoagent_framework.png" alt="Overview of the HoloAgent-0 framework" width="900"/>

## 🤖 Real-Robot Demonstrations

Compressed previews from real-hardware deployments. Full-resolution videos are available on the project page.

| Navigation and Dance Coordination | Long-Horizon Mobile Manipulation |
|:---:|:---:|
| <img src="docs/assets/demos/navigation_dance.gif" alt="Navigation and dance coordination" width="420"/> | <img src="docs/assets/demos/mobile_manipulation.gif" alt="Long-horizon mobile manipulation" width="420"/> |
| Coordinate navigation and humanoid motion across robots. | Decompose long-horizon manipulation into navigation, grasping, placement, and recovery. |

| Active Exploration in a New Environment | Interactive Humanoid Command Execution |
|:---:|:---:|
| <img src="docs/assets/demos/active_exploration.gif" alt="Active exploration in a new environment" width="420"/> | <img src="docs/assets/demos/humanoid_command.gif" alt="Interactive humanoid command execution" width="420"/> |
| Explore new spaces and update 3D memory online. | Follow open-ended commands with navigation and embodied actions. |

| A Day with a Robot Companion | A Day in the Life of a Robot Guide |
|:---:|:---:|
| <img src="docs/assets/demos/robot_companion.gif" alt="A day with a robot companion" width="420"/> | <img src="docs/assets/demos/robot_guide.gif" alt="A day in the life of a robot guide" width="420"/> |
| Combine language, 3D reasoning, navigation, interaction, and action. | Guide users through workspaces with spatial-memory-aware routes. |

## 🤖 FSR-VLN
[![Project](https://img.shields.io/badge/📖-Project-blue)](https://horizonrobotics.github.io/robot_lab/fsr-vln)
[![📄 arXiv](https://img.shields.io/badge/📄-arXiv-b31b1b)](https://arxiv.org/abs/2509.13733)
[![中文介绍](https://img.shields.io/badge/中文介绍-07C160?logo=wechat&logoColor=white)](https://mp.weixin.qq.com/s/HqnBlTNqOL3Z4Kg8tLHCSw)
> ***FSR-VLN*** is the HoloAgent navigation component, combining a Hierarchical Multi-modal Scene Graph with Fast-to-Slow Navigation Reasoning for efficient long-range spatial reasoning.

<img src="docs/assets/FSR_VLN_framework.png" alt="Overall Framework" width="700"/>


## 🏗 Getting Started

For system introduction, repository layout, dependency preparation, layered build instructions, runtime configuration, and deployment notes, refer to:

- [`docs/user_guide/Intruduction.md`](docs/user_guide/Intruduction.md)

This guide is the recommended starting point for setting up the current agentic robot system repository.

## 📚 Publications & Citation

If you find our project useful, please consider citing it:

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

## 🙏 Acknowledgements

This project is built upon and inspired by several outstanding open source projects: [OVO](https://github.com/tberriel/OVO)、[HOV-SG](https://github.com/hovsg/HOV-SG)、[rerun](https://github.com/rerun-io/rerun)、[dimos](https://github.com/dimensionalOS/dimos.git)、[openclaw](https://github.com/openclaw/openclaw).

---

## ⚖️ License

This project is licensed under the [Apache License 2.0](LICENSE). See the `LICENSE` file for details.
