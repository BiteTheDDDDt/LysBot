<p align="center"><img src="assets/lysbot-header.png" alt="LysBot · 磷叶石 Bot" width="100%"></p>

# LysBot · 磷叶石 Bot

LysBot 是一个能接话、记得前情、也能自己查资料的 QQ 群友。默认人设是《宝石之国》的磷叶石（法斯）。它通过 OneBot v11 接入 QQ，在本地保存会话和记忆，可以接入你自己的模型与插件。

[快速开始](QUICKSTART.md) · [QQ 命令](docs/commands.md) · [配置手册](docs/configuration.md) · [架构与消息流程](docs/architecture.md) · [运维](docs/ai-operations.md) · [开发](CONTRIBUTING.md)

## 1. 项目介绍

| 想做什么 | 在 QQ 里怎么用 |
| --- | --- |
| 叫它或接着聊 | @ 任一服务账号、引用它的消息，或在刚才的对话里接着说。只发一个 @ 也会进入判断。它可以回应、等下文或保持安静。 |
| 闲聊和玩梗 | 试试 `/jrrp`。Lys 还能只发表情、戳人、跟着群友复读，或在群里安静了一段时间后分享一句话或一张梗图。 |
| 看看 Lys 在意什么 | 开启[角色做梦](docs/configuration.md#角色做梦)后，Lys 可以从经历里选一件想试的事，试过再决定是否留下这份偏好。她也能对群友和话题形成自己的印象，随新经历改观。master 私聊发送 [`/self`](docs/commands.md#查看梦的片段) 查看近况、印象和梦。默认关闭。 |
| 找回以前的约定 | 问「上次说好几点出发，后来改过吗？」它可以先找相关片段，再回读原话，区分不同群友的说法。 |
| 追问依据或纠错 | 用 `/memory` 看自己在当前会话的记忆。可以追问依据，预览归属或内容纠正，确认后再修改，也能撤销。 |
| 查证与比较 | 用 `/dczx` 调查最近的说法，也能直接请它查官网，或在配置后[查知乎和小红书](docs/configuration.md#社区检索)。普通群聊里的长回答可以做成[报告卡或合并转发](docs/configuration.md#回复对象与呈现形式)。 |
| 查群资料、处理图片和语音 | 可以问群主是谁、看成员或群头像，按配置启用联网搜索、识图、语音、生图和参考图编辑。 |
| 看群里的一天 | 「今日博物志」汇集群像、群友画像和近期活跃趋势。每日新闻可按群内兴趣筛选。 |
| 了解运行状态 | `/status` 对群友开放，展示账号状态、最近回复链路和模型回退。管理命令和权限见 [QQ 命令](docs/commands.md)。 |

以上是当前 `main` 的行为。已部署的版本请以对应 tag 的文档为准。专用能力取决于模型配置、网关支持和 QQ 权限。

## 2. 快速开始

部署和升级默认选 [最新正式发行版](https://github.com/BiteTheDDDDt/LysBot/releases/latest)，固定到对应 tag。`main` 用于开发和验证未发布改动。

**QQ 网关需要自备。** 我们的生产环境使用自研的闭源 QQ 网关，未随 LysBot 一同发布。你可以复用现有网关，或自行寻找 NapCat、SnowLuma 这类项目的替代方案。选型时请确认支持 [OneBot v11 反向 WebSocket](docs/ai-operations.md#外接-onebot-网关)。

### 如果你是人类

准备一个 Bot QQ 账号、你用作管理员的 QQ 号、一台能运行 Docker Compose 的机器，以及可用的模型凭据。QQ 接入需要管理员编号 `MASTER_QQ` 和反向连接令牌 `ACCESS_TOKEN`。模型侧可只配支持工具调用的 `MODEL_GENERAL` 和相应凭据，无需 GPU 或独立向量数据库。

可以直接按 [快速开始](QUICKSTART.md) 操作，或把下面的任务交给能操作部署机器的 AI 助手。

```text
帮我部署 LysBot（https://github.com/BiteTheDDDDt/LysBot）。
固定到最新正式 Release 的 tag，先读这个版本的 AGENTS.md 和 QUICKSTART.md。
用 Docker Compose 启动 bot 服务，接入我自备的 OneBot v11 网关。跳过旧版文档中的 NapCat 安装步骤。
保留已有配置和数据。登录验证由我完成。
检查模型、QQ 连接和实际回复，告诉我运行的版本和启用了哪些功能。
```

### 如果你是 AI

先读 [AGENTS.md](AGENTS.md)。使用 `docker compose up -d bot` 只启动 Bot，避免拉取 Compose 中保留的旧 NapCat 镜像。首次部署、升级和排错分别见 [快速开始](QUICKSTART.md) 与 [AI 操作说明](docs/ai-operations.md)。

## 3. 想调整什么，直接告诉 AI

| 目标 | 从哪里开始 |
| --- | --- |
| 只开基础聊天，按需加能力 | [配置示例](.env.example) · [模型协议与选型](docs/providers.md) · [CLIProxyAPI](docs/cliproxyapi.md) |
| 给参与、规划、聊天、记忆和识图分别选模型，配置回退顺序 | [多模型示例](.env.models.example) · [模型配置](docs/configuration.md) |
| 换人设、补资料和参考图、调整主动互动、接入两个 QQ | [配置手册](docs/configuration.md) |
| 查用量、排查漏答、维护检索索引或升级 | [Planner 用量](docs/ai-operations.md#模型用量与-planner-开销) · [架构排查入口](docs/architecture.md#从现象定位) · [AI 操作说明](docs/ai-operations.md) |
| 注册工具，或把任务完成通知发给管理员 | [扩展接口](docs/extensions.md) · [本地队列示例](examples/queued_notifications/README.md) |

```text
请根据当前运行的版本检查 LysBot 的配置。我想开启 [功能]。
说明缺少哪些模型或权限，保留现有模型顺序和私人配置。
修改后验证功能，说明失败时能保留哪些能力。
```

## 4. 原理、架构与目录

普通主动发言、复读和冷场分享由 `participation` 判断，无 @ 跟聊、直接请求和执行规划使用 `planner`，简单文字反应可直接交给 `chat`。需要查证或办事时，执行规划结合检索和工具结果决定交付内容与形式。`chat` 负责措辞，实际送达以 QQ 回执为准。

[![从 QQ 接入、群消息聚合到规划、检索、回复和回执的处理路径](assets/architecture.svg)](docs/architecture.md)

[架构说明](docs/architecture.md) 解释普通群聊、命令、后台任务各自经过哪些步骤，以及一条回答如何追溯到原消息。

| 目录或文件 | 内容 |
| --- | --- |
| `bot.py`、`src/` | 启动、账号归属、群权限和核心插件 `src/plugins/llm_chat/` |
| `personas/`、`knowledge/` | 人设和共享的静态资料，独立于各会话的动态记忆 |
| `lysbot/`、`extensions/`、`examples/` | 公共扩展 API、本地插件和可选示例 |
| `compose*.yaml`、`scripts/` | 服务编排，安装、诊断和维护工具 |
| `docs/`、`tests/` | 使用手册、隔离测试和合成评估资料 |

聊天记录保存在本地，相关上下文和媒体可能发送给已配置的模型服务。部署前请向群友说明。请勿公开 `.env`、会话库、日志或登录数据。

代码采用 [Apache License 2.0](LICENSE)。角色、横幅和图标的权益说明见 [素材说明](assets/README.md)。
