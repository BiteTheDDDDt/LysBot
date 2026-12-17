# 运行 LysBot

第一次部署时，可以把这段话交给能操作部署机器的 AI 助手。

> 在独立目录部署 LysBot 最新正式 Release，固定到对应 tag，阅读该版本的 AGENTS.md 和 QUICKSTART.md。保留已有配置和数据，不回显密钥。已有 OneBot v11 网关就复用，否则配置 NapCat，把二维码私下展示给我扫码。验证实际 QQ 回复，报告版本、模型、连接和本地索引状态。

账号所有者负责首次 QQ 登录确认。使用账号授权的模型网关时，还需本人确认 OAuth。部署前请向群友说明，消息会在本地保存，相关内容会发送给所配置的模型服务。

## 1. 选定版本并准备环境

查看[最新正式 Release](https://github.com/BiteTheDDDDt/LysBot/releases/latest)，排除 draft 和 prerelease，阅读发行说明。用户指定版本时用指定版本。将下方的 `<发行版tag>` 换成实际 tag。

```bash
git clone --branch "<发行版tag>" https://github.com/BiteTheDDDDt/LysBot.git
cd LysBot
git rev-parse HEAD
docker version
docker compose version
```

已有正确版本时跳过克隆，核对提交 SHA。若查询失败，先排查网络。只有确认项目尚无正式发行版时才临时使用当时的 main 提交，并说明情况、记录 SHA。后续步骤以所选版本的文档为准。

正式部署用仓库的 Dockerfile 和 Docker Compose，Windows 上使用 Linux 容器。下文命令均从仓库根目录执行。默认项目名为 `lysbot`，镜像名为 `lysbot:local`。同机已有实例时先核对项目名、镜像、端口和挂载，单独克隆目录仍可能影响原实例。已有部署升级见[构建与更新](docs/ai-operations.md#构建与更新)。

## 2. 配置基础聊天

仅在缺少 `.env` 时复制 [.env.example](.env.example)。PowerShell 用 `Copy-Item .env.example .env`，Linux/macOS 用 `cp .env.example .env`。保留已有配置，替换所用项的占位值。

| 配置 | 填写内容 |
| --- | --- |
| `MASTER_QQ` | 管理员本人的 QQ 号，和 bot 账号分开 |
| `ACCESS_TOKEN` | 由部署助手生成的长随机串，bot 与 OneBot 反向 WebSocket 客户端共用 |
| `MODEL_GENERAL` | `provider:model_id`，使用账号实际可调用的模型 ID |
| 模型凭据与地址 | 直连时填写对应 provider 的 API key 和必要的地址。使用 CLIProxyAPI 时填写网关访问密钥与地址 |

已有可用 Codex 账号时优先评估 [CLIProxyAPI](docs/cliproxyapi.md)，按指南授权并启动网关。已有直连 API 时也可直接用[对应 provider](docs/providers.md)。

使用仓库的 CLIProxyAPI 覆盖文件时，设置 `CLIPROXYAPI_BASE_URL=http://cliproxyapi:8317/v1`，`CLIPROXYAPI_API_KEY` 使用网关的本地访问密钥。下文的 `docker compose` 都替换成 `docker compose -f compose.yaml -f compose.cliproxyapi.yaml`。

默认由 `MODEL_GENERAL` 同时承担规划和聊天。负责规划的模型及备用候选需支持 OpenAI 兼容的工具调用和结果回传。若 `MODEL_GENERAL` 使用直连 `anthropic`，请另配支持工具的 `MODEL_PLANNER`。搜索、识图、语音和生图按需开启，见[模型配置](docs/configuration.md#模型)。不要提交或粘贴密钥、数据库、登录状态和二维码。

## 3. 构建与诊断

```bash
docker compose build bot
docker compose run --rm setup
docker compose run --rm --no-deps bot python scripts/doctor.py --json
```

`setup` 在 `data/models/bge-small-zh-v1.5/` 准备固定版本的中文 BGE 模型和分词器。通过 SHA-256 校验的文件会复用。bot 运行时只读本地权重。

下载失败时继续执行 doctor。若只有 `embedding_not_ready_keyword_available` 警告，基础聊天、关键词和 SQL 查询仍可用。之后重跑 setup 并执行 `docker compose restart bot`。

先处理 doctor 的 `error`，确认 `ok=true`。它不调用模型，实际工具调用和回复在接通 QQ 后验证。

## 4. 接入 QQ

默认 Compose 提供一个 NapCat 服务。已有网关可直接跳到[复用已有 OneBot v11 网关](#复用已有-onebot-v11-网关)。

### 使用仓库自带的 NapCat 服务

```bash
docker compose up -d bot napcat
docker compose run --rm --no-deps bot python scripts/napcat.py status
```

若首次启动尚未生成 `data/napcat/config/webui.json`，等 NapCat 初始化后重查状态。未登录时执行下方命令，已登录则跳过扫码。

```bash
docker compose run --rm --no-deps bot python scripts/napcat.py qr
```

`qr` 成功保存图片时返回退出码 2，表示等待扫码。仅向账号所有者私下展示宿主机的 `data/private/qq-login.png`，用手机 QQ 扫码确认。重查 `status`，确认 `logged_in=true`、`offline=false` 和 `core_ready=true`。

`connect` 会合并名为 `lysbot` 或目标为 `ws://bot:8080/onebot/v11/ws` 的客户端。已有自定义连接时先核对[脚本行为](docs/ai-operations.md#napcat-自动接入)。

```bash
docker compose run --rm --no-deps bot python scripts/napcat.py connect
```

脚本使用 `ACCESS_TOKEN` 并回读核对配置。确认 `configured=true` 后转到[验证](#5-验证)。此方式无需向宿主机发布 bot 端口。

### 复用已有 OneBot v11 网关

按[外接 OneBot 网关](docs/ai-operations.md#外接-onebot-网关)配置网络或端口映射，再执行 `docker compose up -d bot`。在已有网关配置反向 WebSocket 客户端，使用同一 `ACCESS_TOKEN` 和数组消息格式。跳过内置 NapCat 的启动、扫码和连接脚本。

## 5. 验证

```bash
docker compose ps
docker compose exec bot python scripts/doctor.py --json --runtime
docker compose exec bot python scripts/healthcheck.py
```

1. 等待运行诊断通过、健康检查输出 `ready`。首次登录或反向连接完成前可能显示 `unhealthy`，按[运行诊断](docs/ai-operations.md#结构化诊断)核对连接及 QQ 在线状态，避免反复重建容器。
2. 在允许测试的群里 @ bot 并提出明确的问题，例如“请查一下你现在的群名片”。确认 QQ 实际收到文字回复，并核对工具是否查到了当前名片。任何人可用 `/status` 查看账号分工、最近成功回复和模型路由，master 可用 `/usage` 查用量。详见 [QQ 使用手册](docs/commands.md)。
3. 按[本地检索检查](docs/ai-operations.md#本地检索检查)查看后台索引进度。分别报告版本与 SHA、实际使用的模型、QQ 验证结果和向量覆盖情况。

后续更改 `.env`、人设、插件或源码时，按[构建与更新](docs/ai-operations.md#构建与更新)应用变更。更换 `ACCESS_TOKEN` 时还需同步更新网关。

## 本地 Python 开发

调试和测试使用 Python 3.11+ 虚拟环境，执行 `python -m pip install -e ".[dev]"`。日常验证见[贡献指南](CONTRIBUTING.md)。需要本地联调时，在独立目录配置 `.env`，按需运行 `python scripts/prepare_local_embedding.py`，再执行 `python bot.py`。网关和 bot 都直接运行在同一宿主机且使用默认端口时，连接地址为 `ws://127.0.0.1:8080/onebot/v11/ws`。
