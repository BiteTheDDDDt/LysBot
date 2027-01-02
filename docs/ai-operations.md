# AI 操作入口

[首次部署](../QUICKSTART.md) · [备份数据](#持久化与备份) · [排查故障](#结构化诊断) · [外接 OneBot](#外接-onebot-网关) · [已有 NapCat 部署](#已有-napcat-部署) · [检索进度](#本地检索检查) · [用量](#模型用量与-planner-开销) · [卡片与字体](#卡片与字体)

从仓库根目录执行命令，沿用当前项目名、Compose 文件顺序、网络和挂载。使用[可选模型网关](cliproxyapi.md)时，命令前缀为 `docker compose -f compose.yaml -f compose.cliproxyapi.yaml`，有其他覆盖文件时继续追加 `-f`。

## 构建与更新

1. 普通升级选择[最新正式发行版](https://github.com/BiteTheDDDDt/LysBot/releases/latest)，排除 draft 和 prerelease。用户指定版本时遵从指定，已获授权的持续部署按 [AGENTS.md](../AGENTS.md) 和部署目录约定选提交。阅读发行说明，核对版本、配置和数据迁移要求。已经是目标版本且无需改配置时，跳过重建。
2. 执行 `git status --short`、`git rev-parse HEAD` 和 `docker compose ps -q bot`。用 `docker inspect --format '{{.Image}}' <容器ID>` 核实运行镜像。保留本地修改，记录原 tag、提交 SHA 和正在运行的镜像 ID。构建会复用 `lysbot:local` 标签，先用 `docker image tag "<原镜像ID>" "lysbot:rollback-<唯一标识>"` 留下独立回退标签，按[持久化与备份](#持久化与备份)保存配置和数据。
3. 检查切换版本会影响哪些挂载文件，运行中的服务也能读到宿主机的变化。用 `git fetch origin --tags` 和 `git checkout --detach "<发行版tag>"` 固定版本，核对 `git rev-parse HEAD`，阅读该版本的操作指南。不要强制切换或清理本地文件。
4. 构建目标镜像，用一次性容器检查新配置。若诊断失败，先修复问题，保持原容器运行。

```bash
docker compose build bot
docker compose run --rm --no-deps bot python scripts/doctor.py --json
```

确认 `ok=true` 后只替换 bot，保留已有 QQ 网关、模型网关和挂载。等新容器完成初始化与 OneBot 重连后再检查。

```bash
docker compose up -d --no-deps --no-build bot
docker compose ps
docker compose exec bot python scripts/doctor.py --json --runtime
docker compose exec bot python scripts/healthcheck.py
```

确认 QQ 实际收到回复，复测本次修改的功能，报告版本、提交 SHA、运行镜像 ID 和验证结果。

**回退前先确认旧版能读取当前数据库。** 若迁移不兼容，先停写并保留新数据，在独立副本验证恢复方案，避免覆盖升级后的消息。确认兼容后恢复匹配的源码、配置和挂载，把回退镜像重新标记为 Compose 的 bot 镜像名，再用 `docker compose up -d --no-deps --no-build --force-recreate bot` 恢复并复验。

| 日常改动 | 如何应用 |
| --- | --- |
| 仅改 bot 的 `.env` | 先用上方一次性容器执行 doctor，再运行 `docker compose up -d --no-deps --force-recreate bot`。只重启会继续用旧环境。更换 `ACCESS_TOKEN` 还需更新反向客户端，已有 NapCat 部署可重跑 `connect` |
| 只改挂载的人设、私人插件或补齐 BGE 权重 | `docker compose restart bot`，再核对加载状态。新增依赖需构建镜像 |
| 只改静态知识文件 | 下次检索读取新文件。更改挂载源、`KNOWLEDGE_DIR` 或概述时重新创建 bot |

## 持久化与备份

默认 [compose.yaml](../compose.yaml) 将宿主机 `./data` 挂载到 `/app/data` 并固定 `LLM_CHAT_DATA_DIR=/app/data`。若另设 `LLM_CHAT_DATABASE_PATH`，确认其父目录持久挂载，并将下文的 `/app/data/history.db` 换成真实的容器内路径。改主库路径不会搬迁图库或账号状态。

| 需要保留的内容 | 默认位置和范围 |
| --- | --- |
| 聊天、记忆、用量和检索索引 | `data/history.db`。自动识图缓存单独保存在主库旁的 `history.vision.sqlite3` |
| 图库与运行状态 | `data/memes.db` 和 `data/memes/` 配套保存。`data/onebot-accounts.json` 保存账号归属、暂停和群禁言状态。保留其他业务文件及私人插件数据 |
| QQ 和模型网关 | 自备网关按实际挂载备份。旧 NapCat 部署保留 `data/napcat/{qq,config,plugins}/`，使用 CLIProxyAPI 时保留 `data/cliproxyapi/config.yaml` 和 `data/cliproxyapi/auth/` |
| 配置和定制内容 | `.env`、Compose 覆盖文件以及只读挂载的 `personas/`、`knowledge/` 和 `extensions/`。静态知识供所有会话使用，不放备份、密钥或私人资料 |

在运行库所在的系统内执行 SQLite 一致性备份。默认部署可在容器里在线备份主库。每次换一个未使用的目标文件名。

```bash
docker compose exec bot python scripts/database_maintenance.py snapshot /app/data/history.db /app/data/backups/history-before-upgrade.db
```

确认退出码为 0 且 `integrity` 为 `["ok"]`。目标文件已存在时脚本拒绝覆盖。`check <源库>` 检查完整性和表计数，`reindex-copy <源库> <新副本>` 仅在新副本执行 SQLite `REINDEX`，向量索引[另行维护](#本地检索检查)。

**含向量表时，分开看完整性和行数。** 维护脚本没有加载 `sqlite-vec`，`check` 可能将 `memory_vec_*` 虚拟表的行数记为 `null`。此时即使 `integrity` 为 `["ok"]`，`reindex-copy` 也会返回 `valid=false` 并以 1 退出。行数未知不能单独证明主库损坏，副本也尚未通过全部校验。

主库快照只覆盖这一份 SQLite 数据库。按实际挂载另存其他库、文件和私有配置，需要同步复制时暂停相关写入。不要只复制运行中的 `.db` 或从 Windows 打开 Linux 容器正在使用的 WAL 库。备份应另存到受保护的位置并验证可读，避免使用 `docker compose down -v` 清理部署。

## 结构化诊断

上方 `docker compose run` 在一次性容器中检查拟部署的配置、依赖、人设和本地权重。`docker compose exec bot python scripts/doctor.py --json --runtime` 检查运行中容器的环境和心跳。JSON 的 `checks` 包含 `name`、`status`、`code` 和 `hint`。有 `error` 时退出码为 1，只有 `warning` 时仍返回 0。

doctor 不调用模型，返回 `network_verified=false`。`capabilities` 只反映模型角色是否已填写，需实测账号权限、工具调用和备用链。启动仍报错时核对人设、定时格式、主备账号配置，按[旧配置迁移](configuration.md#旧配置迁移)处理 `ROLE_*` 和 `MODEL_IMAGE_DRIVER`。开启新闻须同时启用简报并配置 `MODEL_SEARCH`。

`shared_knowledge` 在部署前和运行诊断时检查共享文档、知识库概述和启用的公开源码快照。它在本机比对当前配置的模型、社区及 OneBot 凭据，同时检查常见密钥格式。诊断只返回类别，不显示匹配文本或文件名。

- `knowledge_document_credential`、`knowledge_overview_credential` 或 `public_source_credential` 会让 doctor 返回失败。暂停切换，移除相应内容，修正源码后从干净的公开提交重建，再重新检查。如果凭据已公开，先轮换。
- `knowledge_check_incomplete` 和 `public_source_unavailable` 是警告。检查挂载、读取上限或版本，未完成检查的范围不能视为已通过。
- 运行时会跳过命中的文档、隐藏有问题的概述或停用有问题的源码快照。检查只覆盖读取范围内的文本，不检查图片里的文字，也不能识别所有未知密钥。旧日志、备份和数据库不会被改写。

供所有会话查询实现的部署，每次构建前从同一公开提交更新[源码快照](configuration.md#公开核心源码)。验收时可用 `search_knowledge` 的 `source` 范围查询 `daily_luck_score`，核对回读的提交号与运行版本。

**升级后确认读到新容器的心跳。** 重新运行 `docker compose ps -q bot` 取得正式服务的容器 ID。用 `docker inspect --format '{{.State.StartedAt}} {{.Image}}' <容器ID>` 核对启动时刻和镜像，等 `data/health.json` 的 `updated_at`（Unix 秒）晚于本次启动，再看运行诊断。重启过程中该文件可能暂时不存在。同一项目留有一次性容器时，可用 `docker exec <容器ID> python scripts/healthcheck.py` 等命令指定正式容器。

### 按现象排查

bot 约每 10 秒更新 `data/health.json`，连接变化会唤醒检查。Compose 每 15 秒执行 `scripts/healthcheck.py`。这个脚本读取心跳并额外测试本地监听端口，成功输出 `ready`。按下表定位故障，只报告必要的脱敏信息，避免粘贴完整心跳、日志、环境变量和群聊内容。

| 现象 | 下一步 |
| --- | --- |
| `heartbeat_unavailable` 或多个 `not_ready` | 确认插件启动成功、数据目录可写、时间一致。心跳超过 120 秒或超前超过 10 秒会失效 |
| `database_ok` 未通过 | 查看心跳里的 `error`、`database_integrity` 和实际数据库路径，按下文区分读库与巡检故障 |
| `OneBot disconnected` | 检查反向客户端的目标地址、网络、共享 token、网关登录状态 |
| `QQ status unavailable` 或 `qq_status_unavailable` | 先确认 OneBot 已连接，再核对 `get_status` 返回值。`unknown` 包括新连接和查询超时，`degraded` 表示 `online=true, good=false`，两者都会暂停该账号业务 |
| `QQ offline` 或 `qq_offline` | 检查 `account_statuses` 中的 `offline` 和 `blocked`。收到强制下线通知后，等待账号所有者核实，再按[账号恢复步骤](configuration.md#强制下线和群禁言)处理。保留其他账号和群状态 |
| `HTTP listener unavailable` | 检查 bot 进程、`HOST` 和 `PORT`。默认在容器内监听 `0.0.0.0:8080` |
| 健康检查通过但某群无回复 | 查该群账号归属、群禁言、发送回执和模型调用结果。用明确问题测试，单独 @ 时规划器可能保持安静 |

`onebot_connected=true` 表示已有 OneBot 连接，`qq_online` 取决于账号探活。双账号模式只用当前值班号判断整体在线，另查 `active_qq`、`standby_connected`、`account_statuses` 和本群的 `/status`。网关支持版本查询时可从 `gateway_versions` 核对实际版本。

每分钟的数据库探测只读最新一条消息的主键，空表也能通过。整库 `PRAGMA quick_check(1)` 按进程本地时间每天 04:00 执行，默认时区为 `Asia/Shanghai`，错过后会补检。结果写入 `data/database-integrity.json`。首次巡检前 `ok` 为 `null`。巡检失败会持续使 `database_ok=false`，直到下一次巡检成功。手动 `check` 只提供诊断结果。

## 外接 OneBot 网关

QQ 网关由部署者自行准备。使用 `docker compose up -d bot` 启动 Bot，按需另启模型服务。省略服务名会同时启动 `compose.yaml` 中保留的旧 `napcat` 服务。已有登录和网关配置可沿用。

网关作为 OneBot v11 反向 WebSocket 客户端，使用通用连接（Universal）、数组消息格式和与 bot 一致的 `ACCESS_TOKEN`，开启心跳与断线重连。确认支持 `get_status`、消息发送及相应回执。

- 同一 Compose 网络内，网关连接 `ws://bot:8080/onebot/v11/ws`。跨 Compose 项目先接入共同网络并核对服务别名。
- 网关直接运行在同一宿主机时，默认 Compose 没有发布 bot 端口。可在部署侧的覆盖文件中合并下方配置，随后用 `docker compose -f compose.yaml -f compose.override.yaml up -d bot` 启动，网关连接 `ws://127.0.0.1:8080/onebot/v11/ws`。有其他覆盖文件时一并指定。
- 远端网关使用可达的私有网络或受保护的转发地址。容器内的 `127.0.0.1` 仅指向该容器自身。

```yaml
services:
  bot:
    ports:
      - "127.0.0.1:8080:8080"
```

双账号需两条独立的 OneBot 会话，同时设置两个不同的数字 QQ 号 `ONEBOT_PRIMARY_QQ` 和 `ONEBOT_STANDBY_QQ`。账号归属、接管条件和暂停恢复见 [QQ 账号状态与主备](configuration.md#qq-账号状态与主备)。

## 已有 NapCat 部署

仅当已有可运行的 NapCat，且 WebUI 和挂载与[旧服务配置](../compose.yaml)兼容时使用下面的脚本。先查状态，尚未登录才取二维码，账号所有者确认登录后再写配置。

```bash
docker compose run --rm --no-deps bot python scripts/napcat.py status
docker compose run --rm --no-deps bot python scripts/napcat.py qr
docker compose run --rm --no-deps bot python scripts/napcat.py connect
```

- 脚本从 `data/napcat/config/webui.json` 读取 WebUI 凭据。默认后端在容器内为 `http://napcat:6099`，在宿主机为 `http://127.0.0.1:16099`。`--url` 只改 WebUI 后端地址，脚本仍需读取该文件。初次启动等文件生成。若返回 `napcat_requires_2fa`，由账号所有者完成二次验证。接口不兼容时，按已安装版本通过本地 WebUI 核对设置。
- 退出码 0 表示操作完成，1 表示失败，2 表示等待扫码。`status` 查询成功仍需看 `logged_in`、`offline` 和 `core_ready`。`qr` 默认写入 `/app/data/private/qq-login.png`，对应宿主机 `data/private/qq-login.png`，可用 `--output` 指定私有路径。只向账号所有者展示图片，避免泄露二维码 URL、认证响应或凭据。
- `connect` 用 `ACCESS_TOKEN` 配置名为 `lysbot` 的反向客户端。`--ws-url` 指定 bot 地址，默认 `ws://bot:8080/onebot/v11/ws`。**同名或同 URL 的客户端都会合并为这一条**，其他连接保留。已符合预期时返回 `changed=false, configured=true`。有改动时脚本写入并回读核对，之后仍要检查运行心跳。

## 本地检索检查

权重校验和数据库索引进度分开看。运行 doctor 时，`artifacts_verified` 表示两个工件哈希正确，`embedding_not_ready_keyword_available` 表示暂用关键词和 SQL。默认部署可重跑 `docker compose run --rm setup` 后重启 bot。

`setup` 只挂载 `./data`，不会继承 bot 的 `env_file`。自定义 `MEMORY_LOCAL_MODEL_DIR` 时，准备脚本和 bot 必须使用同一目录。可用 `docker compose run --rm --no-deps bot python scripts/prepare_local_embedding.py --directory /app/data/models/bge-small-zh-v1.5`，将路径换成实际可写的持久挂载。下载需要代理时脚本接受 `--proxy`。

确认主库已初始化且路径正确后，查询索引进度。

```bash
docker compose exec bot python scripts/agentic_search_ops.py status --database /app/data/history.db
```

- `projection_jobs` 表示待处理的索引任务数。`fts_rebuild_before_id` 为全文索引下一批的编号上界，补建完成后为空。
- 用 `vectors_ready` 和 `items` 比较已生成向量的条目数与总数，核对生效版本 `active_embedding_version`。`projection_failed` 或 `embedding_failed` 非零时检查耗尽重试的任务。空库或旧索引的计数无法证明本次启动已成功加载模型。
- `clone` 需要 `--source` 和新的 `--database`。`backfill` 写入目标库，建议对独立副本执行，可用 `--seconds` 限时或 `--lexical-only` 只建词法索引。`retry-failed` 会重置有过失败的任务。仅在 bot 已停止且目标索引为空时使用 `import-index`，以 `--source` 指定另一份已准备好的副本。

## 模型用量与 Planner 开销

```bash
docker compose exec bot python scripts/token_usage.py --days 7
docker compose exec bot python scripts/token_usage.py --since 2026-10-20T12:00:00
```

脚本以只读方式打开 SQLite，按总量、自然日、角色和角色下的调用点输出 JSON。默认查看最近 7 天。`--days` 和 `--since` 二选一，`--since` 包含起始时刻，未指定时区时按运行环境本地时间解释。数据库依次取 `--db`、`LLM_CHAT_DATABASE_PATH`、`LLM_CHAT_DATA_DIR` 下的 `history.db`，最后使用当前目录的 `data/history.db`。旧库有 `llm_usage` 基本字段时也能查询，缺失的分步、缓存和字符统计保留为 `null`。

每个候选模型尝试占一条 `llm_usage` 记录，含失败和回退。用 `calls`、`failures` 和 `unknown_usage_calls` 区分调用次数、失败次数和用量未完整返回的次数。某一步缺失用量时仍保留其他步骤的已知小计。成功次数与 Token 覆盖率需分开解读。

- `cache_ratio` 按命中缓存的输入 Token 除以同期有完整用量和缓存计数的输入 Token（`cache_prompt_tokens`）计算。显式返回零命中也计入分母，覆盖的尝试数见 `cache_calls`。缓存量已包含在输入中。
- `api_steps` 累加模型请求步骤，同一步内部的网络重试不单列。`tool_rounds` 按工具批次累计，同轮并行调用多个工具算一轮。覆盖的尝试数见 `step_calls`。
- `context_chars` 按分区累加各次请求实际携带的文本字符，重复发送的历史会重复计入，不含图片字节。覆盖的尝试数见 `context_calls`。字符数便于定位增长来源，不能直接换算费用。

先看 `by_role` 确认增长的角色，再看 `by_caller` 区分哪个阶段调用更多、哪类请求单次更长。一条 `llm_usage` 已累计本次模型尝试的多步用量，无需再加分步数据。

| 用途 | `llm_usage.caller` 示例 | 怎样读数 |
| --- | --- | --- |
| 被动判断 | `planner:passive:direct`、`planner:passive:followup`、`planner:passive:private` | 依次对应群内点名、无 @ 接话和私聊。三项都用 planner。旧版的无 @ 接话也可能记在 participation 下 |
| 主动判断 | `planner:proactive`、`planner:repeat`、`planner:idle` | 使用 participation。复读预判另记 `planner:repeat:decision`，旧版主动预判和接话预判仍会出现在历史统计 |
| 执行规划 | `chat:reply:plan`、`commands:dczx:plan`、`commands:jrrp:plan` | 查 `api_steps` 和 `tool_rounds`。对照 `context_chars` 的 `history`（对话）、`working`（近期查证）、`schemas`（工具定义）和 `tool`（工具结果） |
| 聊天成文 | `chat:reply:render`、`proactive:speak:social`、`agent:progress` | `:social` 直接使用参与判断，没有额外的 `:plan`。进度短句单独记账 |
| 角色做梦 | `memory:choice`、`memory:dream` | 前者记在 planner，后者记在 memory。增量摘要和事实抽取共用 memory，分别看 `memory:incremental_summary`、`memory:important_info_background` |

排查漏接时，先看群消息的 `messages_detail.interaction_json.decision`。新记录里的 `decision_id` 对应 `llm_usage.call_id`，同批多条消息按编号去重。`candidate_count` 和 `responding_to` 记录参与模型看到几条候选、选了哪条。标签只在本批有效。选中的回复已入库时，`responding_to_source_id` 指向对应的助手历史行。对照 `proposed_action`、`action`、`adjustment` 和 `route`，可以区分选错对象、执行阶段旁听和实际进入成文。对照 `proposed_mode`、`final_mode`、`final_format` 及 `run_id` 查看执行阶段的调整。最后按 `delivery`、`sent_parts` 和 `message_ids` 核对回执。历史数据及进入模型前被过滤的消息可能没有这些字段，等待重规划后只保留最新结果。

日志 `[planner] input` 按规则、历史、当前消息、同批消息、接话和送达候选记录字符数。这里的 caller 标识业务用途，role 标识本次所走的模型链。比较不同版本时按 caller 对齐，避免把角色迁移当成用量增减。

`agent_runs.state_json.tool_metrics` 按次记录实际执行的只读工具、状态、错误码和耗时。搜索和社区展开按 `platform` 区分实际来源。模型看到的 `search_web` 可以选择社区，统计时应查看工具记录中的实际平台。总耗时 `elapsed_ms` 已含工具排队 `queue_ms`。社区请求实际发起后才有 `request_ms`。排队超时也会记入工具结果。取得槽位时返还排队占用的请求时间，仍为最终回复保留时间。小红书浏览器继续串行访问。

同一任务的 `turn_timing` 记录会话锁等待 `queue_ms`、含检索与工具的规划耗时 `plan_ms`、聊天成文耗时 `render_ms`。不要再把工具耗时加到规划时间上。消息聚合、参与判断和最终 QQ 投递另计。整轮超时在 `api_errors` 中记录 `turn_timeout` 及当时的阶段，供后续请求参考。多轮检索有可报告的发现或错误且已过间隔时，规划器可调用 `report_progress`，后续独立查询仍可并行。

首次升级时 SQLite 会为群内按发言人查询一次性建立文本编号索引 `idx_md_sender_text`。构建期间可能延长启动时间，额外空间随消息量变化。只读 SQL 返回查询开始时的快照。新消息追加不打断当前读取，更正和删除仍使旧结果失效。

兼容 OpenAI 的调用可用 `llm_usage.call_id` 关联日志 `[agent_step]` 和 `[CALL>]`。执行规划也将分步指标保存在 `agent_runs.state_json.step_metrics`。每步记录输入、输出、总 Token 和命中缓存的输入 Token。上游未提供的值为 `null`。

诊断时仅导出汇总数值，不复制上下文或研究正文。规划、工具调用和回复流程见[架构说明](architecture.md)。

## 卡片与字体

卡片由 Pillow 在本地生成，排版无需生图模型。仓库镜像安装了 Noto CJK、Noto Color Emoji 和用于组合排版的 FriBidi。若中文正常但表情仍显示方框或拆开，先核对运行镜像，再检查字体和 Pillow 的 RAQM 支持。

```bash
docker compose exec bot python -c "from PIL import ImageFont, features; print(features.check('raqm'), ImageFont.truetype('/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf', 109).getname())"
```

默认镜像应显示 `True` 和 Noto Color Emoji。数据目录的 `fonts/` 下如有 `msyh.ttc`、`msyhbd.ttc`、`NotoColorEmoji.ttf`，渲染器会优先尝试这些文件。更换挂载字体后重启 Bot。缺少可用表情字形时，卡片尝试显示中文名称或 Unicode 编号。

### 自己发过的卡片

在同一会话引用 Bot 发出的单图卡片时，先尝试按 QQ 消息编号取回原文。重传完全相同的 PNG 也能命中进程内缓存。缓存最多保留 7 天，每张最多保存 6,000 个字符，容量用完会提前淘汰。重启后，群内报告卡和博物志仍可按近 7 天的有效回执和记录恢复。跨群转发、图片被重新压缩或回执不足时，仍可能发生识图调用。

## 自动识图缓存

群聊的自动识图结果先查内存，再查聊天库旁的 `history.vision.sqlite3`。仅保存成功的描述和分类，描述可能含图中文字，应按私人数据保管。缓存键区分群、原图、视觉模型配置和提示词。命中不会续期，7 天后失效，下次写入清除过期项。磁盘最多保留 4,096 条，每条最多 8 KiB。私聊仅用内存。缓存不可用时继续正常识图。

自动识图会缩小超大、非长条 RGB JPEG 的输入副本，原图仍可用于生图和查证。后台识图对长边至少 2,304 像素的此类图片使用长边 1,792 像素的预览。直接问图沿用原有规则，长边至少 3,000 像素时缩到 2,304，不复用低分辨率预览的识别结果。模型返回的 `cached_tokens` 衡量服务端输入缓存，本地复用识图结果不会发起新请求。

## 维护与开发

- `scripts/review_meme_library.py` 需要 `--database` 指向图库数据库，`--report-dir` 指向私有报告目录。`review` 调用真实视觉模型并写报告，`apply` 修改随机发送资格，`restore` 按记录恢复。日常采集无需重审。
- `scripts/run_news_broadcast.py` 用 `--topic` 指定公开测试话题，或用 `--group` 读取该群最近发布的简报，默认回看 72 小时。预览会调用真实模型，生成合格新闻时保存图片。不会发群消息或将简报标记为已消费。
- 开发测试使用 `python scripts/run_tests.py` 和 `python scripts/smoke_test.py`，后者在临时源码副本中使用本地模型桩与模拟 OneBot。更多入口见[贡献指南](../CONTRIBUTING.md#开发与评估脚本)和[插件扩展](extensions.md)。

## 离线检索对照

在开发环境的仓库根目录用 Bash 执行，使用合成消息和独立空目录。数据库路径中必须有 `agentic-eval` 目录，评估数据集位于 `tests/fixtures/`，默认 Docker 镜像不含该目录。下列命令不联网。默认读取 `data/models/bge-small-zh-v1.5`，也可给 `prepare` 和 `retrieve` 都传入 `--model-directory`。没有本地模型时 `prepare` 会报告 `missing_model`，此时从循环中去掉 `semantic hybrid`，其余对照照常运行。`prepare` 只对空库执行一次。中断后可用相同的输出文件续跑 `retrieve`，切换版本时给 `run` 换个新目录。

```bash
run=data/agentic-eval/run-a
python scripts/evaluate_agentic_search.py prepare --database "$run/history.db"
for variant in like fts keyword semantic hybrid
do
  python scripts/evaluate_agentic_search.py retrieve --database "$run/history.db" --variant "$variant" --output "$run/results.jsonl"
done
python scripts/evaluate_agentic_search.py bigrams --database "$run/history.db"
```

五组依次测原文子串、FTS5、原文与 FTS5、向量、混合检索。每题用固定查询词查一次，按前 8 个结果关联的全部原消息 ID 计算所需来源的覆盖比例。`source_recall_at_8` 是各题比例的平均值，`complete` 是来源全齐的题数。统计题、无标准来源题和报错题不参与平均，先确认 `errors` 为 0。该指标只衡量首轮召回。另一个 `bigrams` 实验在内存中单测 FTS5 的称呼命中率和索引数据块字节数，不能用来推算整个生产库大小。
