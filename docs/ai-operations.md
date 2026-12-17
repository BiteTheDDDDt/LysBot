# AI 操作入口

LysBot 的人机边界：人在 QQ 里聊天和管理，最多编辑 `.env`；安装、运维和开发交给 AI。仓库根目录的 `AGENTS.md` 是代码助手入口，`QUICKSTART.md` 是部署入口，不提供要求人维护的独立控制台。

## 构建与更新

公开部署和项目自身的生产环境统一使用仓库内的 Dockerfile、Compose 文件与以下更新流程。首次安装见 [QUICKSTART](../QUICKSTART.md)。私有配置、人设、插件、现有数据卷和网络通过 `.env`、挂载或 Compose override 接入。

1. 查询最新正式 Release（排除 draft、prerelease），与当前部署版本比较，阅读发行说明中的配置、数据及升级注意事项。用户指定版本时遵从指定；已经是目标版本时无需重建。普通升级不使用 `git pull` 跟随 main。
2. 保留当前源码 tag／SHA、运行镜像的独立回退标签、现有配置及必要的数据备份，不覆盖未提交的修改。获取目标 tag 并固定到该版本；在保留本地改动后执行 `git fetch origin --tags`、`git checkout --detach <发行版tag>`，不使用强制切换或清理。若用户需要开发版或未发布修复，记录所选提交 SHA；尚无正式 Release 时的处理见 QUICKSTART。
3. 阅读所选 tag 内的文档，核对该版本的检查结果及升级要求。在该源码版本构建 bot 镜像，构建完成后先检查配置，再替换运行实例：

```bash
docker compose build bot
docker compose run --rm --no-deps bot python scripts/doctor.py --json
docker compose up -d --no-deps bot
docker compose exec bot python scripts/healthcheck.py
```

4. 检查 QQ 实际回复及本次修改涉及的功能，记录并报告发行版 tag、提交 SHA、运行镜像与验证结果。doctor 不调用真实模型，不能代替功能验证。

使用私有 override 的部署，每条命令都沿用同一组 Compose 文件和项目名，避免意外创建第二个实例。只更新 bot 时保留现有 NapCat、CLIProxyAPI 与数据；不顺带升级这些服务。配置检查失败时先修复，已有运行实例继续使用原镜像。

只改 `.env` 时执行 `docker compose up -d --no-deps --force-recreate bot`，不需要重新构建。只改挂载的人设或 Python 插件时重启 bot；依赖变化需要重新构建。首次构建需要下载依赖；后续仅修改源码会复用 Docker 依赖缓存，数据库、图库和向量权重通过挂载保留。

## 结构化诊断

```bash
docker compose run --rm --no-deps bot python scripts/doctor.py --json
docker compose exec bot python scripts/doctor.py --json --runtime
```

诊断只读配置与本地状态，不调用模型，也不打印凭据。JSON 包含 `schema_version`、`ok`、`capabilities` 和逐项 `checks`。每项有 `status`、稳定 `code` 和 `hint`。向量未准备好是 warning，基础聊天仍可运行；缺少 master、通用模型或凭据是 error。

配置通过不等于模型服务请求成功，诊断明确返回 `network_verified=false`。实际 QQ 回复与运行健康状态分别验证。

日常健康检查每分钟只读一次消息表的最新主键，空库也能通过。整库 `PRAGMA quick_check(1)` 由独立任务按进程本地时间每天 04:00 执行。首次启动登记下次检查时间，错过时在服务恢复后补检。状态保存在数据目录的 `database-integrity.json`，也可从 `health.json` 的 `database_integrity` 读取。首次巡检前 `ok` 为 null，检查失败会使 `database_ok` 为 false，后续普通探针成功也会保留故障信息，直到下次巡检成功。排障时可用 `scripts/database_maintenance.py` 手动检查数据库。

### 模型用量与 Planner 开销

```bash
docker exec "$(docker compose ps -q bot)" python scripts/token_usage.py --days 7
python scripts/token_usage.py --db /path/to/history.db --since 2026-10-20T12:00:00
```

脚本以只读方式打开 SQLite，按总量、自然日、角色和角色下的调用点输出 JSON。默认查看最近 7 天，`--since` 包含起始时刻，未指定时区时按运行环境本地时间解释。数据库依次取 `--db`、`LLM_CHAT_DATABASE_PATH`、`LLM_CHAT_DATA_DIR` 下的 `history.db`，最后使用当前目录的 `data/history.db`。旧库也能直接查询，缺失的分步、缓存和字符统计保留为 `null`。

每个候选模型尝试占一条 `llm_usage` 记录，含失败和回退。用 `calls`、`failures` 和 `unknown_usage_calls` 区分调用次数、失败次数和用量未完整返回的次数。某一步缺失用量时仍保留其他步骤的已知小计。成功次数与 Token 覆盖率需分开解读。

- `cache_ratio` 按命中缓存的输入 Token 除以同期有完整用量和缓存计数的输入 Token（`cache_prompt_tokens`）计算。显式返回零命中也计入分母，覆盖的尝试数见 `cache_calls`。缓存量已包含在输入中。
- `api_steps` 累加模型请求步骤，同一步内部的网络重试不单列。`tool_rounds` 按工具批次累计，同轮并行调用多个工具算一轮。覆盖的尝试数见 `step_calls`。
- `context_chars` 按分区累加各次请求实际携带的文本字符，重复发送的历史会重复计入，不含图片字节。覆盖的尝试数见 `context_calls`。字符数便于定位增长来源，不能直接换算费用。

按 `llm_usage.caller` 区分参与判断（`planner:passive`、`planner:proactive`）和执行规划（如 `chat:reply:plan`）。一次执行可能经历多次模型请求。该行已经累计本次模型尝试的多步用量，不要再叠加分步数据。

兼容 OpenAI 的调用可用 `llm_usage.call_id` 关联日志 `[agent_step]` 和 `[CALL>]`。执行规划也将分步指标保存在 `agent_runs.state_json.step_metrics`。每步记录输入、输出、总 Token 和命中缓存的输入 Token。上游未提供的值为 `null`。

跨轮追问优先使用原生引用或已定位的接话对应的资料。其他近期记录提供索引，执行规划可用 `inspect_memory(run_id)` 展开，仍受会话、时效和纠正版本约束。诊断时仅导出汇总数值，不复制上下文或研究正文。

执行规划只预览已入库、可以按 ID 回读的长背景消息。当前请求和直接引用保留原文。检索返回中相同的来源属性合并到 `item_defaults`，超出上下文预算时先缩短较早轮次的摘录。原始记录、校验字段和实际发送内容不受预览影响。

### 自动识图缓存

群聊的自动识图结果先查内存，再查聊天库旁的 `history.vision.sqlite3`。仅保存成功的描述和分类，描述可能含图中文字，应按私人数据保管。缓存键区分群、原图、视觉模型配置和提示词。命中不会续期，7 天后失效，下次写入清除过期项。磁盘最多保留 4,096 条，每条最多 8 KiB。私聊仅用内存。缓存不可用时继续正常识图。

自动识图会缩小超大、非长条 JPEG 的输入副本，原图仍可用于生图和查证。模型返回的 `cached_tokens` 衡量服务端输入缓存，本地复用识图结果不会发起新请求。

## NapCat 自动接入

```bash
docker compose run --rm --no-deps bot python scripts/napcat.py status
docker compose run --rm --no-deps bot python scripts/napcat.py qr
docker compose run --rm --no-deps bot python scripts/napcat.py connect
```

脚本从共享数据目录的私有 `napcat/config/webui.json` 读取 WebUI 凭据，通过 NapCat 后端接口认证，不需要人进入页面填写连接表单。`qr` 将二维码写入 `/app/data/private/qq-login.png`，对应宿主机的 `data/private/qq-login.png`；AI 仅向账号所有者展示这张图片，由其用手机 QQ 扫码并确认。不要公开 QR URL、二维码图片或原始认证响应。

登录后运行 `connect`，脚本保留其他连接，只更新名为 `lysbot` 的反向 WebSocket，使用 `.env` 的 `ACCESS_TOKEN`，写入后回读核对。反复执行应不产生重复连接。默认连接 `ws://bot:8080/onebot/v11/ws`，本地 Python 部署可通过 `--ws-url` 显式指定地址。

输出为 JSON：退出码 0 表示操作完成，1 表示失败，2 表示需要本人扫码。`status` 查询成功时仍应检查 `logged_in`、`core_ready`，不能把 HTTP 成功当作 QQ 已在线。

这些接口依据 [NapCat WebUI 后端](https://github.com/NapNeko/NapCatQQ/tree/main/packages/napcat-webui-backend/src) 实现，已有模拟接口测试；新接入真实 NapCat 版本时应实际验证，接口变化需明确报错，不能假装配置成功。

## 维护与开发

仓库保留以下运维入口。参数以各脚本的 `--help` 为准；在 Docker 内对数据操作时使用容器内路径。

| 脚本 | 用途与数据影响 |
| --- | --- |
| `doctor.py` | 只读配置、工件与可选运行状态，不调用模型 |
| `napcat.py` | 查询登录、保存私有二维码、配置本项目的反向 WebSocket |
| `healthcheck.py` | Compose 自动调用，检查进程心跳、数据库、OneBot 连接和 OneBot `get_status` 返回的 QQ 在线状态；掉线或查不到状态时报告未就绪 |
| `prepare_local_embedding.py` | setup 服务调用，下载并校验固定 BGE 权重；已有有效文件时复用 |
| `database_maintenance.py` | SQLite 完整性检查、一致性备份、在新副本上重建普通索引；不替换运行数据库 |
| `agentic_search_ops.py` | 查询全文/向量索引进度；索引补建、失败任务重试和副本索引导入会写数据，按需执行 |
| `review_meme_library.py` | 历史图库重审；review 调用视觉模型并写报告，apply 修改随机发送资格，restore 按记录恢复。日常采集由 bot 自动处理，无需部署时重审 |
| `run_news_broadcast.py` | 新闻预览，不向 QQ 发消息、不消费简报；会调用真实模型并保存预览图片，调试新闻链路时使用 |

例如备份数据库：

```bash
docker compose exec bot python scripts/database_maintenance.py snapshot /app/data/history.db /app/data/backups/history-before-upgrade.db
```

目标文件必须不存在。在实际运行库所在的系统内执行，不从另一个 Windows/Linux 环境跨系统打开正在使用 WAL 的数据库。普通 SQLite `REINDEX` 不等于重新生成向量；向量状态与维护使用 `agentic_search_ops.py`。

开发测试和可复现评估入口见 [贡献指南](../CONTRIBUTING.md#开发与评估脚本)。

- 所有人均可在 QQ 使用 `/status` 查看状态。用量由 master 使用 `/usage` 查询。
- AI 排错先读结构化诊断，再取必要且脱敏的日志；不把完整环境或群聊数据库放入答复。
- 更新代码由 AI 构建并替换对应 bot 服务；生产数据、`.env` 和私人插件留在部署侧。
- 测试通过 `scripts/run_tests.py` 和 `scripts/smoke_test.py` 验证。后者始终使用临时源码副本与本地模拟服务，不读取项目 `.env` 或加载私人扩展。
- 需要扩展功能时使用 `lysbot` API 与 NoneBot 生命周期，不要求用户再学习另一套插件平台。

## 离线检索对照

在仓库根目录使用合成消息和独立空目录运行。下列命令不联网。默认读取 `data/models/bge-small-zh-v1.5`，也可给 `prepare` 和 `retrieve` 都传入 `--model-directory`。没有本地模型时 `prepare` 会报告 `missing_model`，此时可跑原文、全文和双字对照。已有结果会断点续跑，切换代码版本时给 `run` 换个新目录。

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
