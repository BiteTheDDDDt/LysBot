# 开发指南

先看 [消息处理架构](docs/architecture.md)。运行入口是 `bot.py`，核心插件在 `src/plugins/llm_chat/`，可信的本地扩展通过 [公共接口](docs/extensions.md) 注册。部署与维护另见 [AI 操作说明](docs/ai-operations.md)。

## 开发环境与验证

在仓库根目录使用 Python 3.11 或更高版本的虚拟环境。Ubuntu 上先安装 `fonts-noto-cjk`、`fonts-noto-color-emoji` 和 `libfribidi0`，与 [Docker 镜像](Dockerfile) 的字体和排版环境保持一致。Windows 会优先寻找微软雅黑等本地字体。Pillow 缺少可用中文字体时仍可能生成 PNG，字形和换行会有差异。

```bash
python -m pip install -e ".[dev]"
python scripts/run_tests.py
python scripts/smoke_test.py
git diff --check
```

[GitHub Actions](.github/workflows/tests.yml) 在推送、拉取请求和手动触发时，分别在 Ubuntu、Windows 上用 Python 3.11 和 3.13 跑单元测试与冒烟测试。Linux 还会强制检查彩色表情的实际像素和组合排版。工作流不负责部署或发布。结果见 [Actions 记录](https://github.com/BiteTheDDDDt/LysBot/actions)。

- `run_tests.py` 使用临时数据和虚构凭据，禁用 HTTPX 传输。按文件运行可用 `python scripts/run_tests.py -p test_command_matching.py`。
- `smoke_test.py` 在临时目录启动真实 Bot 进程，用本地模型桩和模拟 OneBot 验证消息与回执。两项检查都不需要真实 QQ、模型凭据或 `.env`。
- 修改排版时检查字形、换行、省略号和分页。换行符由排版器处理，省略号应计入实际行宽。测试溢出时用明确的行数或足够长的内容，避免把某一款字体的换行位置当成通用规则。
- 测试使用合成资料。涉及预算、来源、会话隔离、取消、权限或投递时补充相应回归，覆盖未确认回执和可能的重复发送。不要把真实聊天、截图、账号、配置或评估结果放入 Git。

## 核心模块边界

下表中的文件默认位于 [核心插件目录](src/plugins/llm_chat/)。按现象排查时先看 [消息流程和证据位置](docs/architecture.md#从现象定位)。

| 关注点 | 从哪里读 |
| --- | --- |
| 启动与网关 | [bot.py](bot.py) 加载核心与扩展。[bootstrap.py](src/bootstrap.py) 准备环境，[onebot_accounts.py](src/onebot_accounts.py) 判断账号归属和在线状态，[group_speech.py](src/group_speech.py) 管理群内发言状态 |
| 入站与聚合 | `incoming.py` 展开引用、转发、提及与图片，`chat.py` 串联入库、聚合与等待，`_reply_to_messages` 统一私聊和群聊的执行，`interaction.py` 将决策和回执关联到原消息 |
| 群聊参与 | `planner.py` 决定初始动作，`followups.py` 按到达时间绑定群友消息和已送达的回复，`proactive.py`、`repeat.py` 和 `idle_memes.py` 对应普通主动、复读与冷场分享 |
| 模型路由 | `roles.py` 解析用途和回退顺序，`providers.py` 描述协议能力，`models.py` 选择候选和缓存适配器，`model_adapters.py` 统一回合入口，`openai_compat.py` 和 `anthropic_compat.py` 负责各自协议转换 |
| 执行规划 | `model_turn.py` 管理回合和 planner 到 chat 的交接，`agent_runner.py` 执行工具循环、保存依据和动作记录，`working_context.py` 按需恢复近期任务 |
| 工具与资源 | `capabilities.py` 声明工具，`tools.py` 绑定处理函数并用 `turn_tools` 管理本轮收话人和媒体，`execution.py` 管理资源、并发和时限，`network_retry.py` 统一处理可重试的网络错误 |
| 会话与记忆 | `memory.py` 管理连接、事务和队列。`memory_selection.py` 选择摘要批次，`memory_facts.py` 核对原文与归属，`memory_schema.py` 在传入连接上建表和迁移，`memory_queries.py` 复用当前连接，`memory_changes.py` 处理纠错和撤销 |
| 检索与引用 | `search_tools.py` 提供历史、静态知识和网页检索入口。`memory_index.py`、`local_embedding.py` 管理索引和本地向量，`retrieval.py` 召回与回读，`history_sql.py` 限定查询视图，`knowledge.py` 读取共享静态资料 |
| 回复和排版 | `qq_addressing.py` 处理收话人、引用和 @，`turns.py` 安排文字与表情顺序，`turn_delivery.py` 按回执更新历史和接话窗口，`reply_documents.py` 准备报告或转发，`markdown_card.py` 与 `card_renderer.py` 处理不同卡片，共用 `card_text.py` 测宽和绘制 |
| 定时内容 | `briefing.py`、`news_broadcast.py` 生成博物志和新闻，`digest_repository.py` 复用记忆连接读写，`delivery.py`、`delivery_outbox.py` 处理投递与回执 |
| 用户说明与诊断 | `commands.py` 提供命令，`status.py` 和 `status_card.py` 汇集并展示状态，`health.py` 写心跳，`usage_db.py` 记录模型用量 |

### 改动后怎么验证

| 改动 | 优先运行的测试 | 核对要点 |
| --- | --- | --- |
| 无 @ 接话 | `test_dialogue_turns.py`、`test_followup_sources.py` | 群友互聊、同一话题前后两次回复、旁文、请求来源和回执 |
| 群消息聚合和等待 | `test_chat_aggregation.py`、`test_turn_boundaries.py`、`test_planner_wait.py` | 单条群消息也走聚合。等待中的一个人改口后，只让剩下的人重新规划 |
| 私聊、原图和媒体 | `test_image_references.py`、`test_turn_lifecycle.py`、`test_incoming_pipeline.py` | 原始图序号、请求来源、工具上下文、取消与发送回执 |
| 记忆抽取与检索 | `test_important_info_queue.py`、`test_memory_selection.py`、`test_search_tools.py` | 不同人说相同的话、纠正边界、原文校验、基础与多步检索 |
| 模型与接入 | `test_model_routing.py`、`test_command_matching.py`、`scripts/smoke_test.py` | 候选顺序、请求地址、命令权限与真实进程的启动关闭 |

核心仍为单进程应用。复用现有 manager、任务和连接管理，避免同名模块或重复的上下文变量。共享模型类型从 `model_types.py` 引入。写入时遵守会话失效检查、事务互斥和取消回滚，仓储不要长期持有某次打开的连接。

## 开发与评估脚本

| 目的 | 入口和边界 |
| --- | --- |
| 评估群聊接话 | `python scripts/evaluate_dialogue.py` 用预设选择检查合成对话中的对象绑定。加 `--live` 评估实际参与模型，加 `--live --render` 继续生成纯文字回复。可用 `--suite social` 只跑闲聊，或用 `--suite followups` 检查追问和交错消息。两种在线模式都消耗模型额度。使用临时目录，关闭工具，不连接 QQ。分别看误接 `intrusion`、漏接 `miss`、错对象 `wrong_target`、成文阶段放弃 `declined` 和四个汉字的回复 `four_han`。用量只计成功返回的模型结果 |
| 评估历史召回 | `scripts/evaluate_agentic_search.py` 的 `prepare` 和 `retrieve` 使用合成资料及独立的 `agentic-eval` 数据库，`agent` 会调用真实模型并消耗额度 |
| 比较分词策略 | 同一脚本的 `bigrams` 动作在内存中比较 FTS5 词项、命中和空间开销，调用 `scripts/evaluate_search_bigrams.py` |
| 验证本地向量 | `scripts/evaluate_local_embedding.py` 使用已有 BGE 工件和独立目录验证召回、来源、隔离和延迟，禁止网络请求 |
| 发布前检查 | `python scripts/check_release.py` 检查工作树和暂存区中的常见密钥格式及已知敏感路径。推送前在本地执行，CI 也会复查。历史路径检查限当前检出的 Git 历史，仍需人工检查素材来源和私有数据 |

实际命令见 [离线检索对照](docs/ai-operations.md#离线检索对照)。保留被忽略的 `data/` 作为本地结果目录。新增脚本应有明确的用途、使用入口和验证方式，临时排查和一次性迁移脚本留在本地。

## 文档与发行版

改动命令时一起核对 `/help` 和 [QQ 手册](docs/commands.md)。新增配置时检查 [.env.example](.env.example)、[配置手册](docs/configuration.md) 和诊断脚本。主流程变化时同步 [架构图](assets/architecture.svg) 与 [架构说明](docs/architecture.md)。`knowledge/project.md` 供所有会话查询，只写公开的项目事实。

普通部署使用最新正式 Release，`main` 用于持续开发。版本 tag 形如 `v主版本.次版本.修订号`，与 `pyproject.toml` 保持一致。提前体验的版本标为 prerelease。

只有用户明确要求发版时才创建 tag 或 GitHub Release。发布前确认目标提交的四组 CI 全部通过，完成发布检查及相关功能验证。tag 固定到该提交，发布后不移动。发行说明写清功能、已知限制、升级操作和 [快速开始](QUICKSTART.md) 入口，尤其说明配置与扩展接口的变化。

发行版交付所选 tag 的源码，继续使用仓库 Dockerfile 和 Compose 构建部署。持续部署只更新已获授权的实例，不随发布上传运行数据、私人配置或登录资料。
