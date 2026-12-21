# LysBot 架构与消息流程

LysBot 在一个 NoneBot2 进程里处理会话、模型调用和后台任务。QQ 网关通过 OneBot v11 反向 WebSocket 接入。项目生产环境使用自研闭源 QQ 网关，公开部署需[自行接入兼容网关](ai-operations.md#外接-onebot-网关)。SQLite 保存会话和检索数据，本地向量检索按需启用。

[部署](../QUICKSTART.md) · [配置](configuration.md) · [命令](commands.md) · [运行排查](ai-operations.md) · [模块索引](../CONTRIBUTING.md#核心模块边界)

![普通群聊从接入、规划、检索到投递的流程](../assets/architecture.svg)

## 一条消息如何变成回复

假设群友先发一条纯 @，再补一句「上次说周几出发？后来改过吗？」。

1. **选出负责的账号。** [账号适配器](../src/onebot_accounts.py) 检查连接、QQ 在线状态和群归属。共同群可以 @ 任一账号，由值班号处理。只有一个账号加入的群，由加入该群的账号负责。群内禁言时继续记录消息，暂停发言。
2. **保留原始指向。** [入站处理](../src/plugins/llm_chat/incoming.py) 和 [群消息监听](../src/plugins/llm_chat/chat.py) 保留消息编号、原生 @、引用与发送者。适配器可能已经移除了开头或结尾的 @，所以会检查原始消息段。只 @ Bot 时也有可交给规划器的事件描述。图片按原始序号记录，失败项保留位置。
3. **合并这一轮的线索。** 群内直接请求先进入聚合窗口。窗口中的未点名补充可以帮助理解请求，另有明确对象的发言单独处理。补充消息与直接请求分开传入，避免把旁人的话当作工具调用授权。
4. **判断是否回应。** [参与规划](../src/plugins/llm_chat/planner.py) 根据对话决定回复、等待、旁听或互动，并给出初步对象、篇幅与动作。纯 @ 可能是在叫人，也可能还没说完。选择等待时可以重看上下文。选择旁听时通常不会产生后续的执行记录。
5. **查清楚再决定如何交付。** [执行规划](../src/plugins/llm_chat/model_turn.py) 可以让 [AgentRunner](../src/plugins/llm_chat/agent_runner.py) 先召回出发计划，再按来源回读原话，查找后来的改期记录。它可据此调整最初的回复对象、篇幅和版式。两个规划阶段共用 `planner` 角色，各自的输入和任务不同。
6. **写出并交付结果。** 需要文字时，`chat` 按人设和交接材料成文。程序负责 [原生引用和 @](../src/plugins/llm_chat/qq_addressing.py)、排版和投递。判断「谁是说话对象」「引用哪条消息」「是否提醒某人」时可以分别选择。最后按 QQ 回执更新历史和接话上下文。

如果只需回答「改到周六了」，直接发一句即可。比较多份行程时，规划器可以选择表格卡片。工具已送达语音、图片等结果时，可以省去后续文字。上述流程不会为每条群消息固定调用两次规划模型和一次聊天模型。

## 哪些入口走不同的路径

| 入口 | 特有处理 | 源码 |
| --- | --- | --- |
| 私聊 | 逐条进入规划，保留媒体与检索意图，跳过群聊聚合和群聊报告版式选择 | [chat.py](../src/plugins/llm_chat/chat.py) |
| 没有 @ 的接话 | 从已送达回复取对话线索，结合本轮实际对象判断是否还在接上文 | [followups.py](../src/plugins/llm_chat/followups.py) |
| 普通主动聊天 | 按群收集消息和未读上下文，判断是否值得插话 | [proactive.py](../src/plugins/llm_chat/proactive.py) |
| 多人复读 | 同文队形形成后独立做一次轻量判断，只选跟读或旁听，不推进普通主动聊天进度 | [repeat.py](../src/plugins/llm_chat/repeat.py) |
| 冷场分享 | 检查近期人类发言和上次分享，可以发短句、分享梗图或保持安静 | [idle_memes.py](../src/plugins/llm_chat/idle_memes.py) |
| `/jrrp` 与 `/dczx` | 命令匹配后直接进入各自的生成流程。人品由算法计分，评语可查本人历史。调查可参考引用或近期话题，输出命令卡片 | [commands.py](../src/plugins/llm_chat/commands.py) |
| 今日博物志与新闻 | 定时按账号归属选群，经生成、渲染、发件箱和回执记录完成投递 | [briefing.py](../src/plugins/llm_chat/briefing.py) · [news_broadcast.py](../src/plugins/llm_chat/news_broadcast.py) |

命令在普通聊天前匹配，未匹配的斜杠消息也不会转成聊天请求。`/status` 和 `/memory` 等查询可以直接读本地数据制作卡片。完整权限和用法见 [QQ 命令](commands.md)。

## 规划器能查哪些资料

| 想查的内容 | 工具和数据边界 |
| --- | --- |
| 一段记不清原话的讨论 | `recall_history` 默认用 `hybrid` 混合召回，也支持关键词、语义、时间线和聚合查询 |
| 谁在什么时候说了什么 | `read_history` 按 `source_id` 读取原文及来源链，也可从锚点看相邻对话 |
| 谁最活跃、改期后有多少人确认 | `query_history` 在当前会话的只读视图中执行模型编写的 SQLite 查询，支持筛选、关联、CTE 和窗口函数 |
| 上次回复的依据、某人的记忆变更 | `inspect_memory` 可以按执行记录或人物查看。纠正重要信息通过 `revise_memory` 的预览、确认、撤销流程，修改权限取自真实请求者 |
| 项目说明、设定和参考图 | `search_knowledge` 找条目，`read_knowledge` 取正文和图片引用。`knowledge/` 是所有会话共享的资料目录 |
| 当前群主、名片、成员、公告和头像 | `get_group_facts` 向 QQ 网关实时查询，实际字段取决于网关和权限 |
| 公开资料与群友给出的链接 | `search_web` 调用搜索模型，`read_web` 单独处理用户明确给出的地址。搜索结果中的 URL 不会自动交给网页读取工具逐条复核 |
| [社区检索](configuration.md#社区检索) | `search_community` 直接查已接入的知乎或小红书，`read_community` 按本轮来源 ID 展开同题回答或笔记。两者共用只读工具执行层和证据上下文 |

能力目录由 [capabilities.py](../src/plugins/llm_chat/capabilities.py) 声明。表中列的是可选路径，实际开放范围还取决于配置、会话、任务类型和可用模型。工具的权限、超时、并发与资源释放见 [执行层](../src/plugins/llm_chat/execution.py) 和 [扩展接口](extensions.md)。

### 长期记忆、近期依据和自我上下文

- **长期记忆**按群或私聊隔离。消息原文、摘要、人物事实和来源关系保存在 SQLite。纠正记忆时保留原文和变更记录。回读和统计会检查来源是否仍有效。
- **历史检索**先用 FTS5 和 BM25 等方式找关键词候选。配置本地 BGE 并准备好工件后，可以用 ONNX Runtime 在 CPU 上计算向量，通过 sqlite-vec 召回近义内容。混合检索按各路名次融合，向量不可用时仍能查关键词和只读 SQL。见 [索引](../src/plugins/llm_chat/memory_index.py)、[检索](../src/plugins/llm_chat/retrieval.py) 和 [查询视图](../src/plugins/llm_chat/history_sql.py)。
- **按人查询**先从会话和发言人索引取得原话及关联窗口，再做范围和来源校验。摘要、人物事实各自展示正文，支持原话另列。重切窗口时将淘汰的条目编号随同索引写入一个持久队列，后台跨向量版本按编号清理。
- **近期依据**来自 [工作上下文](../src/plugins/llm_chat/working_context.py)。追问时可先读最近任务的简短索引，按引用或执行编号展开具体依据。在有效期和上下文预算内可复用已有结果，证据过期或问题改变时再查。网页标题、摘要和已读正文在跨轮恢复后保留原阅读状态。网址仅在归因时忽略 `utm_source`，多条合格来源有歧义时不合并。今日人品的本人原话候选与规划中选用的依据分别记录。
- **图片和语音**确认送达后，即使没有文字补充，也能成为下一轮接话的对象。媒体及补文的回执关联到同一轮。群聊参与判断可以使用已有的简短图片观察，普通晒图仍由参与策略决定是否回应。
- **[角色随笔](../src/plugins/llm_chat/reflections.py)** 默认关闭。开启后，摘要模型按群分别提取角色的具体反应，通用模型只读本轮灵感和角色设定。旧文仅在本地用于查重，不作为写作样本。同一人设在各群可参考成品，私聊不参与。随笔单独保存在 SQLite 的 `persona_reflections` 表，聊天历史和 SQL 查询仍按会话隔离。见[配置与开销](configuration.md#角色随笔)。
- **自己的近况**由 [记忆模块](../src/plugins/llm_chat/memory.py) 组装。普通群聊可参考随笔、本群禁言状态和近两天本群已发布的封面梦境意象。梦境可以独立生成，也可以与随笔互相启发，两者都只作创作素材。`/jrrp` 保留实时群状态，优先参考请求者自己的发言。

## 版式和回执

| 普通群聊的 `reply_format` | QQ 收到什么 | 如何记账 |
| --- | --- | --- |
| `text` | 一条或按规划分开的文字，可配合互动 | 每次投递按实际回执记录 |
| `markdown_card` | 简短结论、最多三张报告图、图外可复制来源合成一条消息 | 各页共用一个回执，历史保留文字和原链接 |
| `forward` | 先发一句重点，收到回执后再发原生合并转发 | 两次投递分别确认，只记录已送达部分 |

[报告准备](../src/plugins/llm_chat/reply_documents.py) 在首次发送前完成。[排版器](../src/plugins/llm_chat/markdown_card.py) 按内容分配列宽，测量全部段落和表格后绘制一张长图。短结论、图和可复制的来源链接共用一条消息。超过单图容量、需要保留代码或遇到无法排版的结构时，整份正文转为合并转发。实际发送后若回执不明，不能据此认定发送失败并再发一份。

群聊回复的执行记录、定时任务的 [发件箱](../src/plugins/llm_chat/delivery_outbox.py) 和插件的独立队列用途不同。QQ 返回 `message_id` 用于确认投递，不表示对方已经阅读。

## 从现象定位

| 现象 | 先看哪里 |
| --- | --- |
| 「@ 了为什么没回？」 | 能收到命令回复时先看 `/status`。禁言、掉线时改查 `python scripts/doctor.py --json --runtime` 和 `health.json`。再查该条消息的 `mentioned_bot`、`quoted_bot`、`directed_to_bot`。`decision_json` 可区分入口跳过、规划旁听、等待和发送失败。缺记录时无法仅凭沉默判断原因。 |
| 「答完又有人补了一句，为什么没有单独回复？」 | 检查聚合窗口和收到顺序。补充消息可能已经作为本轮旁文使用。多条请求也可能共用一组回执。 |
| 「模型成功了，怎么没发出去？」 | 先分清规划、文字生成和 QQ 投递。看 `sent_parts`、`message_ids` 和 `notice_message_id`，再结合 `run_id` 查执行记录。失败提示的回执只代表提示已发送。 |
| 「选了卡片，怎么发了转发？」 | 在新执行记录中对照 `reply_format_choice` 和 `reply_format`，再看日志中的「报告改用可复制的合并转发」或「报告投递确认」。旧记录可能没有原始选择。 |
| 「查到的资料不对」 | 按来源编号回读原话，核对会话、发言人、时间、转述和纠正关系。实时群资料还要核对 QQ 网关的返回值。 |

`decision_json` 是历史查询视图里的字段。原始消息的交互信息由 [interaction.py](../src/plugins/llm_chat/interaction.py) 维护。需要离线排查时，按 [运维手册](ai-operations.md) 保护数据和凭据，避免把真实群聊复制到公开问题或测试里。
