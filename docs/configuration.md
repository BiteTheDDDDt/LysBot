# 配置与运行

首次部署见 [QUICKSTART](../QUICKSTART.md)，日常使用见 [QQ 命令手册](commands.md)。以下选项可在 [.env.example](../.env.example) 中查找。

| 想调整的内容 | 入口 |
| --- | --- |
| 模型、网络代理、超时与额度 | [模型](#模型) · [候选链与自动 fallback](#候选链与自动-fallback) · [超时与额度](#超时与额度) |
| 角色、接话、复读、冷群互动、回复图卡 | [人设和群聊行为](#人设和群聊行为) |
| 历史、记忆纠错、随笔和资料 | [本地检索](#本地检索) · [角色随笔](#角色随笔) · [静态知识库](#静态知识库) |
| 简报、新闻、重试和回执 | [简报与新闻](#简报与新闻) |
| 双账号、禁言、掉线恢复 | [QQ 账号状态与主备](#qq-账号状态与主备) |

在项目根目录的 `.env` 填写 `MASTER_QQ`、OneBot 反向 WebSocket 的 `ACCESS_TOKEN`、`MODEL_GENERAL` 和对应 provider 的凭据。`MASTER_QQ` 填管理者的个人 QQ 号。启动时程序据此设置唯一的 NoneBot 超级用户，旧的 `SUPERUSERS` 不会扩大权限。内置好友请求和群请求处理器也只通过 master 发起的请求。

修改 `.env` 后用 `docker compose up -d --force-recreate bot` 应用。Compose 将 `./data` 挂载到 `/app/data`，固定 `LLM_CHAT_DATA_DIR=/app/data` 和 `TZ=Asia/Shanghai`。本地 Python 默认使用 `./data`。`LLM_CHAT_DATABASE_PATH` 可单独指定历史数据库路径，使用旧数据库卷时确保容器能读写该路径。

## 模型

每个候选写成 `provider:model_id`。先给通用模型选一个支持工具调用的型号，再按需配置其他用途。模型协议、支持的型号和计费说明见 [provider 指南](providers.md)。已有可用 Codex 账号时可先评估 [CLIProxyAPI](cliproxyapi.md)，Google TTS 独立配置。

| 配置项 | 用途 | 留空时 |
| --- | --- | --- |
| `MODEL_GENERAL` | 通用文本、每日简报、新闻选题、撰写角色随笔 | 必填 |
| `MODEL_PLANNER` | 判断是否参与、安排动作、调用工具、核查资料和决定交付形式 | 继承通用链 |
| `PLANNER_DECISION_MODEL` | 可选的主动接话、复读分类；仅一个 `openai:model_id`，见[参与判断](providers.md#可选的参与判断) | 仅用普通 planner |
| `MODEL_CHAT` | 按人设写最终回复 | 继承通用链 |
| `MODEL_SUMMARY` | 压缩对话、挑选用户记忆候选、按群提炼随笔灵感 | 继承通用链 |
| `MODEL_IMPORTANT_INFO` | 后台提取重要信息 | 继承通用链 |
| `MODEL_FALLBACK` | 追加到普通文本角色的备用链 | 只用角色自己的链或继承的通用链 |
| `MODEL_SEARCH` | DashScope 原生搜索，或已适配 GPT 的 Responses 原生搜索 | 关闭 `search_web`，不能启用新闻 |
| `MODEL_VISION` | 识图、表情分类、按需描述头像和生图结果 | 关闭模型识图 |
| `MODEL_TTS` | Google 原生语音合成 | 关闭语音合成 |
| `MODEL_IMAGE_GEN` | OpenAI 或 CLIProxyAPI 的 Images API 生图、改图 | 关闭生图，仍可本地排版图卡 |

**留空 `MODEL_SEARCH` 仍可能访问网络。** 默认开启的 `read_web` 可按需读取用户提供的公开链接。找现成图片时，`search_web_images` 优先使用搜索模型，未配置或没有图片候选时查 Wikimedia Commons。选中后下载、校验并发送原图及来源，无需生图模型。

provider 的凭据名和地址见 [.env.example](../.env.example)。`PROVIDER_PROXY_ALL` 设置模型请求的公共代理，`PROVIDER_PROXY_GOOGLE` 等单独设置优先。设为 `direct` 可让指定 provider 直连，例如同一 Compose 网络内的 `PROVIDER_PROXY_CLIPROXYAPI=direct`。

## 候选链与自动 fallback

各 `MODEL_*` 可以用竖线分隔多个候选，从左到右尝试。下面的摘要链先尝试 GPT，再尝试 Google，接着轮到全局备用中的 Google 和 OpenRouter。

```dotenv
MODEL_SUMMARY="cliproxyapi:gpt-6-luna | google:gemini-3.5-flash-lite"
MODEL_FALLBACK="google:gemini-3.5-flash-lite | openrouter:nvidia/nemotron-3-ultra-550b-a55b:free"
```

- 显式指定文本角色时使用该角色的链，留空才继承 `MODEL_GENERAL`。两种情况都在末尾追加 `MODEL_FALLBACK`。四个专用能力只使用自己的链。
- 启动时检查 provider 名、专用能力协议和凭据。每条启用的链至少需要一个有凭据的适用候选。启动校验不请求上游，账号实际可用性仍需另行验证。
- 链中保留重复项。运行时会跳过缺少凭据或处于冷却期的候选。整轮预算用尽、任务取消或调用明确禁用回退时，后续候选可能没有尝试机会。
- [.env.models.example](../.env.models.example) 只含模型路由，按需与本地配置合并。master 的 `/model` 临时覆盖当前会话的聊天首选，重启后失效。

用 [`/status`](commands.md#看懂状态卡) 核对账号和模型。回退图从左到右显示角色首选、角色备用和紫色的全局备用。全局备用还会汇总各用途在同一备用位置的最近结果。配置改变后，只有位置和模型都匹配的调用才计入该点。

## 超时与额度

下表的超时均以秒为单位。聚合等待、参与判断和后续回答分阶段执行，单个请求还受所在阶段剩余时间限制。

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `PLANNER_TOTAL_TIMEOUT` | 75 | 单独调用规划模型的总时限，包括参与判断 |
| `CHAT_TURN_TIMEOUT` | 180 | 普通回答的执行规划、工具调用、回退与正文生成 |
| `CHAT_MEDIA_TURN_TIMEOUT` | 600 | 已规划媒体的回答可用更长时限，包括媒体生成、发送和后处理 |
| `LLM_REQUEST_TIMEOUT` | 120 | OpenAI 兼容接口的单次请求 |
| `GOOGLE_TTS_REQUEST_TIMEOUT` / `IMAGE_GEN_REQUEST_TIMEOUT` | 60 / 240 | 语音和生图的单次请求 |
| `IMPORTANT_INFO_REQUEST_TIMEOUT` | 15 | 后台重要信息提取的单次请求 |
| `NETWORK_MAX_RETRIES` | 1 | 统一请求层对可重试错误追加的次数，范围 0 到 2 |
| `IMAGE_GEN_DAILY_LIMIT` | 20 | 同一进程的聊天和简报共享生图额度，非正数表示不限 |

每次生图在尝试候选链前计一次额度，失败也占用。进程重启或本地日期变化会重置计数。QQ 发送有单独的回执处理规则，`NETWORK_MAX_RETRIES` 不会让投递超时的消息自动重发。

同一轮调查里，搜索模型耗尽网络重试后会按现有退避时间暂停后续查询。其他可用候选仍可接手，新一轮调查独立判断。空结果不会触发网络退避。

同域图片并发下载共用正在进行的解析。每次请求和跳转都检查系统解析结果。遇到代理模拟地址时，已校验的公网 HTTPS DNS 结果最多复用 60 秒，遇到更短的 TTL 提前失效。日志分别记录系统解析和 HTTPS DNS 耗时及缓存命中。识图队列优先处理明确问图及应邀补图，后台收图可以使用全部空闲位置，正在执行的识图不会被抢占。由后台发起的识图用量单列为 `vision:background`，共用一次识图时按发起方记账。

## 人设和群聊行为

`PERSONA_FILE` 默认指向 [personas/phosphophyllite.toml](../personas/phosphophyllite.toml)。`name` 和 `prompt` 必填，可选 `aliases`、`appearance`、`voice` 和 `image_reference_document`。改动人设后重启 bot。Google TTS 默认音色为 `GOOGLE_TTS_VOICE=Leda`，`GOOGLE_TTS_PERSONA_PROMPT` 留空时使用人设声音描述。

| 配置项 | 默认值 | 作用 |
| --- | --- | --- |
| `TRIGGER_WORDS` | `[]` | 额外的群聊开头触发词，按 JSON 数组填写，例如 `["阿磷","小磷"]` |
| `ENABLE_TARGETED_REPLY` | `true` | 允许规划器选择 QQ 原生引用，原生 @ 单独决定 |
| `ENABLE_MODEL_CARD` | `false` | 群聊文字收到回执后，尝试在 bot 群名片上更新实际模型后缀 |
| `ENABLE_PROACTIVE` | `true` | 控制普通主动发言、复读和冷群分享，关闭后仍可直接提问或续接对话 |
| `PROACTIVE_COOLDOWN` | `300` | 普通主动发言和复读确认发送后的群级冷却秒数 |
| `ENABLE_GROUP_REPEAT` | `true` | 单独控制群复读，依赖主动发言 |
| `IDLE_MEME_ENABLED` | `true` | 控制冷群的短句和梗图两种分享，依赖主动发言 |

### 群聊参与与回复长度

私聊逐轮处理。群聊先记录到达顺序、发送者和 QQ 消息关系，再展开引用、合并转发和图片。明确 @ 任一 bot 账号、引用 bot、使用触发词或被适配器判定为发给 bot 都算直接请求，单独一个 @ 也可以。普通图片可以在后台补充描述，纯图片和表情包通常不会单独触发主动评论。

| 群聊队列 | 默认何时开始判断 | 一批处理哪些消息 |
| --- | --- | --- |
| 有直接请求 | 停止入队 10 秒，或从首条入队起满 15 秒，取先到者 | 从首条直接请求起取最多 5 条，之前已排队的接话不占这 5 条。仅直接请求作为本轮指令，其余相关内容可作背景 |
| 只有未 @ 的接话候选 | 与直接请求相同，停止入队 10 秒或首条满 15 秒 | 同一批的有效候选一起判断，明确发给别人的消息不作接话 |

收到回复后，同群任何人都可以接话。各条对话分别保留最长 10 分钟的接话机会，接续回复可以刷新。遇到跳过的消息，相关对话的剩余时间可缩短到最多 2 分钟。bot 明确请某人补图时，该群友可以直接发图或引用自己的图片。若直接请求和接话一起到达，按直接请求的节奏处理。

有效补图与同一人的点名消息可一起处理。补图和另一人的点名同时到达时，分别规划，图片不自动成为另一人的操作输入。接话进度按实际引用或唯一对应的对象更新。

参与规划先决定回应、等待或旁听，并选择对象和动作。等待后最多重新判断 3 次，累计等待上限 120 秒。新的直接请求会取消旧的等待。多人可以共用一轮文字回答，涉及戳一戳或指定媒体工具时，按连续发言者分开规划。

每个群的普通主动判断间隔为 30 分钟，处理直接请求或接话时也会刷新这个间隔。复读和冷群分享分别有自己的触发条件。

- 同群 60 秒内有 3 位不同群友发送相同的普通纯文本时，`planner:repeat` 决定是否**复读**原文。同一句连续出现只判断一次，间隔超过 60 秒才算新一波。复读绕过普通主动判断的 30 分钟间隔，不推进未读进度，仍受会话占用、等待、禁言和主动发言冷却限制。尝试发送后本群 10 分钟内不再复读，收到消息编号才写入已发历史。
- **冷群分享**每 5 分钟检查一次。每天从本地时间 09:00 起到 23:00 之前，群内安静至少 30 分钟后，bot 可以发一句原创短话、从本地图库挑一张梗图或保持安静。两次分享至少相隔 8 小时，期间须有新的群友发言。选择沉默后也要等到有新发言才重新判断。

### 回复对象与呈现形式

执行规划可以查询、核对资料，按结果修正回复对象和篇幅。收话人、引用的 QQ 消息和原生 @ 分开选择。引用只用本轮和近期 QQ 消息候选。收话人和 @ 还可选当前消息提及的人或本轮通过 QQ 确认的群成员。引用同一人时避免重复 @。即时媒体发出后保持原送达选择。

群资料、公告和成员目录通过 QQ 实时查询。成员可按名片、昵称、QQ 号片段或身份筛选并翻页。成员详情、群头像和成员头像取决于网关。头像可用作改图原图，识图可用时还能请求画面描述。

`tiny` 用于一个极短反应，`sentence` 用于日常短句，`detailed` 适合需要展开的回答。群聊纯文字回合还可以在查证后选择 `reply_format`。用户指定的形式优先。

| 格式 | 适用情况与实际发送 |
| --- | --- |
| `text` | 日常聊天和单点结论，直接发送文字 |
| `markdown_card` | 调查、榜单和对比。短结论、一张按内容增高的图卡和可复制的 HTTP(S) 来源链接合在一条消息里，长表连续排列 |
| `forward` | 长文、代码或大量链接。先发短结论，收到回执后再合并转发正文 |

本地排版失败、格式不支持或内容超出单张图卡容量时（例如高度超过 16,000 像素），报告会在发送前改为合并转发，保留完整正文。对话历史保留已发部分的原文和来源。媒体和文字分别确认，图片或语音已发出时，补充文字失败也不会重发媒体。

引导句已发出而正文未确认或失败时，`decision_json.delivery` 记为 `partial`。查看 `unconfirmed_parts` 与 `failed_parts` 可区分未确认和明确失败的部分。

## 本地检索

LysBot 按群和私聊分别存储聊天记录、摘要、重要信息和来源。默认超过 100 条近期消息时触发后台摘要，通常每次压缩较早的 50 条，保留最近至少 50 条。摘要从原消息中选出值得提取的重要信息，后台任务再处理这些候选。压缩后原消息仍可检索。

提取事实时，只有年份或月份的时间保留原精度，精确日期字段留空。同批里部分事实的来源校验失败时，仍可保存其他已通过校验的事实。

| 配置项 | 默认值 | 作用 |
| --- | --- | --- |
| `ENABLE_IMPORTANT_INFO` | `true` | 开启重要信息提取和持久化重试，关闭后仍可生成对话摘要 |
| `AGENTIC_SEARCH_ENABLED` | `true` | 全局启用多步检索、原文回读、只读 SQL、依据追溯和记忆纠错 |
| `MEMORY_INDEX_ENABLED` | `true` | 启动后台索引任务 |
| `MEMORY_LOCAL_MODEL_DIR` | 留空 | 默认读取数据目录下的 `models/bge-small-zh-v1.5` |
| `MEMORY_LOCAL_THREADS` | `4` | ONNX 本地推理线程数，限制在 1 到 8 |

设为 `AGENTIC_SEARCH_ENABLED=false` 后，仍可按关键词查历史，静态知识和基础联网搜索按各自配置启用。`read_history`、`query_history`、`inspect_memory`、`revise_memory`、`read_web` 和社区检索工具从规划工具中移除。此开关不影响聊天存档和后台索引。

### 社区检索

社区检索默认关闭。启用多步检索后，普通对话和 `/dczx` 可以独立使用已配置的平台，无需 `MODEL_SEARCH`。Planner 用 `search_community` 查公开讨论，再按需用 `read_community` 展开本轮有 `expand` 标记的来源。普通网页仍只对用户提供的链接开放 `read_web`。

Planner 按需要的证据选择首轮来源，用户指定平台时优先遵循。问本地近况、生活体验或流传说法时，主动查小红书，从标题中挑相关笔记读正文和日期。评价技术差距、行业实践或时事争议时，主动查知乎，对照不同回答的论据。通用事实、公开数据、原始文档和官方公告用 `search_web`。同时关心新规条文和现场执行情况时，可以首轮并行查公告与当事人笔记。只需一个来源就能回答时，无需遍查各站。

| 平台 | Bot 进程环境与依赖 | 可读取的内容 |
| --- | --- | --- |
| 知乎 `zhihu` | `ZHIHU_ACCESS_SECRET` 和 PATH 中的[官方 zhihu-cli](https://developer.zhihu.com/docs?key=zhihu_cli) | 问题、文章和回答摘要，可继续比较同一问题下的回答摘要 |
| 小红书 `xhs` | `XHS_MCP_URL` 填 [xiaohongshu-mcp](https://github.com/xpzouying/xiaohongshu-mcp/blob/main/docs/API.md) 的服务根地址，如 `http://xhs-mcp:18060`。`XHS_MCP_TOKEN` 对应服务端 `AUTH_TOKEN` | 先搜标题，再读单篇笔记文字，按需附首屏最多 3 条评论 |

Docker 部署时，选取对应容器架构的知乎 CLI，校验[官方发布清单](https://developer-cdn.zhihu.com/zhihu-cli/releases/stable/manifest.json)中的 SHA-256 后，将可执行文件只读挂载到 Bot 容器的 `/usr/local/bin/zhihu-cli`。用 `zhihu-cli auth status --verify` 和 `zhihu-cli quota` 验证账号与剩余额度。免费额度耗尽后可能产生费用，详见[知乎计价](https://developer.zhihu.com/docs?key=billing_price)。

小红书使用第三方服务自带的 HTTP 接口，需单独运行并由账号所有者扫码登录。将服务放在独立的容器网络内，设置鉴权并为其单独持久化登录状态。Bot 无需挂载该服务的 Cookie。Bot 仅调用搜索和详情，不提供发布、点赞或关注操作。登录失效或遇到验证时，由账号所有者在服务端重新确认。

查询会把检索词发给对应平台。启用后，可使用 Bot 的会话共用部署账号和额度。结果中的公开来源与摘录会进入当前会话的检索记录。小红书详情所需的临时令牌只留在本轮内存中，后续追问可复用已读内容，需重新展开时再次搜索。

### 找回依据

- `recall_history` 按关键词、语义、时间或人物找线索。默认混合检索，词法查询默认匹配任意词。要求多词同时出现可用 `match_mode=all`，连续原话用 `exact_phrase`。
- 检索为回读原文预留时间。超时且已有可用条目时返回 `partial`，不提供不稳定的分页游标。可收窄时间、作者或来源继续查，部分结果不能用于推算总数。
- 追问时按原消息编号展开检索窗口，分别提供作者、时间和摘录。联网摘要按查询独立保存，共用网址也能区分。近期检索索引区分 Web、知乎和小红书。展开时优先保留已引用的证据，其余材料按平台交错取用。小红书的正文和评论分别保留摘录，截断时有标记。
- `read_history` 按来源编号核对原话和前后文。`query_history` 只允许在当前会话的 `messages`、`summaries`、`facts` 视图上做 SQLite 只读查询，可联表、用 CTE 和窗口函数。传空 SQL 可看字段说明。`facts.user_id` 指被描述者，核对原话作者要回查消息。
- 默认可接续最近 30 分钟内的查证记录。普通追问可用 `inspect_memory(run_id)` 展开之前的依据，指定引用的回复会优先匹配。旧规划表示当时的意图，投递情况看回执。查看与纠正本人记忆见 [QQ 手册](commands.md#查看和纠正记忆)。
- 若 bot 保持沉默、复读或只发表情，可用 `read_history` 查看原消息的 `interaction`。SQL 视图的 `mentioned_bot`、`quoted_bot`、`directed_to_bot` 分别记录原生 @、引用和综合指向。`decision_json` 包含参与方式、简短理由、计划和投递结果。`sent_parts` 和 `message_ids` 对应已发部分，合并回复共用回执，单独的失败提示看 `notice_message_id`。旧记录缺少字段表示未知。

### 角色随笔

新记录会关联实际触发回复的消息编号。本群提炼时可参考这些请求的短摘，帮助区分代答、复述和自己的看法。旧记录没有关联时不猜配，跨群写作不传请求原文。

`ENABLE_REFLECTIONS` 默认关闭。设为 `true` 后，使用同一 `PERSONA_FILE` 的角色可以在不同群里延续自己的兴趣和想法。只有写好的短随笔会进入其他群的回复上下文。普通私聊既不提供素材，也不读取随笔。master 可以通过 [`/self` 命令](commands.md#查看角色随笔)单独查看。写随笔本身不会发消息，主动分享仍遵守原有的时段、冷却和禁言限制。

- **各群分别提炼灵感**，原文不合并。每个有素材的群调用一次 `MODEL_SUMMARY`，从角色发言或已发布的梦境中挑一个具体反应或联想。相关摘要只作背景，新闻开启时还可参考已播报的公开标题。有合适的素材时，再调用一次 `MODEL_GENERAL`，只根据本轮灵感和角色设定写作。可以只写半句，也可以留白。写作时不传入往期随笔，程序在本地对最近两篇做完全相同的文本查重。这些调用会额外消耗 token，重试和回退也可能增加用量。
- 后台每小时检查，**同一人设每 8 小时最多完成一轮**。主动留白也算完成，调用失败后在下次检查时重试。普通群聊可参考近 7 天的最新一篇，按话题再从近 30 天选一篇相关随笔。`/jrrp` 保留实时群状态，优先参考本人发言，不自动带入随笔或梦境。
- 更正来源群的记忆后，依赖该群的随笔停止使用。新随笔只记录本轮提供灵感的群，旧随笔保留原来的依赖关系。程序会检查昵称、标识和照搬的原文片段，但改写后的细节仍可能被认出。**需要严格隔离的部署请保持关闭。**

### 索引与状态

本地向量模型固定为 512 维的 BGE small 中文 ONNX 工件，版本、SHA-256 和分段策略固定。由 Compose 的 `setup` 服务或 [prepare_local_embedding.py](../scripts/prepare_local_embedding.py) 预先准备，运行时只读本地文件。缺少工件时保留关键词和只读 SQL 查询，无需 embedding API key。模型或分段策略变化时应重建索引。

SQLite 保存向量、FTS5、原文和来源关系。FTS5 按正文与昵称字段用 BM25 排序，混合模式融合候选后再核对来源。索引未就绪或候选不足时保留原文查询。旧版 FTS5 从新到旧分批补建，可跨重启继续，复用有效向量。待更新向量使用部分索引，重试耗尽的条目会阻止不完整的新版本接管。

在运行数据库的系统内查看索引状态，使用独立数据库卷时替换命令中的路径。

```bash
docker compose exec bot python scripts/agentic_search_ops.py status --database /app/data/history.db
```

`fts_rebuild_before_id` 是下一批的编号上界，完成后为空。`projection_jobs` 为索引任务数，`vectors_ready` 为有效向量数。排查和备份见 [AI 操作说明](ai-operations.md)。避免在 Windows 和 Linux 同时打开同一份 WAL 数据库。

## 静态知识库

**静态资料向所有群和私聊开放，并可能发给配置的模型服务。** 请把凭据、私人资料、聊天备份及仅供单个群使用的材料留在共享目录之外。

默认读取 `knowledge/` 下的 UTF-8 `.md` 和 `.txt` 文件。内置 [project.md](../knowledge/project.md) 受版本控制，其他本地资料默认被 Git 忽略。可以把术语放在 `knowledge/local/术语.md`，把排查方法放在 `knowledge/local/skills/排查问题.md`。用 `# 标题` 开头，正文写适用范围和步骤即可。skill 文档可供检索，不会注册工具、执行脚本或授予权限。

- Compose 只读挂载 `./knowledge` 到 `/app/knowledge`。`KNOWLEDGE_DIR` 指定进程看到的目录，改用其他宿主目录时同步调整挂载。设 `KNOWLEDGE_DIR=` 可关闭两个静态知识工具，依赖该目录的参考图也会停用。
- `KNOWLEDGE_OVERVIEW` 是规划器常驻的类别说明，默认包括项目信息、背景知识和 skill。新增同类文档无需改概述。程序不会把整个目录或正文常驻在提示词中。
- `search_knowledge` 在本地按关键词搜索，空查询可分页浏览目录。`read_knowledge` 用带版本的 `document_id` 读取正文，长文按 `next_offset` 继续。修改文件后下一次搜索即可生效，旧 ID 失效后需要重新搜索，跨轮复用时也会校验。
- 单次最多扫描 4096 个目录项、512 篇文档和 8 MiB 文本，单文件上限 256 KiB。搜索每页最多 20 条，阅读每页最多 6000 个字符。超限、无法读取或编码无效时注意返回的 `partial` 或警告。隐藏文件、目录穿越、符号链接和目录联接不可用。

Markdown 可用独立一行 `![早期外观参考](phos.png)` 引用同目录或子目录的本地原图。每篇最多检查前 3 个图片链接，支持 PNG、JPEG 和 WebP，单图上限 4 MiB。`read_knowledge` 返回的 `image_refs` 中的 ID 可用于 `generate_image.reference_image_ids`。

人设的 `image_reference_document` 填相对知识库根目录的 Markdown 路径。画当前角色时，若本轮没有附图或引用图，且未显式选择原图，默认取该文档前两张可用原图。显式传 `[]` 可取消默认参考。多位群友提供图片时需要明确选图。

## 简报与新闻

| 配置项 | 默认值 | 用途 |
| --- | --- | --- |
| `ENABLE_DAILY_BRIEFING` / `BRIEFING_TIME` | `false` / `00:00` | 启用简报并指定计划时间 |
| `BRIEFING_ENABLE_PORTRAIT` | `true` | 简报启用且有 `MODEL_IMAGE_GEN` 时生成群像和群友漫画 |
| `BRIEFING_PORTRAIT_TIMEOUT` | `240` | 每幅图各自的整条生图候选链时限，单位为秒 |
| `ENABLE_DAILY_NEWS_BROADCAST` / `NEWS_BROADCAST_TIME` | `false` / `08:00` | 开启新闻必须同时启用简报并配置 `MODEL_SEARCH` |
| `NEWS_LOOKBACK_HOURS` / `NEWS_MAX_ITEMS` | `48` / `5` | 新闻首发时间窗口和每群单次条数上限，条数限制在 1 到 10 |

时间按本地时区填写，格式为 `HH:MM`。简报统计计划时刻之前的 24 小时，**至少有 200 条群友消息**才生成，bot 自己的消息不计入门槛。补跑仍使用原计划时刻取材，按小时分配上下文，避免只选到最热闹时段。简报和新闻均按群归属与禁言状态筛选。

取材按包括时间、作者和消息编号在内的实际行长分配。优先补足内容较少的时段，每条正文最多取前 1,200 字。画像只允许引用本次实际提供给模型的消息。

简报可展示群像、今日群友画像、近七个自然日的群聊数据和本群 AI 调用统计。画像最多 4 位，标签和短评要有本人发言支持，不写回长期人物记忆。统计图用头像标出每日发言最多的人，头像缺失仍显示数量。群像和漫画分别生成，按 1600 × 900 横图处理。生图不可用或失败时仍可生成简报，漫画缺失时使用文字画像。

梦境封面可直接从本群当天聊天取材，独立于随笔开关。启用随笔后，两者可以互相启发。若本群在近两天收到过梦境封面，普通群聊可以取最近一次仍能核对原始记录的意象作创作素材。

`BRIEFING_REFERENCE_DOCUMENTS` 可填 JSON 对象。`ensemble`、`interaction`、`comic` 三个数组分别列出多人剧照、互动剧照和漫画分镜的 Markdown 路径，均相对 `KNOWLEDGE_DIR`。两类剧照用相同的文件主名表示同一集，选图时避开同集配对。每幅图最多使用 2 张参考图，文件不变时同群同日重试沿用同一选择。

新闻使用本群近 36 小时内最新一份已确认送达、尚未完成播报的简报，结合近 7 天的话题选出公共兴趣点，核验新闻首发日期并排除近期发过的链接。没有合适的新内容时不发空卡。

### 补跑与投递

- 每 10 分钟检查错过的计划，补跑窗口为 12 小时。每群每天最多尝试生成 3 次简报，前两次失败后分别等待至少 30 和 60 分钟。新闻搜索或核验失败、没有合适条目时，按简报记录重试，每隔至少 90 分钟再试，最多 3 次。
- 新闻图卡在本地生成失败，或简报的图片文件读取失败时，可改发文字。简报整卡渲染或保存失败按生成失败处理。发送图片后，只有网关明确指出图片段格式无效，才改用文字再次投递。
- 投递前先写入持久化记录。收到 QQ 消息编号记为 `sent`，明确拒绝记为 `rejected`，超时、连接中断或缺少编号记为 `unknown`。这三种状态以及仍为 `sending` 的记录都会阻止同一条任务自动重发，重启后仍有效。

## QQ 账号状态与主备

单号部署不填 `ONEBOT_PRIMARY_QQ` 和 `ONEBOT_STANDBY_QQ`。双号部署同时填写两个不同的数字 QQ 号，分别建立到同一 bot 的 OneBot v11 反向 WebSocket 连接。两个账号都应能给 `MASTER_QQ` 发私聊。`data/health.json` 的 `account_statuses` 按 QQ 号记录状态，双号还可查看 `active_qq` 和 `standby_connected`。

| 账号状态 | 判断与处理 |
| --- | --- |
| `online` | 当前连接确认在线且未报告接收异常，可处理归属范围内的业务 |
| `unknown` | 刚连接、探活超时或结果不明，暂停该账号业务并等下次探活 |
| `degraded` | `online=true, good=false`，接收异常，暂停该账号业务 |
| `offline` | 连接断开、当前会话报告下线或探活明确离线，适用普通掉线接管 |
| `blocked` | 平台发出 `bot_offline` 强制下线通知，暂停并持久化，需账号所有者确认恢复 |

### 群归属和切换

只有一个账号加入的群由该账号独立服务。共同群的收发和定时任务由当前值班号负责，群友可以 @ 或引用任一账号。私聊和按值班账号运行的插件任务随值班号切换，发给非值班号的私聊不会触发业务回复。

首次启动优先使用 `ONEBOT_PRIMARY_QQ`。若首选账号未连接或已确认离线，备用账号在线且查到群列表时可先服务。运行中值班号持续离线 90 秒，另一在线账号可接管已确认的共同群。首选账号恢复在线并确认共同群后自动接回。探活超时或接收异常不会当作普通离线。切换后只处理交接时刻之后的新事件，已经交给网关的请求仍可能送达。

### 强制下线和群禁言

值班号进入 `blocked` 时业务暂停，不触发普通接管。双号部署可以由另一在线账号私聊提醒 master，无可用账号时先保留提醒。提醒的投递结果不明确时只记录日志。账号所有者在官方客户端核实并确认可以恢复后，停止 bot，备份 `data/onebot-accounts.json`，只从 `blocked` 数组移除对应 QQ 号。保留群归属、其他暂停账号和待发提醒，重启后核对心跳。

个人禁言或适用于 bot 的全员禁言生效时，继续记录该群消息，暂停群发言、命令回复和定时投递，作废已排队的回复。全员禁言下群主和管理员仍可发言。禁言不会触发主备切换。解除或个人禁言到期后从新消息恢复。状态按账号和群保存在 `onebot-accounts.json` 中，重连后首次处理该群业务时向 QQ 校准，查询失败保留已知状态。个人禁言结束后的一天内，本群角色上下文仍可见这段经历。

## 旧配置迁移

- 非空的 `ROLE_*` 和 `MODEL_IMAGE_DRIVER` 会导致启动校验失败。请迁移到相应的 `MODEL_*`，生图使用 `MODEL_IMAGE_GEN`。旧的 `codexproxy` 名称仍有兼容映射，新配置建议使用 `cliproxyapi`。
- `AGENTIC_SEARCH_SESSIONS` 已移除，改用全局 `AGENTIC_SEARCH_ENABLED`。原生引用使用 `ENABLE_TARGETED_REPLY`，旧的 `TARGETED_REPLY_MIN_INTERVENING_MESSAGES` 已停用。
- `ENABLE_SUMMARY`、`MAX_HISTORY_MESSAGES`、`SUMMARY_THRESHOLD`、`SUMMARY_MESSAGES` 和 `MEMORY_EMBEDDING_*` 不再由环境变量控制。聊天聚合时长、工具轮次、定时补偿等细节使用程序默认值。可配置的插件字段以 [config.py](../src/plugins/llm_chat/config.py) 的 `Config` 为准，`RuntimeConfig` 新增的字段只在程序内部使用。
