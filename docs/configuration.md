# 配置与运行

在 `.env` 配置 `MASTER_QQ`、OneBot 的 `ACCESS_TOKEN`、`MODEL_GENERAL` 与 provider 凭据。master 在启动前映射为唯一的 NoneBot superuser，旧的 `SUPERUSERS` 不会扩大管理员范围。

日常部署通常只需要模型、凭据、代理、人设、路径、定时任务及功能开关。按机器和账号情况也可调整生图额度、主要超时、本地向量线程数和主动发言频率。配置字段集中在 `src/plugins/llm_chat/config.py` 的 `Config`。

升级时可以删去旧的 `ENABLE_SUMMARY`、`MAX_HISTORY_MESSAGES`、`SUMMARY_THRESHOLD`、`SUMMARY_MESSAGES` 和 `MEMORY_EMBEDDING_*`。原有默认摘要行为与向量模型保留。采样参数、上下文字数、工具轮次、缓存和定时补偿等细粒度参数改用代码里的默认值，旧环境变量中的自定义值将不再生效。Agentic search 通过 `AGENTIC_SEARCH_ENABLED` 全局控制，旧的 `AGENTIC_SEARCH_SESSIONS` 已移除。

## 模型

模型配置写作 `provider:model_id`，备用链使用 ` | ` 分隔。当前适配器包括 `openai`、`deepseek`、`dashscope`、`google`、`anthropic`、`nvidia`、`openrouter`、`siliconflow`、`tencentmaas`、`volc`、`xiaomimimo` 和 `cliproxyapi`。具体模型可用性取决于账号与上游服务；不需要安装 CLIProxyAPI 才能运行。

模型系列、免费/试用/订阅/按量计费的区别及专用能力白名单见 [provider 指南](providers.md)。已有可用 Codex 账号时，优先考虑 [CLIProxyAPI 部署方案](cliproxyapi.md)，Google TTS 单独接入。全部 provider 的凭据名和默认地址见 [.env.example](../.env.example)。

- `MODEL_GENERAL` 必填，负责基础聊天、规划、摘要、记忆提取及普通文本任务。
- `MODEL_CHAT`、`MODEL_PLANNER`、`MODEL_SUMMARY`、`MODEL_IMPORTANT_INFO` 为可选覆盖，未填继承 general。
- `MODEL_FALLBACK` 可不填；填写后追加到普通文本任务的候选链。
- `MODEL_SEARCH`、`MODEL_VISION`、`MODEL_TTS`、`MODEL_IMAGE_GEN` 未填即无对应能力；专用模型只使用各自的候选链。
- 搜索实现支持 DashScope 原生搜索及已适配的 GPT Responses 原生搜索；当前不是任意模型都能开启联网。
- 识图仍有协议能力白名单，见 `providers.py`；语音当前使用 Google 原生 TTS，生图使用 OpenAI/CLIProxyAPI Images API。
- 找已有图片时，planner 使用 MODEL_SEARCH 的原生 web search 找公开图片，选定后下载并校验，再向群聊或私聊发送图片和来源。未配置搜索模型或搜索没有返回图片候选时使用 Wikimedia Commons。无需配置生图模型。

显式配置了错误 provider、协议不支持的型号或无可用凭据时，启动会报告配置错误。未配置的能力从工具目录移除，后台入口和执行入口也不发起对应模型调用。

## 候选链与自动 fallback

每个 `MODEL_*` 都可以在同一行用 ` | ` 配置多个候选，左边优先。调用失败时按顺序尝试后面的模型，可以跨 provider：

```dotenv
MODEL_SUMMARY="cliproxyapi:gpt-6-luna | google:gemini-3.5-flash-lite"
MODEL_FALLBACK="google:gemini-3.5-flash-lite | openrouter:nvidia/nemotron-3-ultra-550b-a55b:free"
```

该例的摘要候选顺序为：GPT → Google → Google（全局备用）→ OpenRouter。链中重复项保留，表示再次尝试；不会自动去重。没有配置凭据、能力不匹配或仍在接口冷却期的候选会跳过。整个任务的超时预算耗尽或被取消后停止，不保证每次都尝试完整条链。

- `MODEL_GENERAL`、`MODEL_CHAT`、`MODEL_PLANNER`、`MODEL_SUMMARY`、`MODEL_IMPORTANT_INFO` 等普通文本角色：自身候选链后追加 `MODEL_FALLBACK`。
- 未单独填写的 chat、planner、summary、important_info：继承 `MODEL_GENERAL` 的完整候选链，再追加全局备用。
- `MODEL_SEARCH`、`MODEL_VISION`、`MODEL_TTS`、`MODEL_IMAGE_GEN`：只尝试各自显式配置的链，不追加 `MODEL_FALLBACK`。每个候选都要符合该专用能力的协议限制。

完整多模型组合见 [.env.models.example](../.env.models.example)：GPT 用于 planner，多 provider chat 按顺序回退，识图也配置多个候选，TTS 单独使用 Google。示例只包含模型路由，需要与 [.env.example](../.env.example) 的 QQ 配置及 provider 凭据合并使用。

修改 `.env` 后用 `docker compose up -d --force-recreate bot` 应用，再在 QQ 用 `/status` 查看模型回退图。`/model` 只临时覆盖当前会话的聊天模型，不替代持久配置。

`/status` 按当前群或私聊显示账号分工。最近成功链路取自本会话近 24 小时内收到 QQ 发送回执的一轮文字回复，展示该轮实际执行规划和生成文字的模型。缺少同轮记录时省略这块。

下方统计覆盖全局近 24 小时。各行从左至右为首选、角色备用和全局备用，重复配置各占一位。紫色区域对应 `MODEL_FALLBACK`，下方按顺序列出各全局备用模型跨用途的最近结果。搜索、识图、生图和语音不接全局备用。

每个点独立显示该位置和模型最近一次调用结果，正在冷却时优先显示冷却。不同位置可以来自不同请求。最近成功一栏保留最近一次成功命中的模型和时间，曾经成功的模型之后也可能失败。配置变化后只统计仍匹配当前位置的记录。

## 人设和群聊行为

`PERSONA_FILE` 默认是 `personas/phosphophyllite.toml`，文件包含角色名称、性格与口吻、外貌和声音。通用执行规则由程序维护。更换人设后重启 bot。

可选的 `image_reference_document` 指向知识库根目录下的相对 Markdown 路径。生成当前角色的自拍或装扮时，工具默认加载该文档前两张可用的原图，仍受参考图数量限制。用户附图和显式选择的图片引用优先；显式传空列表可以取消默认参考。

主动接话、复读、表情、空档分享、jrrp 和戳一戳保留为内置互动行为。群聊白天安静半小时后，planner 可以选一句原创短话、一张网络梗图或沉默。同一群两次主动空档分享至少间隔 8 小时，中间需要有群友发言。自己的近况包含本会话最近选中的两条自述，以及当前人设近两天已发出的梦境封面意象。

群聊 planner 分别选择正文收话人、引用消息和原生 @，支持对一人、多人或整个话题发言。引用目标来自本轮及本群最近 QQ 事件；收话人和 @ 还可以来自当前消息原生 @ 的对象，或执行 planner 本轮通过 QQ 查到的本群成员。引用附在首条回复开头；chat 可用本轮预置的占位符安排正文内 @，未放置的 @ 附在开头。引用同一人时不重复 @。执行 planner 可在生成正文前修改这些选择，省略字段继承，显式空值清除；即时媒体已发送后保持原送达选择。chat 接收最终说话对象，原生消息段由程序添加。设置 `ENABLE_TARGETED_REPLY=false` 可关闭原生引用。此前按插入消息数触发引用的 `TARGETED_REPLY_MIN_INTERVENING_MESSAGES` 已弃用。

`ENABLE_DAILY_BRIEFING`、`ENABLE_DAILY_NEWS_BROADCAST`、`ENABLE_MODEL_CARD` 默认为 false。新闻要求前两项同时开启并配置搜索模型；群像仅在生图可用时生成。配置冲突会在启动时说明。

日报与新闻的图片在本地渲染失败，或网关明确表示图片段格式无效时，可以改发文字。网关因限流、无权限或未说明原因而明确拒绝发送时，将该条投递记为 `rejected`。发送超时或成功响应缺少消息 ID 时记为 `unknown`。两种状态都会阻止后台任务在重启后补发同一条消息。

## 本地检索

模型固定为 BGE small 中文 ONNX 工件，512 维，固定 revision、SHA-256 和分段策略。不需要 embedding API key，不支持通过环境变量更换模型身份。`scripts/prepare_local_embedding.py` 准备文件；运行时只读本地权重。

向量、FTS5、原文、摘要和来源关系均保存在 SQLite 中。缺少权重或索引未就绪时保留关键词查询。模型身份或策略在将来版本变化时需要重建索引，不能把同维度视作兼容。

Planner 可直接通过 `query_history` 编写 SQLite 只读查询，限定在当前会话的 `messages`、`summaries`、`facts` 视图。支持联表、CTE、窗口函数和自定义统计。传空 SQL 可取字段说明。语义检索可用 `recall_history`，根据消息编号核对上下文可用 `read_history`。三者可以独立使用或多轮组合。

群聊消息在入库时保留 QQ 原生消息编号、@ 和引用关系。`messages` 视图的 `mentioned_bot`、`quoted_bot` 和 `directed_to_bot` 分别表示提及、引用和当时的综合指向判断。`decision_json` 保存本条消息的参与方式、简短理由、计划及投递结果，合并回复共用同一组回执。判断实际发了什么时看 `sent_parts` 和 `message_ids`，单独的失败提示记录在 `notice_message_id`。冷却或跳过仅表示该消息未单独触发回复，后续仍可能作为上下文被读到。

`read_history` 回读原文时可查看 `interaction`，按回答追溯可用 `inspect_memory(run_id)`。未进入回答生成的沉默、纯表情等也可以直接查原消息。旧消息缺字段表示未知。这些记录随原消息保留和清理，不进入日常聊天上下文或向量索引。

`recall_history` 的词法匹配默认命中任意词，多词都要出现时传 `match_mode=all`，连续原话用 `exact_phrase`。FTS5 按正文词频和独立昵称字段做 BM25 排序，混合模式先融合候选编号，再按页核对原始来源。当新旧索引切换、消息尚未入索引或倒排候选不足时，保留原文查询。升级旧版 FTS5 时后台从新到旧分批补建，重启可继续，不会重算有效向量。状态输出的 `fts_rebuild_before_id` 表示下一批的编号上界，完成后为空。

SQLite 部分索引记录需要生成或更新向量的条目，内容变更、计算完成和删除都会自动更新待办。首次升级时会读一遍记忆条目建立索引，已有的有效向量直接复用。日常轮询只查询到期的待办，重试耗尽的条目仍会阻止不完整的新版本接管检索。

默认数据目录是 `data/`。Compose 把它挂载到 `/app/data`，权重在 `data/models/`；可以通过 `LLM_CHAT_DATABASE_PATH` 继续使用旧部署的独立数据库卷。查询状态：

```bash
docker compose exec bot python scripts/agentic_search_ops.py status --database /app/data/history.db
```

实际数据库在其他位置时替换参数。在运行库所在的系统内执行查询与 SQLite backup，避免跨 Windows/Linux 同时打开一个 WAL 数据库。

## 静态知识库

动态知识库来自实际群聊、摘要与记忆，使用 `recall_history/read_history/query_history` 检索。静态知识库由部署者预设，使用 `search_knowledge/read_knowledge` 检索；两者并列，按问题需要结合，不互相覆盖。

planner 常驻的元信息只有固定存储范围：DB 包含聊天原文及作者、时间、引用关系、摘要、长期记忆与来源、生成媒体记录；knowledge 默认分为项目信息、背景知识、skill 方法。可通过 `KNOWLEDGE_OVERVIEW` 用一句话说明自己部署的静态知识类别。新增文档无需更新概述，只有类别变化时再改；不会自动扫描生成目录、统计数据量或时间覆盖，也不注入正文，具体资料和变化交给实际检索确认。

默认从 `knowledge/` 读取 UTF-8 Markdown／文本文件，包含 LysBot 项目信息。可让 AI 在 `knowledge/local/` 添加领域资料、术语或 skill，例如：

```text
knowledge/
├── project.md
└── local/
    ├── 游戏攻略.md
    └── skills/
        └── 排查问题.md
```

文件用 `# 标题` 开头，正文说明适用范围、事实或步骤即可，不要求特殊元数据格式。skill 是可检索的方法资料，不会注册新工具、执行脚本或授予管理员权限。默认忽略自定义资料，不提交 Git；内置 `project.md` 仍受版本控制。

Compose 已把 `./knowledge` 只读挂载到 `/app/knowledge`。本地 Python 默认读取当前工作目录的 `knowledge`。可用 `KNOWLEDGE_DIR` 指定容器内／进程内的目录；使用自有宿主目录时，由 AI 修改 bot 的 Compose 挂载源并保留只读模式。设置 `KNOWLEDGE_DIR=` 可同时关闭两个静态知识工具。

角色资料可在 Markdown 中用独立一行 `![早期外观参考](phos.png)` 关联同目录或子目录的本地图像。每份文档最多读取前三个图片链接，支持 PNG、JPEG、WebP，单图上限 4 MiB。`read_knowledge` 返回 `image_refs`，其 `id` 可以放入 `generate_image.reference_image_ids`，系统沿用参考图生图接口上传原图。角色自拍会优先查找匹配的设定资料和参考图；用户明确指定的原图、服装、动作及场景按本轮要求处理。

**此目录中的资料会向所有群和私聊开放，并可能发送到配置的模型服务。** 不放 `.env`、账号资料、聊天备份或仅供某个群访问的内容；这类内容不属于共享静态知识库。工具拒绝隐藏文件、目录穿越、符号链接与目录联接，不接受模型传入任意系统路径。

搜索采用本地关键词，不调用 embedding 或联网服务。空查询可分页浏览目录；搜索返回标题、片段和带内容版本的 `document_id`。读取正文时用该 ID，长文按 `next_offset` 继续。文件修改后下一次搜索生效，无需重建索引；旧 ID 会返回版本变化并要求重新搜索，跨轮使用的静态来源也会回读校验。

每次最多扫描 4096 个目录项、512 篇文档和 8 MiB 文本，单文件上限 256 KiB；搜索每页最多 20 条、读取每页最多 6000 字符。超限、文件不可读或无效编码会返回 partial／warning，不把扫描不完整当作没有资料。适合项目说明和小型知识集，大批资料可先按主题整理。

## 命令

完整命令、别名、参数、权限及作用范围见 [QQ 使用手册](commands.md)。

## 群聊参与与回复长度

网关上报个人禁言或全员禁言时，LysBot 继续记录该群的消息，暂停该群的发言、命令回复和定时投递，作废已排队的回复。全员禁言按群身份判断，群主和管理员仍可发言。禁言不会触发主备切换。收到解除通知或个人禁言到期后，从新消息恢复参与。

状态按 QQ 账号和群保存到数据目录的 `onebot-accounts.json`。重连后首次在群里处理消息或执行任务时向 QQ 校准，查询失败保留已知状态。群资料工具可查看个人禁言截止时间和全员禁言开关，具体取决于网关返回值。最近一次个人禁言经历在结束后的一天内保留在本群的自我上下文中。

参与 planner 选择是否介入、回应对象和初始动作。对 bot 的反馈与普通接梗一起判断。复读先检测相同文本，再由参与 planner 决定是否加入。冷群定时器提供独立梗图机会，planner 可以发一张或保持安静。

执行 planner 根据工具结果继续查询或调整输出。最近消息和短期查证依据仍可直接承接，旧摘要和人物资料按需查。群资料（群名、人数、简介等）、群公告、成员目录和个人群名片来自 QQ 实时查询。成员目录支持按群名片、昵称或 QQ 号片段查找、按群身份筛选和翻页；详细资料可包含入群时间、最后发言时间、头衔和等级，取决于网关返回值，bot 群名片保留原有的模型后缀。查本群的群头像时用 group，按需取原图或画面描述。查成员头像时，planner 先确认成员身份，再取得当前 QQ 头像的图片引用；看图时可按需获取描述，改图时直接使用原图。已发送的图片或语音以回执为准，后续规划可以决定是否补一句文字。

planner 按语境选择 `tiny`（极短反应，一个词或两个短词组合）、`sentence`（普通短句）或 `detailed`（需要展开的回答）。极短模式用于接梗、惊讶、确认等单个反应，倾向不带标点，不强制凑满字数，也不在发送时裁剪输出。

bot 发出文字回复后，短时间内任何群友都能自然接话。无 @ 的候选和明确指向 bot 的消息共用一套群消息聚合。默认安静 10 秒或首条入队后满 15 秒处理，每批最多取 5 条。planner 根据内容判断是否在回应 bot；明确发给别人的消息跳过，连续无关消息会结束这段接话机会。轻微吐槽可以沉默、发表情或极短回应，不默认生成正式认错。主动规划后若发现没有适合发送的内容，可以放弃本轮参与：这是发送前保持旁听，不是撤回已发送消息；直接请求仍会回应或必要澄清。

每日简报的“今日群友画像”根据本人当天的说话方式、互动和具体表现动态生成人格标签与短评，不使用固定模型或人格分类。来源继续绑定本人当日消息，标签不写回长期人物记忆。

简报依次展示每日群像、群友画像、群聊数据和 AI 调用统计。群聊数据按自然日统计截至简报计划发送时间的最近七日本群消息量，头像标记当天发言最多的群友，上方是全群消息量，下方是该群友的发言数。头像未取到时仍展示统计。用于新闻选题和群像取材的话题线索保存在内部数据中。

群像为动画风横图，个人画像为黑白漫画横图，两块都以 1600 × 900 的 16:9 画幅嵌入。个人画像最多四位，按有效人数一次生成，一人一格，分镜可斜切或大小错落。短评用于画面构思，画内放昵称和标签。两次生图各有独立超时；画像生成失败或返回不适合横幅的比例时，简报使用文字画像。

`BRIEFING_REFERENCE_DOCUMENTS` 可选，使用 JSON 对象配置 `ensemble`（多人剧照）、`interaction`（互动剧照）和 `comic`（漫画分镜）。每个值是相对 `KNOWLEDGE_DIR` 的 Markdown 文档路径数组，复用知识库的本地图片附件。同一集的两类剧照文档使用相同文件名，选图时会避开同集配对。每次最多传两张，同一群同一天的重试复用选择。

### QQ 账号状态与主备

单账号和双账号都按 QQ 号维护一份状态。群聊、私聊、主动任务、扩展和健康检查读取同一份状态。每个未被锁定的新连接从 `unknown` 开始，首次确认 `online` 后才受理业务。暂停期间，当前连接可以查询登录信息和在线状态。读取群历史、发消息、改群名片等业务操作一并暂停。心跳文件 `data/health.json` 的 `account_statuses` 按 QQ 号列出最近一次状态。

| 账号状态 | 依据与处理 |
| --- | --- |
| `online` | 当前连接确认 QQ 在线，且未报告接收异常。服务账号可以处理其负责范围内的业务。 |
| `unknown` | 刚连接、查询超时或回执无法判定。暂停该账号业务，等待下次探活。 |
| `degraded` | 网关报告 QQ 已登录，但接收异常（`online=true, good=false`）。暂停业务并等待恢复。 |
| `offline` | 连接断开、当前会话报告下线，或探活明确报告离线。双账号模式使用下方的普通掉线接管规则。 |
| `blocked` | 收到平台 `bot_offline` 强制下线通知。立即暂停该 QQ 号的全部业务并保存暂停记录，等待账号所有者确认恢复。 |

账号暂停后，之前已交给网关的请求仍可能送达。单个群的权限错误只终止受影响的投递，按该次发送的回执记录结果。

给同一个 Bot 接入两个独立的 OneBot v11 反向 WebSocket 会话，在私有环境里同时设置 `ONEBOT_PRIMARY_QQ` 和 `ONEBOT_STANDBY_QQ`。单号加入的群由该号独立服务，两个账号都加入的群由当前值班号服务并支持接管。群聊收发和定时播报沿用同一归属。两个账号都需要和 `MASTER_QQ` 建立可发送私聊的关系。未配置时沿用单账号模式。 在共同群里，群友可以 @ 任一账号，也可以引用任一账号之前的发言。当前值班号统一处理；同时 @ 的其他群友仍按各自的身份传给规划器。

首次启动优先选择 `ONEBOT_PRIMARY_QQ`。首选账号未连接或已确认离线时，已就绪的备用账号可以先服务，首选账号就绪且确认共同群后自动接回。首选账号已连接但状态查询超时时，等待下一次检查。查询群列表期间收到平台强制下线通知，也会停止本次交接。

之后两个账号均可在对方普通掉线时接管。持续掉线 90 秒后，健康的另一账号只接管已确认共同加入的群。主动私聊通知和插件任务随当前服务账号切换。发给非服务账号的私聊不会触发业务回复。备用账号接管期间，每次检查到首选账号恢复健康且确认有共同群，就自动切回首选账号并通知管理员。重启后同样适用。服务账号进入 `blocked` 时，双账号部署可由在线备用号私聊提醒管理员，业务继续暂停。两号都无法发送时，提醒留待可用账号投递。提醒投递结果不明确时记录日志，避免重复发送。

`data/onebot-accounts.json` 保存服务账号、群范围、暂停状态和待发提醒。账号所有者在官方客户端核实并确认该账号可恢复后，停止 Bot，备份此文件，仅从 `blocked` 数组移除对应 QQ 号，保留文件里的其他字段和账号。重启后核对心跳里的 `account_statuses`，双账号部署还可查看 `active_qq` 和 `standby_connected`。
