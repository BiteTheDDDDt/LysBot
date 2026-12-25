# Provider、模型能力与费用

## 怎么选

先确认账号能调用哪些模型。基础聊天只需在 QQ 配置之外填写 `MODEL_GENERAL` 和对应凭据，选一个能完成多轮工具调用的文本模型。已有可用 Codex 账号时，优先评估 [CLIProxyAPI + Codex OAuth](cliproxyapi.md)。需要语音再单独配置 Google TTS。

项目建议按 CLIProxyAPI → NVIDIA → OpenRouter → DashScope / 腾讯 TokenHub / 火山方舟的顺序评估。已有可用 API 时可以直接接入。用相同的短请求比较工具调用成功率、延迟和实际用量。**这个顺序只用于选型，程序按你写入的候选顺序调用。**

例如，已有 DeepSeek API 时，可将 [.env.example](../.env.example) 中的示例模型和凭据换成下面两行，模型 ID 以账号目录为准。

```dotenv
MODEL_GENERAL=deepseek:deepseek-flash
DEEPSEEK_API_KEY=replace-with-your-deepseek-key
```

## 文本角色怎么分配

普通对话由 planner 判断如何参与、调用工具，再由 chat 根据结果组织文字。仅发送媒体或选择旁听时可以跳过最后的文字生成。额度较少、表达合适的模型可优先分给 chat，工具调用稳定的模型留给 planner。

| 配置 | 代码中的用途 | 选型重点 |
| --- | --- | --- |
| `MODEL_GENERAL` | 必填。承担简报正文、新闻兴趣提取等通用任务，也是下列四项的默认值 | 只配此项时，兼顾工具调用、结构化输出和表达 |
| `MODEL_PLANNER` | 判断是否接话、回应谁、是否等待。执行时多轮检索、调用工具、核对结果并选择交付方式 | 可靠的指令遵循、JSON 和标准 `tool_calls` 往返 |
| `MODEL_CHAT` | 根据规划结果生成最终文字，也用于进度短句和冷场分享文字 | 语气、人设和表达。最终措辞阶段不调用工具 |
| `MODEL_SUMMARY` | 压缩历史，挑选用户记忆候选，启用做梦后按群生成梦的片段 | 长上下文、人物归属、原文编号和 JSON |
| `MODEL_IMPORTANT_INFO` | 后台从候选发言提取重要信息及来源 | 准确区分事实、偏好、约定与转述，支持短时限内的结构化提取 |
| `MODEL_FALLBACK` | 可选的全局文本备用链，也可能接手 planner | 验证工具调用和预算，避免所有候选共用同一故障来源 |

master 可用 [`/model provider:model_id`](commands.md) 临时切换当前会话的聊天模型，保留原链作备用。planner 和专用模型保持原配置。重启后恢复默认模型，持久修改请编辑 `.env`。

## 全部 provider

下表列出 [注册表](../src/plugins/llm_chat/providers.py) 和 [适配器](../src/plugins/llm_chat/model_adapters.py) 已接入的能力。型号举例仅说明如何填写。费用、试用资格和账号权限请到对应入口核对。

| provider | 文本模型填写与协议 | 可选专用能力 | 费用与目录入口 |
| --- | --- | --- | --- |
| `cliproxyapi` | 使用本地 `/v1/models` 返回的 ID，如 `gpt-6-luna`。Claude、Gemini 等经网关也走 Chat Completions | 识图、GPT 原生搜索、GPT Image | [网关项目](https://github.com/router-for-me/CLIProxyAPI)、[Codex](https://learn.chatgpt.com/docs/pricing)、[Antigravity](https://antigravity.google/docs/models/) |
| `nvidia` | 保留目录前缀，如 `google/gemma-4-31b-it`。调用工具时附带 `tool_choice=auto` | 识图 | [NIM FAQ](https://docs.api.nvidia.com/nim/docs/product) |
| `openrouter` | 保留厂商前缀及 `:free` 等后缀。适配器默认请求开启 reasoning | 无 | [模型目录](https://openrouter.ai/collections/free-models/)、[计费 FAQ](https://openrouter.ai/docs/faq) |
| `dashscope` | 百炼兼容接口，按地域核对模型 ID、密钥及地址 | 原生搜索 | [试用额度](https://help.aliyun.cn/zh/model-studio/new-free-quota)、[计费](https://help.aliyun.cn/zh/model-studio/bill-query-and-cost-management) |
| `tencentmaas` | 腾讯云 TokenHub 模型 ID。`kimi-k3` 自动省略固定采样参数并用 `max_completion_tokens` | 无 | [体验包](https://cloud.tencent.com/document/product/1823/130053)、[计费](https://cloud.tencent.com/document/product/1823/130054) |
| `volc` | 火山方舟模型 ID 或推理接入点 ID，经方舟兼容适配器 | 无 | [试用额度](https://docs.volcengine.com/docs/ark/free-inference-quota?lang=zh&redirect=1)、[计费](https://docs.volcengine.com/docs/ark/model-pricing?lang=zh&redirect=1) |
| `openai` | GPT 文本；推理模型调用函数时使用 Responses | 识图、GPT 原生搜索、GPT Image | [API 定价](https://developers.openai.com/api/docs/pricing)、[订阅 API credits](https://developers.openai.com/api/docs/guides/chatgpt-api-credits) |
| `deepseek` | 如 `deepseek-flash`、`deepseek-v4-pro` | 无 | [模型与价格](https://api-docs.deepseek.com/quick_start/pricing) |
| `google` | Google 文本和视觉走 OpenAI 兼容接口 | Gemma 识图、原生 TTS | [Gemini API 定价](https://ai.google.dev/gemini-api/docs/pricing) |
| `anthropic` | Claude 原生 Messages。当前适配器仅发送文本，不能承担工具调用 | 无 | [模型与定价](https://platform.claude.com/docs/en/about-claude/pricing) |
| `siliconflow` | 保留厂商前缀，密钥与站点地址需匹配 | 识图 | [模型价格](https://www.siliconflow.cn/pricing) |
| `xiaomimimo` | MiMo 文本模型，适配器添加 `api-key` 请求头 | 无 | [API 定价](https://mimo.mi.com/docs/en-US/pricing)、[平台及套餐](https://platform.xiaomimimo.com/) |

**自定义地址**请填写 API 前缀。OpenAI 兼容文本接口会追加 `/chat/completions`，各专用接口路径见下表。改 URL 不会改变 provider 的能力规则。直连 Anthropic 时请显式设置 `ANTHROPIC_BASE_URL=https://api.anthropic.com`。当前代码默认值已有 `/v1`，适配器再追加 `/v1/messages` 会重复路径。

### 从 CLIProxyAPI 换到 OpenAI 直连

只切换正文时，设置 `OPENAI_API_KEY` 和 `MODEL_CHAT="openai:gpt-6.3-astra | cliproxyapi:gpt-6.3-astra"`。两项分别读取各自的密钥和地址，后者仅在回退时接手。群名片显示实际生成正文的渠道，不跟随 planner 或搜索模型。要让未单配的文本角色也走直连，请改 `MODEL_GENERAL`，并检查已有的角色覆盖项。

- 直连 GPT-5、GPT-6 和 o 系列普通文本、识图用 Chat Completions。输出预算映射为 `max_completion_tokens`（包含推理 token），不传通用采样和惩罚参数。
- 同系列调用函数和回传工具结果改用 [Responses](https://developers.openai.com/api/docs/guides/function-calling)，预算为 `max_output_tokens`。请求设置 `store: false`，同一模型在本轮内续传加密推理项；持久化和跨渠道回退只保留可见内容及工具记录。自定义地址必须支持所用协议，只测通普通聊天不能证明 planner 可用。
- `MODEL_SEARCH`、`MODEL_VISION`、`MODEL_IMAGE_GEN` 和 `MODEL_TTS` 不继承文本模型。分别按下表配置；不要把语音切到 GPT 文本模型。

### 可选的参与判断

留空时只用普通 `MODEL_PLANNER`（未指定时继承 `MODEL_GENERAL`）。如要使用 [OpenAI Decisions API](https://developers.openai.com/api/docs/guides/decisions)，另配 `OPENAI_API_KEY` 和 `PLANNER_DECISION_MODEL=openai:gpt-6-luna`。这不是一个工具模型或候选链；只接受单个模型，沿用 `OPENAI_BASE_URL`，该地址须支持 `POST /decisions`。更改后重建 bot 容器。移除这一项即可完全停用，不必修改任何角色。

启用会把符合条件的近期群聊和当前消息作为分类输入，按平台价格收费。隐式接话还会带上当时能看到的 Bot 回复。复读只传附近对话与复读原文。私聊、点名、冷场、戳一戳和等待后重判仍走普通规划。

- 主动窗口可选旁听、纯反应、文字接话或交给完整规划。纯反应（`tiny`）可以直接交 Chat，文字接话（`reply`）保留执行规划和检索。需要等待、指定对象或其他动作时交给完整规划。复读只在已有队形里判断群友的意图，玩梗时跟读，办事时旁听。
- 没有点名的单条群消息只有一段可能的上文时，Decisions 可判断它明确与 Bot 无关并旁听。可能在接话、补充、追问或纠正时交给完整参与规划。分类器不能在这条路径上授权发言或操作。涉及多个对话、图片、引用或 @ 的接话直接用完整规划。
- 隐式接话提前旁听的置信度门槛为 0.80，主动和复读为 0.50。该值来自分类接口的 confidence 字段，不能当作正确率。日志 `[participation]` 的 `route=decision` 表示省去了一次完整参与判断。
- 低置信度、拒答、请求失败或缺少凭据都走原规划链。单次预判不重试，上限取 3 秒、`PLANNER_TOTAL_TIMEOUT` 的 20% 和 `LLM_REQUEST_TIMEOUT` 中最短者，含回退的总预算仍受 `PLANNER_TOTAL_TIMEOUT` 限制。失败时暂时跳过此分类接口，普通对话不受冷却影响。
- `doctor` 检查本地设置，不验证服务权限。分类请求按 `planner` 记账，调用来源为 `planner:proactive:decision`、`planner:passive:followup:decision` 或 `planner:repeat:decision`。转交普通 LLM 时会另有一笔普通 planner 用量。

## 专用能力究竟能填什么

四项都可留空。填写后，**每个候选**都须通过对应的本地规则，再由部署者验证真实接口。下列 ID 匹配均忽略大小写。

| 配置 | 代码接受的 provider 和型号 | 实际请求 |
| --- | --- | --- |
| `MODEL_VISION` | `openai` 和 `cliproxyapi` 支持下列搜索 GPT 系列，另支持 GPT-4o、4.1、5/5.x 标准型号及相应 mini/nano 版本。`cliproxyapi` 另匹配含 `gpt-5.`、`gpt-6-luna`、`gemini` 或 `claude` 且不含 `image` 的 ID。`google` 含 `gemma`。`nvidia` 含 `gemma` 或 `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`。`siliconflow` 含 `qwen`、`VL`、`GLM-4.6V` 或 `GLM-4.5V` | Chat Completions 图片输入。子串匹配也可能放行纯文本型号，需实测识图 |
| `MODEL_SEARCH` | `dashscope` 接受任意非空 ID，需模型支持原生搜索。`openai` 和 `cliproxyapi` 接受 GPT-6 或 6.x 的 Astra、Sol、Terra、Luna（如 `gpt-6.3-astra`），GPT-5.6 的 Sol、Terra、Luna 和 `gpt-5.5`，可带 `-YYYY-MM-DD` 后缀 | 百炼 `enable_search` 或 GPT `/responses` 的 `web_search`。默认多步检索要求接口提供可核验来源 |
| `MODEL_TTS` | `google` 且 ID 含 `tts` | 使用 `GOOGLE_API_KEY` 和独立的 `GOOGLE_TTS_BASE_URL`，请求 `/models/{model_id}:generateContent` 获取音频 |
| `MODEL_IMAGE_GEN` | `openai` 或 `cliproxyapi` 且 ID 含 `gpt-image` | 纯文字生图请求 `/images/generations`，带参考图请求 `/images/edits`，两者分别验证 |

几种看似相近的操作有不同依赖。

- **识图与带图搜索**分别配置。默认多步检索允许将会话原图随 `search_web` 发给 GPT Responses 搜索候选，百炼搜索适配器不接收图片。
- **查找已有图片**优先使用原生搜索。未配 `MODEL_SEARCH` 或没有图片候选时，仍可访问 Wikimedia Commons，无需生图模型。
- **读取用户明确提供的网页**在默认多步检索下不依赖 `MODEL_SEARCH`。留空搜索模型仍可能访问外部网站。
- **每日新闻**要求开启简报并配置 `MODEL_SEARCH`。简报群像和群友漫画需要 `MODEL_IMAGE_GEN`，关闭插画仍可生成正文。

## 候选链与请求重试

完整组合见 [.env.models.example](../.env.models.example)。复制所需行并替换同名键。格式为 `provider:model_id`，以第一个冒号分隔，候选之间用 `|`。

```dotenv
MODEL_SUMMARY="cliproxyapi:gpt-6-luna | google:gemini-3.5-flash-lite"
MODEL_FALLBACK="google:gemini-3.5-flash-lite | openrouter:nvidia/nemotron-3-ultra-550b-a55b:free"
```

此例的摘要顺序为 GPT → Google → Google → OpenRouter。第一个成功结果结束尝试。重复项保留，适合表达“稍后再试同一型号”。

1. **确定候选。** 四个文本覆盖项分别继承 `MODEL_GENERAL`，显式设置后直接替换 general 链。普通文本任务再追加 `MODEL_FALLBACK`。四个专用能力只用各自的链。
2. **校验配置。** 未知 provider、格式错误、专用协议不匹配都会导致启动校验失败。为每条填写的链至少配置一个候选所需的 key，包括全局备用链。未配凭据的候选无法发起请求。升级时移除旧 `ROLE_*` 和 `MODEL_IMAGE_DRIVER`。
3. **重试单次请求。** `NETWORK_MAX_RETRIES` 默认 1，有效范围 0–2。连接故障、暂时限流等可按剩余时间重试，明确的认证失败、余额不足、参数错误和本地步骤超时不重试。默认等待 25 秒，可根据 `Retry-After` 等上游信息调整。生图和语音对结果不明的已提交请求采用更严格的重试规则。
4. **切换候选。** 即使 `NETWORK_MAX_RETRIES=0`，模型回退仍然有效。文本调用遇到明确给出恢复时间的 `model_cooldown` 时会暂时跳过该型号。识图在剩余时间内为后续候选预留时间。整轮超时或取消会终止后续尝试，网络重试不会自动重发整轮 QQ 消息。

具体逻辑见 [角色映射](../src/plugins/llm_chat/roles.py)、[请求重试](../src/plugins/llm_chat/network_retry.py) 和 [配置手册](configuration.md)。

## 部署与费用检查

1. 按 [快速部署](../QUICKSTART.md) 在容器中运行 `python scripts/doctor.py --json` 检查配置。doctor 不向模型发请求。再用虚构短文本、无隐私图片分别验证工具返回、搜索来源、识图和媒体接口。真实测试可能消耗额度。
2. 先复用已有服务，不擅自开通付费服务。分别核对免费层限流、试用额度有效期、订阅适用范围、按量计费和额度用尽后的行为。多家备用意味着请求内容可能发给不同服务商。
3. 一轮 QQ 对话可能包含规划、工具后续请求、最终文字、后台摘要和记忆提取。master 可用 `/usage` 查看当前会话近 24 小时统计，`/usage 7d global` 查看全局一周统计。接口可能不返回完整用量，金额以服务商账单为准。
4. `IMAGE_GEN_DAILY_LIMIT` 默认每进程每天 20 次，聊天与简报共用。进入生图候选链前扣一次，失败也占用，重启后重新计数。上游可能按多次请求计费。本地 BGE 不调用远程 embedding API，仍需磁盘和 CPU。
