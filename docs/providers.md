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

主动发言由 `participation` 判断，明确请求和无 @ 跟聊由 `planner` 判断。简单反应可以直达 `chat`，检索和操作由 `planner` 规划。旁听、复读或只发媒体时可以跳过最终文字生成。可用[调用点统计](ai-operations.md#模型用量与-planner-开销)分别核对各任务。

| 配置 | 工作 | 选择时关注 |
| --- | --- | --- |
| `MODEL_GENERAL` | 通用首选用于博物志、新闻选题。其余候选是每个文本角色的公共备用 | 最小配置只需这一项，接手执行规划的候选要能处理多轮工具调用 |
| `MODEL_PARTICIPATION` | 普通主动参与、复读和冷场互动 | 群聊语境、指代和结构化输出，适合快速低成本模型 |
| `MODEL_PLANNER` | 明确请求、无点名跟聊、执行规划、多轮检索、工具调用、自我选择和人物印象 | 可靠的指令遵循、JSON 和标准 `tool_calls` 往返 |
| `MODEL_CHAT` | 组织最终文字、进度、报告和日常闲聊 | 人设和表达自然，忠实传达依据 |
| `MODEL_MEMORY` | 摘要、候选选择、长期事实抽取、做梦 | 长上下文、人物归属、原文编号和 JSON |

留空的文本角色继承完整通用链。已配置的角色只追加公共备用，见[迁移与回退规则](configuration.md#候选链与自动-fallback)。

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
| `anthropic` | Claude 原生 Messages，支持工具调用与工具结果往返 | 无 | [模型与定价](https://platform.claude.com/docs/en/about-claude/pricing) |
| `siliconflow` | 保留厂商前缀，密钥与站点地址需匹配 | 识图 | [模型价格](https://www.siliconflow.cn/pricing) |
| `xiaomimimo` | MiMo 文本模型，适配器添加 `api-key` 请求头 | 无 | [API 定价](https://mimo.mi.com/docs/en-US/pricing)、[平台及套餐](https://platform.xiaomimimo.com/) |

**自定义地址**请填写 API 前缀。OpenAI 兼容文本接口会追加 `/chat/completions`，各专用接口路径见下表。改 URL 不会改变 provider 的能力规则。直连 Anthropic 可沿用默认地址，`ANTHROPIC_BASE_URL` 接受根地址或带 `/v1` 的前缀，适配器会拼出单个 `/v1/messages` 并保留自定义路径前缀。

### 直连 Anthropic

`anthropic:` 使用原生 Messages 接口。参与判断和执行规划可以请求结构化 JSON，普通成文不带规划格式。兼容网关明确拒绝 `output_config` 时，适配器移除该字段重试一次。重试成功后，同一适配器会记住该限制。

自动选择工具和强制指定工具是两项能力。需要指定媒体工具时，路由会跳过不支持强制调用的候选，沿原顺序继续。只配置这类模型时，请在规划链中添加支持指定工具的候选。详见 [Claude 工具选择规则](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools#forcing-tool-use) 和 [结构化输出](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)。`cliproxyapi:` 下的 Claude 仍走该网关的兼容协议。

### 从 CLIProxyAPI 换到 OpenAI 直连

只切换正文时，设置 `OPENAI_API_KEY` 和 `MODEL_CHAT="openai:gpt-6.3-astra | cliproxyapi:gpt-6.3-astra"`。两项分别读取各自的密钥和地址，后者仅在回退时接手。群名片显示实际生成正文的渠道，不跟随 planner 或搜索模型。要让未单配的文本角色也走直连，请改 `MODEL_GENERAL`，并检查已有的角色覆盖项。

- 直连 GPT-5、GPT-6 和 o 系列普通文本、识图用 Chat Completions。输出预算映射为 `max_completion_tokens`（包含推理 token），不传通用采样和惩罚参数。
- 同系列调用函数和回传工具结果改用 [Responses](https://developers.openai.com/api/docs/guides/function-calling)，预算为 `max_output_tokens`。请求设置 `store: false`，同一模型在本轮内续传加密推理项；持久化和跨渠道回退只保留可见内容及工具记录。自定义地址必须支持所用协议，只测通普通聊天不能证明 planner 可用。
- `MODEL_SEARCH`、`MODEL_VISION`、`MODEL_IMAGE_GEN` 和 `MODEL_TTS` 不继承文本模型。分别按下表配置；不要把语音切到 GPT 文本模型。

### 可选的参与判断

如需 [OpenAI Decisions API](https://developers.openai.com/api/docs/guides/decisions)，设置 `OPENAI_API_KEY` 和 `PLANNER_DECISION_MODEL=openai:gpt-6-luna`。仅接受单个模型，沿用 `OPENAI_BASE_URL`，该地址须支持 `POST /decisions`。更改后重建 bot 容器。

只有复读这个二选一任务会先试 Decisions，输入为附近对话和复读原文。拿不准、失败或未配置时直接使用 `participation`。普通主动判断一次完成，不经过预分类。预判按 `participation` 记账，调用来源为 `planner:repeat:decision`。转交参与模型时另记一笔。`doctor` 只检查本地设置。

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
- **读取用户明确提供的网页**和[知乎、小红书检索](configuration.md#社区检索)都需要启用多步检索，但可以独立于 `MODEL_SEARCH` 使用。社区查询直接发给对应平台，共用部署者配置的账号。
- **每日新闻**要求开启简报并配置 `MODEL_SEARCH`。简报群像和群友漫画需要 `MODEL_IMAGE_GEN`，关闭插画仍可生成正文。

## 候选链与请求重试

每个候选写成 `provider:model_id`，以第一个冒号分隔，多个候选之间用 `|`。文本角色继承、全局备用、重复候选和启动校验见[配置手册](configuration.md#候选链与自动-fallback)。

- **重试单次请求。** `NETWORK_MAX_RETRIES` 默认 1，有效范围 0–2。连接故障、暂时限流等可按剩余时间重试，明确的认证失败、余额不足、参数错误和本地步骤超时不重试。默认等待 25 秒，可根据 `Retry-After` 等上游信息调整。生图和语音对结果不明的已提交请求采用更严格的重试规则。
- **切换候选。** 即使 `NETWORK_MAX_RETRIES=0`，模型回退仍然有效。文本调用遇到明确给出恢复时间的 `model_cooldown` 时会暂时跳过该型号。识图在剩余时间内为后续候选预留时间。整轮超时或取消会终止后续尝试，网络重试不会自动重发整轮 QQ 消息。

具体逻辑见 [角色映射](../src/plugins/llm_chat/roles.py)、[请求重试](../src/plugins/llm_chat/network_retry.py) 和 [配置手册](configuration.md)。

## 部署与费用检查

1. 按 [快速部署](../QUICKSTART.md) 在容器中运行 `python scripts/doctor.py --json` 检查配置。doctor 不向模型发请求。再用虚构短文本、无隐私图片分别验证工具返回、搜索来源、识图和媒体接口。真实测试可能消耗额度。
2. 先复用已有服务，不擅自开通付费服务。分别核对免费层限流、试用额度有效期、订阅适用范围、按量计费和额度用尽后的行为。多家备用意味着请求内容可能发给不同服务商。
3. 一轮 QQ 对话可能包含规划、工具后续请求、最终文字、后台摘要和记忆提取。master 可用 `/usage` 查看当前会话近 24 小时统计，`/usage 7d global` 查看全局一周统计。接口可能不返回完整用量，金额以服务商账单为准。
4. `IMAGE_GEN_DAILY_LIMIT` 默认每进程每天 20 次，聊天与简报共用。进入生图候选链前扣一次，失败也占用，重启后重新计数。上游可能按多次请求计费。本地 BGE 不调用远程 embedding API，仍需磁盘和 CPU。
