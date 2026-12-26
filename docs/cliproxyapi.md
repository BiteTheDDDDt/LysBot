# 用 CLIProxyAPI 接入 Codex，按需添加 Google TTS

已有可用 Codex 账号时，优先评估通过 CLIProxyAPI 接入基础聊天，再分别验证识图、联网搜索和生图。需要语音时单独配置 Google 原生 API。使用其他渠道时，按对应的授权方式查询可用模型。直接用普通 API 可跳到 [provider 指南](providers.md)。

[CLIProxyAPI](https://github.com/router-for-me/CLIProxyAPI) 是第三方网关。请分别核对 [账号授权](https://learn.chatgpt.com/docs/auth)、[订阅额度](https://learn.chatgpt.com/docs/pricing) 和 [API credits 范围](https://developers.openai.com/api/docs/guides/chatgpt-api-credits)。模型示例只说明配置格式，实际权限以账号和接口验证结果为准。

## 1. 准备私有配置

先读 [AGENTS.md](../AGENTS.md) 和 [快速部署](../QUICKSTART.md)，从 [.env.example](../.env.example) 准备本地 `.env`。已有可用网关时，保留原配置和授权文件，直接使用第 3 节的地址和模型配置。新建网关时按以下步骤操作。

1. 创建 `data/cliproxyapi/auth/`，把 [配置模板](../deploy/cliproxyapi/config.example.yaml) 复制为 `data/cliproxyapi/config.yaml`。已有文件只编辑必要项。Compose 会只读挂载该文件，缺失时不会自动创建。
2. 使用密码学随机数生成长访问密钥，替换 `access.api-keys` 的占位值，同步填入 `.env` 的 `CLIPROXYAPI_API_KEY`。OneBot 的 `ACCESS_TOKEN` 单独生成。避免输出密钥、OAuth JSON、回调地址或浏览器会话。
3. 限制私有配置和授权目录仅部署账号可读。[Compose 覆盖文件](../compose.cliproxyapi.yaml) 固定了镜像版本 `v8.0.59`。模板使用 v8 配置，关闭管理面板和请求日志，设置 `disable-image-generation: "chat"`。升级时先核对[对应版本配置](https://github.com/router-for-me/CLIProxyAPI/blob/v8.0.59/config.example.yaml)。

## 2. 首次 Codex 授权

在 LysBot 根目录运行一次性容器。退出后授权文件仍保存在宿主机的 `data/cliproxyapi/auth/`。

```bash
docker compose -f compose.yaml -f compose.cliproxyapi.yaml run --rm --no-deps -p 127.0.0.1:1455:1455 cliproxyapi ./CLIProxyAPI --config /CLIProxyAPI/config.yaml --codex-login --no-browser
```

由部署 AI 私下将本次授权入口交给账号所有者，在浏览器登录确认。AI 处理回调，确认进程成功退出且生成授权文件，不读取其他项目或 Codex 客户端的认证文件。

浏览器与 Docker 在同一台电脑上时使用 localhost 回调。远程部署时先将本地 1455 端口通过 SSH 转发到服务器 `127.0.0.1:1455`，仅在本次授权期间保留。不要在公网开放回调端口。遇到端口冲突或登录参数变化时，先核对固定版本的 `./CLIProxyAPI --help`，保留其他服务运行。

## 3. 启动网关与选择模型

```bash
docker compose -f compose.yaml -f compose.cliproxyapi.yaml up -d cliproxyapi
```

在宿主机用本地访问密钥向 `http://127.0.0.1:8317/v1/models` 发 Bearer 认证请求，仅提取 `id` 和可选的 `owned_by`。LysBot 配置了网关密钥后也会在启动时读取此目录，用于标注模型上游。缺少上游元数据不阻塞回复，目录查询成功也不能保证模型能调用。

选择支持多轮工具调用的模型，在 `.env` 中替换同名键。使用仓库的 Compose 覆盖文件时，Bot 通过服务名访问网关。

```dotenv
MODEL_GENERAL=cliproxyapi:gpt-6-luna
CLIPROXYAPI_BASE_URL=http://cliproxyapi:8317/v1
CLIPROXYAPI_API_KEY=replace-with-your-local-proxy-key
```

- 宿主机 Python 调试可用默认值 `http://127.0.0.1:8317/v1`。其他 Compose 项目需配置共享网络或容器可达的地址。容器里的 `127.0.0.1` 指向容器自身。
- 地址保留 `/v1`，不附加 `/models` 或 `/chat/completions`。使用 `PROVIDER_PROXY_ALL` 时，可设置 `PROVIDER_PROXY_CLIPROXYAPI=direct` 跳过全局代理。
- 旧部署可将 `codexproxy:`、`CODEXPROXY_API_KEY`、`CODEXPROXY_BASE_URL` 和 `PROVIDER_PROXY_CODEXPROXY` 分别迁移为 `cliproxyapi:`、`CLIPROXYAPI_API_KEY`、`CLIPROXYAPI_BASE_URL` 和 `PROVIDER_PROXY_CLIPROXYAPI`。运行时显式填写的新密钥和地址优先，即使留空也会覆盖相应旧值。doctor 按新凭据名检查。

## 4. 按实际验证结果开启专用能力

只添加需要的行。每个角色都可用 `|` 指定多个候选，专用能力只使用各自的链。聊天能用的 ID 可能无法通过搜索或识图规则，详见 [provider 指南](providers.md)。

```dotenv
MODEL_VISION=cliproxyapi:gpt-6-luna
MODEL_SEARCH=cliproxyapi:gpt-6-luna
MODEL_IMAGE_GEN=cliproxyapi:gpt-image-2
# 不需要语音可省略以下两项。
MODEL_TTS=google:gemini-3.1-flash-tts-preview
GOOGLE_API_KEY=replace-with-your-google-key
```

真实验证可能消耗额度。使用虚构短文本和无隐私的小图，只记录结果类别。

| 能力 | 验证目标 |
| --- | --- |
| 文本与工具 | `/v1/chat/completions` 返回标准 `tool_calls`，回传工具结果后能继续回答。单独配置 planner 时优先测试 planner 和它的备用候选 |
| 识图 | Chat Completions 接收 `image_url` 图片输入，返回符合测试图内容的描述 |
| 搜索 | `/v1/responses` 的 `web_search` 返回已完成的 `web_search_call`，并含 `action.sources` 或 `url_citation` 中的有效公开链接。流式响应需到达 `response.completed` |
| 生图和编辑 | 分别验证 `/v1/images/generations` 和带参考图的 `/v1/images/edits`。仅支持 Responses 内置画图工具的网关无法满足这两项请求 |
| TTS | 使用 `GOOGLE_API_KEY` 向 `GOOGLE_TTS_BASE_URL` 下的 `generateContent` 接口请求音频，核对返回的音频内容 |

能力不可用时留空对应项。若关闭 `MODEL_SEARCH`，同时关闭新闻播报，保留独立的简报设置。

## 5. 接回常规部署与维护

回到 [快速部署](../QUICKSTART.md) 完成构建、setup、doctor、自备 QQ 网关的接入和实际回复验证。使用本仓库的模型网关覆盖文件时，后续 Compose 命令都带上两个文件。例如修改 Bot 的 `.env` 后，使用以下命令重建 Bot 容器。

```bash
docker compose -f compose.yaml -f compose.cliproxyapi.yaml up -d --no-deps --force-recreate bot
```

- 连接失败先检查网络、服务名和端口。401 核对本地访问密钥和上游授权状态。429 区分限流、模型冷却与额度耗尽，避免盲目增加重试次数。
- 更新网关前备份私有配置和授权目录。核对目标版本与配置后，仅拉取和重建网关服务。升级后重新验证已启用的接口，分别报告模型网关、模型能力、OneBot 连接、QQ 回复和本地向量状态。
