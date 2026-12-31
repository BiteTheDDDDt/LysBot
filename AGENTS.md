# LysBot 的开发与运维约定

## 产品方向

LysBot 的部署、运维和开发由 AI 通过仓库文档与稳定命令完成。人的日常交互留在 QQ，最多手改 `.env`。不要另建要求人操作的管理网页、表单或复杂向导。首次 QQ 登录由账号所有者完成验证。项目生产环境使用自研闭源 QQ 网关，公开部署由用户自备 OneBot v11 网关。先核对现有服务、网络和挂载。使用 `docker compose up -d bot` 启动 Bot，跳过旧发行版中的 NapCat 安装步骤。

正式部署统一使用本仓库的 Dockerfile 和 Docker Compose，从选定的源码版本构建镜像后运行；项目自身的生产环境遵循同一流程。部署差异通过 `.env`、挂载的人设/私人插件和必要的 Compose override 表达，不维护另一套核心源码或构建方式。更新步骤见 `docs/ai-operations.md`；本地 Python 直接运行用于调试和测试。

普通部署和升级默认选择 GitHub 最新正式 Release，排除 draft 和 prerelease，固定到对应 tag，并阅读该 tag 下的文档。用户指定版本时遵从指定；仅在用户要求开发、提前体验或排查未发布修复时使用 main／指定提交。若尚无正式 Release，明确说明后使用当时的 main 提交并记录 SHA，不能称其为发行版。现有部署不自动跟随 main 更新。

部署者已授权持续部署时，按该部署目录的约定执行：完成改动及验证后直接更新获授权的生产实例，不等待发布 Release。生产更新与公开发版是两个动作；创建发行 tag 或 GitHub Release 必须有用户明确的发版请求。

## 快速定位

- 首次部署：`QUICKSTART.md`。
- 消息流程、规划阶段与投递排查见 `docs/architecture.md`。模块索引和 CI 检查见 `CONTRIBUTING.md`。
- 模型选型与费用：`docs/providers.md`；已有可用 Codex 账号时优先评估 `docs/cliproxyapi.md`，复用账号授权网关承担大部分能力，Google TTS 独立配置。专用接口逐项验证，不擅自开通付费服务。
- 模型、人设、命令：`docs/configuration.md`。
- QQ 命令与权限：`docs/commands.md`；实际多模型组合：`.env.models.example`（仅路由，不含凭据）。
- 扩展 API：`lysbot/`，说明在 `docs/extensions.md`。
- 静态知识：`knowledge/`，与动态群聊检索并列；配置与边界见 `docs/configuration.md` 的静态知识库章节。
- 脚本用途与数据影响：`docs/ai-operations.md`；开发评估入口见 `CONTRIBUTING.md`。一次性交付记录、素材生成提示词和临时排障脚本不提交仓库。
- Bot 入口在 `bot.py`，身份与环境初始化在 `src/bootstrap.py`，单号与双号归属在 `src/onebot_accounts.py`。
- 群聊与记忆核心：`src/plugins/llm_chat/`。

## 实现约定

- 基础聊天在模型侧可只配置支持工具调用的 `MODEL_GENERAL` 及凭据。participation、planner、chat、memory 可覆盖 general 首选，通用链第二项起是公共备用。简报正文和新闻兴趣提取使用 general。记忆任务按 caller 保留各自的预算和重试行为。
- 搜索、视觉、语音和生图由对应 `MODEL_*` 是否配置决定；能力目录、提示词、执行和后台任务使用同一判断。
- 本地 BGE 模型身份固定，工件缺失时保留关键词／SQL 查询。不增加向量服务或远程 embedding 回退。
- 主动聊天、复读、冷场短句或梗图、jrrp 和 dczx 属于内置互动行为。静音控制、掉线邮件、个人投资通知不回到核心。
- 每日新闻依赖简报开关和搜索模型。简报、新闻、群名片显示使用简单开关。
- master 权限从真实事件身份取得，不能从模型参数或提示词推断。私人扩展通过 NoneBot 与 `lysbot` API 接入。
- 可变的角色身份、口吻、外貌和声音放在 `personas/`；程序协议与执行规则由源码维护。

## AI 操作入口

- `python scripts/doctor.py --json`：配置、模型工件与依赖诊断；加 `--runtime` 检查运行心跳与连接。
- [外接 OneBot 网关](docs/ai-operations.md#外接-onebot-网关)说明反向连接、端口和消息格式。仅在维护已有 NapCat 部署时使用[配套脚本](docs/ai-operations.md#已有-napcat-部署)。
- 所有诊断输出使用结构化 JSON、稳定错误码与下一步提示，不依赖 AI 从长段日志猜测是否成功。

不要在输出中粘贴 `.env`、认证 token、二维码 URL、数据库内容或完整群聊。正常的已知错误应给出必要类别与处理办法。遵守现有授权范围，避免把例行安装拆成一连串不必要的确认。

## 验证

```bash
python scripts/run_tests.py
python scripts/smoke_test.py
git diff --check
```

测试使用临时数据与虚构凭据。smoke test 复制必要源码到临时目录，使用本地模型桩与模拟 OneBot，不连接真实 QQ 或外部模型。涉及预算、来源、隔离、取消、发送回执与权限的改动要有回归验证。

开发时保留现有生产配置、数据库、登录状态和运行服务。需要数据验证时使用一致性备份的独立副本。代码仓库不包含私有数据和旧敏感 Git 历史；发布前运行 `scripts/check_release.py` 并检查素材来源。
