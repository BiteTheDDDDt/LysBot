# 扩展 LysBot

本地扩展在 Bot 进程内运行，拥有该进程可用的权限。只安装可信代码。插件可以注册供规划器调用的工具，也可以独立处理事件、定时任务和通知。

## 加载插件

1. 确认 Compose 实际挂载到 `/app/extensions` 的宿主机目录。默认是仓库的 `extensions/`，其中的私人代码由 Git 忽略。
2. 在该目录放一个 `.py` 模块或带 `__init__.py` 的包。使用 `from lysbot import ...` 导入 [公共接口](../lysbot/__init__.py)。如果插件有额外依赖，先确保运行 Bot 的 Python 环境已安装。
3. 仅修改挂载的插件时，重启 Bot 即可。修改镜像依赖需要重新构建。检查启动日志中的插件加载结果，再验证具体功能。核心健康检查通过不代表每个本地插件都已加载。

[启动入口](../bot.py) 先加载核心，再加载扩展。注册动作放在模块加载时完成。给插件取独立名称，避免与 `llm_chat` 或其他插件重名。

## 向 planner 注册工具

下面的示例可以保存为 `extensions/project_status.py`。它返回演示数据，不连接外部系统。

```python
from lysbot import ToolContext, register_tool


async def project_status(context: ToolContext, project: str):
    if not isinstance(project, str) or not 1 <= len(project.strip()) <= 80:
        raise ValueError("请提供 1 到 80 字的项目名")
    return f"{project.strip()} 暂无待办"


register_tool(
    "project_status",
    "查询项目状态",
    {"type": "object", "properties": {"project": {"type": "string"}}, "required": ["project"]},
    project_status,
    master_only=True,
    read_only=True,
)
```

[注册实现](../lysbot/plugins.py) 将工具加入现有能力目录。执行规划器根据请求判断是否调用，调用受当前回合预算和执行策略约束。

| 接口 | 约定 |
| --- | --- |
| `register_tool` | 名称以小写字母开头，只含小写字母、数字和下划线，最长 64 个字符，不能覆盖同名工具。参数描述须为可序列化的对象 schema，处理函数须为异步函数。 |
| `ToolContext` | 程序从当前回合注入 `session_id`、`requester_id` 和 `is_master`。没有单一请求者时，`requester_id` 可以为空。 |
| `master_only=True` | 同时约束工具可见性和实际执行。管理员身份取自真实请求者，模型不能通过参数授予权限。 |
| `read_only=True` | 允许规划器并行查询，也可能在 `/dczx` 调查里使用。只给没有写入、投递等副作用的工具设置，插件自行检查参数类型、数据范围、网络访问和返回体积。 |
| `is_master(user_id)` | 在自定义事件处理器中检查真实事件的用户编号。 |

注册工具只在执行规划时可用。普通群聊的一句简短反应可直接交给聊天模型，不会经过工具调用。工具返回值可能进入模型上下文。只返回完成当前任务所需的内容，避免暴露配置、凭据和其他会话的数据。

## 定时任务和外部通知

任务完成通知可以直接发送给管理员，无需调用模型。下面是已有插件里可复用的异步函数，调用前应先由插件决定是否需要发送。

```python
from lysbot import get_service_bot, notify_master


async def send_result(text: str):
    bot = get_service_bot()
    if bot is None:
        return "pending", None
    return await notify_master(bot, text)
```

- `get_service_bot()` 返回当前唯一可承担全局业务的值班号。双号可以同时在线。没有唯一可用账号时返回 `None`，保留待办，下一轮重新取账号。示例的 `pending` 由调用方定义。
- `notify_master(bot, text)` 只给配置中的唯一管理员发纯文本。文本去掉首尾空白后须为 1 到 4000 个字符。收到 `message_id` 时返回 `("sent", receipt)`，结果不明确时可返回 `("unconfirmed", None)`，明确拒绝等异常可能向调用方抛出。
- 插件负责持久化、过期和重复提交。发送结果未确认时，先核对回执，避免直接重发。QQ 回执不表示对方已读。

需要完整队列、提交脚本和失败处理时，使用 [本地队列示例](../examples/queued_notifications/README.md)。它默认不启用，按任务 ID 最多尝试一次，单条文本上限为 1800 个字符。
