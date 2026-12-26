"""LLM聊天插件"""
from pathlib import Path

from dotenv import load_dotenv
from nonebot.plugin import PluginMetadata

from .config import Config
from .logging_setup import setup_logging

# nonebot/pydantic-settings 只把已声明的 config 字段从 .env 读进来，
# MODEL_* 路由等自定义 key 不会进 os.environ；这里显式加载一次
# (override=False 保证已存在的 env 优先，避免覆盖容器/CI 注入的值)
_env_path = Path(__file__).resolve().parents[3] / ".env"
if _env_path.exists():
    load_dotenv(_env_path, override=False)

# 在最早期初始化日志（创建分类目录、注册 sink）
setup_logging()

# 启动校验：分层模型配置必须可解析，工具候选必须匹配协议能力。
from .roles import validate_all as _validate_role_specs
from .logging_setup import general_logger as _gl
_role_errors = _validate_role_specs()
if _role_errors:
    _msg = "Role 路由配置校验失败:\n  - " + "\n  - ".join(_role_errors)
    _gl.bind(category="llm").error(_msg)
    raise RuntimeError(_msg)
_gl.bind(category="llm").info("[startup] Role 路由配置校验通过")

# Import in registration order without exporting each plugin's incidental imports.
from . import chat, commands, events, briefing, news_broadcast, idle_memes, reflections  # noqa: F401


# ---- 资源清理：关闭 db / OpenAI 客户端，缓解 Ctrl+C 关停卡死 ----
import nonebot as _nb

_driver = _nb.get_driver()


@_driver.on_startup
async def _llm_chat_start_background_workers():
    import asyncio
    from src.onebot_accounts import accounts
    from .config import config
    from .knowledge import source_catalog

    if config.knowledge_dir.strip():
        await asyncio.to_thread(source_catalog)
    accounts.on_group_muted = chat.pause_group_replies
    from .model_identity import refresh_proxy_model_identity
    await refresh_proxy_model_identity()
    from .memory import memory_manager
    await memory_manager.start()
    from . import conversation, health
    conversation.start()
    health.start()
    _gl.bind(category="llm").info("[startup] 重要信息持久化 worker 已启动")


@_driver.on_shutdown
async def _llm_chat_cleanup():
    from . import conversation, health, usage_db
    from .llm_logger import drain_usage_tasks
    from .memes import meme_manager
    from .memory import memory_manager
    from .models import model_manager
    from .multimodal import close_downloads
    from .proactive import proactive_manager

    # Stop producers before their consumers. Keep the clients available to
    # memory workers, then flush accounting before closing its database.
    for name, close in (
        ("health", health.close),
        ("proactive", proactive_manager.close_waits),
        ("chat", chat.close_chat_tasks),
        ("incoming", chat.close_incoming_tasks),
        ("conversation", conversation.close),
        ("downloads", close_downloads),
        ("vision", model_manager.close_pending),
        ("memory", memory_manager.close),
        ("models", model_manager.close_clients),
        ("usage", drain_usage_tasks),
        ("usage_db", usage_db.close_db),
        ("memes", meme_manager.close),
    ):
        try:
            await close()
        except Exception as error:
            _gl.bind(category="llm").warning(f"[shutdown] 关闭 {name} 失败: {type(error).__name__}")


__plugin_meta__ = PluginMetadata(
    name="LysBot",
    description="有记忆、能检索历史的磷叶石群友",
    usage="私聊可直接发送消息，群里可 @、引用或接着聊。管理员可发 /help 查看命令。",
    config=Config,
)
