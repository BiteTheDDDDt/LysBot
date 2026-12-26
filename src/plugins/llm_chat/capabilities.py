"""Static capability declarations shared by tool exposure and execution policy.

No provider clients, database connections or plugin lifecycle are created here.
Dynamic context checks and resource limits remain in the existing implementations.
"""

from dataclasses import dataclass
from .execution import ExecutionPolicy


@dataclass(frozen=True)
class Capability:
    schema: dict
    read_only: bool = False
    media: bool = False
    memory_scoped: bool = False
    agentic_only: bool = False
    runner_managed: bool = False

    @property
    def name(self):
        return self.schema["function"]["name"]

    @property
    def execution(self):
        from .config import config
        from .network_retry import retry_budget
        return ExecutionPolicy(
            self.name, permission="current" if self.read_only else "send",
            timeout=lambda: float(config.chat_media_turn_timeout if self.media else
                                  retry_budget(config.agent_tool_timeout) if self.name in {"search_web", "search_web_images"} else config.agent_tool_timeout),
            check_result=self.read_only,
        )


SEARCH_WEB_TOOL = {
    "type": "function",
    "function": {
        "name": "search_web",
        "description": "查公开事实、统计数据、新闻报道和原始出处，核对公告、文档或论文。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "domains": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
                "freshness_days": {"type": "integer", "minimum": 1, "maximum": 365},
                "limit": {"type": "integer", "minimum": 1, "maximum": 15},
                "image_refs": {"type": "array", "items": {"type": "string"}, "maxItems": 3,
                               "description": "用原图辨认对象或出处，填会话图片 ID（img_…）"},
            },
            "required": ["query"],
        },
    },
}

SEARCH_COMMUNITY_TOOL = {
    "type": "function",
    "function": {
        "name": "search_community",
        "description": "直搜当事人经历、业内分析和讨论。用发帖人的短语搜，带 expand 可用 read_community 展开。",
        "parameters": {
            "type": "object",
            "properties": {
                "platform": {"type": "string", "enum": ["zhihu", "xhs"]},
                "query": {"type": "string", "minLength": 1, "maxLength": 200},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["platform", "query"], "additionalProperties": False,
        },
    },
}

READ_COMMUNITY_TOOL = {
    "type": "function",
    "function": {
        "name": "read_community",
        "description": "传本轮带 expand 的社区来源 ID，读取同题回答摘要或笔记正文。",
        "parameters": {
            "type": "object",
            "properties": {"source_id": {"type": "string"}, "include_comments": {
                "type": "boolean", "description": "仅小红书，附首屏最多 3 条评论"
            }},
            "required": ["source_id"], "additionalProperties": False,
        },
    },
}

POKE_TOOL = {
    "type": "function",
    "function": {
        "name": "send_poke",
        "description": "QQ 戳一戳，可主动用。",
        "parameters": {
            "type": "object",
            "properties": {
                "target_id": {
                    "type": "string",
                    "description": "QQ 号或 sender（发送者）",
                },
                "reason": {"type": "string"},
            },
            "required": ["target_id"],
        },
    },
}

VOICE_INTENT_POLICY = (
    "看是否想收到合成语音，包括用声音演绎当前的梗，用 voice 读台词。已有录音、原曲或视频需说明实际能力。"
)


VOICE_TOOL = {
    "type": "function",
    "function": {
        "name": "send_voice",
        "description": VOICE_INTENT_POLICY + "直接发送 QQ 语音并返回回执。",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "只填台词，免引号。"},
                "emotion": {
                    "type": "string",
                    "enum": ["neutral", "cheerful", "sad", "angry", "whisper", "excited", "sarcastic"],
                    "description": "默认 neutral。",
                },
            },
            "required": ["text"],
        },
    },
}

IMAGE_GENERATION_TOOL = {
    "type": "function",
    "function": {
        "name": "generate_image",
        "description": "用户希望收到新画面时使用，包括要看当前角色的装扮或场景。讨论已有图片或询问能力时用文字回复。直接生成并发 QQ 图片，返回回执和描述。",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "按指定主体、风格、构图和文字作画。自拍和装扮用当前人设外貌，服装、动作和场景按要求。",
                },
                "orientation": {
                    "type": "string",
                    "enum": ["auto", "square", "landscape", "portrait"],
                    "description": "默认 auto。",
                },
                "reference_image_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "按序填图片 ID 或 read_knowledge 的 ki: 引用。省略用本轮附图或引用图，历史图须填 ID，全新绘图传 []。"
                    "prompt 写修改和保留项，原图不可用时重读或请重发。",
                },
            },
            "required": ["prompt"],
        },
    },
}

RECALL_HISTORY_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_history",
        "description": "默认 hybrid/any/relevance/8。keyword 原话，semantic 近义，timeline/aggregate 可省 query。"
        "author_ids 发言人，subject_ids 事实所属，sender_names 模糊。24h/7d/ISO，媒体须指定。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "sources": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["messages", "summaries", "important_info", "generated_media"]},
                },
                "sender_names": {"type": "array", "items": {"type": "string"}},
                "since": {"type": "string"},
                "until": {"type": "string"},
                "roles": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["user", "assistant", "system"]},
                },
                "match_mode": {"type": "string", "enum": ["all", "any"]},
                "sort": {"type": "string", "enum": ["relevance", "newest", "oldest"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 30},
                "mode": {"type": "string", "enum": ["hybrid", "keyword", "semantic", "timeline", "aggregate"]},
                "author_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
                "subject_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
                "exact_phrase": {"type": "string", "description": "连续原话或型号"},
                "cursor": {"type": "string"},
                "group_by": {"type": "string", "enum": ["author", "day", "role"]},
            },
        },
    },
}

READ_HISTORY_TOOL = {
    "type": "function",
    "function": {
        "name": "read_history",
        "description": "完整 source_id 回读原文、来源、@、引用、决策和投递，anchor_id 展开前后文。",
        "parameters": {
            "type": "object",
            "properties": {
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 30,
                },
                "anchor_id": {"type": "string"},
                "before": {"type": "integer", "minimum": 0, "maximum": 20},
                "after": {"type": "integer", "minimum": 0, "maximum": 20},
                "cursor": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 30},
            },
        },
    },
}

READ_WEB_TOOL = {
    "type": "function",
    "function": {
        "name": "read_web",
        "description": "仅读用户给的链接，传地址目录 ID。",
        "parameters": {
            "type": "object",
            "properties": {"source_id": {"type": "string"}, "focus": {"type": "string"}, "cursor": {"type": "string"}},
            "required": ["source_id"],
        },
    },
}

QUERY_HISTORY_TOOL = {
    "type": "function",
    "function": {
        "name": "query_history",
        "description": "本会话 SQLite SELECT。"
        "messages(id,source_id,sender_id,name,role,content,timestamp,qq_message_id,mentioned_user_ids,"
        "quoted_message_id,quoted_user_id,mentioned_bot,quoted_bot,directed_to_bot,decision_json)。"
        "空 sql 看结构示例。decision_json 含决策和投递。选 source_id 附至多 8 条原文。",
        "parameters": {
            "type": "object",
            "properties": {
                "sql": {"type": "string"},
                "parameters": {
                    "type": "string",
                    "description": "JSON 字符串，:name 用对象，? 用数组",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                },
            },
        },
    },
}

MEMORY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_memory",
            "description": "按 run_id 查回答的触发消息和依据，最近一轮可留空。owner_id 查个人记忆及变更。",
            "parameters": {
                "type": "object",
                "properties": {"owner_id": {"type": "integer"}, "run_id": {"type": "string"}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "revise_memory",
            "description": "本人或管理员纠错。preview 指定 important_info 引用和改动，展示差异和 confirm_text。用户亲发口令才 apply。"
            "undo 需操作 ID 和撤销口令。",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["preview", "apply", "undo"]},
                    "ref": {"type": "string"},
                    "content": {"type": "string"},
                    "owner_id": {"type": "integer"},
                    "assertion": {
                        "type": "string",
                        "enum": ["asserted", "negated", "planned", "reported", "uncertain", "withdrawn"],
                    },
                    "reason": {"type": "string"},
                    "operation_id": {"type": "string"},
                },
                "required": ["action"],
                "additionalProperties": False,
            },
        },
    },
]

PROGRESS_TOOL = {
    "type": "function",
    "function": {
        "name": "report_progress",
        "description": "继续调查时给群友一句实质进展，附已有依据 ID（最多3个）。只报故障可传空数组。",
        "parameters": {
            "type": "object",
            "properties": {"summary": {"type": "string"}, "source_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["summary", "source_ids"],
            "additionalProperties": False,
        },
    },
}

SEARCH_KNOWLEDGE_TOOL = {
    "type": "function",
    "function": {
        "name": "search_knowledge",
        "description": "搜静态资料片段，空 query 列目录。",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "maxLength": 500},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20},
            "offset": {"type": "integer", "minimum": 0, "maximum": 512},
        }, "additionalProperties": False},
    },
}

READ_KNOWLEDGE_TOOL = {
    "type": "function",
    "function": {
        "name": "read_knowledge",
        "description": "读静态正文及 image_refs。命中处用 offset=read_offset，翻页用 next_offset。版本失效重搜。",
        "parameters": {"type": "object", "properties": {
            "document_id": {"type": "string"},
            "offset": {"type": "integer", "minimum": 0, "maximum": 262144},
            "max_chars": {"type": "integer", "minimum": 1, "maximum": 6000},
        }, "required": ["document_id"], "additionalProperties": False},
    },
}

GROUP_FACTS_TOOL = {
    "type": "function",
    "function": {
        "name": "get_group_facts",
        "description": "bot_admin 查本群中的 Bot 管理者，leadership 查群主和群管理，members 搜名片、昵称、QQ 或角色，next_offset 翻页。"
        "member/avatar 填 user_id。含禁言状态，include_avatar 取头像，describe 识别。",
        "parameters": {"type": "object", "properties": {
            "scope": {"type": "string", "enum": ["group", "members", "notices", "bot", "bot_admin", "leadership", "member", "avatar"]},
            "query": {"type": "string", "maxLength": 120},
            "role": {"type": "string", "enum": ["owner", "admin", "member"]},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 30},
            "user_id": {"type": "string"},
            "include_avatar": {"type": "boolean"},
            "describe": {"type": "boolean"},
        }, "required": ["scope"], "additionalProperties": False},
    },
}

DAILY_LUCK_TOOL = {
    "type": "function",
    "function": {
        "name": "get_daily_luck",
        "description": "今日人品 /jrrp，可主动接梗，默认查发言人。",
        "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}},
                       "additionalProperties": False},
    },
}

FACT_CHECK_TOOL = {
    "type": "function",
    "function": {
        "name": "start_fact_check",
        "description": "从近期发言选查证对象，可主动或用于 /dczx。",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}

def _image_lookup_tool(name, description, param):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": {param: {"type": "string", "maxLength": 200}},
                           "required": [param], "additionalProperties": False}}}


CAPABILITIES = {
    cap.name: cap
    for cap in (
        Capability(SEARCH_COMMUNITY_TOOL, read_only=True, agentic_only=True),
        Capability(SEARCH_WEB_TOOL, read_only=True),
        Capability(FACT_CHECK_TOOL, read_only=True, memory_scoped=True),
        Capability(DAILY_LUCK_TOOL, read_only=True),
        Capability(RECALL_HISTORY_TOOL, read_only=True, memory_scoped=True),
        Capability(READ_HISTORY_TOOL, read_only=True, memory_scoped=True, agentic_only=True),
        Capability(SEARCH_KNOWLEDGE_TOOL, read_only=True),
        Capability(READ_KNOWLEDGE_TOOL, read_only=True),
        Capability(QUERY_HISTORY_TOOL, read_only=True, memory_scoped=True, agentic_only=True),
        Capability(MEMORY_TOOLS[0], read_only=True, memory_scoped=True, agentic_only=True),
        # Keep context-dependent schemas and per-request data after the stable catalog.
        Capability(GROUP_FACTS_TOOL, read_only=True),
        Capability(POKE_TOOL),
        Capability(MEMORY_TOOLS[1], agentic_only=True),
        Capability(READ_COMMUNITY_TOOL, read_only=True, agentic_only=True),
        Capability(PROGRESS_TOOL, runner_managed=True),
        Capability(READ_WEB_TOOL, read_only=True, agentic_only=True),
        Capability(_image_lookup_tool("search_web_images", "搜公开图片，返回标题和 ID。只填公开对象和画面特征。", "query"), read_only=True),
        Capability(_image_lookup_tool("send_web_image", "发送本轮搜图候选原图，未匹配则 image_id 留空。", "image_id"), media=True),
        Capability(VOICE_TOOL, media=True),
        Capability(IMAGE_GENERATION_TOOL, media=True),
    )
}
READ_TOOLS = {name for name, cap in CAPABILITIES.items() if cap.read_only}
MEDIA_TOOLS = {name for name, cap in CAPABILITIES.items() if cap.media}
MEMORY_READ_TOOLS = {name for name, cap in CAPABILITIES.items() if cap.memory_scoped}
BASE_CHAT_TOOLS = [cap.schema for cap in CAPABILITIES.values() if not cap.media]
MEDIA_CHAT_TOOLS = {name: cap.schema for name, cap in CAPABILITIES.items() if cap.media}
AVAILABLE_TOOLS = [cap.schema for cap in CAPABILITIES.values()]


def bind_handlers(namespace):
    """Fail at startup if a declared ordinary capability lacks its implementation."""
    handlers = {}
    for name, cap in CAPABILITIES.items():
        if cap.runner_managed:
            continue
        handler = namespace.get(name)
        if not callable(handler):
            raise ValueError(f"Missing capability handler: {name}")
        handlers[name] = handler
    return handlers


def capability_available(name):
    if name == "send_poke":
        from src.qq_official import qq_official_channel_enabled
        return not qq_official_channel_enabled()
    if name in {"search_community", "read_community"}:
        from .community import platforms
        return bool(platforms())
    if name in {"search_knowledge", "read_knowledge"}:
        from .config import config
        return bool(config.knowledge_dir.strip())
    from .roles import role_available
    role = {"search_web": "search", "send_voice": "tts", "generate_image": "image_gen"}.get(name)
    return role_available(role) if role else True
