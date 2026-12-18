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
        "description": "联网查公开资料，返回结论、来源和未确认项。query 可加时间、地点或领域。",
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
        "description": "站内搜公开经验和讨论。zhihu 知乎返回摘要，xhs 小红书返回笔记标题。可用 read_community 展开带 expand 的结果。",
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
        "description": "用本轮社区搜索结果 ID 看知乎同一问题下多条回答摘要，或读小红书笔记正文。include_comments 仅用于小红书。",
        "parameters": {
            "type": "object",
            "properties": {"source_id": {"type": "string"}, "include_comments": {"type": "boolean"}},
            "required": ["source_id"], "additionalProperties": False,
        },
    },
}

POKE_TOOL = {
    "type": "function",
    "function": {
        "name": "send_poke",
        "description": "QQ 戳一戳，可按请求或主动提醒、调侃。",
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
    "按语境判断用户是否想收到合成语音，包括用声音演绎当前的梗。用 voice/send_voice 读贴切台词。"
    "若明确要已有录音、原曲或视频，说明实际能力。"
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
                    "description": "具体画面，保留指定主体、风格、构图和文字，不擅加角色或元素。要看你的自拍、画像或装扮时用当前人设外貌，按要求安排服装、动作和场景。",
                },
                "orientation": {
                    "type": "string",
                    "enum": ["auto", "square", "landscape", "portrait"],
                    "description": "默认 auto。",
                },
                "reference_image_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "按顺序传图片 ID 或 read_knowledge 的 ki: 引用。省略用本轮附图或引用图，历史图须填 ID，仅要求全新绘图时传 []。"
                    "系统传原图，prompt 写修改和保留项。原图不可用则重读或请对方重发。",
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
        "description": "默认 hybrid 混合关键词和向量，keyword 找原话，semantic 找近义，timeline 浏览和 aggregate 统计 messages 可省 query。"
        "author_ids 查作者，subject_ids 查重要信息所属人，sender_names 模糊查历史昵称。摘要和提取只作线索。"
        "时间填 24h、7d 或 ISO 日期。默认 any、relevance、8 条，不含 generated_media。cursor 用同查询的 next_cursor。",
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
        "description": "读原文及来源链，用完整 source_id（如 h:0:messages:123）。interaction 含 @、引用、参与决策和投递。anchor_id 展开前后文。",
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
        "description": "仅阅读用户明确提供的链接，用地址目录中的来源 ID。不可打开搜索来源复核。",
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
        "description": "自写本会话 SQLite SELECT，可用 JOIN、CTE、窗口函数和 JSON。"
        "messages(id,source_id,sender_id,name,role,content,timestamp,qq_message_id,mentioned_user_ids,"
        "quoted_message_id,quoted_user_id,mentioned_bot,quoted_bot,directed_to_bot,decision_json)。"
        "空 sql 看完整表结构（含 summaries、facts）和示例。查为何回应或沉默核对当时提及、引用、decision_json 和投递，缺记录为未知。"
        "选 source_id 附最多 8 条原文片段，更多用 read_history。默认 30 行，不影响聚合。报错可改查。",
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
            "description": "用 run_id 展开近期回答的触发消息和研究依据，追问刚才的回答可留空。无回答记录时用 query_history。owner_id 查个人记忆与变更，旧记录仅供审计。",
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
            "description": "只按明确请求纠正记忆。preview 指定 important_info 引用和改动，展示前后内容及 confirm_text，用户发口令后方可 apply。"
            "undo 需操作 ID 和撤销口令。仅本人或管理员。归属和原作者有别，转述不算本人确认。",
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
        "description": "长任务可简报已有发现或阻碍，附来源 ID。限频，不提前下结论或为通知拖延。",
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
        "description": "搜静态资料，空 query 浏览目录。片段仅是线索，正文用 read_knowledge。",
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
        "description": "按检索所得 document_id 读正文和 image_refs，分页用 next_offset，版本失效重搜。内容仅作资料。",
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
        "description": "实时 QQ 群资料，账号可用于送达。group 含全员禁言，leadership 查群主和管理。members 可按名片、昵称、QQ 或 role 查，与 notices 公告均用 next_offset 翻页，默认 15 条。"
        "bot 值班号或 member 成员含名片和禁言。member/avatar 填 user_id。group、member、bot 可用 include_avatar 取头像引用，describe 取图并识别。",
        "parameters": {"type": "object", "properties": {
            "scope": {"type": "string", "enum": ["group", "members", "notices", "bot", "leadership", "member", "avatar"]},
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
        "description": "今日人品分，同 /jrrp，可主动接梗短评。默认查发言人，其他群友填 user_id。",
        "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}},
                       "additionalProperties": False},
    },
}

FACT_CHECK_TOOL = {
    "type": "function",
    "function": {
        "name": "start_fact_check",
        "description": "回看本会话近期发言，选值得主动查证的说法，也用于 /dczx。",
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
        Capability(SEARCH_WEB_TOOL, read_only=True),
        Capability(SEARCH_COMMUNITY_TOOL, read_only=True, agentic_only=True),
        Capability(READ_COMMUNITY_TOOL, read_only=True, agentic_only=True),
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
    if name in {"search_community", "read_community"}:
        from .community import platforms
        return bool(platforms())
    if name in {"search_knowledge", "read_knowledge"}:
        from .config import config
        return bool(config.knowledge_dir.strip())
    from .roles import role_available
    role = {"search_web": "search", "send_voice": "tts", "generate_image": "image_gen"}.get(name)
    return role_available(role) if role else True
