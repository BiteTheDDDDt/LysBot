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
        "description": "原生联网查公开资料，返回结论、来源和未确认项。可用公开活动线索消歧，勿外传私聊、群内原话或个人资料。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "公开搜索短语，按需加时间、地点或领域",
                },
                "domains": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
                "freshness_days": {"type": "integer", "minimum": 1, "maximum": 365},
                "limit": {"type": "integer", "minimum": 1, "maximum": 15},
                "image_refs": {"type": "array", "items": {"type": "string"}, "maxItems": 3,
                               "description": "看原图联网辨认角色、物品或出处，传会话图片 ID（img_…）"},
            },
            "required": ["query"],
        },
    },
}

POKE_TOOL = {
    "type": "function",
    "function": {
        "name": "send_poke",
        "description": "QQ 戳一戳。可按请求或主动提醒、调侃。",
        "parameters": {
            "type": "object",
            "properties": {
                "target_id": {
                    "type": "string",
                    "description": "QQ 号或 sender（发送者）",
                },
                "reason": {
                    "type": "string",
                    "description": "本次互动缘由",
                },
            },
            "required": ["target_id"],
        },
    },
}

VOICE_INTENT_POLICY = (
    "根据语境判断用户是否想收到合成语音，包括用声音演绎当前的梗。需要语音时使用 voice/send_voice。"
    "用适合当下语境的台词交付。用户明确要求已有录音、原曲或视频时，说明实际支持的能力。"
)


VOICE_TOOL = {
    "type": "function",
    "function": {
        "name": "send_voice",
        "description": VOICE_INTENT_POLICY + "工具直接生成并发送一条 QQ 语音，返回实际发送结果。是否补充文字由本轮回复规划决定。",
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "真正要朗读的文本，不要加入发送说明或引号。"},
                "emotion": {
                    "type": "string",
                    "enum": ["neutral", "cheerful", "sad", "angry", "whisper", "excited", "sarcastic"],
                    "description": "朗读语气，默认 neutral。",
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
        "description": "用户希望收到新画面时使用，包括要看当前角色以指定外观出现在某个场景。讨论已有图片或询问能力时用文字回复。工具直接生成并发送一张 QQ 图片，返回实际发送结果与可用的画面描述。是否补充文字由本轮回复规划决定。",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "完整、具体的画面描述，忠实保留用户指定的主体、风格、构图和文字，不要添加用户未要求的角色或元素。用户索要你的自拍、照片、画像或某种装扮时，主体就是当前人设，外貌使用角色配置，结合用户指定的服装、动作、场景和构图。",
                },
                "orientation": {
                    "type": "string",
                    "enum": ["auto", "square", "landscape", "portrait"],
                    "description": "图片方向：自动、方图、横图或竖图，默认 auto。",
                },
                "reference_image_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "参考或修改已有图片时，选择上下文中的图片引用 "
                    "ID，按参考顺序填写。prompt "
                    "写修改要求和需保留的内容，系统会传入原图，无需凭描述重建。省略默认使用本轮附图/引用图；仅当用户要求全新绘图时传 "
                    "[]。使用历史图片必须明确填写 "
                    "ID。也可填入 read_knowledge 返回的 image_refs 中的 ki: 引用，系统会传入对应知识库原图。原图不可用时请重新读取资料或请用户引用重发。",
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
        "description": "查当前会话。hybrid 混合关键词与向量，keyword 找原话，semantic 找近义，timeline 浏览，aggregate 统计 messages。"
        "author_ids 指发言人，subject_ids 指重要信息描述的人。摘要和提取只作线索。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "语义问题或关键词，timeline/aggregate 可省"},
                "sources": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["messages", "summaries", "important_info", "generated_media"]},
                    "description": "默认不含 generated_media",
                },
                "sender_names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "模糊历史昵称，同名用 author_ids 消歧",
                },
                "since": {
                    "type": "string",
                    "description": "起始时间，24h、7d 或 ISO 日期",
                },
                "until": {
                    "type": "string",
                    "description": "截止时间，格式同 since",
                },
                "roles": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["user", "assistant", "system"]},
                },
                "match_mode": {
                    "type": "string",
                    "enum": ["all", "any"],
                    "description": "关键词默认 any，all 要求全部命中",
                },
                "sort": {
                    "type": "string",
                    "enum": ["relevance", "newest", "oldest"],
                    "description": "默认 relevance",
                },
                "limit": {
                    "type": "integer",
                    "description": "默认 8",
                    "minimum": 1,
                    "maximum": 30,
                },
                "mode": {"type": "string", "enum": ["hybrid", "keyword", "semantic", "timeline", "aggregate"]},
                "author_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
                "subject_ids": {"type": "array", "items": {"type": "string"}, "maxItems": 10},
                "exact_phrase": {"type": "string", "description": "连续原话或型号"},
                "cursor": {"type": "string", "description": "同一查询的 next_cursor"},
                "group_by": {"type": "string", "enum": ["author", "day", "role"]},
            },
            "required": [],
        },
    },
}

READ_HISTORY_TOOL = {
    "type": "function",
    "function": {
        "name": "read_history",
        "description": "按 ID 读原文和来源链，interaction 含原生 @、引用、参与决策与投递记录。用 anchor_id 展开前后对话。",
        "parameters": {
            "type": "object",
            "properties": {
                "ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 30,
                    "description": "完整引用 ID，如 SQL 的 source_id（h:0:messages:123），不用数字 id",
                },
                "anchor_id": {"type": "string"},
                "before": {"type": "integer", "minimum": 0, "maximum": 20},
                "after": {"type": "integer", "minimum": 0, "maximum": 20},
                "cursor": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 30},
            },
            "required": [],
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
        "description": "自主写只读 SQLite，支持 JOIN、CTE、窗口函数和 JSON，限当前会话。"
        "messages(id,source_id,sender_id,name,role,content,timestamp,qq_message_id,mentioned_user_ids,"
        "quoted_message_id,quoted_user_id,mentioned_bot,quoted_bot,directed_to_bot,decision_json)，summaries 和 facts 详见空查询。"
        "查我为何回应或沉默，看当时消息的 decision_json 和实际投递，缺记录表示未知。"
        "返回 columns+rows，选 source_id 可附最多 8 条原文片段，更多用 read_history。错误可修正重查。",
        "parameters": {
            "type": "object",
            "properties": {
                "sql": {"type": "string", "description": "一条 SELECT，留空返回表结构和示例"},
                "parameters": {
                    "type": "string",
                    "description": "JSON 字符串，:name 用对象，? 用数组",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "默认 30 行，不影响聚合范围",
                },
            },
            "required": [],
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
        "description": "QQ 实时群资料。group 群信息和全员禁言，leadership 群主及管理，members 查成员，notices 公告，后两项可用 next_offset 翻页。"
        "bot 值班号，member 查指定成员，均含群名片和禁言。avatar 取成员头像。账号可用于送达。",
        "parameters": {"type": "object", "properties": {
            "scope": {"type": "string", "enum": ["group", "members", "notices", "bot", "leadership", "member", "avatar"]},
            "query": {"type": "string", "maxLength": 120, "description": "members 按名片、昵称或 QQ 查"},
            "role": {"type": "string", "enum": ["owner", "admin", "member"], "description": "members 群身份"},
            "offset": {"type": "integer", "minimum": 0},
            "limit": {"type": "integer", "minimum": 1, "maximum": 30, "description": "每页默认 15"},
            "user_id": {"type": "string", "description": "member/avatar 的 QQ 号"},
            "include_avatar": {"type": "boolean", "description": "取 group 群头像或 member/bot 个人头像引用"},
            "describe": {"type": "boolean", "description": "取图并识别头像"},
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
        Capability(FACT_CHECK_TOOL, read_only=True, memory_scoped=True),
        Capability(DAILY_LUCK_TOOL, read_only=True),
        Capability(POKE_TOOL),
        Capability(VOICE_TOOL, media=True),
        Capability(IMAGE_GENERATION_TOOL, media=True),
        Capability(_image_lookup_tool("search_web_images", "用配置的联网搜索模型查找公开网站上的现有图片，返回候选标题和 ID。只填写公开对象和画面特征。", "query"), read_only=True),
        Capability(_image_lookup_tool("send_web_image", "发送本轮搜图候选中选定的一张原有图片；没有匹配时 image_id 留空。", "image_id"), media=True),
        Capability(RECALL_HISTORY_TOOL, read_only=True, memory_scoped=True),
        Capability(GROUP_FACTS_TOOL, read_only=True),
        Capability(READ_HISTORY_TOOL, read_only=True, memory_scoped=True, agentic_only=True),
        Capability(SEARCH_KNOWLEDGE_TOOL, read_only=True),
        Capability(READ_KNOWLEDGE_TOOL, read_only=True),
        Capability(READ_WEB_TOOL, read_only=True, agentic_only=True),
        Capability(QUERY_HISTORY_TOOL, read_only=True, memory_scoped=True, agentic_only=True),
        Capability(MEMORY_TOOLS[0], read_only=True, memory_scoped=True, agentic_only=True),
        Capability(MEMORY_TOOLS[1], agentic_only=True),
        Capability(PROGRESS_TOOL, runner_managed=True),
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
    if name in {"search_knowledge", "read_knowledge"}:
        from .config import config
        return bool(config.knowledge_dir.strip())
    from .roles import role_available
    role = {"search_web": "search", "send_voice": "tts", "generate_image": "image_gen"}.get(name)
    return role_available(role) if role else True
