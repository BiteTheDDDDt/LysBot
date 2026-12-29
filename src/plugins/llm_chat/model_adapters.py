"""Provider wire protocols and request formatting, independent of model routing."""
from abc import ABC, abstractmethod
import json
import hashlib
import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx
from openai import AsyncOpenAI

from .config import config, get_tool_usage_prompt
from .image_references import image_data_url
from .llm_logger import native_usage
from .network_retry import ResponseError
from .openai_compat import chat_wire_message, normalize_chat_kwargs, requires_responses, tool_completion
from .providers import parse_spec, model_supports_tools, model_supports_forced_tools
from .streaming import collect_completion
from .logging_setup import general_logger
from .model_types import (
    Message, current_session_id,
    REQUEST_TIMEOUT_EXTRA_KEY, REQUEST_MAX_RETRIES_EXTRA_KEY, OUTPUT_SCHEMA_EXTRA_KEY,
)


class ModelAdapter(ABC):
    """模型适配器基类。`model_name` 为 spec 字符串。"""

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    async def chat(
        self,
        messages: List[Message],
        extra_body: Optional[Dict[str, Any]] = None,
        tools_enabled: bool = False,
        required_tool: Optional[str] = None,
        media_followup: bool = True,
    ) -> str:
        pass

    @abstractmethod
    async def chat_with_images(
        self,
        messages: List[Message],
        images: List[str],
        extra_body: Optional[Dict[str, Any]] = None,
        tools_enabled: bool = False,
        required_tool: Optional[str] = None,
        media_followup: bool = True,
    ) -> str:
        pass


_TOOL_PREFIX = re.compile(
    r"(?:<\|?tool_call\|?>|<(?:function|parameter)\s*=|<tools?>\s*[<{\[]|```tool_(?:call|code)\b)",
    re.IGNORECASE,
)


def _strip_fake_tool_calls(text: str) -> str:
    """A stray protocol prefix invalidates the reply. Inline examples are ordinary prose."""
    from .response_safety import INVALID_REPLY
    if not text:
        return text
    return INVALID_REPLY if _TOOL_PREFIX.match(text.lstrip()) else text.strip()


class OpenAICompatibleAdapter(ModelAdapter):
    """OpenAI 兼容接口适配器。"""

    def __init__(
        self,
        model_name: str,
        api_key: str,
        base_url: str,
        model_id: str,
        extra_body: Optional[Dict[str, Any]] = None,
        auth_header: Optional[str] = None,
        proxy_url: Optional[str] = None,
    ):
        super().__init__(model_name)
        self.model_id = model_id
        try:
            self._provider, _ = parse_spec(model_name)
        except ValueError:
            self._provider = ""
        request_timeout = max(1.0, float(config.llm_request_timeout))
        max_retries = 0  # network_retry owns retries; never multiply SDK attempts.
        client_kwargs: Dict[str, Any] = {
            "api_key": api_key,
            "base_url": base_url,
            "timeout": request_timeout,
            "max_retries": max_retries,
        }
        self._http_client = None
        if proxy_url:
            self._http_client = httpx.AsyncClient(proxy=proxy_url, timeout=request_timeout)
            client_kwargs["http_client"] = self._http_client
        elif self._uses_buffered_stream():
            # SDK 3.7's default httpx2 transport can leave an async generator
            # open at SSE completion. Use the existing stable httpx dependency.
            self._http_client = httpx.AsyncClient(timeout=request_timeout, trust_env=False)
            client_kwargs["http_client"] = self._http_client
        if auth_header:
            client_kwargs["default_headers"] = {auth_header: api_key}
        self.client = AsyncOpenAI(**client_kwargs)
        self.default_extra_body = dict(extra_body) if extra_body else {}

    def _uses_buffered_stream(self) -> bool:
        return self._provider == "cliproxyapi" and self.model_id.lower() == "gpt-oss-120b-medium"

    async def _create_completion(self, client, kwargs: Dict[str, Any]):
        if self._provider == "openai":
            if requires_responses(self.model_id, kwargs):
                return await tool_completion(client, kwargs)
            # Tool steps and provider fallback append messages after prepare_request.
            kwargs = {**kwargs, "messages": [chat_wire_message(m) for m in kwargs["messages"]]}
        else:
            internal_fields = {
                "_anthropic_content", "_anthropic_prefix", "_is_error", "is_error", "_responses_items",
            }
            kwargs = {
                **kwargs,
                "messages": [
                    {key: value for key, value in message.items() if key not in internal_fields}
                    for message in kwargs["messages"]
                ],
            }
        # Antigravity's non-streaming gpt-oss endpoint rejects an upstream-added
        # stream_options field (reproduced with CLIProxyAPI v7.2.149). Only this
        # confirmed route uses SSE; callers still receive a complete response.
        if not self._uses_buffered_stream():
            return await client.chat.completions.create(**kwargs)

        stream_kwargs = {**kwargs, "stream": True, "stream_options": {"include_usage": True}}
        async with await client.chat.completions.create(**stream_kwargs) as raw_stream:
            return await collect_completion(raw_stream)

    def _format_messages(self, messages: List[Message], *, supports_names=True) -> List[Dict[str, Any]]:
        formatted = []
        for msg in messages:
            msg_dict = {"role": msg.role}
            if hasattr(msg, "reasoning_details") and msg.reasoning_details:
                msg_dict["reasoning_details"] = msg.reasoning_details
            text = msg.content
            if msg.name:
                if not supports_names:
                    if msg.role == "user" and not (text or "").startswith("【发言人："):
                        text = f"【发言人：{msg.name}】\n{text or ''}"
                elif re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", msg.name):
                    msg_dict["name"] = msg.name
                else:
                    name_hash = hashlib.md5(msg.name.encode("utf-8")).hexdigest()[:8]
                    msg_dict["name"] = f"user_{name_hash}"
                    if msg.role == "user" and msg.name not in text:
                        text = f"【发言人：{msg.name}】\n{text}"
            if msg.images:
                content = ([{"type": "text", "text": text}] if text else [])
                for img in msg.images:
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": image_data_url(img)},
                    })
                msg_dict["content"] = content
            else:
                msg_dict["content"] = text
            formatted.append(msg_dict)
        return formatted

    def prepare_request(
        self,
        messages: List[Message],
        extra_body: Optional[Dict[str, Any]] = None,
        tools_enabled: bool = False,
        required_tool: Optional[str] = None,
        media_followup: bool = True,
    ):
        from .tools import get_chat_tools

        formatted = self._format_messages(messages)

        supports_tools = tools_enabled and model_supports_tools(self.model_name)
        if required_tool and not supports_tools:
            raise RuntimeError(
                f"模型 {self.model_name} 不支持 required_tool={required_tool}"
            )
        selected_tools = get_chat_tools(required_tool) if supports_tools else []
        # Tool-free callers own their output contract. Only the execution
        # planner needs the tool guide in its reusable system prefix.
        if supports_tools:
            for message in formatted:
                if message.get("role") == "system" and isinstance(message.get("content"), str):
                    message["content"] += get_tool_usage_prompt(
                        required_tool or "", media_followup=media_followup,
                    )
                    break

        kwargs: Dict[str, Any] = {
            "model": self.model_id,
            "messages": formatted,
            "stream": False,
            "temperature": config.model_temperature,
            "top_p": config.model_top_p,
            "frequency_penalty": config.model_frequency_penalty,
            "presence_penalty": config.model_presence_penalty,
            "max_tokens": config.model_max_tokens,
        }

        if self._provider == "tencentmaas" and self.model_id.lower() == "kimi-k3":
            # Kimi K3 的采样参数是固定值，官方建议不要显式传入；输出上限
            # 也使用 max_completion_tokens，而不是兼容模型常用的 max_tokens。
            for fixed_param in (
                "temperature",
                "top_p",
                "frequency_penalty",
                "presence_penalty",
            ):
                kwargs.pop(fixed_param, None)
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")

        if self._provider == "google":
            kwargs.pop("frequency_penalty", None)
            kwargs.pop("presence_penalty", None)

        if supports_tools:
            kwargs["tools"] = selected_tools
            # NVIDIA NIM 要求 tools 与 tool_choice 配套传入。
            if self._provider == "nvidia":
                kwargs["tool_choice"] = "auto"

        merged_extra: Dict[str, Any] = {}
        if self.default_extra_body:
            merged_extra.update(self.default_extra_body)
        if extra_body:
            merged_extra.update(extra_body)
        request_timeout = merged_extra.pop(REQUEST_TIMEOUT_EXTRA_KEY, None)
        request_max_retries = merged_extra.pop(REQUEST_MAX_RETRIES_EXTRA_KEY, None)
        merged_extra.pop(OUTPUT_SCHEMA_EXTRA_KEY, None)
        if merged_extra:
            kwargs["extra_body"] = merged_extra

        client = self.client
        request_options: Dict[str, Any] = {}
        if request_timeout is not None:
            request_options["timeout"] = max(1.0, float(request_timeout))
            kwargs["timeout"] = request_options["timeout"]
        if request_max_retries is not None:
            request_options["max_retries"] = 0
        if request_options:
            client = self.client.with_options(**request_options)
        kwargs = normalize_chat_kwargs(self._provider, self.model_id, kwargs)
        return client, kwargs, formatted, supports_tools, selected_tools

    async def chat(self, messages, extra_body=None, tools_enabled=False,
                   required_tool=None, media_followup=True) -> str:
        from .agent_runner import AgentRunner, current_run
        active = current_run.get() if tools_enabled else None
        runner = active or AgentRunner(current_session_id.get() or "_unknown_")
        token = current_run.set(runner) if tools_enabled and active is None else None
        completed=False
        try:
            if token is not None:
                await runner.start(messages)
            response=await runner.run(self,messages,extra_body,tools_enabled,required_tool,media_followup)
            completed=True
            return response
        finally:
            if token is not None:
                try:
                    await runner.finish("complete" if completed else "interrupted")
                finally:
                    current_run.reset(token)

    async def chat_with_images(
        self,
        messages: List[Message],
        images: List[str],
        extra_body: Optional[Dict[str, Any]] = None,
        tools_enabled: bool = False,
        required_tool: Optional[str] = None,
        media_followup: bool = True,
    ) -> str:
        if messages and messages[-1].role == "user":
            messages = [*messages[:-1], Message(
                **{**messages[-1].__dict__, "images": list(images)},
            )]
        return await self.chat(
            messages,
            extra_body=extra_body,
            tools_enabled=tools_enabled,
            required_tool=required_tool,
            media_followup=media_followup,
        )


class VolcAdapter(OpenAICompatibleAdapter):
    """火山引擎豆包适配器，重写 _format_messages 以适配多模态消息顺序。"""

    def _format_messages(self, messages: List[Message]) -> List[Dict[str, Any]]:
        formatted = []
        for msg in messages:
            if msg.images:
                content = []
                for img in msg.images:
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": image_data_url(img)},
                    })
                if msg.content:
                    content.append({"type": "text", "text": msg.content})
                formatted.append({"role": msg.role, "content": content})
            else:
                formatted.append({"role": msg.role, "content": msg.content})
        return formatted


class ClaudeAdapter(ModelAdapter):
    """Claude (Anthropic 原生协议) 适配器"""

    def __init__(
        self,
        model_name: str,
        api_key: str,
        base_url: str,
        model_id: str,
        proxy_url: Optional[str] = None,
    ):
        super().__init__(model_name)
        self.api_key = api_key
        self.base_url = (base_url or "").rstrip("/").removesuffix("/v1")
        self.messages_url = f"{self.base_url}/v1/messages"
        self.model_id = model_id
        self.proxy_url = proxy_url
        self._provider = "anthropic"
        # ModelManager reuses this adapter for the configured endpoint and model.
        self._output_config_unsupported = False

    def _uses_buffered_stream(self):
        return False

    def prepare_request(self, messages, extra_body=None, tools_enabled=False,
                        required_tool=None, media_followup=True):
        from .tools import get_chat_tools

        merged_extra = dict(extra_body or {})
        request_timeout = merged_extra.pop(REQUEST_TIMEOUT_EXTRA_KEY, None)
        merged_extra.pop(REQUEST_MAX_RETRIES_EXTRA_KEY, None)
        output_schema = merged_extra.pop(OUTPUT_SCHEMA_EXTRA_KEY, None)
        if "tools" in merged_extra:
            raise RuntimeError("Anthropic tools 由 AgentRunner 管理，不接受 extra_body.tools")
        supports_tools = bool(tools_enabled and model_supports_tools(self.model_name))
        if required_tool and not supports_tools:
            raise RuntimeError(f"模型 {self.model_name} 不支持 required_tool={required_tool}")
        if required_tool and not model_supports_forced_tools(self.model_name, merged_extra):
            raise RuntimeError(f"模型 {self.model_name} 不支持强制 Anthropic tool_choice")
        selected_tools = get_chat_tools(required_tool) if supports_tools else []
        formatted = OpenAICompatibleAdapter._format_messages(self, messages, supports_names=False)
        for message in formatted:
            if message.get("role") == "system" and isinstance(message.get("content"), str) and supports_tools:
                message["content"] += get_tool_usage_prompt(required_tool or "", media_followup=media_followup)
                break

        kwargs = dict(merged_extra)
        if output_schema is not None or "output_config" in kwargs:
            kwargs["output_config"] = self._normalize_output_config(kwargs.get("output_config", {}), output_schema)
        system_parts = []
        for message in formatted:
            if message.get("role") != "system":
                continue
            content = message.get("content") or ""
            if isinstance(content, list):
                system_parts.extend(part.get("text", "") for part in content
                                    if part.get("type") == "text" and part.get("text"))
            elif content:
                system_parts.append(content)
        kwargs.update({"model": self.model_id, "messages": formatted,
                       "system": "\n\n".join(system_parts),
                       "max_tokens": merged_extra.get("max_tokens", config.model_max_tokens)})
        if supports_tools:
            kwargs["tools"] = selected_tools
            kwargs.setdefault("tool_choice", {"type": "auto"})
        choice = kwargs.pop("tool_choice", None)
        if choice is not None:
            choice = self._anthropic_tool_choice(choice)
            forced = choice.get("type") in {"any", "tool"}
            if forced and not supports_tools:
                raise RuntimeError("tools_enabled=False 时不允许强制 tool_choice")
            if choice and choice.get("type") in {"any", "tool"}:
                if not model_supports_forced_tools(self.model_name, kwargs):
                    raise RuntimeError(f"模型 {self.model_name} 不支持强制 Anthropic tool_choice")
            if choice and supports_tools:
                kwargs["tool_choice"] = choice
        timeout = max(1.0, float(request_timeout)) if request_timeout is not None else max(1.0, float(config.llm_request_timeout))
        kwargs["timeout"] = timeout
        return None, kwargs, formatted, supports_tools, selected_tools

    @staticmethod
    def _normalize_json_schema(schema):
        # Remove validation constraints outside the common Anthropic grammar subset.
        constraints = {
            "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
            "minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties",
            "uniqueItems", "pattern", "format", "default", "examples",
        }
        schema_maps = {"properties", "$defs", "definitions"}
        schema_lists = {"anyOf", "allOf"}
        keywords = schema_maps | schema_lists | {
            "type", "title", "description", "enum", "const", "required",
            "additionalProperties", "items", "$ref", "$schema",
        }

        def visit(node):
            if not isinstance(node, dict):
                raise ValueError("Anthropic output_config.format.schema 的节点必须是对象")
            if unknown := node.keys() - keywords - constraints:
                raise ValueError(f"Anthropic JSON Schema 不支持关键字 {', '.join(sorted(unknown))}")
            result = {key: value for key, value in node.items() if key not in constraints}
            for key in schema_maps & node.keys():
                if not isinstance(node[key], dict):
                    raise ValueError(f"Anthropic JSON Schema 的 {key} 必须是对象")
                result[key] = {name: visit(child) for name, child in node[key].items()}
            for key in schema_lists & node.keys():
                if not isinstance(node[key], list) or not node[key]:
                    raise ValueError(f"Anthropic JSON Schema 的 {key} 必须是非空数组")
                result[key] = [visit(child) for child in node[key]]
            if "items" in node:
                result["items"] = visit(node["items"])
            schema_type = result.get("type")
            if ("properties" in result or schema_type == "object"
                    or isinstance(schema_type, list) and "object" in schema_type):
                result["additionalProperties"] = False
            return result

        normalized = visit(schema)
        if normalized.get("type") != "object":
            raise ValueError("Anthropic output_config.format.schema 顶层必须是 object")
        return normalized

    @classmethod
    def _normalize_output_config(cls, output_config, schema):
        if not isinstance(output_config, dict):
            raise ValueError("Anthropic output_config 必须是对象")
        normalized = dict(output_config)
        if schema is not None:
            normalized.setdefault("format", {"type": "json_schema", "schema": schema})
        output_format = normalized.get("format")
        if isinstance(output_format, dict) and output_format.get("type") == "json_schema":
            normalized["format"] = {
                **output_format, "schema": cls._normalize_json_schema(output_format.get("schema")),
            }
        return normalized

    @staticmethod
    def _output_config_unsupported_response(response):
        # Require a field-specific error. For example, "unknown field tools"
        # and validation errors inside a supported schema must propagate.
        field = r"""(?:\boutput_config(?:\.format)?\b(?![.\[])|\bjson_schema\b|["'\x60]format["'\x60])"""
        bare_format = r"\bformat\b(?![.\[])"
        rejection = (
            r"(?:extra inputs? (?:are |is )?not permitted|extra fields? (?:are |is )?not permitted|"
            r"unknown(?: (?:field|parameter|key|argument))?|"
            r"unrecognized(?: (?:request )?(?:field|parameter|key|argument)(?: supplied)?)?|"
            r"unsupported(?: (?:field|parameter|key|argument))?|not (?:supported|recognized|allowed|permitted)|"
            r"unexpected (?:field|parameter|key|argument)|not (?:yet )?implemented)"
        )
        boundary = r"""[\s"'\x60:]*"""
        messages = [response.text]
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                messages.append(error.get("message"))
            else:
                messages.append(error)
            messages.extend((body.get("message"), body.get("detail")))
        for message in messages:
            if not isinstance(message, str):
                continue
            if re.search(
                rf"(?:{field}|^\s*{bare_format}){boundary}(?:(?:is|are)\s+)?{rejection}\b|"
                rf"\b{rejection}{boundary}(?:{field}|{bare_format})",
                message, re.IGNORECASE,
            ):
                return True
        # Pydantic/FastAPI often reports the field and message in separate keys.
        detail = body.get("detail") if isinstance(body, dict) else None
        return isinstance(detail, list) and any(
            isinstance(item, dict) and item.get("type") in {"extra_forbidden", "value_error.extra"}
            and isinstance(item.get("loc"), list)
            and item["loc"][-2:] in (["body", "output_config"], ["output_config", "format"])
            for item in detail
        )

    @staticmethod
    def _anthropic_tool_choice(choice):
        if isinstance(choice, str):
            aliases = {"auto": "auto", "none": "none", "required": "any"}
            if choice not in aliases:
                raise ValueError(f"不支持的 tool_choice: {choice}")
            return {"type": aliases[choice]}
        if not isinstance(choice, dict):
            raise ValueError("tool_choice 必须是字符串或对象")
        kind = choice.get("type")
        if kind in {"auto", "none", "any"}:
            normalized = {"type": kind}
            if kind != "none" and isinstance(choice.get("disable_parallel_tool_use"), bool):
                normalized["disable_parallel_tool_use"] = choice["disable_parallel_tool_use"]
            return normalized
        if kind == "tool" and choice.get("name"):
            normalized = {"type": "tool", "name": choice["name"]}
            if isinstance(choice.get("disable_parallel_tool_use"), bool):
                normalized["disable_parallel_tool_use"] = choice["disable_parallel_tool_use"]
            return normalized
        function = choice.get("function")
        if isinstance(function, dict) and function.get("name"):
            normalized = {"type": "tool", "name": function["name"]}
            if isinstance(choice.get("disable_parallel_tool_use"), bool):
                normalized["disable_parallel_tool_use"] = choice["disable_parallel_tool_use"]
            return normalized
        raise ValueError(f"无效的 Anthropic tool_choice: {choice!r}")

    @staticmethod
    def _system_prompt(messages):
        system_parts = []
        for message in messages:
            if message.get("role") != "system":
                continue
            content = message.get("content") or ""
            if isinstance(content, list):
                system_parts.extend(part.get("text", "") for part in content
                                    if part.get("type") == "text" and part.get("text"))
            elif content:
                system_parts.append(content)
        return "\n\n".join(system_parts)

    def _anthropic_messages(self, messages, system, tools):
        chat_messages = []
        message_index = 0
        while message_index < len(messages):
            message = messages[message_index]
            if message.get("role") == "system":
                message_index += 1
                continue
            role = message["role"]
            if role == "tool":
                result_blocks = []
                while message_index < len(messages) and messages[message_index].get("role") == "tool":
                    tool_message = messages[message_index]
                    block = {"type": "tool_result", "tool_use_id": tool_message["tool_call_id"],
                             "content": tool_message.get("content", "")}
                    if tool_message.get("_is_error") or tool_message.get("is_error"):
                        block["is_error"] = True
                    result_blocks.append(block)
                    message_index += 1
                chat_messages.append({"role": "user", "content": result_blocks})
                continue
            if role == "assistant" and message.get("_anthropic_content"):
                blocks = message["_anthropic_content"]
                prefix = self._prefix_digest(system, chat_messages, tools)
                if message.get("_anthropic_prefix") != prefix:
                    blocks = [block for block in blocks if block.get("type") not in {"thinking", "redacted_thinking"}]
                chat_messages.append({"role": "assistant", "content": blocks})
                message_index += 1
                continue
            content = []
            text = message.get("content") or ""
            if isinstance(text, list):
                for part in text:
                    if part.get("type") == "text" and part.get("text"):
                        content.append({"type": "text", "text": part["text"]})
                    elif part.get("type") == "image_url":
                        data_url = part["image_url"]["url"]
                        header, encoded = data_url.split(",", 1)
                        media_type = header.split(";", 1)[0].split(":", 1)[1]
                        content.append({"type": "image", "source": {
                            "type": "base64", "media_type": media_type, "data": encoded,
                        }})
            elif text:
                content.append({"type": "text", "text": text})
            if role == "assistant":
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    raw_arguments = function.get("arguments")
                    try:
                        arguments = json.loads(raw_arguments)
                    except (TypeError, ValueError) as error:
                        raise RuntimeError("跨 provider 工具历史包含无效 JSON 参数") from error
                    if not isinstance(arguments, dict):
                        raise RuntimeError("跨 provider 工具历史参数必须是 JSON 对象")
                    content.append({"type": "tool_use", "id": call.get("id"),
                                    "name": function.get("name"), "input": arguments})
            for image in message.get("images") or []:
                data_url = image_data_url(image)
                header, encoded = data_url.split(",", 1)
                media_type = header.split(";", 1)[0].split(":", 1)[1]
                content.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": encoded}})
            chat_messages.append({"role": role, "content": content or ""})
            message_index += 1
        return chat_messages

    @staticmethod
    def _prefix_digest(system, messages, tools=None):
        return hashlib.sha256(json.dumps([system, messages, tools or []], sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    async def _create_completion(self, client, kwargs):
        source_messages = kwargs.get("messages", [])
        system = self._system_prompt(source_messages)
        payload = {key: value for key, value in kwargs.items()
                   if key not in {"messages", "system", "tools", "tool_choice", "timeout", OUTPUT_SCHEMA_EXTRA_KEY}}
        payload["model"] = kwargs.get("model", self.model_id)
        payload["max_tokens"] = kwargs.get("max_tokens", config.model_max_tokens)
        tools = [{"name": tool["function"]["name"],
                  "description": tool["function"].get("description", ""),
                  "input_schema": tool["function"].get("parameters", {"type": "object", "properties": {}})}
                 for tool in kwargs.get("tools", [])]
        payload["messages"] = self._anthropic_messages(source_messages, system, tools)
        if system:
            payload["system"] = system
        if kwargs.get("tools"):
            payload["tools"] = tools
        choice = kwargs.get("tool_choice")
        requested_tool_choice = self._anthropic_tool_choice(choice) if choice else None
        if choice:
            if requested_tool_choice.get("type") in {"any", "tool"} and (payload.get("output_config") or {}).get("format"):
                raise RuntimeError("Anthropic output_config.format 不允许强制 tool_choice")
            if requested_tool_choice.get("type") in {"any", "tool"} and not model_supports_forced_tools(self.model_name, payload):
                raise RuntimeError(f"模型 {self.model_name} 不支持强制 Anthropic tool_choice")
            if requested_tool_choice.get("type") in {"any", "tool"} and not payload.get("tools"):
                raise RuntimeError("强制 tool_choice 需要在同一请求中启用 tools")
            if payload.get("tools"):
                payload["tool_choice"] = requested_tool_choice
        request_prefix = self._prefix_digest(system, payload["messages"], tools)
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
        if self._output_config_unsupported:
            payload.pop("output_config", None)
        async with httpx.AsyncClient(proxy=self.proxy_url, timeout=kwargs.get("timeout")) as http:
            response = await http.post(self.messages_url, headers=headers,
                                       json=payload, timeout=kwargs.get("timeout"))
            if (
                "output_config" in payload
                and response.status_code == 400
                and self._output_config_unsupported_response(response)
            ):
                general_logger.warning(
                    f"[anthropic] endpoint 不支持 output_config，降级重试 model={self.model_id}"
                )
                self._output_config_unsupported = True
                retry_payload = {key: value for key, value in payload.items() if key != "output_config"}
                response = await http.post(self.messages_url, headers=headers,
                                           json=retry_payload, timeout=kwargs.get("timeout"))
        if not response.is_success:
            raise ResponseError.from_http(response, prefix="Anthropic ")
        data = response.json()
        blocks = data.get("content") or []
        text = "\n".join(block["text"] for block in blocks
                          if block.get("type") in (None, "text") and block.get("text"))
        tool_blocks = [block for block in blocks if block.get("type") == "tool_use"]
        call_ids = set()
        for block in tool_blocks:
            if not isinstance(block.get("input"), dict):
                raise RuntimeError("Anthropic tool_use.input 必须是对象")
            call_id, name = block.get("id"), block.get("name")
            if not isinstance(call_id, str) or not call_id.strip():
                raise RuntimeError("Anthropic tool_use.id 必须是非空字符串")
            if not isinstance(name, str) or not name.strip():
                raise RuntimeError("Anthropic tool_use.name 必须是非空字符串")
            if call_id in call_ids:
                raise RuntimeError(f"Anthropic 响应包含重复 tool_use.id: {call_id}")
            call_ids.add(call_id)
        stop_reason = data.get("stop_reason")
        if tool_blocks and stop_reason != "tool_use":
            raise RuntimeError(f"Anthropic 返回 tool_use 但 stop_reason={stop_reason!r}")
        if tool_blocks and requested_tool_choice and requested_tool_choice.get("type") == "none":
            raise RuntimeError("Anthropic 在 tool_choice=none 时返回了 tool_use")
        calls = [SimpleNamespace(
            id=block["id"], type="function",
            function=SimpleNamespace(name=block["name"], arguments=json.dumps(block["input"], ensure_ascii=False)),
        ) for block in tool_blocks]
        if not text.strip() and not calls:
            raise RuntimeError("Anthropic 返回了纯 thinking 或空 content")
        if stop_reason == "pause_turn":
            raise RuntimeError("Anthropic pause_turn 表示回合尚未完成，拒绝作为正常答复返回")
        finish_reason = {
            "max_tokens": "length",
            "model_context_window_exceeded": "length",
            "server_timeout": "length",
            "refusal": "content_filter",
            "schema_enforcement_failed": "content_filter",
        }.get(stop_reason, "tool_calls" if calls else "stop")
        message = SimpleNamespace(content=text or None, tool_calls=calls or None,
                                  reasoning_details=None, role="assistant")
        def model_dump(exclude_none=True):
            result = {"role": "assistant", "content": text or None, "tool_calls": [
                {"id": call.id, "type": "function", "function": {"name": call.function.name,
                 "arguments": call.function.arguments}} for call in calls] or None,
                "_anthropic_content": blocks,
                "_anthropic_prefix": request_prefix,
            }
            return {key: value for key, value in result.items() if value is not None} if exclude_none else result
        message.model_dump = model_dump
        usage = native_usage(data.get("usage"), anthropic=True)
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)], usage=usage)

    async def chat(
        self,
        messages: List[Message],
        extra_body: Optional[Dict[str, Any]] = None,
        tools_enabled: bool = False,
        required_tool: Optional[str] = None,
        media_followup: bool = True,
    ) -> str:
        from .agent_runner import AgentRunner, current_run
        active = current_run.get() if tools_enabled else None
        runner = active or AgentRunner(current_session_id.get() or "_unknown_")
        token = current_run.set(runner) if tools_enabled and active is None else None
        completed = False
        try:
            if token is not None:
                await runner.start(messages)
            response = await runner.run(self, messages, extra_body, tools_enabled, required_tool, media_followup)
            completed = True
            return response
        finally:
            if token is not None:
                try:
                    await runner.finish("complete" if completed else "interrupted")
                finally:
                    current_run.reset(token)

    async def chat_with_images(
        self,
        messages: List[Message],
        images: List[str],
        extra_body: Optional[Dict[str, Any]] = None,
        tools_enabled: bool = False,
        required_tool: Optional[str] = None,
        media_followup: bool = True,
    ) -> str:
        if messages and messages[-1].role == "user":
            messages = [*messages[:-1], Message(**{**messages[-1].__dict__, "images": list(images)})]
        return await self.chat(
            messages,
            extra_body=extra_body,
            tools_enabled=tools_enabled,
            required_tool=required_tool,
            media_followup=media_followup,
        )
