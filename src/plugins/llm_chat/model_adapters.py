"""Provider wire protocols and request formatting, independent of model routing."""
from abc import ABC, abstractmethod
from dataclasses import replace
import hashlib
import re
from typing import Any, Dict, List, Optional

import httpx
from openai import AsyncOpenAI

from . import anthropic_compat as anthropic
from .config import config, get_tool_usage_prompt
from .image_references import image_data_url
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
    def prepare_request(self, messages, extra_body=None, tools_enabled=False, required_tool=None, media_followup=True):
        """Prepare mutable runner state. Wire conversion happens at each step."""

    @abstractmethod
    async def _create_completion(self, client, kwargs):
        """Issue one request and expose its text, calls and usage to the runner."""

    def _uses_buffered_stream(self):
        return False

    def _format_messages(self, messages: List[Message], *, supports_names=True) -> List[Dict[str, Any]]:
        formatted = []
        for msg in messages:
            msg_dict = {"role": msg.role}
            if hasattr(msg, "reasoning_details") and msg.reasoning_details:
                msg_dict["reasoning_details"] = msg.reasoning_details
            text = msg.content
            if msg.name:
                if not supports_names:
                    if msg.role == "user" and not (text or "").startswith(f"【发言人：{msg.name}】"):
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

    def _prepare_turn(self, messages, tools_enabled, required_tool, media_followup):
        from .tools import get_chat_tools

        formatted = self._format_messages(messages)
        supports_tools = tools_enabled and model_supports_tools(self.model_name)
        if required_tool and not supports_tools:
            raise RuntimeError(f"模型 {self.model_name} 不支持 required_tool={required_tool}")
        tools = get_chat_tools(required_tool) if supports_tools else []
        if supports_tools:
            for message in formatted:
                if message["role"] == "system" and isinstance(message.get("content"), str):
                    message["content"] += get_tool_usage_prompt(required_tool or "", media_followup=media_followup)
                    break
        return formatted, supports_tools, tools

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
            messages = [*messages[:-1], replace(messages[-1], images=list(images))]
        return await self.chat(
            messages,
            extra_body=extra_body,
            tools_enabled=tools_enabled,
            required_tool=required_tool,
            media_followup=media_followup,
        )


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

    def prepare_request(
        self,
        messages: List[Message],
        extra_body: Optional[Dict[str, Any]] = None,
        tools_enabled: bool = False,
        required_tool: Optional[str] = None,
        media_followup: bool = True,
    ):
        formatted, supports_tools, selected_tools = self._prepare_turn(
            messages, tools_enabled, required_tool, media_followup,
        )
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

    def _format_messages(self, messages):
        return super()._format_messages(messages, supports_names=False)

    def prepare_request(self, messages, extra_body=None, tools_enabled=False,
                        required_tool=None, media_followup=True):
        merged_extra = dict(extra_body or {})
        request_timeout = merged_extra.pop(REQUEST_TIMEOUT_EXTRA_KEY, None)
        merged_extra.pop(REQUEST_MAX_RETRIES_EXTRA_KEY, None)
        output_schema = merged_extra.pop(OUTPUT_SCHEMA_EXTRA_KEY, None)
        if "tools" in merged_extra:
            raise RuntimeError("Anthropic tools 由 AgentRunner 管理，不接受 extra_body.tools")
        formatted, supports_tools, selected_tools = self._prepare_turn(
            messages, tools_enabled, required_tool, media_followup,
        )
        if required_tool and not model_supports_forced_tools(self.model_name, merged_extra):
            raise RuntimeError(f"模型 {self.model_name} 不支持强制 Anthropic tool_choice")
        kwargs = merged_extra
        if output_schema is not None or "output_config" in kwargs:
            kwargs["output_config"] = anthropic.output_config(kwargs.get("output_config", {}), output_schema)
        kwargs.update(model=self.model_id, messages=formatted, system=anthropic.system_prompt(formatted))
        kwargs.setdefault("max_tokens", config.model_max_tokens)
        if supports_tools:
            kwargs["tools"] = selected_tools
            kwargs.setdefault("tool_choice", {"type": "auto"})
        choice = kwargs.pop("tool_choice", None)
        if choice is not None:
            choice = anthropic.tool_choice(choice)
            forced = choice.get("type") in {"any", "tool"}
            if forced and not supports_tools:
                raise RuntimeError("tools_enabled=False 时不允许强制 tool_choice")
            if forced and not model_supports_forced_tools(self.model_name, kwargs):
                raise RuntimeError(f"模型 {self.model_name} 不支持强制 Anthropic tool_choice")
            if supports_tools:
                kwargs["tool_choice"] = choice
        timeout = config.llm_request_timeout if request_timeout is None else request_timeout
        kwargs["timeout"] = max(1.0, float(timeout))
        return None, kwargs, formatted, supports_tools, selected_tools

    async def _create_completion(self, client, kwargs):
        payload = anthropic.request_body(kwargs, self.model_name, self.model_id, config.model_max_tokens)
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
        if self._output_config_unsupported:
            payload.pop("output_config", None)
        async with httpx.AsyncClient(proxy=self.proxy_url, timeout=kwargs.get("timeout")) as http:
            response = await http.post(self.messages_url, headers=headers,
                                       json=payload, timeout=kwargs.get("timeout"))
            if (
                "output_config" in payload
                and response.status_code == 400
                and anthropic.unsupported_output_config(response)
            ):
                general_logger.warning(
                    f"[anthropic] endpoint 不支持 output_config，降级重试 model={self.model_id}"
                )
                retry_payload = {key: value for key, value in payload.items() if key != "output_config"}
                response = await http.post(self.messages_url, headers=headers,
                                           json=retry_payload, timeout=kwargs.get("timeout"))
                # A failed retry doesn't establish a compatibility limitation.
                if response.is_success:
                    self._output_config_unsupported = True
        if not response.is_success:
            raise ResponseError.from_http(response, prefix="Anthropic ")
        return anthropic.completion(response.json(), payload)
