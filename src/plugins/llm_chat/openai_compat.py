"""Official OpenAI wire rules. Compatible gateways keep their own protocols."""

import re
from types import SimpleNamespace

from openai.types.chat import ChatCompletionMessage

_REASONING_MODEL = re.compile(r"^(?:gpt-[56]|o[1-9]\d*)(?:[.-]|$)", re.IGNORECASE)
_SAMPLING = ("temperature", "top_p", "frequency_penalty", "presence_penalty")


def normalize_chat_kwargs(provider: str, model_id: str, kwargs: dict) -> dict:
    """Keep the configured completion budget without sending legacy sampling knobs."""
    if provider != "openai" or not _REASONING_MODEL.match(model_id):
        return kwargs

    request = dict(kwargs)
    # The SDK merges extra_body last. Don't let an old override put max_tokens
    # back on the wire or send both limits together.
    extra = dict(request.pop("extra_body", None) or {})
    for options in (request, extra):
        for key in _SAMPLING:
            options.pop(key, None)
        if "max_tokens" in options:
            options.setdefault("max_completion_tokens", options.pop("max_tokens"))
    if "max_completion_tokens" in extra:
        request["max_completion_tokens"] = extra.pop("max_completion_tokens")
    if extra:
        request["extra_body"] = extra
    return request


def chat_wire_message(message: dict) -> dict:
    """Serialize a turn without mutating the agent's cross-provider transcript."""
    role = message["role"]
    internal_fields = {"_anthropic_content", "_anthropic_prefix", "_is_error", "is_error",
                       "reasoning_content", "annotations", "extra_content"}
    if role == "tool":
        # The runner uses name internally to track read tools and budgets.
        return {k: message[k] for k in ("role", "tool_call_id", "content") if k in message}
    if role != "assistant":
        return {k: v for k, v in message.items() if k not in internal_fields and k != "reasoning_details"}

    # Assistant responses can contain annotations and provider-specific
    # reasoning/signature fields that aren't part of a Chat input message.
    wire = {k: message[k] for k in ("role", "content", "name", "refusal") if k in message}
    if message.get("tool_calls"):
        wire["tool_calls"] = [
            {
                "id": call["id"],
                "type": "function",
                "function": {k: call["function"][k] for k in ("name", "arguments")},
            }
            for call in message["tool_calls"]
        ]
    return wire


def requires_responses(model_id: str, kwargs: dict) -> bool:
    """Keep the tool-free closing step on Responses when it includes tool outputs."""
    return bool(_REASONING_MODEL.match(model_id)) and (
        bool(kwargs.get("tools")) or any(
            m.get("tool_calls") or m["role"] == "tool" for m in kwargs["messages"]
        )
    )


def _input_items(messages):
    for message in messages:
        role = message["role"]
        if role == "assistant" and message.get("_responses_items"):
            # Stateless follow-up, including encrypted reasoning and message phase.
            yield from message["_responses_items"]
            continue
        content = message.get("content")
        if role == "tool":
            yield {"type": "function_call_output", "call_id": message["tool_call_id"], "output": content}
            continue
        # Responses has no Chat message.name; keep the speaker in group context.
        name = message.get("name")
        if role == "user" and name:
            prefix = f"【发言人：{name}】\n"
            if isinstance(content, str) and not content.startswith("【发言人："):
                content = prefix + content
            elif isinstance(content, list) and not any(
                part.get("text", "").startswith("【发言人：") for part in content
            ):
                content = [{"type": "text", "text": prefix}, *content]
        if isinstance(content, list):
            content = [
                {"type": "input_image", "image_url": part["image_url"]["url"]}
                if part["type"] == "image_url" else {"type": "input_text", "text": part["text"]}
                for part in content
            ]
        if content:
            yield {"role": role, "content": content}
        # A fallback may start with calls already executed on a different provider.
        for call in message.get("tool_calls") or ():
            fn = call["function"]
            yield {"type": "function_call", "call_id": call["id"],
                   "name": fn["name"], "arguments": fn["arguments"]}


async def tool_completion(client, kwargs: dict):
    """Bridge the runner's function loop to stateless Responses for reasoning models."""
    request = {
        "model": kwargs["model"], "store": False,
        "input": list(_input_items(kwargs["messages"])),
        "max_output_tokens": kwargs["max_completion_tokens"],
        "include": ["reasoning.encrypted_content"],
    }
    if "timeout" in kwargs:
        request["timeout"] = kwargs["timeout"]
    if kwargs.get("tools"):
        request["tools"] = [
            {"type": "function", "strict": False, **tool["function"]} for tool in kwargs["tools"]
        ]
        choice = kwargs.get("tool_choice")
        if choice:
            request["tool_choice"] = (
                {"type": "function", "name": choice["function"]["name"]} if isinstance(choice, dict) else choice
            )
    effort = (kwargs.get("extra_body") or {}).get("reasoning_effort")
    if effort:
        request["reasoning"] = {"effort": effort}
    response = await client.responses.create(**request)
    if response.status != "completed":
        status = response.status if response.status in ("failed", "incomplete", "cancelled", "queued", "in_progress") else "unknown"
        raise RuntimeError(f"OpenAI Responses 未正常完成 (status={status})")

    texts, calls, replay = [], [], []
    for item in response.output:
        if getattr(item, "status", None) not in (None, "completed"):
            raise RuntimeError("OpenAI Responses 返回未完成的输出项")
        if item.type == "function_call":
            if not item.call_id or not item.name:
                raise RuntimeError("OpenAI Responses 工具调用缺少标识")
            calls.append({"id": item.call_id, "type": "function",
                          "function": {"name": item.name, "arguments": item.arguments}})
        elif item.type == "message" and getattr(item, "phase", None) != "commentary":
            for part in item.content:
                if part.type == "output_text":
                    texts.append(part.text)
                elif part.type == "refusal":
                    texts.append(part.refusal)
        if item.type in ("message", "reasoning", "function_call"):
            replay.append(item.model_dump(mode="json", exclude_none=True))

    usage = response.usage
    message = ChatCompletionMessage(role="assistant", content="\n".join(texts) or None, tool_calls=calls or None)
    return SimpleNamespace(
        model=response.model,
        choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if calls else "stop")],
        responses_items=replay if calls else None,
        usage={
            "prompt_tokens": usage.input_tokens, "prompt_tokens_details": usage.input_tokens_details,
            "completion_tokens": usage.output_tokens, "total_tokens": usage.total_tokens,
        } if usage else None,
    )
