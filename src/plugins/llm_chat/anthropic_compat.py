"""Translate native Anthropic Messages at the edge of the shared tool loop."""
import hashlib
import json
import re
from types import SimpleNamespace

from openai.types.chat import ChatCompletionMessage

from .image_references import image_data_url
from .llm_logger import native_usage
from .model_types import OUTPUT_SCHEMA_EXTRA_KEY
from .providers import model_supports_forced_tools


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


def output_config(output_config, schema):
    if not isinstance(output_config, dict):
        raise ValueError("Anthropic output_config 必须是对象")
    normalized = dict(output_config)
    if schema is not None:
        normalized.setdefault("format", {"type": "json_schema", "schema": schema})
    output_format = normalized.get("format")
    if isinstance(output_format, dict) and output_format.get("type") == "json_schema":
        normalized["format"] = {
            **output_format, "schema": _normalize_json_schema(output_format.get("schema")),
        }
    return normalized


def unsupported_output_config(response):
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


def tool_choice(choice):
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


def system_prompt(messages):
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


def _tool_error(message):
    if message.get("_is_error") or message.get("is_error"):
        return True
    try:
        result = json.loads(message.get("content", ""))
    except (TypeError, ValueError):
        return False
    return isinstance(result, dict) and result.get("status") in (
        "invalid_arguments", "unavailable", "error", "failed", "failure",
    )


def wire_messages(messages, system, tools):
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
                if _tool_error(tool_message):
                    block["is_error"] = True
                result_blocks.append(block)
                message_index += 1
            chat_messages.append({"role": "user", "content": result_blocks})
            continue
        if role == "assistant" and message.get("_anthropic_content"):
            blocks = message["_anthropic_content"]
            prefix = prefix_digest(system, chat_messages, tools)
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


def prefix_digest(system, messages, tools=None):
    serialized = json.dumps([system, messages, tools or []], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


def request_body(kwargs, model_name, model_id, max_tokens):
    """Build the actual request after the runner has narrowed the available tools."""
    source_messages = kwargs.get("messages", [])
    system = system_prompt(source_messages)
    payload = {key: value for key, value in kwargs.items()
               if key not in {"messages", "system", "tools", "tool_choice", "timeout", OUTPUT_SCHEMA_EXTRA_KEY}}
    payload["model"] = kwargs.get("model", model_id)
    payload["max_tokens"] = kwargs.get("max_tokens", max_tokens)
    tools = [{"name": tool["function"]["name"],
              "description": tool["function"].get("description", ""),
              "input_schema": tool["function"].get("parameters", {"type": "object", "properties": {}})}
             for tool in kwargs.get("tools", [])]
    payload["messages"] = wire_messages(source_messages, system, tools)
    if system:
        payload["system"] = system
    if kwargs.get("tools"):
        payload["tools"] = tools
    choice = kwargs.get("tool_choice")
    requested_tool_choice = tool_choice(choice) if choice else {}
    if requested_tool_choice.get("type") in {"any", "tool"}:
        if not tools:
            raise RuntimeError("强制 tool_choice 需要在同一请求中启用 tools")
        if not model_supports_forced_tools(model_name, payload):
            raise RuntimeError(f"模型 {model_name} 不支持强制 Anthropic tool_choice")
        # A named step expects tool blocks, not a structured text answer.
        # Leave the runner's schema intact for the next, automatic step.
        if output := payload.get("output_config"):
            options = {k: v for k, v in output.items() if k != "format"}
            if options:
                payload["output_config"] = options
            else:
                payload.pop("output_config")
    if tools and requested_tool_choice:
        payload["tool_choice"] = requested_tool_choice
    return payload


def completion(data, payload):
    """Translate one complete content array, validating all tool inputs before execution."""
    tools = payload.get("tools", [])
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
    if bool(tool_blocks) != (stop_reason == "tool_use"):
        raise RuntimeError(f"Anthropic 工具块与 stop_reason={stop_reason!r} 不一致")
    if tool_blocks and not tools:
        raise RuntimeError("Anthropic 在未提供工具时返回了 tool_use")
    if tool_blocks and payload.get("tool_choice", {}).get("type") == "none":
        raise RuntimeError("Anthropic 在 tool_choice=none 时返回了 tool_use")
    calls = [{
        "id": block["id"], "type": "function",
        "function": {"name": block["name"], "arguments": json.dumps(block["input"], ensure_ascii=False)},
    } for block in tool_blocks]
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
    replay = {}
    if calls:
        # Only this provider's transient messages retain native content blocks.
        replay["_anthropic_content"] = blocks
        replay["_anthropic_prefix"] = prefix_digest(payload.get("system", ""), payload["messages"], tools)
    message = ChatCompletionMessage(role="assistant", content=text or None, tool_calls=calls or None, **replay)
    usage = native_usage(data.get("usage"), anthropic=True)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)], usage=usage)
