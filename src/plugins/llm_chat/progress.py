"""Optional, bounded progress messages during research."""
import asyncio
import hashlib
import json
import time

from .config import config


def progress_ready(run):
    """A progress update needs something to report and time for another step."""
    return bool(
        run.progress_callback
        and run.progress_count < config.agent_progress_max_messages
        and time.monotonic() - run.progress_last_at >= config.agent_progress_interval
        and run.remaining() >= 15
        and (run.evidence or run.api_errors)
    )


async def report_progress(run, summary="", source_ids=None):
    from .conversation import ensure_send_allowed
    from .models import Message, ChatResponse, model_manager

    if not progress_ready(run):
        return json.dumps({"status": "skipped", "reason": "progress_not_ready"})
    if not isinstance(summary, str) or not 1 <= len(summary) <= 400 or not isinstance(source_ids, list):
        return json.dumps({"status": "invalid_arguments"})
    if len(source_ids) > 3 or any(not isinstance(ref, str) or ref not in run.evidence for ref in source_ids):
        return json.dumps({"status": "invalid_arguments", "reason": "unknown_source"})
    if not source_ids and not run.api_errors:
        return json.dumps({"status": "skipped", "reason": "no_findings_or_failure_to_report"})
    request_key = "progress_request:" + hashlib.sha256(
        json.dumps([summary, source_ids], ensure_ascii=False).encode()
    ).hexdigest()
    if request_key in run.actions:
        return json.dumps({"status": "skipped", "reason": "already_attempted"})
    await run.validate_scope()
    # Count attempts, not just confirmed sends: uncertain delivery must not replay.
    run.progress_count += 1
    run.actions[request_key] = {"status": "attempted", "name": "report_progress"}
    run.progress_last_at = time.monotonic()
    await run.checkpoint()
    payload = {"proposed_update": summary,
               "sources": [{"id": ref, "read_state": run.evidence[ref].get("read_state"),
                            "excerpt": run.evidence[ref].get("excerpt", "")[:500]} for ref in source_ids],
               "errors": run.api_errors[-2:]}
    messages = [Message("system", "用一句群聊短话说清查到了什么、还在核对什么。只说材料支持的进展，"
                        "标题线索和已读正文分开。若仅有错误，说清卡在哪步。只输出公开可说的内容。"),
                Message("user", json.dumps(payload, ensure_ascii=False))]
    try:
        response = await asyncio.wait_for(model_manager.chat(
            messages, role="chat", caller="agent:progress", session_id=run.session_id,
        ), timeout=min(8, run.remaining() - 5))
        text = ChatResponse(str(response).strip(), model_spec=getattr(response, "model_spec", None))
        if not text or len(text) > 120:
            return json.dumps({"status": "skipped", "reason": "invalid_progress_text"})
        ensure_send_allowed(int(run.session_id[6:]) if run.session_id.startswith("group_") else None)
        await run.deliver("progress:" + text, lambda: run.progress_callback(text))
        run.progress_messages.append(text)
        await run.checkpoint()
        return json.dumps({"status": "sent", "text": text}, ensure_ascii=False)
    except asyncio.CancelledError:
        raise
    except Exception as error:  # noqa: BLE001 -- optional progress cannot break the actual answer.
        from .diagnostics import api_failure
        return json.dumps({"status": "unavailable", "error": api_failure(error, operation="progress")}, ensure_ascii=False)
