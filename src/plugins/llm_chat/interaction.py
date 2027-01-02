"""A compact, source-scoped record of participation, separate from the chat transcript."""
import asyncio
from contextlib import asynccontextmanager

from .incoming import event_message_id
from .memory import memory_manager
from .memory_index import digest


class DecisionTrace:
    def __init__(self, session_id, source_ids, *, mode):
        self.session_id = session_id
        self.source_ids = source_ids
        self.data = {"mode": mode, "delivery": "skipped"}
        self._media = {}
        self._document = False

    def skip(self, reason):
        self.data.update(delivery="skipped", reason=reason)

    def reply_interaction(self, *, media=False):
        """Keep the request and confirmed QQ receipts attached to the delivered reply."""
        metadata = {"kind": "media" if media else "reply"}
        if self.data.get("message_ids"):
            metadata["message_ids"] = self.data["message_ids"]
        if media:
            metadata.update(self._media)
        elif self._document:
            metadata["document"] = True
        if (not media or self._media) and self.data["mode"] == "proactive":
            metadata["origin"] = "proactive"
        if self.source_ids:
            metadata["request_source_ids"] = list(self.source_ids)
        return metadata

    def failure(self, reason, notice_id=None):
        self.finish("failed")
        self.data["failure"] = reason
        if notice_id is not None:
            self.data["notice_message_id"] = notice_id

    def side_effect(self, result):
        if self.data.get("action") == "poke":
            status = getattr(result, "delivery_status", "failed")
            self.finish(status, sent_parts=["poke"] if status == "sent" else [])

    def plan(self, decision):
        if decision is None:
            self.data.update(delivery="failed", reason="参与规划失败")
            return
        self.data.update(decision.audit)
        anchor = decision.followup_anchor
        if anchor is not None and anchor.answer_source_id is not None:
            self.data["responding_to_source_id"] = anchor.answer_source_id
        self.data.update(action=decision.action, reason=decision.reason[:240], route=decision.route,
                         parts=[part.type for part in decision.parts],
                         delivery="not_sent" if decision.should_continue else "silent")
        if decision.action == "wait":
            self.finish("waiting")

    @property
    def delivered(self):
        return self.data["delivery"] in {"sent", "partial"}

    def execution(self, policy, run):
        self.finish("not_sent", run_id=getattr(run, "id", None))
        if run is not None:
            self.data.update(final_mode=policy.mode, final_format=policy.reply_format,
                             route="chat" if policy.social_reply else "plan")

    def finish(self, delivery, *, run_id=None, message_ids=(), sent_parts=()):
        # A failed follow-up or bookkeeping step cannot undo an earlier send.
        if sent_parts or self.data["delivery"] not in ("sent", "partial", "unconfirmed", "failed"):
            self.data["delivery"] = delivery
        if run_id:
            self.data["run_id"] = run_id
        for key, values in (("message_ids", message_ids), ("sent_parts", sent_parts)):
            if values:
                self.data[key] = list(dict.fromkeys((*self.data.get(key, ()), *values)))

    def sent(self, response=None, *, message_ids=(), text=False, meme=None, image=None, voice=None,
             interrupted=None, text_first=False):
        ids, parts = [], []
        status = "sent"
        for kind, receipt in (("meme", meme), ("image", image), ("voice", voice)):
            if receipt:
                if receipt.get("delivery_status") == "unconfirmed":
                    status = "unconfirmed"
                    self.data.setdefault("unconfirmed_parts", []).append(kind)
                    continue
                parts.append(kind)
                if (mid := event_message_id(receipt)) is not None:
                    ids.append(mid)
                    # Only the confirmed suffix is our prose. The stored prefix can
                    # contain a transcript, an image prompt or a meme description.
                    if receipt.get("delivery_status", "sent") == "sent":
                        if isinstance(text, str) and text and message_ids:
                            self._media.update(media_type=kind, caption_chars=len(text), caption_digest=digest(text))
                        if (kind == "image" and receipt.get("delivery_status") == "sent"
                                and receipt.get("model") and not receipt.get("source") and receipt.get("description")):
                            self._media.update(media_type=kind, drawing=receipt["description"].strip()[:240])
        if text:
            parts.insert(0 if text_first else len(parts), "text")
        if text_first or meme:
            ids[:0] = message_ids
        else:
            ids.extend(message_ids)
        if interrupted:
            kind, outcome = interrupted
            issues = self.data.setdefault(outcome + "_parts", [])
            if kind not in issues:
                issues.append(kind)
        if parts and (self.data.get("unconfirmed_parts") or self.data.get("failed_parts")):
            status = "partial"
        self.finish(status, run_id=getattr(getattr(response, "agent_run", None), "id", None),
                    message_ids=ids, sent_parts=parts)

    def record_turn(self, response, turn, message_ids, planned_meme):
        from .tools import meme_was_sent_this_round

        run_id = getattr(getattr(response, "agent_run", None), "id", None)
        self._document = getattr(getattr(response, "reply_policy", None), "reply_format", "text") in (
            "markdown_card", "forward",
        )
        if not turn.sent_meme and (turn.interrupted == ("meme", "unconfirmed") or meme_was_sent_this_round()):
            self.data["unconfirmed_parts"] = ["meme"]
            self.finish("unconfirmed", run_id=run_id)
        elif planned_meme and not turn.sent_meme and not turn.sent_anything:
            self.data["failed_parts"] = ["meme"]
            self.failure("表情包未能发送")
        if turn.sent_anything:
            self.sent(response, message_ids=message_ids, text=turn.text_for_memory, meme=turn.sent_meme,
                      interrupted=turn.interrupted)

    async def save(self):
        if self.source_ids:
            await memory_manager.record_decision(self.session_id, self.source_ids, self.data)


async def end_wait(session_id, source_ids, mode, decision, delivery):
    trace = DecisionTrace(session_id, source_ids, mode=mode)
    trace.plan(decision)
    trace.finish(delivery)
    await trace.save()


@asynccontextmanager
async def track_decision(session_id, source_ids, *, mode):
    trace = DecisionTrace(session_id, source_ids, mode=mode)
    try:
        yield trace
    except asyncio.CancelledError:
        trace.finish("cancelled")
        raise
    except Exception:
        trace.finish("failed")
        raise
    finally:
        await trace.save()
