"""Owned execution scopes for capabilities and scheduled workflows."""
import asyncio
import time
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import Callable
from .network_retry import retry_scope

from .conversation import (
    activity_scope, current_scope, ensure_current_session, ensure_send_allowed, session_scope,
)


@dataclass(frozen=True)
class ExecutionPolicy:
    name: str
    permission: str = "current"  # current session or permission to send in it
    timeout: Callable[[], float] | None = None
    slots: Callable[[], object] | None = None
    check_result: bool = True


class Resources(AsyncExitStack):
    async def __aexit__(self, *exception):
        # Shutdown can cancel both a parent and its awaited child. Finish owned
        # cleanup even if that delivers a second cancellation, then propagate it.
        task = asyncio.create_task(super().__aexit__(*exception))
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
        result = task.result()
        if cancelled:
            raise asyncio.CancelledError
        return result

    def own_client(self, client):
        self.push_async_callback(client.aclose)
        return client

    async def create(self, factory, cleanup, *args):
        """A thread cannot be cancelled: collect its result before releasing it."""
        task = asyncio.create_task(asyncio.to_thread(factory, *args))
        try:
            result = await asyncio.shield(task)
        except asyncio.CancelledError:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            try:
                result = task.result()
            except (Exception, asyncio.CancelledError):
                pass
            else:
                cleanup(result)
            raise
        self.callback(cleanup, result)
        return result


@dataclass
class _ReadScope:
    timings: dict
    timer: asyncio.Timeout
    deadline: float


_read_scope: ContextVar[_ReadScope | None] = ContextVar("read_scope", default=None)


@contextmanager
def timed_stage(field):
    """Account for completed and interrupted stages in the current read call."""
    scope = _read_scope.get()
    started = time.monotonic()
    try:
        yield
    finally:
        if scope:
            elapsed = round((time.monotonic() - started) * 1000)
            scope.timings[field] = scope.timings.get(field, 0) + elapsed


@asynccontextmanager
async def operation_slot(gate):
    async with AsyncExitStack() as stack:
        if gate is not None:
            loop = asyncio.get_running_loop()
            started = loop.time()
            with timed_stage("queue_ms"):
                await stack.enter_async_context(gate)
            # A stalled queue can time out. A successful wait shouldn't eat
            # the request allowance, or borrow from the final reply's reserve.
            scope = _read_scope.get()
            if scope and not scope.timer.expired() and (end := scope.timer.when()) is not None:
                scope.timer.reschedule(min(scope.deadline, end + (loop.time() - started)))
        yield


@asynccontextmanager
async def execution_scope(policy, *, session_id=None, run_id=None, timeout=None, slots=None,
                          timings=None, turn_deadline=None):
    """Check both sides of queueing/execution; cleanup outlives the work timeout."""
    state = current_scope()
    sid = session_id or (state.session_id if state else None)
    if sid is None:
        # Model/command callers can carry scope without a serialized chat turn.
        from .model_types import current_session_id
        sid = current_session_id.get()
    if sid == "_unknown_":
        sid = None
    group_id = int(sid[6:]) if sid and sid.startswith("group_") else None

    def check():
        if policy.permission == "send":
            ensure_send_allowed(group_id)
        elif policy.permission == "current":
            ensure_current_session()
        else:
            raise ValueError(f"Unknown execution permission: {policy.permission}")

    with session_scope(sid) if sid else nullcontext():
        with activity_scope(policy.name, kind="operation", session_id=sid, run_id=run_id) as activity:
            async with Resources() as resources:
                limit = timeout if timeout is not None else (policy.timeout() if policy.timeout else None)
                loop = asyncio.get_running_loop()
                if turn_deadline is not None:
                    remaining = max(0, turn_deadline - loop.time())
                    limit = min(limit, remaining) if limit is not None else remaining
                gate = slots if slots is not None else (policy.slots() if policy.slots else None)
                try:
                    async with asyncio.timeout(limit) as timer, AsyncExitStack() as retry_stack:
                        if timings is not None:
                            scope = _ReadScope(timings, timer, turn_deadline or timer.when() or float("inf"))
                            retry_stack.callback(_read_scope.reset, _read_scope.set(scope))
                        check()
                        activity["phase"] = "queued" if gate else "running"
                        async with operation_slot(gate):
                            check()
                            if timer.when() is not None:
                                retry_stack.enter_context(retry_scope(max(0, timer.when() - loop.time())))
                            activity["phase"] = "running"
                            yield resources
                            if policy.check_result:
                                check()
                finally:
                    activity["phase"] = "cleaning"


def operation(policy):
    """Declare lifecycle at a reusable service entry point (no tool registration)."""
    def decorate(function):
        @wraps(function)
        async def wrapped(*args, **kwargs):
            async with execution_scope(policy, session_id=kwargs.get("session_id")):
                return await function(*args, **kwargs)
        return wrapped
    return decorate
