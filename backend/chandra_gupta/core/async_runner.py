"""Dedicated background asyncio event-loop bridge for sync callers (Stage 13)."""

from __future__ import annotations

import asyncio
import sys
import threading
from collections.abc import Coroutine
from concurrent.futures import Future
from typing import Any, TypeVar

T = TypeVar("T")

_LOOP_LOCK = threading.Lock()
_ASYNC_LOOP: asyncio.AbstractEventLoop | None = None
_ASYNC_THREAD: threading.Thread | None = None


def _build_event_loop() -> asyncio.AbstractEventLoop:
    # psycopg async requires SelectorEventLoop on Windows (not ProactorEventLoop).
    if sys.platform == "win32" and hasattr(asyncio, "SelectorEventLoop"):
        return asyncio.SelectorEventLoop()
    return asyncio.new_event_loop()


def get_background_loop() -> asyncio.AbstractEventLoop:
    """Start (once) and return the dedicated daemon-thread asyncio event loop."""
    global _ASYNC_LOOP, _ASYNC_THREAD
    if _ASYNC_LOOP is not None and _ASYNC_LOOP.is_running():
        return _ASYNC_LOOP

    with _LOOP_LOCK:
        if _ASYNC_LOOP is not None and _ASYNC_LOOP.is_running():
            return _ASYNC_LOOP
        loop = _build_event_loop()
        ready = threading.Event()

        def _runner() -> None:
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        thread = threading.Thread(
            target=_runner,
            name="chandra-gupta-async-loop",
            daemon=True,
        )
        thread.start()
        ready.wait(timeout=5.0)
        _ASYNC_LOOP = loop
        _ASYNC_THREAD = thread
        return loop


def submit_async(coro: Coroutine[Any, Any, T]) -> Future[T]:
    """Schedule a coroutine on the background loop and return its Future."""
    loop = get_background_loop()
    return asyncio.run_coroutine_threadsafe(coro, loop)


def run_async(coro: Coroutine[Any, Any, T], timeout: float | None = None) -> T:
    """Run a coroutine on the background loop and wait synchronously for its result."""
    return submit_async(coro).result(timeout=timeout)
