"""Hedged LLM requests: protect the slow tail without paying double on every turn.

Start the primary. If it has sent no token after `hedge_after` seconds, start a
backup as well and keep whichever produces a token first; the loser is
cancelled. If the primary fails outright, the backup starts at once. Typical
setup: Groq as primary, Gemini as backup (VA_LLM_BACKUP=gemini, VA_HEDGE_MS=600).
"""
import asyncio
import logging

from .. import clock
from ..dialogue import Action

_DONE = object()


class HedgedLLM:
    def __init__(self, primary, backup, hedge_after: float, metrics=None):
        self.primary, self.backup, self.hedge_after = primary, backup, hedge_after
        self.metrics = metrics
        self.name = f"{primary.name}+{backup.name}"

    def _count(self, name: str) -> None:
        if self.metrics is not None:
            self.metrics.count(name)

    async def warmup(self) -> None:
        await asyncio.gather(self.primary.warmup(), self.backup.warmup())

    async def stream(self, messages: list[dict], note: str, action: Action):
        q: asyncio.Queue = asyncio.Queue()
        tasks: dict[str, asyncio.Task] = {}

        async def pump(tag, llm):
            try:
                async for tok in llm.stream(messages, note, action):
                    await q.put((tag, tok))
                await q.put((tag, _DONE))
            except Exception as e:  # reported through the queue, handled below
                logging.warning("%s LLM failed: %s", tag, str(e)[:300])
                await q.put((tag, e))

        def start(tag, llm):
            tasks[tag] = asyncio.create_task(pump(tag, llm))

        start("primary", self.primary)
        deadline = clock.now() + self.hedge_after
        winner, failed = None, set()
        try:
            while True:
                timeout = None
                if winner is None and "backup" not in tasks:
                    timeout = max(0.0, deadline - clock.now()) * clock.get_scale()
                try:
                    tag, item = await asyncio.wait_for(q.get(), timeout)
                except asyncio.TimeoutError:
                    self._count("hedge_fired")
                    start("backup", self.backup)
                    continue
                if winner is not None and tag != winner:
                    continue
                if isinstance(item, Exception) or (item is _DONE and winner is None):
                    failed.add(tag)
                    if "backup" not in tasks:
                        self._count("hedge_after_error")
                        start("backup", self.backup)
                        continue
                    if failed >= set(tasks):
                        raise item if isinstance(item, Exception) else RuntimeError("both LLMs returned nothing")
                    continue
                if item is _DONE:
                    return
                if winner is None:
                    winner = tag
                    if tag == "backup":
                        self._count("hedge_won_by_backup")
                    for other, t in tasks.items():
                        if other != tag:
                            t.cancel()
                yield item
        finally:
            for t in tasks.values():
                t.cancel()
