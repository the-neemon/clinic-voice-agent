"""One clock for the whole agent.

Simulated runs can be sped up (scale < 1) so a benchmark of 100 calls takes
seconds. Every timestamp and sleep goes through here, so latencies are always
reported in "call time", whatever the scale. Real providers must run at scale 1.
"""
import asyncio
import time

_scale = 1.0


def set_scale(scale: float) -> None:
    global _scale
    _scale = scale


def get_scale() -> float:
    return _scale


def now() -> float:
    return time.perf_counter() / _scale


async def sleep(seconds: float) -> None:
    await asyncio.sleep(max(0.0, seconds) * _scale)
