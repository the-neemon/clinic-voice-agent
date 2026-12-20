"""Per-stage latency samples and counters, with p50/p95."""
import json
import math
from collections import Counter, defaultdict

STAGES = [
    ("endpoint", "caller stops -> turn committed (STT silence + finalise + our extra wait)"),
    ("llm_ttft", "turn committed -> first LLM token (about 0 when speculation hits)"),
    ("first_chunk", "turn committed -> first text chunk handed to TTS"),
    ("tts_ttfb", "chunk handed to TTS -> first audio bytes"),
    ("e2e", "caller stops -> first audio of the answer  (what the caller feels)"),
    ("first_sound", "caller stops -> first agent sound, filler included"),
    ("react", "caller starts making sound -> agent pauses or ducks (voice activity only)"),
    ("quiet", "caller starts an interruption -> agent silent (pause mode: on the sound; duck mode: on the words)"),
    ("bargein", "caller's first real word -> agent audio stopped (needs words, not just sound)"),
]


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile."""
    if not values:
        return float("nan")
    v = sorted(values)
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)]


class Metrics:
    def __init__(self):
        self.samples: dict[str, list[float]] = defaultdict(list)
        self.counts: Counter = Counter()
        self.turns: list[dict] = []

    def record(self, stage: str, seconds: float) -> None:
        self.samples[stage].append(seconds * 1000)

    def count(self, name: str, n: int = 1) -> None:
        self.counts[name] += n

    def merge(self, other: "Metrics") -> None:
        for k, v in other.samples.items():
            self.samples[k].extend(v)
        self.counts.update(other.counts)
        self.turns.extend(other.turns)

    def summary(self) -> dict:
        return {k: {"n": len(self.samples[k]), "p50": percentile(self.samples[k], 50),
                    "p95": percentile(self.samples[k], 95)} for k, _ in STAGES if self.samples.get(k)}

    def table(self) -> str:
        lines = [f"{'stage':<12}{'n':>6}{'p50 ms':>9}{'p95 ms':>9}   meaning", "-" * 96]
        for key, meaning in STAGES:
            v = self.samples.get(key)
            if v:
                lines.append(f"{key:<12}{len(v):>6}{percentile(v, 50):>9.0f}{percentile(v, 95):>9.0f}   {meaning}")
        if self.counts:
            lines.append("")
            lines.append("counts: " + ", ".join(f"{k}={v}" for k, v in sorted(self.counts.items())))
        return "\n".join(lines)

    def dump_turns(self, path: str) -> None:
        with open(path, "w") as f:
            for t in self.turns:
                f.write(json.dumps(t, ensure_ascii=False, default=str) + "\n")
