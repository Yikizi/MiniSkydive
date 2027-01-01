"""Local rolling latency estimates. No prompts, screenshots or credentials on disk."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from statistics import median

from ..llm.agent_cli import DEFAULTS, LOOK


class Timing:
    def __init__(self, cfg, directory: Path):
        self.cfg = cfg
        self.path = directory / "latency.json"
        self.samples = {}
        self.dirty = False
        try:
            raw = json.loads(self.path.read_text("utf8"))
            if isinstance(raw, dict):
                for k, values in list(raw.items())[-24:]:
                    if isinstance(values, list):
                        self.samples[k] = [
                            v
                            for v in values[-64:]
                            if isinstance(v, (float, int)) and 0 < v < 86400000
                        ]
        except (OSError, ValueError):
            pass

    def key(self, role):
        cfg = self.cfg
        if role == "look" and getattr(cfg, "gemini_decisions", False):
            return "google/gemini-decision-2/low/look"
        provider = cfg.dialect.lower()
        fast, smart = DEFAULTS.get(provider, (cfg.model, cfg.model))
        model, effort = {
            "plan": (cfg.agent_smart_model or smart, cfg.agent_smart_effort),
            "first_token": (cfg.agent_fast_model or fast, cfg.agent_fast_effort),
            "look": (cfg.agent_look_model or LOOK.get(provider, cfg.model), "low"),
        }[role]
        return f"{provider}/{model}/{effort}/{role}"

    def record(self, role, ms):
        if ms and 0 < ms < 86400000:
            key = self.key(role)
            self.samples[key] = (self.samples.pop(key, []) + [round(ms, 2)])[-64:]
            self.dirty = True

    def save(self):
        if not self.dirty:
            return
        try:
            tmp = self.path.with_suffix(f".{os.getpid()}.{id(self)}.tmp")
            tmp.write_text(json.dumps(self.samples), "utf8")
            tmp.replace(self.path)
            self.dirty = False
        except OSError as exc:
            print(f"[TIME] latency cache: {exc}", flush=True)

    def estimate(self, role):
        values = sorted(self.samples.get(self.key(role), []))
        if not values:
            return None
        return dict(
            n=len(values),
            p50_s=round(median(values) / 1000, 3),
            p95_s=round(values[math.ceil(0.95 * len(values)) - 1] / 1000, 3),
        )

    def snapshot(self, upkeep):
        stats = {r: self.estimate(r) for r in ("plan", "first_token", "look")}
        result = {"latency": stats}
        nearest = min(upkeep.reminders.values(), key=lambda r: r.due, default=None)
        if upkeep.due or nearest:
            remaining = 0 if upkeep.due else max(0, nearest.due - time.time())
            result.update(
                next_event="due" if upkeep.due else nearest.name,
                in_s=round(remaining, 2),
            )
            if stats["plan"]:
                result["spare_s"] = round(max(0, remaining - stats["plan"]["p95_s"]), 2)
        return result

    def note(self, upkeep, *, short=False):
        data = self.snapshot(upkeep)
        times = data["latency"]
        if short and "in_s" not in data:
            return ""
        parts = [time.strftime("%H:%M:%S")]
        if not short:
            for role, est in times.items():
                if est:
                    parts.append(
                        f"{role} p50/p95 {est['p50_s']:g}/{est['p95_s']:g}s (n={est['n']})"
                    )
        if "in_s" in data:
            parts.append(f"{data['next_event']} in {data['in_s']:g}s")
            if "spare_s" in data:
                parts.append(f"{data['spare_s']:g}s spare after reserving one p95 plan")
        return "TIME " + " | ".join(parts) + "\n"
