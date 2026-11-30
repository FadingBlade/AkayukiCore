# REFERENCE CODE from docs/akayuki_design.md. Status: logic tested in t11-t13
# parry.py
import time
THREAT_ZONES = {"head", "torso", "left_arm", "right_arm", "legs"}   # zones from the anticipation net (5.1)

class ParryScheduler:
    def __init__(self, ping_ms, pipeline_ms=8, offset_ms=0, hold_ms=120, tti_fallback=None):
        self.ping, self.pipe, self.off = ping_ms / 1e3, pipeline_ms / 1e3, offset_ms / 1e3
        self.hold = hold_ms / 1e3
        self.fallback = tti_fallback or {}   # per-zone median time to contact (s) from your labels
        self.press_at = None; self.release_at = None

    def wake_in(self, now, idle=0.05):
        if self.press_at is not None and self.release_at is None:
            return min(idle, max(0.0, self.press_at - now))
        return idle

    def update(self, now, t_cap, type_probs, tti_pred, tti_head_ok):
        kind = max(type_probs, key=type_probs.get)
        if self.press_at is None and type_probs[kind] > 0.6:
            if kind in THREAT_ZONES and type_probs.get("miss", 0.0) < 0.5:
                tti = tti_pred if tti_head_ok else self.fallback.get(kind, tti_pred)
                self.press_at = max(now, t_cap + tti - self.ping - self.pipe + self.off)
        if self.press_at is not None and now >= self.press_at and self.release_at is None:
            self.release_at = now + self.hold
            return "parry_down"
        if self.release_at is not None and now >= self.release_at:
            self.press_at = self.release_at = None
            return "parry_up"
        return None
