"""Passive token-level reasoning monitor. One instance per generation span.

Observe only committed target IDs. Feed no prompt, tool or visible output.
The monitor has no sampling or cancellation hooks and exports only counts.
"""
from __future__ import annotations

MAX_TOKENS = 131072
MAX_PERIOD = 256
MIN_CYCLE = 96
WINDOW = 128
MIN_DISTANCE = 256
POLICY = "reasoning-loops-v1"


class LoopWatch:
    """Bounded streaming monitor. Discard after the reasoning span ends."""

    def __init__(self):
        self._tokens = []
        self._matches = [0] * (MAX_PERIOD + 1)
        self._seen = {}
        self._collisions = {}
        self._cycle = self._period = None
        self._replay = self._distance = None
        self._truncated = False

    def push(self, token: int) -> bool:
        """Observe one committed reasoning token. True only on a new event."""
        if type(token) is not int or token < 0:
            raise ValueError("Expected a nonnegative integer token")
        ids = self._tokens
        if len(ids) >= MAX_TOKENS:
            self._truncated = True
            return False
        ids.append(token)
        n = len(ids)
        event = False
        if self._cycle is None:
            # An offset p with k consecutive matches proves k+p periodic tokens.
            # Update even before three copies could fit, retaining the run length.
            matches = self._matches
            for p in range(1, min(MAX_PERIOD + 1, n)):
                if ids[-1 - p] == token:
                    matches[p] += 1
                    if matches[p] >= 2 * p and matches[p] + p >= MIN_CYCLE:
                        self._cycle, self._period = n, p
                        event = True
                        break
                else:
                    matches[p] = 0
        if self._replay is None and n >= WINDOW:
            start = n - WINDOW
            block = ids[start:n]
            key = hash(tuple(block))
            first = self._seen.setdefault(key, start)
            if first != start:
                # Verify all IDs even on a matching hash. Retain the earliest
                # start for each distinct window, including colliding windows.
                if ids[first:first + WINDOW] != block:
                    bucket = self._collisions.setdefault(key, {})
                    first = bucket.setdefault(tuple(block), start)
                if start - first >= MIN_DISTANCE:
                    self._replay, self._distance = n, start - first
                    self._seen.clear()
                    self._collisions.clear()
                    event = True
        return event

    def summary(self) -> dict:
        """One-based end positions in the observed span, or None if absent."""
        return dict(policy=POLICY, observed=len(self._tokens), incomplete=self._truncated,
                    cycle=self._cycle, period=self._period,
                    replay=self._replay, distance=self._distance)


class ReasoningStream:
    """Pair with EngineProcess.generate for a prompt ending in an open thought.

    The first close or stop ends observation. Keep yielding the original stream
    including heartbeats and all visible output. On cancellation, propagate
    generator close so the engine can drain the active request.
    """

    def __init__(self, close_id: int, stop_ids=()):
        self.watch = LoopWatch()
        self._end = frozenset((close_id, *stop_ids))
        self._active = True

    def observe(self, stream):
        try:
            for token in stream:
                if self._active and token is not None:
                    if token in self._end:
                        self._active = False
                    else:
                        self.watch.push(token)
                yield token
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                close()
