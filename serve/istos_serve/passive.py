"""Opt-in passive observation for serialized Istos reasoning trials."""

from .loop_watch import ReasoningStream
from .output import THINK_CLOSE
from .service import Service


class _ObservedEngine:
    """Tap only the first real GEN in the current service turn."""

    def __init__(self, engine):
        self._engine = engine
        self.observer = None
        self.segments = 0

    def __getattr__(self, name):
        return getattr(self._engine, name)

    @property
    def progress(self):
        return self._engine.progress

    @progress.setter
    def progress(self, value):
        self._engine.progress = value

    def generate(self, *args, **kwargs):
        stream = self._engine.generate(*args, **kwargs)
        self.segments += 1
        if self.observer is not None and self.segments == 1:
            return self.observer.observe(stream)
        return stream


class PassiveService(Service):
    """Use explicitly in an offline harness. Leave the regular Service unchanged.

    Read last_loop_observation at the done event while holding the turn.
    No observation is available for direct, tool, cancelled or failed turns.
    Multi-segment turns cover only the first generation, never injected IDs.
    """

    def __init__(self, cfg, tokenizer, engine, vision=None, model_name=None):
        super().__init__(cfg, tokenizer, _ObservedEngine(engine), vision, model_name)
        ids = tokenizer.encode(THINK_CLOSE, parse_special=True)
        if len(ids) != 1 or ids[0] in self.stop_ids:
            raise ValueError("Passive observation requires a distinct single-token reasoning close")
        self._close_id = ids[0]
        self.last_loop_observation = None

    def _generate(self, prep, cancel):
        self.last_loop_observation = None
        engine = self.engine
        engine.segments = 0
        if prep.thinking and not prep.tools:
            engine.observer = ReasoningStream(self._close_id, self.stop_ids)
        output = super()._generate(prep, cancel)
        try:
            for kind, event in output:
                if kind == "done" and engine.observer is not None and event["finish"] != "cancel":
                    self.last_loop_observation = {
                        **engine.observer.watch.summary(), "segments": engine.segments,
                    }
                yield kind, event
        finally:
            engine.observer = None
            output.close()
