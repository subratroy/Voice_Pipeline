"""tinyasr live recognition behind the same push/flush/reset calls as Nemotron.

tinyasr-kit's wheel ships the whole TinyASR C library but wraps only its file
mode, so the live-session calls are bound here (include/tinyasr.h, API v10).
"""

from __future__ import annotations

import ctypes
import json
from dataclasses import dataclass

import numpy as np

_ERR = 512
CLOCK = ctypes.CFUNCTYPE(ctypes.c_double)


@dataclass
class AsrEvent:
    text: str
    text_delta: str = ""     # always empty: tinyasr revises its drafts


class TinyASR:
    """One language's model. `lang` is a plain code ("en", "zh") or a variant."""

    def __init__(self, lang: str = "en", threads: int = 4) -> None:
        from tinyasr_kit import _native
        from tinyasr_kit.downloads import default_model_dir
        from tinyasr_kit.models import MODEL_FILES, VAD_FILE, fetch_model

        code = lang if lang in MODEL_FILES else next(
            (c for c in MODEL_FILES if c.startswith(lang + "-")), None)
        if code is None:
            raise SystemExit(f"tinyasr has no model for language '{lang}'")
        self.lang = code
        self.lib = _native.library()     # also checks the API version
        ptr, s, n = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
        for name, res, args in (
            ("new", ptr, [ptr, s, CLOCK, ctypes.c_uint32, ctypes.c_int, s, n]),
            ("push", s, [ptr, ptr, n]),
            ("finish", s, [ptr]),
            ("free", None, [ptr]),
        ):
            f = getattr(self.lib, f"tinyasr_session_{name}")
            f.restype, f.argtypes = res, args
        d = default_model_dir()
        # Kept: the recognizer frees the models when it is collected.
        self._rec = _native.Recognizer(fetch_model(MODEL_FILES[code], d),
                                       fetch_model(VAD_FILE, d), None, threads)
        self.handle = self._rec._handle

    def create_stream(self, beam: int = 4, low_cpu: bool = False,
                      clock=None) -> "TinyASRSession":
        return TinyASRSession(self, beam, low_cpu, clock)


class TinyASRSession:
    """push() audio, flush() for the final text, reset() before the next turn."""

    def __init__(self, model: TinyASR, beam: int, low_cpu: bool, clock) -> None:
        self._m = model
        self._beam, self._low_cpu = beam, low_cpu
        self._clock = CLOCK(clock) if clock else CLOCK()   # CLOCK() is NULL
        self._h = None
        self.reset()

    def reset(self) -> None:
        self._free()
        err = ctypes.create_string_buffer(_ERR)
        self._h = self._m.lib.tinyasr_session_new(
            self._m.handle, self._m.lang.encode(), self._clock, self._beam,
            int(self._low_cpu), err, _ERR)
        if not self._h:
            raise RuntimeError(f"tinyasr: {err.value.decode()}")
        self._text = ""
        self.eou: list[tuple[float, float]] = []   # (seconds, P(turn over))

    def _take(self, raw: bytes | None) -> None:
        for ev in json.loads(raw or b"[]"):
            if ev["type"] == "commit":
                for w in ev["words"]:
                    self._text += ("" if w.get("join") else " ") + w["text"]
            elif ev["type"] == "eou":
                self.eou.append((ev["at"], ev["p"]))

    def push(self, pcm) -> AsrEvent:
        x = np.ascontiguousarray(pcm, dtype=np.float32)
        self._take(self._m.lib.tinyasr_session_push(self._h, x.ctypes.data, x.size))
        return AsrEvent(self._text.strip())

    def flush(self) -> AsrEvent:
        self._take(self._m.lib.tinyasr_session_finish(self._h))
        return AsrEvent(self._text.strip())

    def _free(self) -> None:
        if self._h:
            self._m.lib.tinyasr_session_free(self._h)
            self._h = None

    def __del__(self) -> None:
        self._free()
