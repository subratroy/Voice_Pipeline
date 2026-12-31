#!/usr/bin/env python
"""Compare ASR engines on the same clips through the live VAD segmenter.

    bench_asr.py run --engine tinyasr --manifest clips.jsonl --out tiny.jsonl
    bench_asr.py score nemotron.jsonl tiny.jsonl      # first file = baseline

Manifest lines: {"id", "lang", "path", "ref"}; audio is 16 kHz mono PCM16.
Run ONE engine per process (peak memory is per process), and take timings with
nothing else running. For accuracy runs in parallel use --threads 1 --cpu-clock:
tinyasr adapts to how long its own passes take, and CPU time does not see load.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mic_vad_asr import (  # noqa: E402
    SAMPLE_RATE, VAD_HOP, Segmenter, Stat, Timers, wav_frames)

ENGINES = ("nemotron", "nemotron-batch", "tinyasr", "tinyasr-lowcpu")
CHAR_LANGS = {"zh", "ja", "ko"}


class BatchSession:
    """Nemotron's offline transcribe() run once, when the utterance ends."""

    def __init__(self, model) -> None:
        self._m = model
        self.reset()

    def reset(self) -> None:
        self._parts = []

    def push(self, x):
        self._parts.append(x)

    def flush(self):
        import mlx.core as mx
        return self._m.transcribe(mx.array(np.concatenate(self._parts)))


def open_session(a, lang: str):
    """(session, push function, chunk ms)"""
    if a.engine.startswith("tinyasr"):
        from asr_engines import TinyASR
        s = TinyASR(lang, a.threads).create_stream(
            low_cpu=a.engine.endswith("lowcpu"),
            clock=time.thread_time if a.cpu_clock else None)
        return s, s.push, a.chunk_ms or 80
    import mlx.core as mx
    from nemotron_asr_mlx import from_pretrained
    m = from_pretrained("dboris/nemotron-asr-mlx")
    if a.engine == "nemotron-batch":
        s = BatchSession(m)
        return s, s.push, 560
    s = m.create_stream(chunk_ms=560)
    return s, lambda x: s.push(mx.array(x)), a.chunk_ms or 560


def run(a) -> None:
    from ten_vad import TenVad

    clips = [json.loads(l) for l in open(a.manifest)]
    if a.lang:
        clips = [c for c in clips if c["lang"] == a.lang]
    langs = {c["lang"] for c in clips}
    if len(langs) != 1:
        raise SystemExit(f"one language per run; pass --lang (have {sorted(langs)})")

    sess, push, chunk_ms = open_session(a, langs.pop())
    # Warm up on real speech, so compile/first-touch cost stays out of the stats.
    warm = np.concatenate(list(wav_frames(clips[0]["path"], 0)))[:SAMPLE_RATE * 3]
    n = SAMPLE_RATE * chunk_ms // 1000
    for i in range(0, len(warm), n):
        push(warm[i:i + n].astype(np.float32) / 32768)
    sess.flush()
    sess.reset()

    pushes, finals = Stat("push / chunk"), Stat("finalise (tail + flush + reset)")
    audio_s = n_utt = 0
    with open(a.out, "w") as out:
        for c in clips:
            seg = Segmenter(TenVad(VAD_HOP, 0.5), Timers(chunk_ms),
                            hangover_ms=a.hangover_ms, min_utterance_ms=300,
                            preroll_ms=128, asr_chunk_ms=chunk_ms)
            texts, eou = [], []
            # Extra silence: ten-vad can hold "speech" past the end of a clip,
            # and an utterance left open would leak into the next one.
            for frame in wav_frames(c["path"], a.hangover_ms + 1000):
                audio_s += VAD_HOP / SAMPLE_RATE
                events = list(seg.push_frame(frame))
                ending = any(k == "end" for k, _ in events)
                t_end = time.perf_counter()
                for kind, x in events:
                    if kind == "chunk":
                        t = time.perf_counter()
                        push(x)
                        if not ending:
                            pushes.add(time.perf_counter() - t)
                    elif kind == "end":
                        text = sess.flush().text.strip()
                        eou.append(getattr(sess, "eou", []))
                        sess.reset()
                        finals.add(time.perf_counter() - t_end)
                        if x and text:
                            texts.append(text)
            if seg._in_speech:
                raise SystemExit(f"{c['id']}: utterance never ended")
            n_utt += len(texts)
            out.write(json.dumps({**c, "hyp": " ".join(texts), "utts": texts,
                                  "eou": eou}, ensure_ascii=False) + "\n")

    busy = sum(pushes.samples) + sum(finals.samples)
    print(f"{a.engine} [{clips[0]['lang']}] {len(clips)} clips, {n_utt} utterances, "
          f"{audio_s:.0f}s audio, chunk {chunk_ms} ms, threads {a.threads}")
    print(pushes.row())
    print(finals.row())
    print(f"  realtime use {busy / audio_s * 100:.1f}%   peak RSS "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} MB", end="")
    if a.engine.startswith("nemotron"):
        import mlx.core as mx
        print(f"   peak MLX {mx.get_peak_memory() / 1e6:.0f} MB", end="")
    print()


def edits(r: list, h: list) -> int:
    d = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1]


def score(a) -> None:
    from transformers.models.whisper.english_normalizer import (
        BasicTextNormalizer, EnglishTextNormalizer)
    norms = {"en": EnglishTextNormalizer({})}
    basic = BasicTextNormalizer()

    def errs(path):
        rows = {}
        for l in open(path):
            c = json.loads(l)
            f = norms.get(c["lang"], basic)
            # The normalisers delete bracketed text, but FLEURS speakers read it.
            r, h = (f(re.sub(r"[()\[\]<>（）]", " ", c[k])) for k in ("ref", "hyp"))
            if c["lang"] in CHAR_LANGS:
                r, h = list(r.replace(" ", "")), list(h.replace(" ", ""))
            else:
                r, h = r.split(), h.split()
            rows[c["id"]] = (edits(r, h), len(r), c, r, h)
        return rows

    base, rng = None, np.random.default_rng(0)
    for path in a.files:
        rows = errs(path)
        ids = sorted(rows)
        e = np.array([rows[i][0] for i in ids], float)
        n = np.array([rows[i][1] for i in ids], float)
        unit = "CER" if rows[ids[0]][2]["lang"] in CHAR_LANGS else "WER"
        line = f"{os.path.basename(path):<34} {unit} {e.sum() / n.sum() * 100:5.1f}%  ({len(ids)} clips, {int(n.sum())} units)"
        if base is None:
            base = (ids, e, n)
        elif base[0] == ids:
            k = rng.integers(0, len(ids), (5000, len(ids)))
            d = (e[k].sum(1) - base[1][k].sum(1)) / n[k].sum(1) * 100
            lo, hi = np.percentile(d, [2.5, 97.5])
            line += (f"  vs baseline {(e.sum() - base[1].sum()) / n.sum() * 100:+.1f}"
                     f" [{lo:+.1f}, {hi:+.1f}]")
        print(line)
        if a.show:
            for i in sorted(ids, key=lambda i: -rows[i][0])[:a.show]:
                print(f"    {i} ({rows[i][0]}/{rows[i][1]})\n      ref {' '.join(rows[i][3])}\n      hyp {' '.join(rows[i][4])}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--engine", choices=ENGINES, required=True)
    r.add_argument("--manifest", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--lang")
    r.add_argument("--threads", type=int, default=4, help="tinyasr only")
    r.add_argument("--cpu-clock", action="store_true", help="tinyasr only")
    r.add_argument("--chunk-ms", type=int, default=0, help="0 = engine default")
    r.add_argument("--hangover-ms", type=int, default=600)
    s = sub.add_parser("score")
    s.add_argument("files", nargs="+")
    s.add_argument("--show", type=int, default=0, help="print the N worst clips")
    a = p.parse_args()
    (run if a.cmd == "run" else score)(a)


if __name__ == "__main__":
    main()
