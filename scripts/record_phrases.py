#!/usr/bin/env python
"""Record yourself reading 25 sentences, to compare speech models on your voice.

    .venv-commands/bin/python scripts/record_phrases.py

Everything stays in recordings/ (ignored by git). Stop with Ctrl-C at any time;
running it again carries on where you left off. Writes phrases.jsonl for
bench_asr.py.
"""

import json
import sys
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

SR = 16000
OUT = Path(__file__).resolve().parent.parent / "recordings"

# Ordinary sentences show how well an accent is understood; if only the file
# names go wrong, the names are the problem.
PHRASES = [("command", s) for s in (
    "Open Google Chrome.",
    "Open YouTube.",
    "Go to github dot com.",
    "Search for flights to Goa.",
    "Search for mixture of experts on YouTube.",
    "Open the calculator.",
    "What is the weather in Mumbai today?",
    "Open system settings.",
    "Don't open Safari.",
)] + [("file", s) for s in (
    "Open payslip 4267 dot pdf.",
    "Open my payslip.",
    "Open one bit bonsai dot pdf.",
    "Open yarn dot pdf in the download folder.",
    "Open chinchilla law dot pdf.",
    "Open English core dot pdf.",
    "Open qwen three TTS dot pdf.",
    "Find the pipeline comparison report.",
)] + [("ordinary", s) for s in (
    "I usually have my breakfast at eight in the morning.",
    "The train was late, so we walked home in the rain.",
    "She bought three books and a small wooden table.",
    "Please remind me to call the electrician on Thursday.",
    "We are planning a short trip to the mountains next month.",
    "The new version is faster, but it uses more memory.",
    "Could you repeat the last part a little more slowly?",
    "My brother works at a hospital near the old bridge.",
)]


def record() -> np.ndarray:
    chunks = []
    with sd.InputStream(samplerate=SR, channels=1, dtype="int16",
                        callback=lambda x, *_: chunks.append(x[:, 0].copy())):
        input("   RECORDING... read it, then press Enter ")
    return np.concatenate(chunks) if chunks else np.zeros(0, np.int16)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    print(f"\n{len(PHRASES)} sentences. Speak the way you normally would, at your "
          "normal distance.\n")
    for i, (_, text) in enumerate(PHRASES, 1):
        path = OUT / f"{i:02d}.wav"
        if path.exists():
            continue
        while True:
            print(f"[{i}/{len(PHRASES)}]  {text}")
            input("   Press Enter to start ")
            pcm = record()
            if len(pcm) < SR // 2 or np.abs(pcm.astype(int)).max() < 300:
                print("   I heard almost nothing. Check microphone access for your "
                      "terminal in System Settings, then try again.\n")
                continue
            if input("   Enter to keep it, r to redo: ").strip().lower() != "r":
                break
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(pcm.tobytes())
        print()
    with open(OUT / "phrases.jsonl", "w") as f:
        for i, (kind, text) in enumerate(PHRASES, 1):
            f.write(json.dumps({"id": f"{kind}-{i:02d}", "lang": "en", "kind": kind,
                                "path": str(OUT / f"{i:02d}.wav"), "ref": text}) + "\n")
    print("All done, thank you. Tell Claude the recordings are ready.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nStopped. Run it again to carry on from here.")
