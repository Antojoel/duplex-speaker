"""Record the bench prompts as 16 kHz WAVs with macOS `say`, so real-mode runs use
real speech that is the same every time (reproducible).

    uv run python -m bench.make_audio            # default voice
    uv run python -m bench.make_audio --voice Daniel
Replace any file with your own recording (16 kHz, mono, 16-bit) to test your own voice.
"""

import argparse
import subprocess

from .bench import AUDIO, PROMPTS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="Samantha")
    a = ap.parse_args()
    AUDIO.mkdir(exist_ok=True)
    for key, text in PROMPTS.items():
        out = AUDIO / f"{key}.wav"
        subprocess.run(["say", "-v", a.voice, "-o", str(out), "--data-format=LEI16@16000", text], check=True)
        print("wrote", out.name, "-", text)


if __name__ == "__main__":
    main()
