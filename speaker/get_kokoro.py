"""Download the Kokoro model files used by TTS_BACKEND=kokoro (325,532,387 + 28,214,398 bytes).

  uv sync --extra kokoro
  uv run python -m speaker.get_kokoro          # writes models/kokoro-v1.0.onnx and models/voices-v1.0.bin
"""

from __future__ import annotations

from pathlib import Path

import httpx

BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")


def main(out_dir: str = "models"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = out / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"{dest} already there")
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        with httpx.stream("GET", BASE + name, follow_redirects=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
        tmp.rename(dest)
        print(f"{dest} {dest.stat().st_size} bytes")


if __name__ == "__main__":
    main()
