#!/usr/bin/env python3
"""Download the lab's GGUF files into models/ (or $N22_MODELS), check sha256, resume if the network drops.

  python tools/get_models.py --tier 16gb     # Qwen3-8B Q4_K_M + Q8_0 (13,7 GB) — the outline's lab model
  python tools/get_models.py --tier 8gb      # Qwen3-1.7B Q4_K_M + Q8_0 (2,9 GB) — laptops with 8 GB
  python tools/get_models.py --tier smoke    # Qwen3-0.6B BF16 (1,2 GB), then llama-quantize → Q8_0, Q4_K_M
  python tools/get_models.py --list

Sizes and hashes read from the Hugging Face API on 2026-12-06. Qwen3 is Apache-2.0.
Base logits for KLD (door 1) are NOT here: the GV shares that file (≈ 620 MB for 8 chunks × 512 tokens).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEST = Path(os.environ.get("N22_MODELS", ROOT / "models"))
HF = "https://huggingface.co/{repo}/resolve/main/{file}"

FILES = {
    "Qwen3-8B-Q4_K_M.gguf": ("Qwen/Qwen3-8B-GGUF", 5027783488, "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"),
    "Qwen3-8B-Q8_0.gguf": ("Qwen/Qwen3-8B-GGUF", 8709518112, "408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6"),
    "Qwen3-1.7B-Q4_K_M.gguf": ("unsloth/Qwen3-1.7B-GGUF", 1107409472, "b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897"),
    "Qwen3-1.7B-Q8_0.gguf": ("unsloth/Qwen3-1.7B-GGUF", 1834426944, "0becaa825564295d82e9af4d008bca5f8b7f5f73bf1c6a0b58f7c53ef26b47fd"),
    "Qwen3-0.6B-BF16.gguf": ("unsloth/Qwen3-0.6B-GGUF", 1198182848, "f9c9f1d3c1e21755b82d4e165f88dbbbd4355646d632fb5d6cef7c66ed4ee04e"),
}
TIERS = {
    "16gb": ["Qwen3-8B-Q4_K_M.gguf", "Qwen3-8B-Q8_0.gguf"],
    "8gb": ["Qwen3-1.7B-Q4_K_M.gguf", "Qwen3-1.7B-Q8_0.gguf"],
    "smoke": ["Qwen3-0.6B-BF16.gguf"],
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


CHUNK = 16 * 1024 * 1024


def fetch(name: str, jobs: int = 12) -> Path:
    repo, size, digest = FILES[name]
    out, part, done_file = DEST / name, DEST / (name + ".part"), DEST / (name + ".part.done")
    if out.exists() and out.stat().st_size == size:
        print(f"✓ {name} đã có")
        return out
    url = HF.format(repo=repo, file=name)
    n_chunks = (size + CHUNK - 1) // CHUNK
    done: set[int] = set()
    if part.exists() and not done_file.exists():
        # Legacy sequential .part file: keep full chunks already written
        have_full = min(part.stat().st_size, size) // CHUNK
        done = set(range(have_full))
    elif part.exists() and done_file.exists():
        done = {int(x) for x in done_file.read_text(encoding="utf-8").split() if x.isdigit()}
    with open(part, "r+b" if part.exists() else "wb") as f:
        f.truncate(size)
    if done:
        done_file.write_text("\n".join(str(i) for i in sorted(done)) + "\n", encoding="utf-8")

    todo = [i for i in range(n_chunks) if i not in done]
    have_bytes = sum(min(CHUNK, size - i * CHUNK) for i in done)
    print(f"↓ {name} ({size / 1e9:.2f} GB, {jobs} luồng){' tiếp từ ' + f'{have_bytes / 1e9:.2f} GB' if have_bytes else ''}", flush=True)

    lock = threading.Lock()
    got = have_bytes
    last_pct = -1
    t0 = time.monotonic()

    def pull_chunk(idx: int) -> None:
        nonlocal got, last_pct
        start = idx * CHUNK
        end = min(size, start + CHUNK) - 1
        want = end - start + 1
        last_err: Exception | None = None
        for attempt in range(6):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "lab22-get-models/1.0"})
                buf = bytearray()
                with urllib.request.urlopen(req, timeout=60) as r:
                    if r.status != 206 and not (start == 0 and end == size - 1 and r.status == 200):
                        raise IOError(f"HTTP {r.status} cho Range {start}-{end}")
                    while len(buf) < want:
                        blk = r.read(min(1 << 20, want - len(buf)))
                        if not blk:
                            break
                        buf.extend(blk)
                if len(buf) != want:
                    raise IOError(f"thiếu dữ liệu chunk {idx}: {len(buf)}/{want} byte")
                with lock:
                    with open(part, "r+b") as pf:
                        pf.seek(start)
                        pf.write(buf)
                    with open(done_file, "a", encoding="utf-8") as df:
                        df.write(f"{idx}\n")
                    got += want
                    pct = int(got * 100 // size)
                    if pct > last_pct:
                        last_pct = pct
                        dt = max(0.001, time.monotonic() - t0)
                        mb_s = (got - have_bytes) / 1e6 / dt
                        print(f"  {pct:3d}% ({got / 1e9:.2f}/{size / 1e9:.2f} GB · {mb_s:.1f} MB/s)", flush=True)
                return
            except Exception as e:  # noqa: BLE001
                last_err = e
                time.sleep(min(10, 1.5 ** attempt))
        raise RuntimeError(f"Chunk {idx} lỗi sau 6 lần thử: {last_err}")

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            futs = [ex.submit(pull_chunk, i) for i in todo]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()

    print("  kiểm sha256 …", end="", flush=True)
    if sha256(part) != digest:
        part.unlink(missing_ok=True)
        done_file.unlink(missing_ok=True)
        raise SystemExit(f"\n✗ {name}: sha256 không khớp, đã xoá file. Chạy lại lệnh.")
    done_file.unlink(missing_ok=True)
    part.replace(out)
    print(" khớp", flush=True)
    return out


def quantize_smoke(bf16: Path) -> None:
    from servekit.server import find
    for q in ("Q8_0", "Q4_K_M"):
        out = DEST / bf16.name.replace("BF16", q)
        if out.exists():
            print(f"✓ {out.name} đã có")
            continue
        print(f"⚙ llama-quantize → {out.name}")
        subprocess.run([find("llama-quantize"), str(bf16), str(out), q], check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=list(TIERS))
    ap.add_argument("--jobs", type=int, default=12, help="số luồng tải song song (mặc định 12)")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or not a.tier:
        for t, names in TIERS.items():
            print(f"{t:6} " + ", ".join(f"{n} ({FILES[n][1] / 1e9:.2f} GB)" for n in names))
        return
    DEST.mkdir(parents=True, exist_ok=True)
    paths = [fetch(n, jobs=a.jobs) for n in TIERS[a.tier]]
    if a.tier == "smoke":
        quantize_smoke(paths[0])
    print(f"Xong. Model ở {DEST}")


if __name__ == "__main__":
    main()
