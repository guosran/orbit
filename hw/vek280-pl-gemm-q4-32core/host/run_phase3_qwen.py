#!/usr/bin/env python3
"""Thin tokenizer wrapper around the pure C++17 ARM64 Phase 3 VEK280 runtime."""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.expanduser("~/orbit_vek280_q4"))
from qwen_tokenizer import QwenTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xclbin", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--port", type=int, default=19280)
    ap.add_argument("--prompt", default="What is an FPGA? Answer in one short sentence.")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--exe", default="qwen_vek280_q4_32core_fused")
    args = ap.parse_args()

    tok = QwenTokenizer(args.tokenizer)
    chat_prompt = (
        f"<|im_start|>system\nYou are a concise helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{args.prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    ids = tok.encode(chat_prompt)
    ids_csv = ",".join(str(x) for x in ids)
    print(f"Prompt ({len(ids)} tokens): {args.prompt}", flush=True)

    exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.exe)
    cmd = [
        exe,
        "--xclbin", args.xclbin,
        "--port", str(args.port),
        "--prompt-ids", ids_csv,
        "--max-tokens", str(args.max_tokens),
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    gen_ids = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        if line.startswith("GENERATED_IDS:"):
            raw = line.split(":", 1)[1].strip()
            if raw:
                gen_ids = [int(x) for x in raw.split(",")]
    rc = proc.wait()
    if rc != 0:
        sys.exit(rc)
    clean_ids = [t for t in gen_ids if t not in (151645, 151643)]
    print(f"\nDecoded Output ({len(gen_ids)} toks): {tok.decode(clean_ids)!r}", flush=True)


if __name__ == "__main__":
    main()
