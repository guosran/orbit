#!/usr/bin/env python3
"""Interactive live terminal chat with Qwen2.5-3B-Instruct on AMD Versal VEK280 (48-core ORBIT)."""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = "/home/shiran/project/orbit/hw/vek280-pl-gemm/weights/qwen2.5-3b-instruct"
DEFAULT_STREAMER = os.path.join(SCRIPT_DIR, "stream_qwen_q4_512_fused_weights")


def load_local_tokenizer(weights_dir):
    tok_json = os.path.join(weights_dir, "tokenizer.json")
    # 1. Zero-dependency pure-Python QwenTokenizer already in repo!
    pure_tok_dir = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", "vek280-pl-gemm", "host"))
    if os.path.isfile(os.path.join(pure_tok_dir, "qwen_tokenizer.py")):
        sys.path.insert(0, pure_tok_dir)
        from qwen_tokenizer import QwenTokenizer
        tok = QwenTokenizer(tok_json)
        return tok.encode, tok.decode
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tok_json)
        return (lambda s: tok.encode(s, add_special_tokens=False).ids,
                lambda ids: tok.decode(ids, skip_special_tokens=False))
    except Exception:
        pass
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(weights_dir)
        return (lambda s: tok.encode(s, add_special_tokens=False),
                lambda ids: tok.decode(ids, skip_special_tokens=False))
    except Exception:
        raise RuntimeError(f"Please install `tokenizers` or `transformers` (cannot load {tok_json})")


def main():
    ap = argparse.ArgumentParser(description="Live Chat with Qwen2.5-3B-Instruct on VEK280 48-Core ORBIT")
    ap.add_argument("--host", default="143.89.78.220")
    ap.add_argument("--user", default="petalinux")
    ap.add_argument("--port", type=int, default=19280)
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--xclbin", default="/home/petalinux/orbit_vek280_auto.xclbin")
    ap.add_argument("--exe", default="/home/petalinux/orbit_vek280_q4_32core/qwen_vek280_q4_48core_auto")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--system", default="You are a concise, helpful assistant running on an AMD Versal VEK280 FPGA+AIE-ML.")
    args = ap.parse_args()

    encode, decode = load_local_tokenizer(args.weights)

    print(f"[ORBIT VEK280] Connecting to {args.user}@{args.host} (48-core dual-grid 4x8 || 4x4)...", flush=True)
    ssh_cmd = [
        "ssh", f"{args.user}@{args.host}",
        f"{args.exe} --xclbin {args.xclbin} --port {args.port} --interactive --max-tokens {args.max_tokens}"
    ]
    proc = subprocess.Popen(
        ssh_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    ready_for_weights = False
    for line in proc.stdout:
        print(f"  [VEK280] {line}", end="", flush=True)
        if "READY_FOR_FUSED_Q4_512_WEIGHTS" in line:
            ready_for_weights = True
            break
    if not ready_for_weights:
        print("ERROR: VEK280 engine exited before weight streaming!", file=sys.stderr)
        sys.exit(1)

    print("[ORBIT VEK280] Streaming 2.36 GB Q4_G32 weights once (~3 min over 100Mbps Ethernet)...", flush=True)
    streamer = subprocess.Popen(
        [DEFAULT_STREAMER, args.host, str(args.port), args.weights],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )

    def drain_streamer():
        for sline in streamer.stdout:
            print(f"  [STREAM] {sline}", end="", flush=True)

    t_stream = threading.Thread(target=drain_streamer, daemon=True)
    t_stream.start()

    for line in proc.stdout:
        print(f"  [VEK280] {line}", end="", flush=True)
        if "CHAT_READY" in line:
            break
    t_stream.join(timeout=10)
    streamer.wait()

    print("\n========================================================================")
    print("  ORBIT VEK280 48-Core Qwen2.5-3B-Instruct Live Chat Ready!")
    print("  Commands: /reset (clear KV cache), /quit (exit)")
    print("========================================================================\n", flush=True)

    first_turn = True
    try:
        while True:
            try:
                user_msg = input("\nYou> ").strip()
            except EOFError:
                break
            if not user_msg:
                continue
            if user_msg in ("/quit", "/exit"):
                break
            if user_msg == "/reset":
                proc.stdin.write("RESET\n")
                proc.stdin.flush()
                for line in proc.stdout:
                    if "RESET_OK" in line:
                        break
                first_turn = True
                print("[KV cache cleared]")
                continue

            if first_turn:
                prompt_str = (
                    f"<|im_start|>system\n{args.system}<|im_end|>\n"
                    f"<|im_start|>user\n{user_msg}<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                )
                first_turn = False
            else:
                prompt_str = (
                    f"<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n"
                    f"<|im_start|>assistant\n"
                )

            ids = encode(prompt_str)
            csv = ",".join(str(x) for x in ids)
            proc.stdin.write(f"PROMPT:{csv}|{args.max_tokens}\n")
            proc.stdin.flush()

            print("Qwen2.5-3B (VEK280)> ", end="", flush=True)
            gen_ids = []
            prev_text = ""
            for line in proc.stdout:
                line = line.strip()
                if line.startswith("TOK:"):
                    tid = int(line.split(":", 1)[1])
                    gen_ids.append(tid)
                    cur_text = decode(gen_ids)
                    delta = cur_text[len(prev_text):]
                    if delta:
                        print(delta, end="", flush=True)
                        prev_text = cur_text
                elif line.startswith("DONE:"):
                    _, n_tok, ttft, tps = line.split(":")
                    print(f"\n  [{n_tok} toks | TTFT {ttft} ms | {tps} tok/s]", flush=True)
                    break
    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
        except Exception:
            pass
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
