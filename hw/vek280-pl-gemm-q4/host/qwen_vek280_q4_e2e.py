#!/usr/bin/env python3
"""
Full End-to-End Qwen2.5-3B-Instruct Autoregressive Inference Engine on Live VEK280 Silicon!
PHASE 2:
  - 4-Port PL Zero-DSP Q4_G32 Online Dequantizer (38.4 GB/s BF16 peak @ 300 MHz, 3.56x less LPDDR4)
  - Stream-Fed Dynamic k_steps (ZERO RTP locks! Full un-chunked down_proj K=11008 in 1 HW call -> 253 calls/tok!)
  - 8-Core AIE-ML Native mmul<4,8,8> BF16 GEMM (M_TILE=32, 1:1 cycle-aligned with PL dequantizer)
  - Cross-Compiled ARM64 C99 NEON Non-Linear Ops + Single-Call C XRT GEMM Driver (libqwen_arm_ops.so)
"""

import argparse
import ctypes
import os
import socket
import struct
import time
import numpy as np

from qwen_tokenizer import QwenTokenizer

XCL_BO_SYNC_BO_TO_DEVICE = 0
XCL_BO_SYNC_BO_FROM_DEVICE = 1
PL_FREQ_MHZ = 300.0

# Qwen2.5-3B-Instruct exact hyperparameters
HIDDEN = 2048
INTERMEDIATE = 11008
NUM_LAYERS = 36
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 128
KV_DIM = NUM_KV_HEADS * HEAD_DIM  # 256
VOCAB_SIZE = 151936
VOCAB_PAD = 152064  # 594 * 256
RMS_EPS = 1e-6
ROPE_THETA = 1000000.0
EOS_TOKENS = {151645, 151643}
MAX_PROMPT_M = 128


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def recv_exact(sock: socket.socket, buf) -> None:
    view = memoryview(buf)
    total = len(view)
    got = 0
    while got < total:
        n = sock.recv_into(view[got:])
        if n <= 0:
            raise ConnectionError("Unexpected EOF while receiving weights")
        got += n


class Vek280Q4QwenEngine:
    def __init__(self, xclbin_path: str, ops_so_path: str):
        self.xrt = ctypes.CDLL("libxrt_coreutil.so.2")
        self.ops = ctypes.CDLL(ops_so_path)

        # XRT setup prototypes
        self.xrt.xrtDeviceOpen.argtypes = [ctypes.c_uint]
        self.xrt.xrtDeviceOpen.restype = ctypes.c_void_p
        self.xrt.xrtDeviceLoadXclbinFile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.xrt.xrtDeviceLoadXclbinFile.restype = ctypes.c_int
        self.xrt.xrtDeviceGetXclbinUUID.argtypes = [ctypes.c_void_p, ctypes.c_char * 16]
        self.xrt.xrtDeviceGetXclbinUUID.restype = ctypes.c_int
        self.xrt.xrtPLKernelOpen.argtypes = [ctypes.c_void_p, ctypes.c_char * 16, ctypes.c_char_p]
        self.xrt.xrtPLKernelOpen.restype = ctypes.c_void_p
        self.xrt.xrtKernelArgGroupId.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.xrt.xrtKernelArgGroupId.restype = ctypes.c_int
        self.xrt.xrtBOAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint32]
        self.xrt.xrtBOAlloc.restype = ctypes.c_void_p
        self.xrt.xrtBOMap.argtypes = [ctypes.c_void_p]
        self.xrt.xrtBOMap.restype = ctypes.c_void_p
        self.xrt.xrtBOSync.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t]
        self.xrt.xrtBOSync.restype = ctypes.c_int
        self.xrt.xrtRunOpen.argtypes = [ctypes.c_void_p]
        self.xrt.xrtRunOpen.restype = ctypes.c_void_p
        self.xrt.xrtGraphOpen.argtypes = [ctypes.c_void_p, ctypes.c_char * 16, ctypes.c_char_p]
        self.xrt.xrtGraphOpen.restype = ctypes.c_void_p

        # ARM64 C99 ops + single-call XRT dispatcher prototypes
        self.ops.xrt_fast_init.restype = ctypes.c_int
        self.ops.xrt_run_gemm_q4.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
        ]
        self.ops.xrt_run_gemm_q4.restype = ctypes.c_int

        self.ops.rms_norm_bf16_out.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float
        ]
        self.ops.bf16_add_bias_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int
        ]
        self.ops.bf16_res_add_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self.ops.apply_rope_inplace.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
        ]
        self.ops.gqa_causal_attn_bf16_out.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int
        ]
        self.ops.swiglu_bf16_out.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        self.ops.argmax_bf16.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.ops.argmax_bf16.restype = ctypes.c_int

        if self.ops.xrt_fast_init() != 0:
            raise RuntimeError("xrt_fast_init failed")

        self.dev = self.xrt.xrtDeviceOpen(0)
        if not self.dev:
            raise RuntimeError("xrtDeviceOpen(0) failed")
        rc = self.xrt.xrtDeviceLoadXclbinFile(self.dev, xclbin_path.encode())
        if rc != 0:
            raise RuntimeError(f"xrtDeviceLoadXclbinFile failed: rc={rc}")
        self.uuid = (ctypes.c_char * 16)()
        self.xrt.xrtDeviceGetXclbinUUID(self.dev, self.uuid)

        self.k_act = self.xrt.xrtPLKernelOpen(self.dev, self.uuid, b"orbit_pl_act_engine_v2:{act_eng_0}")
        self.k_wgt = self.xrt.xrtPLKernelOpen(self.dev, self.uuid, b"orbit_pl_wgt_q4_4port:{wgt_eng_0}")
        self.k_out = self.xrt.xrtPLKernelOpen(self.dev, self.uuid, b"orbit_pl_out_unpacker_v2:{out_eng_0}")
        self.graph = self.xrt.xrtGraphOpen(self.dev, self.uuid, b"orbit_gemm_q4_graph")
        self.grp = self.xrt.xrtKernelArgGroupId(self.k_wgt, 0)

        self.r_act = self.xrt.xrtRunOpen(self.k_act)
        self.r_wgt = self.xrt.xrtRunOpen(self.k_wgt)
        self.r_out = self.xrt.xrtRunOpen(self.k_out)

        # Reusable scratch BOs (zero dynamic allocation during inference!)
        self.bo_a, self.arr_a, self.ptr_a = self.alloc_bo(MAX_PROMPT_M * INTERMEDIATE * 2)
        c_bytes = max(MAX_PROMPT_M * INTERMEDIATE, VOCAB_PAD) * 2
        self.bo_c, self.arr_c, self.ptr_c = self.alloc_bo(c_bytes)
        self.bo_c2, self.arr_c2, self.ptr_c2 = self.alloc_bo(MAX_PROMPT_M * INTERMEDIATE * 2)
        self.bo_t, self.arr_t, self.ptr_t = self.alloc_bo(4096)

        self.hw_cycles_acc = 0
        self.gemm_wall_acc = 0.0
        self.gemm_calls = 0

    def alloc_bo(self, nbytes: int):
        nbytes = max(nbytes, 4096)
        bo = self.xrt.xrtBOAlloc(self.dev, nbytes, 0, self.grp)
        if not bo:
            raise RuntimeError(f"xrtBOAlloc({nbytes}) failed")
        ptr = self.xrt.xrtBOMap(bo)
        buf = (ctypes.c_uint8 * nbytes).from_address(ptr)
        return bo, np.frombuffer(buf, dtype=np.uint8), ptr

    def sync_to_dev(self, bo, nbytes: int):
        rc = self.xrt.xrtBOSync(bo, XCL_BO_SYNC_BO_TO_DEVICE, nbytes, 0)
        if rc != 0:
            raise RuntimeError(f"sync_to_dev failed: rc={rc}")

    def gemm_q4(self, q4_bos, valid_m: int, K: int, N: int, sync_a: bool = True, out_slot: int = 0):
        """Run A[valid_m, K] (already in bo_a BF16!) @ Q4_B[K, N] -> bo_c (or bo_c2) BF16."""
        m_tiles = (valid_m + 31) // 32
        n_blocks = N // 256
        k_steps = K // 64
        k_beats = K // 8
        n_beats = N // 8
        nbytes_a = valid_m * K * 2
        nbytes_c = valid_m * N * 2
        bo_out = self.bo_c if out_slot == 0 else self.bo_c2

        t0 = time.perf_counter()
        rc = self.ops.xrt_run_gemm_q4(
            self.graph, self.r_act, self.r_wgt, self.r_out,
            self.bo_a, q4_bos[0], q4_bos[1], q4_bos[2], q4_bos[3], bo_out, self.bo_t,
            m_tiles, n_blocks, k_steps, valid_m, k_beats, n_beats,
            nbytes_a, nbytes_c, 1 if sync_a else 0, 1,
        )
        t1 = time.perf_counter()
        if rc != 0:
            raise RuntimeError(f"xrt_run_gemm_q4 failed: rc={rc} (M={valid_m}, K={K}, N={N})")

        self.hw_cycles_acc += int(self.arr_t[:16].view(np.uint64)[1])
        self.gemm_wall_acc += (t1 - t0)
        self.gemm_calls += 1


def receive_q4_weights(eng: Vek280Q4QwenEngine, port: int):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    print(f"READY_FOR_Q4_WEIGHTS on port {port}", flush=True)
    conn, addr = srv.accept()
    print(f"Receiving Qwen2.5-3B-Instruct Q4_G32 weights from {addr} into 8 GB XRT LPDDR4...", flush=True)

    t0 = time.perf_counter()
    embed_bo = None
    embed_u16 = None
    lm_head_bos = [None, None, None, None]
    final_norm = None
    layers = [{} for _ in range(NUM_LAYERS)]
    total_bytes = 0

    hdr_len_buf = bytearray(4)
    size_buf = bytearray(8)

    while True:
        recv_exact(conn, hdr_len_buf)
        nlen = struct.unpack("<I", hdr_len_buf)[0]
        if nlen == 0:
            break
        name_buf = bytearray(nlen)
        recv_exact(conn, name_buf)
        name = name_buf.decode("utf-8")
        recv_exact(conn, size_buf)
        nbytes = struct.unpack("<Q", size_buf)[0]
        total_bytes += nbytes

        if name == "embed_tokens":
            embed_bo, arr, _ = eng.alloc_bo(nbytes)
            recv_exact(conn, arr[:nbytes])
            embed_u16 = arr[:nbytes].view(np.uint16).reshape(VOCAB_SIZE, HIDDEN)
        elif name.startswith("lm_head.p"):
            p = int(name[-1])
            bo, arr, _ = eng.alloc_bo(nbytes)
            recv_exact(conn, arr[:nbytes])
            eng.sync_to_dev(bo, nbytes)
            lm_head_bos[p] = bo
        elif name == "model.norm.weight":
            raw = bytearray(nbytes)
            recv_exact(conn, raw)
            final_norm = np.ascontiguousarray(bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16)))
        else:
            # model.layers.<idx>.<rest>
            parts = name.split(".", 3)
            lidx = int(parts[2])
            rest = parts[3]
            if rest.endswith(".bias") or "layernorm" in rest:
                raw = bytearray(nbytes)
                recv_exact(conn, raw)
                layers[lidx][rest] = np.ascontiguousarray(bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16)))
            else:
                # <proj_name>.p<0..3>
                base_name, p_tag = rest.rsplit(".p", 1)
                p = int(p_tag)
                bo, arr, _ = eng.alloc_bo(nbytes)
                recv_exact(conn, arr[:nbytes])
                eng.sync_to_dev(bo, nbytes)
                if base_name not in layers[lidx]:
                    layers[lidx][base_name] = [None, None, None, None]
                layers[lidx][base_name][p] = bo

    conn.close()
    srv.close()
    dt = time.perf_counter() - t0
    print(f"Loaded {total_bytes/1e9:.2f} GB Q4_G32 weights into VEK280 XRT LPDDR4 in {dt:.1f}s ({total_bytes/1e6/dt:.1f} MB/s)!", flush=True)
    return embed_bo, embed_u16, lm_head_bos, final_norm, layers


def forward_step_q4(eng: Vek280Q4QwenEngine, h: np.ndarray, pos_start: int,
                    layers, kv_k, kv_v, final_norm, lm_head_bos, cos_tab, sin_tab,
                    q_buf, k_buf, v_buf) -> int:
    """
    Zero-allocation forward pass across all 36 layers + LM-Head!
    Returns greedy argmax next token ID.
    """
    m = h.shape[0]
    ops = eng.ops
    h_ptr = h.ctypes.data
    q_ptr = q_buf.ctypes.data
    k_ptr = k_buf.ctypes.data
    v_ptr = v_buf.ctypes.data
    cos_ptr = cos_tab.ctypes.data
    sin_ptr = sin_tab.ctypes.data
    seq_len = pos_start + m

    for l in range(NUM_LAYERS):
        lw = layers[l]

        # 1. Fused RMSNorm -> direct BF16 into bo_a!
        ops.rms_norm_bf16_out(h_ptr, lw["input_layernorm.weight"].ctypes.data, eng.ptr_a, m, HIDDEN, RMS_EPS)

        # Q, K, V projections on VEK280 Q4 PL+AIE-ML (K & V reuse already-synced bo_a!)
        eng.gemm_q4(lw["self_attn.q_proj.weight"], m, HIDDEN, HIDDEN, sync_a=True, out_slot=0)
        ops.bf16_add_bias_f32(eng.ptr_c, lw["self_attn.q_proj.bias"].ctypes.data, q_ptr, m, HIDDEN)

        eng.gemm_q4(lw["self_attn.k_proj.weight"], m, HIDDEN, KV_DIM, sync_a=False, out_slot=0)
        ops.bf16_add_bias_f32(eng.ptr_c, lw["self_attn.k_proj.bias"].ctypes.data, k_ptr, m, KV_DIM)

        eng.gemm_q4(lw["self_attn.v_proj.weight"], m, HIDDEN, KV_DIM, sync_a=False, out_slot=0)
        ops.bf16_add_bias_f32(eng.ptr_c, lw["self_attn.v_proj.bias"].ctypes.data, v_ptr, m, KV_DIM)

        # In-place RoPE on Q and K
        ops.apply_rope_inplace(q_ptr, m, NUM_Q_HEADS, HEAD_DIM, cos_ptr, sin_ptr, pos_start)
        ops.apply_rope_inplace(k_ptr, m, NUM_KV_HEADS, HEAD_DIM, cos_ptr, sin_ptr, pos_start)

        # Store K, V into layer KV cache
        kv_k[l, pos_start : pos_start + m] = k_buf[:m].reshape(m, NUM_KV_HEADS, HEAD_DIM)
        kv_v[l, pos_start : pos_start + m] = v_buf[:m].reshape(m, NUM_KV_HEADS, HEAD_DIM)

        # Fused GQA Causal Attention -> direct BF16 into bo_a!
        ops.gqa_causal_attn_bf16_out(
            q_ptr, kv_k[l].ctypes.data, kv_v[l].ctypes.data, eng.ptr_a,
            m, seq_len, pos_start, NUM_Q_HEADS, NUM_KV_HEADS, HEAD_DIM,
        )

        # O projection on VEK280 + fused residual add directly into h
        eng.gemm_q4(lw["self_attn.o_proj.weight"], m, HIDDEN, HIDDEN, sync_a=True, out_slot=0)
        ops.bf16_res_add_f32(eng.ptr_c, h_ptr, m * HIDDEN)

        # 2. Fused Post-Attention RMSNorm -> direct BF16 into bo_a!
        ops.rms_norm_bf16_out(h_ptr, lw["post_attention_layernorm.weight"].ctypes.data, eng.ptr_a, m, HIDDEN, RMS_EPS)

        # Gate (bo_c) & Up (bo_c2, reuses synced bo_a!)
        eng.gemm_q4(lw["mlp.gate_proj.weight"], m, HIDDEN, INTERMEDIATE, sync_a=True, out_slot=0)
        eng.gemm_q4(lw["mlp.up_proj.weight"], m, HIDDEN, INTERMEDIATE, sync_a=False, out_slot=1)

        # Fused SwiGLU(bo_c, bo_c2) -> direct BF16 into bo_a!
        ops.swiglu_bf16_out(eng.ptr_c, eng.ptr_c2, eng.ptr_a, m * INTERMEDIATE)

        # FULL UN-CHUNKED down_proj (K=11008, k_steps=172 in ONE SINGLE HW CALL!) + fused residual add
        eng.gemm_q4(lw["mlp.down_proj.weight"], m, INTERMEDIATE, HIDDEN, sync_a=True, out_slot=0)
        ops.bf16_res_add_f32(eng.ptr_c, h_ptr, m * HIDDEN)

    # 3. Final RMSNorm on last token row -> direct BF16 into bo_a -> LM-Head -> direct BF16 argmax!
    last_row_ptr = h_ptr + (m - 1) * HIDDEN * 4
    ops.rms_norm_bf16_out(last_row_ptr, final_norm.ctypes.data, eng.ptr_a, 1, HIDDEN, RMS_EPS)
    eng.gemm_q4(lm_head_bos, 1, HIDDEN, VOCAB_PAD, sync_a=True, out_slot=0)
    return int(ops.argmax_bf16(eng.ptr_c, VOCAB_SIZE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xclbin", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--ops-so", default=os.path.join(os.path.dirname(__file__), "libqwen_arm_ops.so"))
    ap.add_argument("--port", type=int, default=19280)
    ap.add_argument("--prompt", default="What is an FPGA? Answer in one short sentence.")
    ap.add_argument("--max-tokens", type=int, default=24)
    args = ap.parse_args()

    tok = QwenTokenizer(args.tokenizer)
    eng = Vek280Q4QwenEngine(args.xclbin, args.ops_so)
    embed_bo, embed_u16, lm_head_bos, final_norm, layers = receive_q4_weights(eng, args.port)

    max_seq = 512
    inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, HEAD_DIM, 2, dtype=np.float32) / HEAD_DIM))
    positions = np.arange(max_seq, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)
    cos_tab = np.ascontiguousarray(np.cos(freqs).astype(np.float32))
    sin_tab = np.ascontiguousarray(np.sin(freqs).astype(np.float32))

    kv_k = np.zeros((NUM_LAYERS, max_seq, NUM_KV_HEADS, HEAD_DIM), dtype=np.float32)
    kv_v = np.zeros((NUM_LAYERS, max_seq, NUM_KV_HEADS, HEAD_DIM), dtype=np.float32)
    q_buf = np.zeros((MAX_PROMPT_M, HIDDEN), dtype=np.float32)
    k_buf = np.zeros((MAX_PROMPT_M, KV_DIM), dtype=np.float32)
    v_buf = np.zeros((MAX_PROMPT_M, KV_DIM), dtype=np.float32)

    chat_prompt = (
        f"<|im_start|>system\nYou are a concise helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{args.prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    prompt_ids = tok.encode(chat_prompt)
    print(f"\nPrompt ({len(prompt_ids)} tokens): {args.prompt}", flush=True)
    print(f"Token IDs: {prompt_ids}", flush=True)

    # ---- PREFILL ----
    eng.hw_cycles_acc = 0
    eng.gemm_wall_acc = 0.0
    eng.gemm_calls = 0
    t_p0 = time.perf_counter()
    h_prefill = np.ascontiguousarray(bf16_u16_to_f32(embed_u16[prompt_ids]))
    next_id = forward_step_q4(
        eng, h_prefill, 0, layers, kv_k, kv_v, final_norm, lm_head_bos, cos_tab, sin_tab,
        q_buf, k_buf, v_buf,
    )
    t_p1 = time.perf_counter()
    prefill_ms = (t_p1 - t_p0) * 1e3
    prefill_hw_ms = eng.hw_cycles_acc / (PL_FREQ_MHZ * 1e3)
    prefill_gemm_wall_ms = eng.gemm_wall_acc * 1e3
    print(
        f"\n[PHASE 2 PREFILL] {len(prompt_ids)} tokens -> TTFT = {prefill_ms:.1f} ms "
        f"(AIE-ML+PL HW={prefill_hw_ms:.1f} ms, GEMM+XRT={prefill_gemm_wall_ms:.1f} ms, "
        f"ARM C non-linear={prefill_ms - prefill_gemm_wall_ms:.1f} ms, {eng.gemm_calls} HW calls)",
        flush=True,
    )

    generated = [next_id]
    print("Generated: " + tok.decode([next_id]), end="", flush=True)

    # ---- AUTOREGRESSIVE DECODE ----
    decode_times = []
    decode_hw_times = []
    decode_gemm_walls = []
    pos = len(prompt_ids)
    h_dec = np.zeros((1, HIDDEN), dtype=np.float32)

    for step in range(1, args.max_tokens):
        if next_id in EOS_TOKENS:
            break
        eng.hw_cycles_acc = 0
        eng.gemm_wall_acc = 0.0
        eng.gemm_calls = 0
        t_d0 = time.perf_counter()
        h_dec[0] = bf16_u16_to_f32(embed_u16[next_id])
        next_id = forward_step_q4(
            eng, h_dec, pos, layers, kv_k, kv_v, final_norm, lm_head_bos, cos_tab, sin_tab,
            q_buf, k_buf, v_buf,
        )
        t_d1 = time.perf_counter()
        pos += 1

        d_ms = (t_d1 - t_d0) * 1e3
        d_hw_ms = eng.hw_cycles_acc / (PL_FREQ_MHZ * 1e3)
        d_gw_ms = eng.gemm_wall_acc * 1e3
        decode_times.append(d_ms)
        decode_hw_times.append(d_hw_ms)
        decode_gemm_walls.append(d_gw_ms)
        generated.append(next_id)
        if next_id not in EOS_TOKENS:
            print(tok.decode([next_id]), end="", flush=True)

    print("\n")
    print("=" * 76)
    print("PHASE 2 FULL QWEN2.5-3B-INSTRUCT Q4_G32 E2E ON LIVE VEK280 SILICON COMPLETE!")
    print(f"  Prompt tokens  : {len(prompt_ids)}")
    print(f"  Generated toks : {len(generated)} -> {tok.decode(generated)!r}")
    print(f"  Prefill TTFT   : {prefill_ms:.1f} ms (HW={prefill_hw_ms:.1f} ms, GEMM+XRT={prefill_gemm_wall_ms:.1f} ms, ARM C={prefill_ms - prefill_gemm_wall_ms:.1f} ms)")
    if decode_times:
        med_d = float(np.median(decode_times))
        med_hw = float(np.median(decode_hw_times))
        med_gw = float(np.median(decode_gemm_walls))
        print(
            f"  Decode latency : {med_d:.1f} ms/tok ({1000.0/med_d:.2f} tok/s) | "
            f"HW={med_hw:.1f} ms, GEMM+XRT={med_gw:.1f} ms, ARM C={med_d - med_gw:.1f} ms"
        )
    print("=" * 76)


if __name__ == "__main__":
    main()
