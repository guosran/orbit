#!/usr/bin/env python3
"""
Full End-to-End Qwen2.5-3B-Instruct Autoregressive Inference Engine on Live VEK280 Silicon!

Architecture (ZERO CPU weight packing, ZERO extra DDR, fixed k_steps=32 -> ZERO RTP hangs):
  - All 36 Transformer layers (252 linear projections) + LM-Head (152,064 vocab) run on:
      VEK280 4-Port PL Layout Engine (300 MHz, 64x Decode zero-pad + on-the-fly micro-tile pack)
      -> 8 Real AIE-ML Cores (native mmul<4,8,8> BF16xBF16->FP32)
      -> 8-Lane PL Output Unpacker
  - Non-linear ops (RMSNorm, RoPE theta=1e6, GQA 16Q/2KV Causal Attention + KV-Cache, SiLU)
    run in FP32 on VEK280 ARM Cortex-A72.
  - All 6.98 GB of real BF16 weights live 100% resident in VEK280's 8 GB XRT LPDDR4 bank (0x50000000000).
"""

import argparse
import ctypes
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


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + bias) >> np.uint32(16)).astype(np.uint16)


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


class Vek280GemmEngine:
    """Thin XRT 2.18 driver pinned to fixed k_steps=32 (K=2048) for infinite zero-hang calls."""

    def __init__(self, xclbin_path: str, init_rtp: bool = False):
        self.lib = ctypes.CDLL("libxrt_coreutil.so.2")
        self.lib.xrtDeviceOpen.argtypes = [ctypes.c_uint]
        self.lib.xrtDeviceOpen.restype = ctypes.c_void_p
        self.lib.xrtDeviceClose.argtypes = [ctypes.c_void_p]
        self.lib.xrtDeviceClose.restype = ctypes.c_int
        self.lib.xrtDeviceLoadXclbinFile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.xrtDeviceLoadXclbinFile.restype = ctypes.c_int
        self.lib.xrtDeviceGetXclbinUUID.argtypes = [ctypes.c_void_p, ctypes.c_char * 16]
        self.lib.xrtDeviceGetXclbinUUID.restype = ctypes.c_int
        self.lib.xrtPLKernelOpen.argtypes = [ctypes.c_void_p, ctypes.c_char * 16, ctypes.c_char_p]
        self.lib.xrtPLKernelOpen.restype = ctypes.c_void_p
        self.lib.xrtKernelClose.argtypes = [ctypes.c_void_p]
        self.lib.xrtKernelClose.restype = ctypes.c_int
        self.lib.xrtKernelArgGroupId.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.xrtKernelArgGroupId.restype = ctypes.c_int
        self.lib.xrtBOAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint32]
        self.lib.xrtBOAlloc.restype = ctypes.c_void_p
        self.lib.xrtBOFree.argtypes = [ctypes.c_void_p]
        self.lib.xrtBOFree.restype = ctypes.c_int
        self.lib.xrtBOMap.argtypes = [ctypes.c_void_p]
        self.lib.xrtBOMap.restype = ctypes.c_void_p
        self.lib.xrtBOSync.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t]
        self.lib.xrtBOSync.restype = ctypes.c_int
        self.lib.xrtRunOpen.argtypes = [ctypes.c_void_p]
        self.lib.xrtRunOpen.restype = ctypes.c_void_p
        self.lib.xrtRunClose.argtypes = [ctypes.c_void_p]
        self.lib.xrtRunClose.restype = ctypes.c_int
        self.lib.xrtRunStart.argtypes = [ctypes.c_void_p]
        self.lib.xrtRunStart.restype = ctypes.c_int
        self.lib.xrtRunWaitFor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        self.lib.xrtRunWaitFor.restype = ctypes.c_int
        self.lib.xrtRunSetArg.restype = ctypes.c_int
        self.lib.xrtGraphOpen.argtypes = [ctypes.c_void_p, ctypes.c_char * 16, ctypes.c_char_p]
        self.lib.xrtGraphOpen.restype = ctypes.c_void_p
        self.lib.xrtGraphRun.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.xrtGraphRun.restype = ctypes.c_int
        self.lib.xrtGraphWaitDone.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.xrtGraphWaitDone.restype = ctypes.c_int
        self.lib.xrtGraphUpdateRTP.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        self.lib.xrtGraphUpdateRTP.restype = ctypes.c_int
        self.lib.xrtGraphClose.argtypes = [ctypes.c_void_p]
        self.lib.xrtGraphClose.restype = ctypes.c_int

        self.dev = self.lib.xrtDeviceOpen(0)
        if not self.dev:
            raise RuntimeError("xrtDeviceOpen(0) failed")
        rc = self.lib.xrtDeviceLoadXclbinFile(self.dev, xclbin_path.encode())
        if rc != 0:
            raise RuntimeError(f"xrtDeviceLoadXclbinFile failed: rc={rc}")
        self.uuid = (ctypes.c_char * 16)()
        self.lib.xrtDeviceGetXclbinUUID(self.dev, self.uuid)

        self.k_act = self.lib.xrtPLKernelOpen(self.dev, self.uuid, b"orbit_pl_act_engine:{act_eng_0}")
        self.k_wgt = self.lib.xrtPLKernelOpen(self.dev, self.uuid, b"orbit_pl_wgt_engine_4port:{wgt_eng_0}")
        self.k_out = self.lib.xrtPLKernelOpen(self.dev, self.uuid, b"orbit_pl_out_unpacker:{out_eng_0}")
        self.graph = self.lib.xrtGraphOpen(self.dev, self.uuid, b"orbit_gemm_graph")
        self.grp = self.lib.xrtKernelArgGroupId(self.k_wgt, 0)

        if init_rtp:
            k_val = ctypes.c_int32(32)  # K = 2048 = 32 * 64
            k_bytes = ctypes.string_at(ctypes.byref(k_val), 4)
            for i in range(8):
                rc = self.lib.xrtGraphUpdateRTP(
                    self.graph, f"orbit_gemm_graph.rtp_k_steps[{i}]".encode(), k_bytes, 4
                )
                if rc != 0:
                    raise RuntimeError(f"xrtGraphUpdateRTP failed: rc={rc}")

        # Reusable scratch BOs (up to M=64, max N=VOCAB_PAD=152064)
        self.bo_a, self.arr_a = self.alloc_bo(64 * HIDDEN * 2)
        self.bo_c, self.arr_c = self.alloc_bo(64 * VOCAB_PAD * 2)
        self.bo_t, self.arr_t = self.alloc_bo(4096)

        self.r_act = self.lib.xrtRunOpen(self.k_act)
        self.r_wgt = self.lib.xrtRunOpen(self.k_wgt)
        self.r_out = self.lib.xrtRunOpen(self.k_out)

        self.hw_cycles_acc = 0
        self.gemm_wall_acc = 0.0
        self.gemm_calls = 0

    def alloc_bo(self, nbytes: int):
        nbytes = max(nbytes, 4096)
        bo = self.lib.xrtBOAlloc(self.dev, nbytes, 0, self.grp)
        if not bo:
            raise RuntimeError(f"xrtBOAlloc({nbytes}) failed")
        ptr = self.lib.xrtBOMap(bo)
        buf = (ctypes.c_uint8 * nbytes).from_address(ptr)
        return bo, np.frombuffer(buf, dtype=np.uint8)

    def sync_to_dev(self, bo, nbytes: int):
        rc = self.lib.xrtBOSync(bo, XCL_BO_SYNC_BO_TO_DEVICE, nbytes, 0)
        if rc != 0:
            raise RuntimeError(f"sync_to_dev failed: rc={rc}")

    def sync_from_dev(self, bo, nbytes: int):
        rc = self.lib.xrtBOSync(bo, XCL_BO_SYNC_BO_FROM_DEVICE, nbytes, 0)
        if rc != 0:
            raise RuntimeError(f"sync_from_dev failed: rc={rc}")

    def gemm_k2048(self, a_f32: np.ndarray, bo_b, N: int) -> np.ndarray:
        """Compute A[M, 2048] @ B[2048, N] on real VEK280 PL Layout Engine + 8 AIE-ML cores."""
        valid_m = a_f32.shape[0]
        assert valid_m <= 64 and a_f32.shape[1] == HIDDEN and N % 256 == 0
        m_tiles = 1
        n_blocks = N // 256
        k_steps = 32
        k_beats = HIDDEN // 8
        n_beats = N // 8

        a_u16 = f32_to_bf16_u16(a_f32)
        nbytes_a = a_u16.nbytes
        nbytes_c = valid_m * N * 2

        t0 = time.perf_counter()
        self.arr_a[:nbytes_a].view(np.uint16)[:] = a_u16.ravel()
        self.sync_to_dev(self.bo_a, nbytes_a)

        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_act), ctypes.c_int(0), ctypes.c_void_p(self.bo_a))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_act), ctypes.c_int(2), ctypes.c_uint32(m_tiles))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_act), ctypes.c_int(3), ctypes.c_uint32(n_blocks))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_act), ctypes.c_int(4), ctypes.c_uint32(k_steps))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_act), ctypes.c_int(5), ctypes.c_uint32(valid_m))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_act), ctypes.c_int(6), ctypes.c_uint32(k_beats))

        for p in range(4):
            self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_wgt), ctypes.c_int(p), ctypes.c_void_p(bo_b))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_wgt), ctypes.c_int(12), ctypes.c_uint32(m_tiles))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_wgt), ctypes.c_int(13), ctypes.c_uint32(n_blocks))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_wgt), ctypes.c_int(14), ctypes.c_uint32(k_steps))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_wgt), ctypes.c_int(15), ctypes.c_uint32(n_beats))

        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_out), ctypes.c_int(8), ctypes.c_void_p(self.bo_c))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_out), ctypes.c_int(9), ctypes.c_void_p(self.bo_t))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_out), ctypes.c_int(10), ctypes.c_uint32(m_tiles))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_out), ctypes.c_int(11), ctypes.c_uint32(n_blocks))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_out), ctypes.c_int(12), ctypes.c_uint32(valid_m))
        self.lib.xrtRunSetArg(ctypes.c_void_p(self.r_out), ctypes.c_int(13), ctypes.c_uint32(n_beats))

        rc_g = self.lib.xrtGraphRun(self.graph, m_tiles * n_blocks)
        if rc_g != 0:
            raise RuntimeError(f"xrtGraphRun failed: rc={rc_g}")
        self.lib.xrtRunStart(self.r_out)
        self.lib.xrtRunStart(self.r_act)
        self.lib.xrtRunStart(self.r_wgt)

        s_act = self.lib.xrtRunWaitFor(self.r_act, 20000)
        s_wgt = self.lib.xrtRunWaitFor(self.r_wgt, 20000)
        s_out = self.lib.xrtRunWaitFor(self.r_out, 20000)
        rc_w = self.lib.xrtGraphWaitDone(self.graph, 20000)
        if s_act != 4 or s_wgt != 4 or s_out != 4 or rc_w != 0:
            raise RuntimeError(f"GEMM failed: act={s_act} wgt={s_wgt} out={s_out} gw={rc_w}")

        self.sync_from_dev(self.bo_c, nbytes_c)
        self.sync_from_dev(self.bo_t, 4096)
        t1 = time.perf_counter()

        self.hw_cycles_acc += int(self.arr_t[:16].view(np.uint64)[1])
        self.gemm_wall_acc += (t1 - t0)
        self.gemm_calls += 1

        return bf16_u16_to_f32(self.arr_c[:nbytes_c].view(np.uint16).reshape(valid_m, N))

    def gemm_down_proj(self, a_f32: np.ndarray, chunk_bos) -> np.ndarray:
        """Compute A[M, 11008] @ B[11008, 2048] via 6 fixed K=2048 hardware chunks."""
        valid_m = a_f32.shape[0]
        acc = np.zeros((valid_m, HIDDEN), dtype=np.float32)
        for c in range(6):
            k0 = c * 2048
            k1 = min(k0 + 2048, INTERMEDIATE)
            if k1 - k0 == 2048:
                sub = a_f32[:, k0:k1]
            else:
                sub = np.zeros((valid_m, 2048), dtype=np.float32)
                sub[:, : k1 - k0] = a_f32[:, k0:k1]
            acc += self.gemm_k2048(sub, chunk_bos[c], HIDDEN)
        return acc


def rms_norm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x * (1.0 / np.sqrt(var + RMS_EPS))) * w


def apply_rope(x: np.ndarray, pos_start: int, cos_tab: np.ndarray, sin_tab: np.ndarray) -> np.ndarray:
    """x: [M, n_heads, head_dim], rotate-half style (Qwen2/Llama)."""
    m = x.shape[0]
    half = HEAD_DIM // 2
    cos = cos_tab[pos_start : pos_start + m, None, :]
    sin = sin_tab[pos_start : pos_start + m, None, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def receive_weights(eng: Vek280GemmEngine, port: int):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", port))
    srv.listen(1)
    print(f"READY_FOR_WEIGHTS on port {port}", flush=True)
    conn, addr = srv.accept()
    print(f"Receiving Qwen2.5-3B-Instruct BF16 weights from {addr} directly into 8 GB XRT LPDDR4...", flush=True)

    t0 = time.perf_counter()
    embed_bo = None
    embed_u16 = None
    lm_head_bo = None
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
            embed_bo, arr = eng.alloc_bo(nbytes)
            recv_exact(conn, arr[:nbytes])
            embed_u16 = arr[:nbytes].view(np.uint16).reshape(VOCAB_SIZE, HIDDEN)
        elif name == "lm_head":
            lm_head_bo, arr = eng.alloc_bo(nbytes)
            recv_exact(conn, arr[:nbytes])
            eng.sync_to_dev(lm_head_bo, nbytes)
        elif name == "model.norm.weight":
            raw = bytearray(nbytes)
            recv_exact(conn, raw)
            final_norm = bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16))
        else:
            # model.layers.<idx>.<rest>
            parts = name.split(".", 3)
            lidx = int(parts[2])
            rest = parts[3]
            if rest.endswith(".bias") or "layernorm" in rest:
                raw = bytearray(nbytes)
                recv_exact(conn, raw)
                layers[lidx][rest] = bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16))
            else:
                bo, arr = eng.alloc_bo(nbytes)
                recv_exact(conn, arr[:nbytes])
                eng.sync_to_dev(bo, nbytes)
                layers[lidx][rest] = bo

    conn.close()
    srv.close()
    dt = time.perf_counter() - t0
    print(f"Loaded {total_bytes/1e9:.2f} GB into VEK280 XRT LPDDR4 in {dt:.1f}s ({total_bytes/1e6/dt:.1f} MB/s)!", flush=True)
    return embed_bo, embed_u16, lm_head_bo, final_norm, layers


def forward_step(eng, x_f32, pos_start, layers, kv_k, kv_v, final_norm, lm_head_bo, cos_tab, sin_tab):
    """Run all 36 Transformer layers + LM-Head (all linear ops on VEK280 PL+AIE-ML!)."""
    m = x_f32.shape[0]
    h = x_f32
    scale = np.float32(1.0 / np.sqrt(HEAD_DIM))

    for l in range(NUM_LAYERS):
        lw = layers[l]
        # 1. Input RMSNorm + QKV projections on VEK280 AIE-ML
        hn = rms_norm(h, lw["input_layernorm.weight"])
        q = eng.gemm_k2048(hn, lw["self_attn.q_proj.weight"], HIDDEN) + lw["self_attn.q_proj.bias"]
        k = eng.gemm_k2048(hn, lw["self_attn.k_proj.weight"], KV_DIM) + lw["self_attn.k_proj.bias"]
        v = eng.gemm_k2048(hn, lw["self_attn.v_proj.weight"], KV_DIM) + lw["self_attn.v_proj.bias"]

        q = apply_rope(q.reshape(m, NUM_Q_HEADS, HEAD_DIM), pos_start, cos_tab, sin_tab)
        k = apply_rope(k.reshape(m, NUM_KV_HEADS, HEAD_DIM), pos_start, cos_tab, sin_tab)
        v = v.reshape(m, NUM_KV_HEADS, HEAD_DIM)

        # Update KV cache
        kv_k[l, pos_start : pos_start + m] = k
        kv_v[l, pos_start : pos_start + m] = v
        seq_len = pos_start + m

        # GQA Causal Attention (16 Q heads, 2 KV heads -> 8 Q heads per KV group)
        attn_out = np.empty((m, NUM_Q_HEADS, HEAD_DIM), dtype=np.float32)
        for kv_h in range(NUM_KV_HEADS):
            k_seq = kv_k[l, :seq_len, kv_h, :]  # [S, D]
            v_seq = kv_v[l, :seq_len, kv_h, :]  # [S, D]
            for g in range(8):
                qh = kv_h * 8 + g
                scores = (q[:, qh, :] @ k_seq.T) * scale  # [M, S]
                if m > 1:
                    # Causal mask for prefill
                    mask = np.triu(np.ones((m, seq_len), dtype=bool), k=pos_start + 1)
                    scores[mask] = -1e9
                scores -= scores.max(axis=-1, keepdims=True)
                probs = np.exp(scores)
                probs /= probs.sum(axis=-1, keepdims=True)
                attn_out[:, qh, :] = probs @ v_seq

        # O projection on VEK280 AIE-ML + residual
        o = eng.gemm_k2048(attn_out.reshape(m, HIDDEN), lw["self_attn.o_proj.weight"], HIDDEN)
        h = h + o

        # 2. Post-attention RMSNorm + SwiGLU FFN on VEK280 AIE-ML + residual
        hn2 = rms_norm(h, lw["post_attention_layernorm.weight"])
        gate = eng.gemm_k2048(hn2, lw["mlp.gate_proj.weight"], INTERMEDIATE)
        up = eng.gemm_k2048(hn2, lw["mlp.up_proj.weight"], INTERMEDIATE)
        silu = gate / (1.0 + np.exp(-np.clip(gate, -30.0, 30.0)))
        ffn_mid = silu * up
        down_chunks = [lw[f"mlp.down_proj.c{c}"] for c in range(6)]
        down = eng.gemm_down_proj(ffn_mid, down_chunks)
        h = h + down

    # 3. Final RMSNorm + LM-Head (only last token row needed for next-token prediction!)
    last_h = rms_norm(h[-1:, :], final_norm)
    logits = eng.gemm_k2048(last_h, lm_head_bo, VOCAB_PAD)[0, :VOCAB_SIZE]
    return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xclbin", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--port", type=int, default=19280)
    ap.add_argument("--prompt", default="What is an FPGA? Answer in one short sentence.")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--init-rtp", action="store_true", help="Set k_steps=32 RTP (use after fresh reboot)")
    args = ap.parse_args()

    tok = QwenTokenizer(args.tokenizer)
    eng = Vek280GemmEngine(args.xclbin, init_rtp=args.init_rtp)
    embed_bo, embed_u16, lm_head_bo, final_norm, layers = receive_weights(eng, args.port)

    # Precompute RoPE cos/sin table (max_seq = 256)
    max_seq = 256
    inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, HEAD_DIM, 2, dtype=np.float32) / HEAD_DIM))
    positions = np.arange(max_seq, dtype=np.float32)
    freqs = np.outer(positions, inv_freq)
    cos_tab = np.cos(freqs).astype(np.float32)
    sin_tab = np.sin(freqs).astype(np.float32)

    kv_k = np.zeros((NUM_LAYERS, max_seq, NUM_KV_HEADS, HEAD_DIM), dtype=np.float32)
    kv_v = np.zeros((NUM_LAYERS, max_seq, NUM_KV_HEADS, HEAD_DIM), dtype=np.float32)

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
    x_prefill = bf16_u16_to_f32(embed_u16[prompt_ids])
    logits = forward_step(eng, x_prefill, 0, layers, kv_k, kv_v, final_norm, lm_head_bo, cos_tab, sin_tab)
    next_id = int(np.argmax(logits))
    t_p1 = time.perf_counter()
    prefill_ms = (t_p1 - t_p0) * 1e3
    prefill_hw_ms = eng.hw_cycles_acc / (PL_FREQ_MHZ * 1e3)
    prefill_gemm_wall_ms = eng.gemm_wall_acc * 1e3
    print(
        f"\n[PREFILL] {len(prompt_ids)} tokens -> TTFT = {prefill_ms:.1f} ms "
        f"(AIE-ML+PL HW={prefill_hw_ms:.1f} ms, GEMM+XRT={prefill_gemm_wall_ms:.1f} ms, "
        f"ARM non-linear={prefill_ms - prefill_gemm_wall_ms:.1f} ms, {eng.gemm_calls} HW calls)",
        flush=True,
    )

    generated = [next_id]
    print("Generated: " + tok.decode([next_id]), end="", flush=True)

    # ---- AUTOREGRESSIVE DECODE ----
    decode_times = []
    decode_hw_times = []
    pos = len(prompt_ids)
    for step in range(1, args.max_tokens):
        if next_id in EOS_TOKENS:
            break
        eng.hw_cycles_acc = 0
        eng.gemm_wall_acc = 0.0
        t_d0 = time.perf_counter()
        x_dec = bf16_u16_to_f32(embed_u16[next_id : next_id + 1])
        logits = forward_step(eng, x_dec, pos, layers, kv_k, kv_v, final_norm, lm_head_bo, cos_tab, sin_tab)
        next_id = int(np.argmax(logits))
        t_d1 = time.perf_counter()
        pos += 1

        d_ms = (t_d1 - t_d0) * 1e3
        d_hw_ms = eng.hw_cycles_acc / (PL_FREQ_MHZ * 1e3)
        decode_times.append(d_ms)
        decode_hw_times.append(d_hw_ms)
        generated.append(next_id)
        if next_id not in EOS_TOKENS:
            print(tok.decode([next_id]), end="", flush=True)

    print("\n")
    print("=" * 72)
    print(f"FULL QWEN2.5-3B-INSTRUCT E2E ON LIVE VEK280 SILICON COMPLETE!")
    print(f"  Prompt tokens  : {len(prompt_ids)}")
    print(f"  Generated toks : {len(generated)} -> {tok.decode(generated)!r}")
    print(f"  Prefill TTFT   : {prefill_ms:.1f} ms (HW={prefill_hw_ms:.1f} ms)")
    if decode_times:
        med_d = float(np.median(decode_times))
        med_hw = float(np.median(decode_hw_times))
        print(f"  Decode latency : {med_d:.1f} ms/tok ({1000.0/med_d:.2f} tok/s) | HW={med_hw:.1f} ms/tok")
    print("=" * 72)


if __name__ == "__main__":
    main()

