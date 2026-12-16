#!/usr/bin/env python3
"""Minimal pure-Python Qwen2.5 BPE tokenizer (uses HuggingFace tokenizer.json, zero deps)."""

import json


def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class QwenTokenizer:
    def __init__(self, tokenizer_json_path: str):
        with open(tokenizer_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = dict(data["model"]["vocab"])
        self.added = {}
        for tok in data.get("added_tokens", []):
            self.added[tok["content"]] = tok["id"]
            self.vocab[tok["content"]] = tok["id"]
        self.id_to_tok = {v: k for k, v in self.vocab.items()}
        self.bpe_ranks = {}
        for rank, m in enumerate(data["model"]["merges"]):
            pair = tuple(m.split(" ")) if isinstance(m, str) else tuple(m)
            self.bpe_ranks[pair] = rank
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}

    def _bpe(self, token: str):
        word = tuple(token)
        if len(word) <= 1:
            return list(word)
        while True:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**12))
            if best not in self.bpe_ranks:
                break
            a, b = best
            new_word = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        return list(word)

    def encode(self, text: str):
        # Split on special added tokens like <|im_start|>, <|im_end|>
        specials = sorted(self.added.keys(), key=len, reverse=True)
        parts = [text]
        for sp in specials:
            new_parts = []
            for p in parts:
                if p in self.added:
                    new_parts.append(p)
                else:
                    segs = p.split(sp)
                    for idx, s in enumerate(segs):
                        if s:
                            new_parts.append(s)
                        if idx + 1 < len(segs):
                            new_parts.append(sp)
            parts = new_parts

        ids = []
        for p in parts:
            if p in self.added:
                ids.append(self.added[p])
            else:
                # Word-level split preserving leading spaces
                words = []
                cur = ""
                for ch in p:
                    if ch in (" ", "\n", "\t") and cur:
                        words.append(cur)
                        cur = ch
                    else:
                        cur += ch
                if cur:
                    words.append(cur)
                for w in words:
                    enc = "".join(self.b2u[b] for b in w.encode("utf-8"))
                    for tok in self._bpe(enc):
                        ids.append(self.vocab[tok])
        return ids

    def decode(self, ids) -> str:
        out_bytes = bytearray()
        out_str = []
        for tid in ids:
            tok = self.id_to_tok.get(int(tid), "")
            if tok in self.added:
                if out_bytes:
                    out_str.append(out_bytes.decode("utf-8", errors="replace"))
                    out_bytes.clear()
                out_str.append(tok)
            else:
                for ch in tok:
                    if ch in self.u2b:
                        out_bytes.append(self.u2b[ch])
        if out_bytes:
            out_str.append(out_bytes.decode("utf-8", errors="replace"))
        return "".join(out_str)

