// Fast C++17 Qwen2.5-3B-Instruct Safetensors -> Fused QKV + GateUp 512-bit Q4_G32 Streamer
// Zero FPGA rebuild! Concatenates per-port 512-bit Q4 tiles along N:
//   - qkv_proj     : [2048, 2048+256+256 = 2560]  (n_blocks = 10 -> 1 HW call instead of 3!)
//   - gate_up_proj : [2048, 11008+11008 = 22016]  (n_blocks = 86 -> 1 HW call instead of 2!)
// Cuts HW calls per token from 253 -> 145 (-42.7%) with 100% bit-identical math!
//
// Compile: g++ -O3 -std=c++17 -fopenmp stream_qwen_q4_512_fused_weights.cpp -o stream_qwen_q4_512_fused_weights

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

struct TensorLoc {
  std::string file;
  uint64_t data_begin = 0;
  uint64_t data_end = 0;
  std::vector<uint64_t> shape;
};

static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

static inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  uint32_t bias = 0x7FFF + ((u >> 16) & 1);
  return uint16_t((u + bias) >> 16);
}

static void send_all(int fd, const void *buf, size_t len) {
  const uint8_t *p = static_cast<const uint8_t *>(buf);
  while (len > 0) {
    ssize_t n = send(fd, p, len, 0);
    if (n <= 0) throw std::runtime_error("TCP send failed");
    p += n;
    len -= size_t(n);
  }
}

static void send_tensor(int fd, const std::string &name, const void *data, uint64_t nbytes) {
  uint32_t nlen = uint32_t(name.size());
  send_all(fd, &nlen, 4);
  send_all(fd, name.data(), nlen);
  send_all(fd, &nbytes, 8);
  send_all(fd, data, size_t(nbytes));
}

static void parse_safetensors_file(const std::string &path,
                                   std::map<std::string, TensorLoc> &out) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("Failed to open " + path);
  uint64_t hlen = 0;
  if (read(fd, &hlen, 8) != 8) throw std::runtime_error("read hlen failed");
  std::string hdr(hlen, '\0');
  if (read(fd, hdr.data(), hlen) != ssize_t(hlen)) throw std::runtime_error("read hdr failed");
  close(fd);

  const uint64_t base_off = 8 + hlen;
  size_t pos = 0;
  auto skip_ws = [&]() {
    while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t')) ++pos;
  };
  auto parse_str = [&]() -> std::string {
    skip_ws(); ++pos;
    std::string s;
    while (pos < hdr.size() && hdr[pos] != '"') {
      if (hdr[pos] == '\\' && pos + 1 < hdr.size()) ++pos;
      s.push_back(hdr[pos++]);
    }
    ++pos;
    return s;
  };
  auto parse_u64 = [&]() -> uint64_t {
    skip_ws();
    uint64_t v = 0;
    while (pos < hdr.size() && hdr[pos] >= '0' && hdr[pos] <= '9') v = v * 10 + uint64_t(hdr[pos++] - '0');
    return v;
  };
  auto skip_value = [&](auto &self) -> void {
    skip_ws();
    if (pos >= hdr.size()) return;
    if (hdr[pos] == '"') {
      (void)parse_str();
    } else if (hdr[pos] == '{') {
      ++pos;
      while (pos < hdr.size()) {
        skip_ws();
        if (hdr[pos] == '}') { ++pos; break; }
        (void)parse_str();
        skip_ws(); if (hdr[pos] == ':') ++pos;
        self(self);
        skip_ws(); if (hdr[pos] == ',') ++pos;
      }
    } else if (hdr[pos] == '[') {
      ++pos;
      while (pos < hdr.size()) {
        skip_ws();
        if (hdr[pos] == ']') { ++pos; break; }
        self(self);
        skip_ws(); if (hdr[pos] == ',') ++pos;
      }
    } else {
      while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']') ++pos;
    }
  };

  skip_ws(); ++pos;
  while (pos < hdr.size()) {
    skip_ws();
    if (hdr[pos] == '}') break;
    std::string key = parse_str();
    skip_ws(); if (hdr[pos] == ':') ++pos;
    skip_ws();
    if (key == "__metadata__") {
      skip_value(skip_value);
    } else {
      TensorLoc loc;
      loc.file = path;
      ++pos;
      while (pos < hdr.size()) {
        skip_ws();
        if (hdr[pos] == '}') { ++pos; break; }
        std::string f = parse_str();
        skip_ws(); if (hdr[pos] == ':') ++pos;
        skip_ws();
        if (f == "shape") {
          ++pos;
          while (pos < hdr.size()) {
            skip_ws();
            if (hdr[pos] == ']') { ++pos; break; }
            loc.shape.push_back(parse_u64());
            skip_ws(); if (hdr[pos] == ',') ++pos;
          }
        } else if (f == "data_offsets") {
          ++pos;
          loc.data_begin = base_off + parse_u64();
          skip_ws(); if (hdr[pos] == ',') ++pos;
          loc.data_end = base_off + parse_u64();
          skip_ws(); if (hdr[pos] == ']') ++pos;
        } else {
          skip_value(skip_value);
        }
        skip_ws(); if (hdr[pos] == ',') ++pos;
      }
      out[key] = std::move(loc);
    }
    skip_ws(); if (hdr[pos] == ',') ++pos;
  }
}

struct MappedFile {
  int fd = -1;
  void *ptr = nullptr;
  size_t size = 0;
  MappedFile(const std::string &path) {
    fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("open failed: " + path);
    struct stat st;
    fstat(fd, &st);
    size = size_t(st.st_size);
    ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
  }
  ~MappedFile() {
    if (ptr && ptr != MAP_FAILED) munmap(ptr, size);
    if (fd >= 0) close(fd);
  }
};

static void quantize_append_4ports_512(
    const uint16_t *w_nk,
    uint64_t N_orig,
    uint64_t K,
    uint64_t N_pad,
    std::vector<uint8_t> port_bufs[4],
    bool append) {
  const uint64_t n_blocks = N_pad / 256;
  const uint64_t k_steps  = K / 256;
  const uint64_t add_bytes = n_blocks * k_steps * 144ULL * 64ULL;
  uint64_t base_off[4];
  for (int p = 0; p < 4; ++p) {
    base_off[p] = append ? port_bufs[p].size() : 0ULL;
    port_bufs[p].resize(size_t(base_off[p] + add_bytes), 0);
  }

  #pragma omp parallel for schedule(static)
  for (uint64_t nb = 0; nb < n_blocks; ++nb) {
    for (uint64_t kb = 0; kb < k_steps; ++kb) {
      for (int p = 0; p < 4; ++p) {
        uint8_t *tile = port_bufs[p].data() + base_off[p] + (nb * k_steps + kb) * 144ULL * 64ULL;
        uint16_t scales[4][64][2];

        for (int s = 0; s < 4; ++s) {
          uint64_t k_base_s = kb * 256 + uint64_t(s) * 64;
          for (int r = 0; r < 64; ++r) {
            uint64_t k_idx = k_base_s + uint64_t(r);
            for (int side = 0; side < 2; ++side) {
              uint64_t n_base = nb * 256 + uint64_t(p) * 64 + uint64_t(side) * 32;
              float vals[32];
              float max_abs = 0.0f;
              for (int j = 0; j < 32; ++j) {
                uint64_t n_idx = n_base + uint64_t(j);
                float v = (n_idx < N_orig) ? bf16_to_f32(w_nk[n_idx * K + k_idx]) : 0.0f;
                vals[j] = v;
                float av = std::fabs(v);
                if (av > max_abs) max_abs = av;
              }
              uint16_t sc_bf16 = (max_abs > 0.0f) ? f32_to_bf16(max_abs / 7.0f) : 0;
              float sc_f32 = bf16_to_f32(sc_bf16);
              float inv_sc = (sc_f32 > 0.0f) ? (1.0f / sc_f32) : 0.0f;
              scales[s][r][side] = sc_bf16;

              uint8_t *dst = tile + uint64_t(2 * r + side) * 64ULL + uint64_t(s) * 16ULL;
              for (int byte_i = 0; byte_i < 16; ++byte_i) {
                int q0 = int(std::lrintf(vals[2 * byte_i + 0] * inv_sc));
                int q1 = int(std::lrintf(vals[2 * byte_i + 1] * inv_sc));
                q0 = std::max(-8, std::min(7, q0));
                q1 = std::max(-8, std::min(7, q1));
                dst[byte_i] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
              }
            }
          }

          for (int sc_idx = 0; sc_idx < 16; ++sc_idx) {
            uint16_t *sc_dst = reinterpret_cast<uint16_t *>(
                tile + uint64_t(128 + sc_idx) * 64ULL + uint64_t(s) * 16ULL);
            int r0 = sc_idx * 4;
            for (int rr = 0; rr < 4; ++rr) {
              sc_dst[2 * rr + 0] = scales[s][r0 + rr][0];
              sc_dst[2 * rr + 1] = scales[s][r0 + rr][1];
            }
          }
        }
      }
    }
  }
}

int main(int argc, char **argv) {
  if (argc < 4) {
    std::cerr << "Usage: " << argv[0] << " <vek280_ip> <port> <model_dir>\n";
    return 1;
  }
  std::string ip = argv[1];
  int port = std::atoi(argv[2]);
  std::string dir = argv[3];

  std::string f1 = dir + "/model-00001-of-00002.safetensors";
  std::string f2 = dir + "/model-00002-of-00002.safetensors";
  std::map<std::string, TensorLoc> locs;
  parse_safetensors_file(f1, locs);
  parse_safetensors_file(f2, locs);
  std::cout << "Parsed " << locs.size() << " tensors. Streaming FUSED QKV+GateUp 512-bit Q4_G32...\n";

  MappedFile mf1(f1), mf2(f2);
  auto get_ptr = [&](const TensorLoc &loc) -> const uint16_t * {
    const uint8_t *base = static_cast<const uint8_t *>(loc.file == f1 ? mf1.ptr : mf2.ptr);
    return reinterpret_cast<const uint16_t *>(base + loc.data_begin);
  };

  int sock = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(uint16_t(port));
  inet_pton(AF_INET, ip.c_str(), &addr.sin_addr);
  if (connect(sock, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
    perror("connect");
    return 1;
  }

  std::vector<uint8_t> pbufs[4];
  auto flush_4ports = [&](const std::string &name) {
    for (int p = 0; p < 4; ++p)
      send_tensor(sock, name + ".p" + std::to_string(p), pbufs[p].data(), pbufs[p].size());
  };

  {
    const auto &loc = locs.at("model.embed_tokens.weight");
    uint64_t V = loc.shape[0], H = loc.shape[1];
    send_tensor(sock, "embed_tokens", get_ptr(loc), V * H * 2);
    uint64_t V_pad = ((V + 255) / 256) * 256;
    quantize_append_4ports_512(get_ptr(loc), V, H, V_pad, pbufs, false);
    flush_4ports("lm_head");
    std::cout << "  Sent embed_tokens (622 MB BF16) + lm_head (175 MB Q4_G32)\n" << std::flush;
  }

  {
    const auto &loc = locs.at("model.norm.weight");
    send_tensor(sock, "model.norm.weight", get_ptr(loc), loc.data_end - loc.data_begin);
  }

  for (int l = 0; l < 36; ++l) {
    std::string pfx = "model.layers." + std::to_string(l) + ".";
    for (const char *suf : {"input_layernorm.weight", "post_attention_layernorm.weight",
                            "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"}) {
      std::string k = pfx + suf;
      const auto &loc = locs.at(k);
      send_tensor(sock, k, get_ptr(loc), loc.data_end - loc.data_begin);
    }

    // 1. FUSED QKV: [2048, 2048 + 256 + 256 = 2560] -> 1 single GEMM call!
    {
      const auto &lq = locs.at(pfx + "self_attn.q_proj.weight");
      const auto &lk = locs.at(pfx + "self_attn.k_proj.weight");
      const auto &lv = locs.at(pfx + "self_attn.v_proj.weight");
      quantize_append_4ports_512(get_ptr(lq), lq.shape[0], lq.shape[1], lq.shape[0], pbufs, false);
      quantize_append_4ports_512(get_ptr(lk), lk.shape[0], lk.shape[1], lk.shape[0], pbufs, true);
      quantize_append_4ports_512(get_ptr(lv), lv.shape[0], lv.shape[1], lv.shape[0], pbufs, true);
      flush_4ports(pfx + "self_attn.qkv_proj.weight");
    }

    // 2. O projection: [2048, 2048]
    {
      const auto &lo = locs.at(pfx + "self_attn.o_proj.weight");
      quantize_append_4ports_512(get_ptr(lo), lo.shape[0], lo.shape[1], lo.shape[0], pbufs, false);
      flush_4ports(pfx + "self_attn.o_proj.weight");
    }

    // 3. FUSED GATE+UP: [2048, 11008 + 11008 = 22016] -> 1 single GEMM call!
    {
      const auto &lg = locs.at(pfx + "mlp.gate_proj.weight");
      const auto &lu = locs.at(pfx + "mlp.up_proj.weight");
      quantize_append_4ports_512(get_ptr(lg), lg.shape[0], lg.shape[1], lg.shape[0], pbufs, false);
      quantize_append_4ports_512(get_ptr(lu), lu.shape[0], lu.shape[1], lu.shape[0], pbufs, true);
      flush_4ports(pfx + "mlp.gate_up_proj.weight");
    }

    // 4. DOWN projection: [11008, 2048]
    {
      const auto &ld = locs.at(pfx + "mlp.down_proj.weight");
      quantize_append_4ports_512(get_ptr(ld), ld.shape[0], ld.shape[1], ld.shape[0], pbufs, false);
      flush_4ports(pfx + "mlp.down_proj.weight");
    }

    if ((l + 1) % 6 == 0 || l == 0)
      std::cout << "  Streamed FUSED 512b Q4_G32 layer " << (l + 1) << "/36\n" << std::flush;
  }

  uint32_t zero = 0;
  send_all(sock, &zero, 4);
  close(sock);
  std::cout << "All Qwen2.5-3B-Instruct FUSED 512-bit Q4_G32 weights streamed to VEK280!\n";
  return 0;
}
