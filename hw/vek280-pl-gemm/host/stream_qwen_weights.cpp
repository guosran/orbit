// Fast C++17 Qwen2.5-3B-Instruct Safetensors Reader, Transposer & TCP Streamer to VEK280
// Parses HuggingFace .safetensors with zero external libraries, transposes [out, in] -> [in, out]
// BF16 weights (splitting down_proj [11008, 2048] into 6 x [2048, 2048] K-chunks for fixed k_steps=32),
// and streams straight over 1 Gbps Ethernet into VEK280's 8 GB XRT LPDDR4 BO memory.
//
// Compile: g++ -O3 -std=c++17 stream_qwen_weights.cpp -o stream_qwen_weights

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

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

static void send_all(int fd, const void *buf, size_t len) {
  const uint8_t *p = static_cast<const uint8_t *>(buf);
  while (len > 0) {
    ssize_t n = send(fd, p, len, 0);
    if (n <= 0)
      throw std::runtime_error("TCP send failed");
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

// Minimal parser for safetensors JSON header (maps tensor_name -> shape & [begin, end])
static void parse_safetensors_file(const std::string &path,
                                   std::map<std::string, TensorLoc> &out) {
  int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0)
    throw std::runtime_error("Failed to open " + path);
  uint64_t hlen = 0;
  if (read(fd, &hlen, 8) != 8)
    throw std::runtime_error("Failed to read header len of " + path);
  std::string hdr(hlen, '\0');
  if (read(fd, hdr.data(), hlen) != ssize_t(hlen))
    throw std::runtime_error("Failed to read header of " + path);
  close(fd);

  const uint64_t base_off = 8 + hlen;
  size_t pos = 0;
  auto skip_ws = [&]() {
    while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t'))
      ++pos;
  };
  auto parse_str = [&]() -> std::string {
    skip_ws();
    if (pos >= hdr.size() || hdr[pos] != '"')
      throw std::runtime_error("Expected '\"'");
    ++pos;
    std::string s;
    while (pos < hdr.size() && hdr[pos] != '"') {
      if (hdr[pos] == '\\' && pos + 1 < hdr.size()) {
        ++pos;
      }
      s.push_back(hdr[pos++]);
    }
    ++pos; // closing "
    return s;
  };
  auto parse_u64 = [&]() -> uint64_t {
    skip_ws();
    uint64_t v = 0;
    while (pos < hdr.size() && hdr[pos] >= '0' && hdr[pos] <= '9') {
      v = v * 10 + uint64_t(hdr[pos++] - '0');
    }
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
        skip_ws();
        if (hdr[pos] == ':') ++pos;
        self(self);
        skip_ws();
        if (hdr[pos] == ',') ++pos;
      }
    } else if (hdr[pos] == '[') {
      ++pos;
      while (pos < hdr.size()) {
        skip_ws();
        if (hdr[pos] == ']') { ++pos; break; }
        self(self);
        skip_ws();
        if (hdr[pos] == ',') ++pos;
      }
    } else {
      while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']')
        ++pos;
    }
  };

  skip_ws();
  if (hdr[pos] != '{') throw std::runtime_error("Expected '{'");
  ++pos;
  while (pos < hdr.size()) {
    skip_ws();
    if (hdr[pos] == '}') break;
    std::string key = parse_str();
    skip_ws();
    if (hdr[pos] == ':') ++pos;
    skip_ws();
    if (key == "__metadata__") {
      skip_value(skip_value);
    } else {
      TensorLoc loc;
      loc.file = path;
      if (hdr[pos] != '{') throw std::runtime_error("Expected tensor obj");
      ++pos;
      while (pos < hdr.size()) {
        skip_ws();
        if (hdr[pos] == '}') { ++pos; break; }
        std::string f = parse_str();
        skip_ws();
        if (hdr[pos] == ':') ++pos;
        skip_ws();
        if (f == "shape") {
          ++pos; // '['
          while (pos < hdr.size()) {
            skip_ws();
            if (hdr[pos] == ']') { ++pos; break; }
            loc.shape.push_back(parse_u64());
            skip_ws();
            if (hdr[pos] == ',') ++pos;
          }
        } else if (f == "data_offsets") {
          ++pos; // '['
          loc.data_begin = base_off + parse_u64();
          skip_ws(); if (hdr[pos] == ',') ++pos;
          loc.data_end = base_off + parse_u64();
          skip_ws(); if (hdr[pos] == ']') ++pos;
        } else {
          skip_value(skip_value);
        }
        skip_ws();
        if (hdr[pos] == ',') ++pos;
      }
      out[key] = std::move(loc);
    }
    skip_ws();
    if (hdr[pos] == ',') ++pos;
  }
}

// Cache-tiled transpose of uint16 [rows, cols] -> [cols, rows]
static void transpose_bf16(const uint16_t *src, uint16_t *dst, uint64_t rows, uint64_t cols) {
  constexpr uint64_t B = 64;
  for (uint64_t r0 = 0; r0 < rows; r0 += B) {
    uint64_t r1 = std::min(r0 + B, rows);
    for (uint64_t c0 = 0; c0 < cols; c0 += B) {
      uint64_t c1 = std::min(c0 + B, cols);
      for (uint64_t r = r0; r < r1; ++r) {
        for (uint64_t c = c0; c < c1; ++c) {
          dst[c * rows + r] = src[r * cols + c];
        }
      }
    }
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
  std::cout << "Parsed " << locs.size() << " tensors from Qwen2.5-3B-Instruct safetensors.\n";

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
  std::cout << "Connected to VEK280 " << ip << ":" << port << ", streaming weights...\n";

  // 1. Send embed_tokens raw [151936, 2048] and lm_head transposed & col-padded [2048, 152064]
  {
    const auto &loc = locs.at("model.embed_tokens.weight");
    const uint16_t *src = get_ptr(loc);
    uint64_t V = loc.shape[0]; // 151936
    uint64_t H = loc.shape[1]; // 2048
    send_tensor(sock, "embed_tokens", src, V * H * 2);
    std::cout << "  Sent embed_tokens [" << V << ", " << H << "] (" << (V * H * 2 / 1e6) << " MB)\n";

    uint64_t V_pad = ((V + 255) / 256) * 256; // 152064
    std::vector<uint16_t> lm_t(H * V_pad, 0);
    for (uint64_t v = 0; v < V; ++v) {
      for (uint64_t h = 0; h < H; ++h) {
        lm_t[h * V_pad + v] = src[v * H + h];
      }
    }
    send_tensor(sock, "lm_head", lm_t.data(), lm_t.size() * 2);
    std::cout << "  Sent lm_head [" << H << ", " << V_pad << "] (" << (lm_t.size() * 2 / 1e6) << " MB)\n";
  }

  // 2. Final RMSNorm
  {
    const auto &loc = locs.at("model.norm.weight");
    send_tensor(sock, "model.norm.weight", get_ptr(loc), loc.data_end - loc.data_begin);
  }

  // 3. All 36 Transformer layers
  std::vector<uint16_t> tmp;
  std::vector<uint16_t> chunk_buf(2048ULL * 2048ULL, 0);
  for (int l = 0; l < 36; ++l) {
    std::string pfx = "model.layers." + std::to_string(l) + ".";

    // 1D norms & QKV biases
    for (const char *suf : {"input_layernorm.weight", "post_attention_layernorm.weight",
                            "self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"}) {
      std::string k = pfx + suf;
      const auto &loc = locs.at(k);
      send_tensor(sock, k, get_ptr(loc), loc.data_end - loc.data_begin);
    }

    // 2D K=2048 projections: transpose [N, 2048] -> [2048, N]
    for (const char *suf : {"self_attn.q_proj.weight", "self_attn.k_proj.weight",
                            "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                            "mlp.gate_proj.weight", "mlp.up_proj.weight"}) {
      std::string k = pfx + suf;
      const auto &loc = locs.at(k);
      uint64_t N = loc.shape[0];
      uint64_t K = loc.shape[1]; // 2048
      tmp.resize(K * N);
      transpose_bf16(get_ptr(loc), tmp.data(), N, K);
      send_tensor(sock, k, tmp.data(), tmp.size() * 2);
    }

    // 2D down_proj [2048, 11008] -> transpose [11008, 2048] -> 6 chunks of [2048, 2048] (chunk 5 zero-padded)
    {
      std::string k = pfx + "mlp.down_proj.weight";
      const auto &loc = locs.at(k);
      uint64_t N = loc.shape[0]; // 2048
      uint64_t K = loc.shape[1]; // 11008
      tmp.resize(K * N);
      transpose_bf16(get_ptr(loc), tmp.data(), N, K);
      for (int c = 0; c < 6; ++c) {
        uint64_t k0 = uint64_t(c) * 2048ULL;
        uint64_t rows = (k0 < K) ? std::min<uint64_t>(2048ULL, K - k0) : 0ULL;
        std::memset(chunk_buf.data(), 0, chunk_buf.size() * 2);
        if (rows > 0)
          std::memcpy(chunk_buf.data(), tmp.data() + k0 * N, rows * N * 2);
        send_tensor(sock, pfx + "mlp.down_proj.c" + std::to_string(c),
                    chunk_buf.data(), chunk_buf.size() * 2);
      }
    }
    if ((l + 1) % 6 == 0 || l == 0)
      std::cout << "  Streamed layer " << (l + 1) << "/36\n" << std::flush;
  }

  // Sentinel end-of-stream
  uint32_t zero = 0;
  send_all(sock, &zero, 4);
  close(sock);
  std::cout << "All Qwen2.5-3B-Instruct weights streamed to VEK280!\n";
  return 0;
}

