#include "Taskflow/NPU1Codegen.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <regex>
#include <sstream>

namespace fs = std::filesystem;

namespace taskflow {

bool parseAmoebaTaskflowMatmuls(const std::string &mlirPath,
                                std::vector<TaskflowMatmulOp> &ops,
                                std::string &error) {
  std::ifstream ifs(mlirPath);
  if (!ifs) {
    error = "Failed to open Taskflow MLIR file: " + mlirPath;
    return false;
  }
  std::stringstream buf;
  buf << ifs.rdbuf();
  std::string text = buf.str();

  // Match taskflow.task @Name ... linalg.matmul ins(..., ... : tensor<MxKxTy>, tensor<KxNxTy>) outs(... : tensor<MxNxOutTy>)
  std::regex taskRe(R"(taskflow\.task\s+@([A-Za-z0-9_]+))");
  std::regex matmulRe(
      R"(linalg\.matmul\s+ins\([^:]+:\s*tensor<(\d+)x(\d+)x(bf16|f32)>,\s*tensor<(\d+)x(\d+)x(bf16|f32)>\)\s*outs\([^:]+:\s*tensor<(\d+)x(\d+)x(bf16|f32)>\))");

  std::vector<std::pair<size_t, std::string>> taskNames;
  for (std::sregex_iterator it(text.begin(), text.end(), taskRe), end; it != end; ++it) {
    taskNames.emplace_back(static_cast<size_t>((*it).position()), (*it)[1].str());
  }

  ops.clear();
  for (std::sregex_iterator it(text.begin(), text.end(), matmulRe), end; it != end; ++it) {
    const auto &m = *it;
    int64_t M = std::stoll(m[1].str());
    int64_t K1 = std::stoll(m[2].str());
    std::string inTy = m[3].str();
    int64_t K2 = std::stoll(m[4].str());
    int64_t N = std::stoll(m[5].str());
    int64_t M2 = std::stoll(m[7].str());
    int64_t N2 = std::stoll(m[8].str());
    std::string outTy = m[9].str();
    if (K1 != K2 || M != M2 || N != N2) {
      error = "Dimension mismatch in linalg.matmul inside " + mlirPath;
      return false;
    }
    std::string tname = "Task_" + std::to_string(ops.size());
    size_t pos = static_cast<size_t>(m.position());
    for (const auto &tn : taskNames) {
      if (tn.first < pos)
        tname = tn.second;
    }
    TaskflowMatmulOp op;
    op.taskName = tname;
    op.M = M;
    op.K = K1;
    op.N = N;
    op.inType = inTy;
    op.outType = outTy;
    ops.push_back(op);
  }

  if (ops.empty()) {
    error = "No linalg.matmul found inside Taskflow MLIR: " + mlirPath;
    return false;
  }
  return true;
}

bool searchOptimalNPU1Schedule(const TaskflowMatmulOp &op,
                               NPU1SchedulePlan &bestPlan,
                               std::string &error) {
  constexpr int64_t kAie2LocalSramBytes = 65536;
  constexpr int64_t kStackBytes = 1024;
  constexpr int64_t kMaxBdSize3 = 64;
  constexpr int64_t kMaxBdSizeInner = 1023;
  constexpr int64_t kMaxBdStrideBytes = 4 * 1024 * 1024; // 4 MiB (20-bit word stride)
  constexpr int64_t nRows = 4;
  constexpr int64_t nCols = 4;

  const int64_t inBytes = (op.inType == "bf16") ? 2 : 4;
  const int64_t outBytes = (op.outType == "bf16") ? 2 : 4;

  struct TileCand { int64_t m, k, n; };
  const std::vector<TileCand> tiles = {
      {32, 32, 32}, {64, 32, 32}, {64, 32, 64}, {64, 64, 32}, {64, 64, 64},
  };

  double bestScore = std::numeric_limits<double>::infinity();
  bool found = false;
  int64_t evaluated = 0, rejSram = 0, rejDma = 0;

  for (const auto &tc : tiles) {
    if (op.M % (tc.m * nRows) != 0 || op.K % tc.k != 0 || op.N % (tc.n * nCols) != 0)
      continue;
    int64_t l1Bytes = 2 * (tc.m * tc.k * inBytes + tc.k * tc.n * inBytes + tc.m * tc.n * outBytes) + kStackBytes;
    if (l1Bytes > kAie2LocalSramBytes) {
      rejSram += 4;
      continue;
    }

    int64_t M_blocks = op.M / (tc.m * nRows);
    int64_t K_div_k = op.K / tc.k;
    int64_t N_blocks = op.N / (tc.n * nCols);
    int64_t n_block = tc.n * nCols;
    int64_t half_n_block = tc.n * 2;

    for (bool bPacked5D : {false, true}) {
      for (bool dualPort : {false, true}) {
        evaluated++;
        // Row-major B uses 1+1 ShimDMA in canonical IRON form; skip dualPort+rowMajor
        if (!bPacked5D && dualPort)
          continue;

        // Check if single-BD packed B fits 4 MiB stride & Size3 <= 64
        int64_t bBlockElems = op.K * (dualPort ? half_n_block : n_block);
        bool singleBdB = bPacked5D && (bBlockElems * inBytes <= kMaxBdStrideBytes) && (N_blocks <= kMaxBdSize3);

        // Hardware AIE2 4D ShimDMA legality check
        if (!bPacked5D) {
          // Row-major B: sizes=[K_div_k, nCols, k, n], strides=[k*N, n, N, 1]
          if (K_div_k > kMaxBdSize3 || tc.k > kMaxBdSizeInner || tc.n > kMaxBdSizeInner ||
              tc.k * op.N * inBytes > kMaxBdStrideBytes) {
            rejDma++;
            continue;
          }
        } else {
          // 5D-packed B: when !singleBdB, K_div_k is emitted on outermost dim 3 (limit kMaxBdSize3=64).
          int64_t maxKDiv = singleBdB ? kMaxBdSizeInner : kMaxBdSize3;
          if (K_div_k > maxKDiv || tc.n > kMaxBdSizeInner) {
            rejDma++;
            continue;
          }
        }

        bool barrierFree = singleBdB && (M_blocks <= 4);

        // Analytical AIE2 roofline cost model (ms):
        // Peak 16-core AIE2 BF16 effective compute ~ 1.65 TFLOP/s at 64x64x64,
        // penalized for smaller K/M/N tiles (microkernel loop & zeroing overhead).
        double flops = 2.0 * static_cast<double>(op.M) * static_cast<double>(op.K) * static_cast<double>(op.N);
        double tileEff = (static_cast<double>(tc.m) / 64.0) * 0.25 +
                         (static_cast<double>(tc.k) / 64.0) * 0.40 +
                         (static_cast<double>(tc.n) / 64.0) * 0.35;
        double effTflops = 1.65 * (0.28 + 0.72 * tileEff);
        double computeMs = (flops / (effTflops * 1e12)) * 1e3;

        // ShimDMA bandwidth: 1+1 channels ~ 22 GB/s, 2+2 channels ~ 44 GB/s;
        // row-major strided B suffers DRAM row-buffer & BD-chunk overhead (~0.62x on wide N).
        double aBytes = static_cast<double>(M_blocks * N_blocks) * static_cast<double>(op.M / M_blocks) * op.K * inBytes;
        double bBytes = static_cast<double>(M_blocks) * op.K * op.N * inBytes;
        double cBytes = static_cast<double>(op.M) * op.N * outBytes;
        double bwGBs = dualPort ? 44.0 : 22.0;
        if (!bPacked5D)
          bwGBs *= (op.N >= 2048 ? 0.58 : 0.85);
        double dmaMs = ((aBytes + bBytes + cBytes) / (bwGBs * 1e9)) * 1e3;

        // Inter-M-block pipeline-drain barrier penalty (~25 us per barrier)
        double barrierMs = barrierFree ? 0.0 : (0.025 * static_cast<double>(M_blocks));
        double totalMs = std::max(computeMs, dmaMs) + barrierMs + 0.08;

        if (totalMs < bestScore) {
          bestScore = totalMs;
          found = true;
          bestPlan.m = tc.m;
          bestPlan.k = tc.k;
          bestPlan.n = tc.n;
          bestPlan.nRows = nRows;
          bestPlan.nCols = nCols;
          bestPlan.bPacked5D = bPacked5D;
          bestPlan.dualPortShim = dualPort;
          bestPlan.barrierFreeStream = barrierFree;
          bestPlan.l1BytesPerCore = l1Bytes;
          bestPlan.estimatedMs = totalMs;
        }
      }
    }
  }

  if (!found) {
    error = "No legal AIE2 NPU1 schedule found for " + op.taskName;
    return false;
  }
  bestPlan.candidatesEvaluated = evaluated;
  bestPlan.candidatesRejectedSram = rejSram;
  bestPlan.candidatesRejectedDma = rejDma;
  return true;
}

bool emitNPU1AieMlir(const TaskflowMatmulOp &op,
                     const NPU1SchedulePlan &plan,
                     const std::string &kernelObjPath,
                     const std::string &outDir,
                     std::string &error) {
  std::error_code ec;
  fs::create_directories(outDir, ec);
  if (ec) {
    error = "Failed to create output directory: " + outDir + " (" + ec.message() + ")";
    return false;
  }

  const int64_t M = op.M, K = op.K, N = op.N;
  const int64_t m = plan.m, k = plan.k, n = plan.n;
  const int64_t nRows = plan.nRows, nCols = plan.nCols;
  const int64_t r = 4, s = 8, t = 4; // AIE2 bf16 intrinsic micro-tile
  const int64_t M_blocks = M / (m * nRows);
  const int64_t K_div_k = K / k;
  const int64_t N_blocks = N / (n * nCols);
  const int64_t m_block = m * nRows;
  const int64_t n_block = n * nCols;
  const int64_t half_m_block = m * 2;
  const int64_t half_n_block = n * 2;
  const int64_t tilesPerCore = M_blocks * N_blocks;
  const std::string inTy = op.inType;
  const std::string outTy = op.outType;
  if (inTy != "bf16") {
    error = "NPU1 codegen currently only supports bf16 input microkernels (got '" +
            inTy + "')";
    return false;
  }
  const std::string mmSym = (outTy == "bf16") ? "matmul_bf16_bf16" : "matmul_bf16_f32";

  std::ostringstream os;
  os << "module {\n";
  os << "  aie.device(npu1) {\n";

  // 1. Tiles: 4x4 compute, 4 MemTiles, 4 ShimTiles
  for (int64_t col = 0; col < nCols; ++col) {
    os << "    %shim_noc_tile_" << col << "_0 = aie.tile(" << col << ", 0)\n";
    os << "    %mem_tile_" << col << "_1 = aie.tile(" << col << ", 1)\n";
    for (int64_t row = 0; row < nRows; ++row) {
      os << "    %tile_" << col << "_" << (row + 2) << " = aie.tile(" << col << ", " << (row + 2) << ")\n";
    }
  }

  // Micro-tile DMA transforms
  std::ostringstream aDims, bDims, cDims;
  aDims << "[<size = " << (m / r) << ", stride = " << (r * k) << ">, "
        << "<size = " << (k / s) << ", stride = " << s << ">, "
        << "<size = " << r << ", stride = " << k << ">, "
        << "<size = " << s << ", stride = 1>]";
  bDims << "[<size = " << (k / s) << ", stride = " << (s * n) << ">, "
        << "<size = " << (n / t) << ", stride = " << t << ">, "
        << "<size = " << s << ", stride = " << n << ">, "
        << "<size = " << t << ", stride = 1>]";
  cDims << "[<size = " << (m / r) << ", stride = " << (r * n) << ">, "
        << "<size = " << (n / t) << ", stride = " << t << ">, "
        << "<size = " << r << ", stride = " << n << ">, "
        << "<size = " << t << ", stride = 1>]";

  // 2. ObjectFifos (2+2 port-balanced across the 4 MemTiles/ShimTiles)
  // A: col 0 feeds rows 0,1; col 1 feeds rows 2,3
  for (int64_t h = 0; h < 2; ++h) {
    os << "    aie.objectfifo @inA_" << h << "(%shim_noc_tile_" << h << "_0, {%mem_tile_" << h
       << "_1}, 2 : i32) : !aie.objectfifo<memref<" << (m * k * 2) << "x" << inTy << ">>\n";
    for (int64_t rOff = 0; rOff < 2; ++rOff) {
      int64_t row = h * 2 + rOff;
      os << "    aie.objectfifo @memA_" << row << "(%mem_tile_" << h << "_1 dimensionsToStream "
         << aDims.str() << ", {%tile_0_" << (row + 2) << ", %tile_1_" << (row + 2)
         << ", %tile_2_" << (row + 2) << ", %tile_3_" << (row + 2)
         << "}, 2 : i32) : !aie.objectfifo<memref<" << m << "x" << k << "x" << inTy << ">>\n";
    }
    os << "    aie.objectfifo.link [@inA_" << h << "] -> [@memA_" << (h * 2) << ", @memA_" << (h * 2 + 1)
       << "]([] [0, " << (m * k) << "])\n";
  }

  // B: col 2 feeds cols 0,1; col 3 feeds cols 2,3
  for (int64_t h = 0; h < 2; ++h) {
    int64_t shimCol = 2 + h;
    os << "    aie.objectfifo @inB_" << h << "(%shim_noc_tile_" << shimCol << "_0, {%mem_tile_" << shimCol
       << "_1}, 2 : i32) : !aie.objectfifo<memref<" << (k * n * 2) << "x" << inTy << ">>\n";
    for (int64_t cOff = 0; cOff < 2; ++cOff) {
      int64_t col = h * 2 + cOff;
      os << "    aie.objectfifo @memB_" << col << "(%mem_tile_" << shimCol << "_1 dimensionsToStream "
         << bDims.str() << ", {%tile_" << col << "_2, %tile_" << col << "_3, %tile_" << col
         << "_4, %tile_" << col << "_5}, 2 : i32) : !aie.objectfifo<memref<" << k << "x" << n << "x" << inTy << ">>\n";
    }
    os << "    aie.objectfifo.link [@inB_" << h << "] -> [@memB_" << (h * 2) << ", @memB_" << (h * 2 + 1)
       << "]([] [0, " << (k * n) << "])\n";
  }

  // C: each column joins its 4 rows into MemTile(col,1) -> ShimTile(col,0)
  for (int64_t col = 0; col < nCols; ++col) {
    os << "    aie.objectfifo @outC_" << col << "(%mem_tile_" << col << "_1, {%shim_noc_tile_" << col
       << "_0}, 2 : i32) : !aie.objectfifo<memref<" << (m * n * nRows) << "x" << outTy << ">>\n";
    for (int64_t row = 0; row < nRows; ++row) {
      os << "    aie.objectfifo @memC_" << row << "_" << col << "(%tile_" << col << "_" << (row + 2)
         << ", {%mem_tile_" << col << "_1 dimensionsFromStream " << cDims.str()
         << "}, 2 : i32) : !aie.objectfifo<memref<" << m << "x" << n << "x" << outTy << ">>\n";
    }
    os << "    aie.objectfifo.link [@memC_0_" << col << ", @memC_1_" << col << ", @memC_2_" << col
       << ", @memC_3_" << col << "] -> [@outC_" << col << "]([0, " << (m * n) << ", "
       << (2 * m * n) << ", " << (3 * m * n) << "] [])\n";
  }

  // 3. External kernel declarations & 16 AIE2 cores
  os << "    func.func private @zero(memref<" << m << "x" << n << "x" << outTy << ">)\n";
  os << "    func.func private @" << mmSym << "(memref<" << m << "x" << k << "x" << inTy
     << ">, memref<" << k << "x" << n << "x" << inTy << ">, memref<" << m << "x" << n << "x" << outTy << ">)\n";

  for (int64_t col = 0; col < nCols; ++col) {
    for (int64_t row = 0; row < nRows; ++row) {
      os << "    %core_" << col << "_" << (row + 2) << " = aie.core(%tile_" << col << "_" << (row + 2) << ") {\n";
      os << "      %c0 = arith.constant 0 : index\n";
      os << "      %cinf = arith.constant 9223372036854775807 : index\n";
      os << "      %c1 = arith.constant 1 : index\n";
      os << "      %ctiles = arith.constant " << tilesPerCore << " : index\n";
      os << "      %ck = arith.constant " << K_div_k << " : index\n";
      os << "      scf.for %iter = %c0 to %cinf step %c1 {\n";
      os << "        scf.for %ti = %c0 to %ctiles step %c1 {\n";
      os << "          %subC = aie.objectfifo.acquire @memC_" << row << "_" << col
         << "(Produce, 1) : !aie.objectfifosubview<memref<" << m << "x" << n << "x" << outTy << ">>\n";
      os << "          %bufC = aie.objectfifo.subview.access %subC[0] : !aie.objectfifosubview<memref<"
         << m << "x" << n << "x" << outTy << ">> -> memref<" << m << "x" << n << "x" << outTy << ">\n";
      os << "          func.call @zero(%bufC) : (memref<" << m << "x" << n << "x" << outTy << ">) -> ()\n";
      os << "          scf.for %ki = %c0 to %ck step %c1 {\n";
      os << "            %subA = aie.objectfifo.acquire @memA_" << row
         << "(Consume, 1) : !aie.objectfifosubview<memref<" << m << "x" << k << "x" << inTy << ">>\n";
      os << "            %bufA = aie.objectfifo.subview.access %subA[0] : !aie.objectfifosubview<memref<"
         << m << "x" << k << "x" << inTy << ">> -> memref<" << m << "x" << k << "x" << inTy << ">\n";
      os << "            %subB = aie.objectfifo.acquire @memB_" << col
         << "(Consume, 1) : !aie.objectfifosubview<memref<" << k << "x" << n << "x" << inTy << ">>\n";
      os << "            %bufB = aie.objectfifo.subview.access %subB[0] : !aie.objectfifosubview<memref<"
         << k << "x" << n << "x" << inTy << ">> -> memref<" << k << "x" << n << "x" << inTy << ">\n";
      os << "            func.call @" << mmSym << "(%bufA, %bufB, %bufC) : (memref<" << m << "x" << k << "x" << inTy
         << ">, memref<" << k << "x" << n << "x" << inTy << ">, memref<" << m << "x" << n << "x" << outTy << ">) -> ()\n";
      os << "            aie.objectfifo.release @memA_" << row << "(Consume, 1)\n";
      os << "            aie.objectfifo.release @memB_" << col << "(Consume, 1)\n";
      os << "          }\n";
      os << "          aie.objectfifo.release @memC_" << row << "_" << col << "(Produce, 1)\n";
      os << "        }\n";
      os << "      }\n";
      os << "      aie.end\n";
      os << "    } {link_with = \"" << kernelObjPath << "\"}\n";
    }
  }

  // 4. Runtime sequence: ORBIT barrier-free continuous DMA stream when M_blocks <= 4 & singleBdB!
  const int64_t inBytes = (inTy == "bf16") ? 2 : 4;
  const int64_t halfTotalB = (K * N) / 2;
  const bool singleBdB = (K * half_n_block * inBytes <= 4 * 1024 * 1024) && (N_blocks <= 64);
  const int64_t nbChunk = singleBdB ? N_blocks : 4;
  const bool barrierFree = plan.barrierFreeStream && singleBdB && (M_blocks <= 4);

  os << "    aiex.runtime_sequence(%arg0: memref<" << M << "x" << K << "x" << inTy
     << ">, %arg1: memref<" << (K * N) << "x" << inTy
     << ">, %arg2: memref<" << M << "x" << N << "x" << outTy << ">) {\n";

  int taskId = 0;
  if (barrierFree) {
    // ZERO inter-M-block pipeline-drain barrier: enqueue all M_blocks back-to-back!
    std::vector<int> freeTasks;
    std::vector<int> finalOutTasks;
    for (int64_t mb = 0; mb < M_blocks; ++mb) {
      bool isLastMb = (mb == M_blocks - 1);
      for (int64_t h = 0; h < 2; ++h) {
        int id = taskId++;
        int64_t offA = (mb * m_block + h * half_m_block) * K;
        os << "      %t" << id << " = aiex.dma_configure_task_for @inA_" << h << " {\n";
        os << "        aie.dma_bd(%arg0 : memref<" << M << "x" << K << "x" << inTy << ">, " << offA << ", "
           << (K * half_m_block) << ", [<size = " << N_blocks << ", stride = 0>, <size = " << K_div_k
           << ", stride = " << k << ">, <size = " << half_m_block << ", stride = " << K
           << ">, <size = " << k << ", stride = 1>]) {burst_length = 0 : i32}\n";
        os << "        aie.end\n";
        os << "      } {repeat_count = " << (N_blocks - 1) << " : i32}\n";
        os << "      aiex.dma_start_task(%t" << id << ")\n";
        freeTasks.push_back(id);
      }
      for (int64_t h = 0; h < 2; ++h) {
        int id = taskId++;
        int64_t offB = h * halfTotalB;
        os << "      %t" << id << " = aiex.dma_configure_task_for @inB_" << h << " {\n";
        os << "        aie.dma_bd(%arg1 : memref<" << (K * N) << "x" << inTy << ">, " << offB << ", "
           << (K * half_n_block) << ", [<size = " << N_blocks << ", stride = " << (K * half_n_block)
           << ">, <size = " << K_div_k << ", stride = " << (k * half_n_block)
           << ">, <size = " << (k * 2) << ", stride = " << n << ">, <size = " << n
           << ", stride = 1>]) {burst_length = 0 : i32}\n";
        os << "        aie.end\n";
        os << "      } {repeat_count = " << (N_blocks - 1) << " : i32}\n";
        os << "      aiex.dma_start_task(%t" << id << ")\n";
        freeTasks.push_back(id);
      }
      for (int64_t col = 0; col < nCols; ++col) {
        int id = taskId++;
        int64_t offC = mb * m_block * N + col * n;
        os << "      %t" << id << " = aiex.dma_configure_task_for @outC_" << col << " {\n";
        os << "        aie.dma_bd(%arg2 : memref<" << M << "x" << N << "x" << outTy << ">, " << offC << ", "
           << (m_block * n) << ", [<size = " << N_blocks << ", stride = " << n_block
           << ">, <size = 1, stride = 0>, <size = " << m_block << ", stride = " << N
           << ">, <size = " << n << ", stride = 1>]) {burst_length = 0 : i32}\n";
        os << "        aie.end\n";
        os << "      } {" << (isLastMb ? "issue_token = true, " : "")
           << "repeat_count = " << (N_blocks - 1) << " : i32}\n";
        os << "      aiex.dma_start_task(%t" << id << ")\n";
        if (isLastMb)
          finalOutTasks.push_back(id);
        else
          freeTasks.push_back(id);
      }
    }
    for (int id : finalOutTasks)
      os << "      aiex.dma_await_task(%t" << id << ")\n";
    for (int id : freeTasks)
      os << "      aiex.dma_free_task(%t" << id << ")\n";
  } else {
    // Chunked streaming for very wide N (e.g., N=11008) where B exceeds 4-deep queue
    for (int64_t mb = 0; mb < M_blocks; ++mb) {
      for (int64_t nb0 = 0; nb0 < N_blocks; nb0 += nbChunk) {
        int64_t nbCnt = std::min(nbChunk, N_blocks - nb0);
        std::vector<int> freeTasks, waitTasks;
        for (int64_t h = 0; h < 2; ++h) {
          int id = taskId++;
          int64_t offA = (mb * m_block + h * half_m_block) * K;
          os << "      %t" << id << " = aiex.dma_configure_task_for @inA_" << h << " {\n";
          os << "        aie.dma_bd(%arg0 : memref<" << M << "x" << K << "x" << inTy << ">, " << offA << ", "
             << (K * half_m_block) << ", [<size = " << nbCnt << ", stride = 0>, <size = " << K_div_k
             << ", stride = " << k << ">, <size = " << half_m_block << ", stride = " << K
             << ">, <size = " << k << ", stride = 1>]) {burst_length = 0 : i32}\n";
          os << "        aie.end\n";
          os << "      } {repeat_count = " << (nbCnt - 1) << " : i32}\n";
          os << "      aiex.dma_start_task(%t" << id << ")\n";
          freeTasks.push_back(id);
        }
        for (int64_t h = 0; h < 2; ++h) {
          if (singleBdB) {
            int id = taskId++;
            int64_t offB = h * halfTotalB + nb0 * K * half_n_block;
            os << "      %t" << id << " = aiex.dma_configure_task_for @inB_" << h << " {\n";
            os << "        aie.dma_bd(%arg1 : memref<" << (K * N) << "x" << inTy << ">, " << offB << ", "
               << (K * half_n_block) << ", [<size = " << nbCnt << ", stride = " << (K * half_n_block)
               << ">, <size = " << K_div_k << ", stride = " << (k * half_n_block)
               << ">, <size = " << (k * 2) << ", stride = " << n << ">, <size = " << n
               << ", stride = 1>]) {burst_length = 0 : i32}\n";
            os << "        aie.end\n";
            os << "      } {repeat_count = " << (nbCnt - 1) << " : i32}\n";
            os << "      aiex.dma_start_task(%t" << id << ")\n";
            freeTasks.push_back(id);
          } else {
            for (int64_t nb = nb0; nb < nb0 + nbCnt; ++nb) {
              int id = taskId++;
              int64_t offB = h * halfTotalB + nb * K * half_n_block;
              os << "      %t" << id << " = aiex.dma_configure_task_for @inB_" << h << " {\n";
              os << "        aie.dma_bd(%arg1 : memref<" << (K * N) << "x" << inTy << ">, " << offB << ", "
                 << (k * half_n_block) << ", [<size = " << K_div_k << ", stride = " << (k * half_n_block)
                 << ">, <size = 2, stride = " << (k * n) << ">, <size = " << k << ", stride = " << n
                 << ">, <size = " << n << ", stride = 1>]) {burst_length = 0 : i32}\n";
              os << "        aie.end\n";
              os << "      } {repeat_count = " << (K_div_k - 1) << " : i32}\n";
              os << "      aiex.dma_start_task(%t" << id << ")\n";
              freeTasks.push_back(id);
            }
          }
        }
        for (int64_t col = 0; col < nCols; ++col) {
          int id = taskId++;
          int64_t offC = mb * m_block * N + nb0 * n_block + col * n;
          os << "      %t" << id << " = aiex.dma_configure_task_for @outC_" << col << " {\n";
          os << "        aie.dma_bd(%arg2 : memref<" << M << "x" << N << "x" << outTy << ">, " << offC << ", "
             << (m_block * n) << ", [<size = " << nbCnt << ", stride = " << n_block
             << ">, <size = 1, stride = 0>, <size = " << m_block << ", stride = " << N
             << ">, <size = " << n << ", stride = 1>]) {burst_length = 0 : i32}\n";
          os << "        aie.end\n";
          os << "      } {issue_token = true, repeat_count = " << (nbCnt - 1) << " : i32}\n";
          os << "      aiex.dma_start_task(%t" << id << ")\n";
          waitTasks.push_back(id);
        }
        for (int id : waitTasks)
          os << "      aiex.dma_await_task(%t" << id << ")\n";
        for (int id : freeTasks)
          os << "      aiex.dma_free_task(%t" << id << ")\n";
      }
    }
  }

  os << "    }\n";
  os << "  }\n";
  os << "}\n";

  std::ofstream mlirOut(fs::path(outDir) / "aie.mlir");
  if (!mlirOut) {
    error = "Failed to write " + (fs::path(outDir) / "aie.mlir").string();
    return false;
  }
  mlirOut << os.str();

  std::ofstream jsonOut(fs::path(outDir) / "orbit_npu1_plan.json");
  if (!jsonOut.is_open()) {
    error = "Failed to open output JSON file in " + outDir;
    return false;
  }
  jsonOut << "{\n"
          << "  \"task\": \"" << op.taskName << "\",\n"
          << "  \"shape\": [" << M << ", " << K << ", " << N << "],\n"
          << "  \"in_type\": \"" << inTy << "\",\n"
          << "  \"out_type\": \"" << outTy << "\",\n"
          << "  \"tile\": [" << m << ", " << k << ", " << n << "],\n"
          << "  \"array\": [" << nRows << ", " << nCols << "],\n"
          << "  \"b_packed_5d\": " << (plan.bPacked5D ? "true" : "false") << ",\n"
          << "  \"dual_port_shim\": " << (plan.dualPortShim ? "true" : "false") << ",\n"
          << "  \"barrier_free_stream\": " << (barrierFree ? "true" : "false") << ",\n"
          << "  \"l1_bytes_per_core\": " << plan.l1BytesPerCore << ",\n"
          << "  \"candidates_evaluated\": " << plan.candidatesEvaluated << ",\n"
          << "  \"candidates_rejected_sram\": " << plan.candidatesRejectedSram << ",\n"
          << "  \"candidates_rejected_dma\": " << plan.candidatesRejectedDma << ",\n"
          << "  \"estimated_ms\": " << plan.estimatedMs << "\n"
          << "}\n";
  return true;
}

} // namespace taskflow
