#include "Backend/NPU1/NPU1Codegen.h"
#include "Taskflow/StaticMapping.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

namespace fs = std::filesystem;

namespace taskflow {

static std::string mlirTypeName(mlir::Type inputType) {
  std::string s;
  llvm::raw_string_ostream os(s);
  inputType.print(os);
  return s;
}

bool parseAmoebaTaskflowMatmuls(const std::string &mlirPath,
                                std::vector<TaskflowMatmulOp> &ops,
                                std::string &error) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect, mlir::arith::ArithDialect,
                  mlir::memref::MemRefDialect>();
  mlir::MLIRContext ctx(registry);
  ctx.allowUnregisteredDialects();

  auto module = mlir::parseSourceFile<mlir::ModuleOp>(mlirPath, &ctx);
  if (!module) {
    error = "Failed to parse MLIR file: " + mlirPath;
    return false;
  }

  ops.clear();
  std::string walkErr;
  module->walk([&](mlir::Operation *op) {
    if (op->getName().getStringRef() != "linalg.matmul") {
      return;
    }
    if (op->getNumOperands() < 3) {
      walkErr = "linalg.matmul has fewer than 3 operands in " + mlirPath;
      return;
    }
    auto aTy = llvm::dyn_cast<mlir::ShapedType>(op->getOperand(0).getType());
    auto bTy = llvm::dyn_cast<mlir::ShapedType>(op->getOperand(1).getType());
    auto cTy = llvm::dyn_cast<mlir::ShapedType>(op->getOperand(2).getType());
    if (!aTy || !bTy || !cTy || !aTy.hasStaticShape() || !bTy.hasStaticShape() ||
        !cTy.hasStaticShape() || aTy.getRank() != 2 || bTy.getRank() != 2 ||
        cTy.getRank() != 2) {
      walkErr = "linalg.matmul operands must be static 2D shaped types in " + mlirPath;
      return;
    }
    int64_t M = aTy.getDimSize(0), K1 = aTy.getDimSize(1);
    int64_t K2 = bTy.getDimSize(0), N = bTy.getDimSize(1);
    int64_t M2 = cTy.getDimSize(0), N2 = cTy.getDimSize(1);
    if (K1 != K2 || M != M2 || N != N2) {
      walkErr = "Dimension mismatch in linalg.matmul inside " + mlirPath;
      return;
    }
    std::string tname = "Task_" + std::to_string(ops.size());
    for (mlir::Operation *parentOp = op->getParentOp(); parentOp; parentOp = parentOp->getParentOp()) {
      if (parentOp->getName().getStringRef() == "taskflow.task") {
        if (auto sym = parentOp->getAttrOfType<mlir::StringAttr>("sym_name")) {
          tname = sym.getValue().str();
        }
        break;
      }
    }
    TaskflowMatmulOp matmulOp;
    matmulOp.taskName = tname;
    matmulOp.M = M;
    matmulOp.K = K1;
    matmulOp.N = N;
    matmulOp.inType = mlirTypeName(aTy.getElementType());
    matmulOp.outType = mlirTypeName(cTy.getElementType());
    ops.push_back(std::move(matmulOp));
  });

  if (!walkErr.empty()) {
    error = walkErr;
    return false;
  }
  if (ops.empty()) {
    error = "No linalg.matmul found inside MLIR: " + mlirPath;
    return false;
  }
  return true;
}

bool searchOptimalNPU1Schedule(const TaskflowMatmulOp &op,
                               NPU1SchedulePlan &bestPlan,
                               std::string &error,
                               const orbit::taskflow::StaticConfig *target) {
  if (op.M <= 0 || op.K <= 0 || op.N <= 0) {
    error = "NPU1 schedule search requires strictly positive M/K/N dimensions";
    return false;
  }
  if (op.inType != "bf16" || (op.outType != "bf16" && op.outType != "f32")) {
    error = "NPU1 schedule search only supports bf16 -> {bf16, f32} (got '" +
            op.inType + "' -> '" + op.outType + "')";
    return false;
  }
  int64_t kLocalSramBytes = 65536;
  constexpr int64_t kStackBytes = 1024;
  constexpr int64_t kMaxBdSize3 = 64;
  constexpr int64_t kMaxBdSizeInner = 1023;
  int64_t kMaxBdStrideBytes = 4 * 1024 * 1024;
  int64_t nRows = 4;
  int64_t nCols = 4;
  double peakTflops = 1.65;
  double hostBwGBs = 44.0;
  std::string deviceName = "npu1";

  if (target) {
    if (target->arrayRows > 0) { nRows = target->arrayRows; }
    if (target->arrayCols > 0) { nCols = target->arrayCols; }
    for (const auto &domain : target->domains) {
      if (domain.kind == "spatial_array") {
        if (auto it = domain.coordinates.find("rows"); it != domain.coordinates.end() && it->second > 0) {
          nRows = it->second;
        }
        if (auto it = domain.coordinates.find("cols"); it != domain.coordinates.end() && it->second > 0) {
          nCols = it->second;
        }
      }
    }
    for (const auto &memory : target->memories) {
      if ((memory.kind.find("l1") != std::string::npos ||
           memory.kind.find("local") != std::string::npos ||
           memory.id.find("l1") != std::string::npos) &&
          memory.capacityBytes > 0) {
        kLocalSramBytes = memory.capacityBytes;
      }
      if ((memory.kind.find("ddr") != std::string::npos ||
           memory.kind.find("system") != std::string::npos ||
           memory.kind.find("dram") != std::string::npos) &&
          memory.bandwidthBytesPerMs > 0.0) {
        hostBwGBs = memory.bandwidthBytesPerMs / 1e6;
      }
    }
    for (const auto &link : target->links) {
      if (link.maxStrideBytes > 0) {
        kMaxBdStrideBytes = std::min(kMaxBdStrideBytes, link.maxStrideBytes);
      }
    }
    if (target->clockFreqMHz > 0.0) {
      peakTflops = (target->clockFreqMHz / 1000.0) * double(nRows * nCols) * 0.103;
    }
    if (target->name.find("npu2") != std::string::npos ||
        target->name.find("aie2p") != std::string::npos) {
      deviceName = "npu2";
    }
  }

  const int64_t inBytes = (op.inType == "bf16") ? 2 : 4;
  const int64_t outBytes = (op.outType == "bf16") ? 2 : 4;

  struct TileCand { int64_t m, k, n; };
  const std::vector<TileCand> tiles = {
      {32, 32, 32}, {64, 32, 32}, {64, 32, 64}, {64, 64, 32}, {64, 64, 64},
  };

  double bestScore = std::numeric_limits<double>::infinity();
  bool found = false;
  int64_t evaluated = 0, rejSram = 0, rejDma = 0;

  for (const auto &tileCand : tiles) {
    if (op.M % (tileCand.m * nRows) != 0 || op.K % tileCand.k != 0 || op.N % (tileCand.n * nCols) != 0) {
      continue;
    }
    int64_t l1Bytes = 2 * (tileCand.m * tileCand.k * inBytes + tileCand.k * tileCand.n * inBytes + tileCand.m * tileCand.n * outBytes) + kStackBytes;
    if (l1Bytes > kLocalSramBytes) {
      rejSram += 4;
      continue;
    }

    int64_t M_blocks = op.M / (tileCand.m * nRows);
    int64_t K_div_k = op.K / tileCand.k;
    int64_t N_blocks = op.N / (tileCand.n * nCols);
    int64_t n_block = tileCand.n * nCols;
    int64_t half_n_block = tileCand.n * std::max<int64_t>(1, nCols / 2);

    for (bool bPacked5D : {false, true}) {
      for (bool dualPort : {false, true}) {
        evaluated++;
        if (dualPort && (nRows < 2 || nCols < 4 || (nRows % 2 != 0) || (nCols % 2 != 0))) {
          continue;
        }
        if (!bPacked5D && dualPort) {
          continue;
        }

        // Check if single-BD packed B fits 4 MiB stride & Size3 <= 64
        int64_t bBlockElems = op.K * (dualPort ? half_n_block : n_block);
        bool singleBdB = bPacked5D && (bBlockElems * inBytes <= kMaxBdStrideBytes) && (N_blocks <= kMaxBdSize3);

        // Hardware AIE2 4D ShimDMA legality check
        if (!bPacked5D) {
          // Row-major B: sizes=[K_div_k, nCols, k, n], strides=[k*N, n, N, 1]
          if (K_div_k > kMaxBdSize3 || tileCand.k > kMaxBdSizeInner || tileCand.n > kMaxBdSizeInner ||
              tileCand.k * op.N * inBytes > kMaxBdStrideBytes) {
            rejDma++;
            continue;
          }
        } else {
          // 5D-packed B: when !singleBdB, K_div_k is emitted on outermost dim 3 (limit kMaxBdSize3=64).
          int64_t maxKDiv = singleBdB ? kMaxBdSizeInner : kMaxBdSize3;
          if (K_div_k > maxKDiv || tileCand.n > kMaxBdSizeInner) {
            rejDma++;
            continue;
          }
        }

        bool barrierFree = singleBdB && (M_blocks <= 4);

        // Analytical AIE2 roofline cost model (ms):
        // Peak 16-core AIE2 BF16 effective compute ~ 1.65 TFLOP/s at 64x64x64,
        // penalized for smaller K/M/N tiles (microkernel loop & zeroing overhead).
        double flops = 2.0 * static_cast<double>(op.M) * static_cast<double>(op.K) * static_cast<double>(op.N);
        double tileEff = (static_cast<double>(tileCand.m) / 64.0) * 0.25 +
                         (static_cast<double>(tileCand.k) / 64.0) * 0.40 +
                         (static_cast<double>(tileCand.n) / 64.0) * 0.35;
        double effTflops = peakTflops * (0.28 + 0.72 * tileEff);
        double computeMs = (flops / (effTflops * 1e12)) * 1e3;

        // ShimDMA bandwidth: 1+1 channels ~ 22 GB/s, 2+2 channels ~ 44 GB/s;
        // row-major strided B suffers DRAM row-buffer & BD-chunk overhead (~0.62x on wide N).
        double aBytes = static_cast<double>(M_blocks * N_blocks) * static_cast<double>(op.M / M_blocks) * op.K * inBytes;
        double bBytes = static_cast<double>(M_blocks) * op.K * op.N * inBytes;
        double cBytes = static_cast<double>(op.M) * op.N * outBytes;
        double bwGBs = dualPort ? hostBwGBs : (hostBwGBs * 0.5);
        if (!bPacked5D) {
          bwGBs *= (op.N >= 2048 ? 0.58 : 0.85);
        }
        double dmaMs = ((aBytes + bBytes + cBytes) / (bwGBs * 1e9)) * 1e3;

        // Inter-M-block pipeline-drain barrier penalty (~25 us per barrier)
        double barrierMs = barrierFree ? 0.0 : (0.025 * static_cast<double>(M_blocks));
        double totalMs = std::max(computeMs, dmaMs) + barrierMs + 0.08;

        if (totalMs < bestScore) {
          bestScore = totalMs;
          found = true;
          bestPlan.deviceName = deviceName;
          bestPlan.m = tileCand.m;
          bestPlan.k = tileCand.k;
          bestPlan.n = tileCand.n;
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
  if (M <= 0 || K <= 0 || N <= 0 || m <= 0 || k <= 0 || n <= 0 ||
      nRows <= 0 || nCols <= 0) {
    error = "NPU1 codegen requires strictly positive matrix, tile, and array dimensions";
    return false;
  }
  if (M % (m * nRows) != 0 || K % k != 0 || N % (n * nCols) != 0 ||
      m % r != 0 || k % s != 0 || n % t != 0) {
    error = "NPU1 codegen matrix/tile dimensions are not divisible by array/microtile extents";
    return false;
  }
  if (plan.dualPortShim && (nRows < 2 || nCols < 4 || (nRows % 2 != 0) || (nCols % 2 != 0))) {
    error = "NPU1 dual-port ShimDMA requires even nRows >= 2 and even nCols >= 4";
    return false;
  }
  const int64_t M_blocks = M / (m * nRows);
  const int64_t K_div_k = K / k;
  const int64_t N_blocks = N / (n * nCols);
  const int64_t m_block = m * nRows;
  const int64_t n_block = n * nCols;
  const int64_t tilesPerCore = M_blocks * N_blocks;
  const std::string inTy = op.inType;
  const std::string outTy = op.outType;
  if (inTy != "bf16" || (outTy != "bf16" && outTy != "f32")) {
    error = "NPU1 codegen only supports bf16 -> {bf16, f32} (got '" + inTy +
            "' -> '" + outTy + "')";
    return false;
  }
  const std::string mmSym = (outTy == "bf16") ? "matmul_bf16_bf16" : "matmul_bf16_f32";

  std::ostringstream os;
  os << "module {\n";
  os << "  aie.device(" << plan.deviceName << ") {\n";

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

  // 2. ObjectFifos (honors plan.dualPortShim: 2+2 dual-port or 1+1 single-port)
  const int64_t numShimPorts = plan.dualPortShim ? 2 : 1;
  const int64_t rowsPerPort = nRows / numShimPorts;
  const int64_t colsPerPort = nCols / numShimPorts;
  for (int64_t h = 0; h < numShimPorts; ++h) {
    os << "    aie.objectfifo @inA_" << h << "(%shim_noc_tile_" << h << "_0, {%mem_tile_" << h
       << "_1}, 2 : i32) : !aie.objectfifo<memref<" << (m * k * rowsPerPort) << "x" << inTy << ">>\n";
    for (int64_t rOff = 0; rOff < rowsPerPort; ++rOff) {
      int64_t row = h * rowsPerPort + rOff;
      os << "    aie.objectfifo @memA_" << row << "(%mem_tile_" << h << "_1 dimensionsToStream "
         << aDims.str() << ", {";
      for (int64_t c = 0; c < nCols; ++c) {
        os << (c ? ", " : "") << "%tile_" << c << "_" << (row + 2);
      }
      os << "}, 2 : i32) : !aie.objectfifo<memref<" << m << "x" << k << "x" << inTy << ">>\n";
    }
    os << "    aie.objectfifo.link [@inA_" << h << "] -> [";
    for (int64_t rOff = 0; rOff < rowsPerPort; ++rOff) {
      os << (rOff ? ", " : "") << "@memA_" << (h * rowsPerPort + rOff);
    }
    os << "]([] [";
    for (int64_t rOff = 0; rOff < rowsPerPort; ++rOff) {
      os << (rOff ? ", " : "") << (rOff * m * k);
    }
    os << "])\n";
  }

  for (int64_t h = 0; h < numShimPorts; ++h) {
    int64_t shimCol = plan.dualPortShim ? (2 + h) : std::min<int64_t>(1, nCols - 1);
    os << "    aie.objectfifo @inB_" << h << "(%shim_noc_tile_" << shimCol << "_0, {%mem_tile_" << shimCol
       << "_1}, 2 : i32) : !aie.objectfifo<memref<" << (k * n * colsPerPort) << "x" << inTy << ">>\n";
    for (int64_t cOff = 0; cOff < colsPerPort; ++cOff) {
      int64_t col = h * colsPerPort + cOff;
      os << "    aie.objectfifo @memB_" << col << "(%mem_tile_" << shimCol << "_1 dimensionsToStream "
         << bDims.str() << ", {";
      for (int64_t r = 0; r < nRows; ++r) {
        os << (r ? ", " : "") << "%tile_" << col << "_" << (r + 2);
      }
      os << "}, 2 : i32) : !aie.objectfifo<memref<" << k << "x" << n << "x" << inTy << ">>\n";
    }
    os << "    aie.objectfifo.link [@inB_" << h << "] -> [";
    for (int64_t cOff = 0; cOff < colsPerPort; ++cOff) {
      os << (cOff ? ", " : "") << "@memB_" << (h * colsPerPort + cOff);
    }
    os << "]([] [";
    for (int64_t cOff = 0; cOff < colsPerPort; ++cOff) {
      os << (cOff ? ", " : "") << (cOff * k * n);
    }
    os << "])\n";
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
    os << "    aie.objectfifo.link [";
    for (int64_t row = 0; row < nRows; ++row) {
      os << (row ? ", " : "") << "@memC_" << row << "_" << col;
    }
    os << "] -> [@outC_" << col << "]([";
    for (int64_t row = 0; row < nRows; ++row) {
      os << (row ? ", " : "") << (row * m * n);
    }
    os << "] [])\n";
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

  // 4. Runtime sequence: honors plan.bPacked5D, plan.dualPortShim, and plan.barrierFreeStream
  const int64_t inBytes = (inTy == "bf16") ? 2 : 4;
  const int64_t portMBlock = m * rowsPerPort;
  const int64_t portNBlock = n * colsPerPort;
  const int64_t halfTotalB = (K * N) / numShimPorts;
  const bool singleBdB = plan.bPacked5D && (K * portNBlock * inBytes <= 4 * 1024 * 1024) && (N_blocks <= 64);
  const int64_t nbChunk = singleBdB ? N_blocks : 4;
  const bool barrierFree = plan.barrierFreeStream && singleBdB && (M_blocks <= 4);

  const std::string arg1Memref = plan.bPacked5D
      ? ("memref<" + std::to_string(K * N) + "x" + inTy + ">")
      : ("memref<" + std::to_string(K) + "x" + std::to_string(N) + "x" + inTy + ">");
  os << "    aiex.runtime_sequence(%arg0: memref<" << M << "x" << K << "x" << inTy
     << ">, %arg1: " << arg1Memref
     << ", %arg2: memref<" << M << "x" << N << "x" << outTy << ">) {\n";

  int taskId = 0;
  if (barrierFree) {
    std::vector<int> freeTasks;
    std::vector<int> finalOutTasks;
    for (int64_t mb = 0; mb < M_blocks; ++mb) {
      bool isLastMb = (mb == M_blocks - 1);
      for (int64_t h = 0; h < numShimPorts; ++h) {
        int id = taskId++;
        int64_t offA = (mb * m_block + h * portMBlock) * K;
        os << "      %t" << id << " = aiex.dma_configure_task_for @inA_" << h << " {\n";
        os << "        aie.dma_bd(%arg0 : memref<" << M << "x" << K << "x" << inTy << ">, " << offA << ", "
           << (K * portMBlock) << ", [<size = " << N_blocks << ", stride = 0>, <size = " << K_div_k
           << ", stride = " << k << ">, <size = " << portMBlock << ", stride = " << K
           << ">, <size = " << k << ", stride = 1>]) {burst_length = 0 : i32}\n";
        os << "        aie.end\n";
        os << "      } {repeat_count = " << (N_blocks - 1) << " : i32}\n";
        os << "      aiex.dma_start_task(%t" << id << ")\n";
        freeTasks.push_back(id);
      }
      for (int64_t h = 0; h < numShimPorts; ++h) {
        int id = taskId++;
        int64_t offB = h * halfTotalB;
        os << "      %t" << id << " = aiex.dma_configure_task_for @inB_" << h << " {\n";
        os << "        aie.dma_bd(%arg1 : " << arg1Memref << ", " << offB << ", "
           << (K * portNBlock) << ", [<size = " << N_blocks << ", stride = " << (K * portNBlock)
           << ">, <size = " << K_div_k << ", stride = " << (k * portNBlock)
           << ">, <size = " << (k * colsPerPort) << ", stride = " << n << ">, <size = " << n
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
        if (isLastMb) {
          finalOutTasks.push_back(id);
        } else {
          freeTasks.push_back(id);
        }
      }
    }
    for (int id : finalOutTasks) {
      os << "      aiex.dma_await_task(%t" << id << ")\n";
    }
    for (int id : freeTasks) {
      os << "      aiex.dma_free_task(%t" << id << ")\n";
    }
  } else {
    for (int64_t mb = 0; mb < M_blocks; ++mb) {
      for (int64_t nb0 = 0; nb0 < N_blocks; nb0 += nbChunk) {
        int64_t nbCnt = std::min(nbChunk, N_blocks - nb0);
        std::vector<int> freeTasks, waitTasks;
        for (int64_t h = 0; h < numShimPorts; ++h) {
          int id = taskId++;
          int64_t offA = (mb * m_block + h * portMBlock) * K;
          os << "      %t" << id << " = aiex.dma_configure_task_for @inA_" << h << " {\n";
          os << "        aie.dma_bd(%arg0 : memref<" << M << "x" << K << "x" << inTy << ">, " << offA << ", "
             << (K * portMBlock) << ", [<size = " << nbCnt << ", stride = 0>, <size = " << K_div_k
             << ", stride = " << k << ">, <size = " << portMBlock << ", stride = " << K
             << ">, <size = " << k << ", stride = 1>]) {burst_length = 0 : i32}\n";
          os << "        aie.end\n";
          os << "      } {repeat_count = " << (nbCnt - 1) << " : i32}\n";
          os << "      aiex.dma_start_task(%t" << id << ")\n";
          freeTasks.push_back(id);
        }
        for (int64_t h = 0; h < numShimPorts; ++h) {
          if (singleBdB) {
            int id = taskId++;
            int64_t offB = h * halfTotalB + nb0 * K * portNBlock;
            os << "      %t" << id << " = aiex.dma_configure_task_for @inB_" << h << " {\n";
            os << "        aie.dma_bd(%arg1 : " << arg1Memref << ", " << offB << ", "
               << (K * portNBlock) << ", [<size = " << nbCnt << ", stride = " << (K * portNBlock)
               << ">, <size = " << K_div_k << ", stride = " << (k * portNBlock)
               << ">, <size = " << (k * colsPerPort) << ", stride = " << n << ">, <size = " << n
               << ", stride = 1>]) {burst_length = 0 : i32}\n";
            os << "        aie.end\n";
            os << "      } {repeat_count = " << (nbCnt - 1) << " : i32}\n";
            os << "      aiex.dma_start_task(%t" << id << ")\n";
            freeTasks.push_back(id);
          } else if (plan.bPacked5D) {
            for (int64_t nb = nb0; nb < nb0 + nbCnt; ++nb) {
              int id = taskId++;
              int64_t offB = h * halfTotalB + nb * K * portNBlock;
              os << "      %t" << id << " = aiex.dma_configure_task_for @inB_" << h << " {\n";
              os << "        aie.dma_bd(%arg1 : " << arg1Memref << ", " << offB << ", "
                 << (k * portNBlock) << ", [<size = " << K_div_k << ", stride = " << (k * portNBlock)
                 << ">, <size = " << colsPerPort << ", stride = " << (k * n) << ">, <size = " << k << ", stride = " << n
                 << ">, <size = " << n << ", stride = 1>]) {burst_length = 0 : i32}\n";
              os << "        aie.end\n";
              os << "      } {repeat_count = " << (K_div_k - 1) << " : i32}\n";
              os << "      aiex.dma_start_task(%t" << id << ")\n";
              freeTasks.push_back(id);
            }
          } else {
            // Row-major B 4D ShimDMA BD: sizes=[K_div_k, colsPerPort, k, n], strides=[k*N, n, N, 1]
            for (int64_t nb = nb0; nb < nb0 + nbCnt; ++nb) {
              int id = taskId++;
              int64_t offB = nb * n_block + h * portNBlock;
              os << "      %t" << id << " = aiex.dma_configure_task_for @inB_" << h << " {\n";
              os << "        aie.dma_bd(%arg1 : " << arg1Memref << ", " << offB << ", "
                 << (K * portNBlock) << ", [<size = " << K_div_k << ", stride = " << (k * N)
                 << ">, <size = " << colsPerPort << ", stride = " << n << ">, <size = " << k
                 << ", stride = " << N << ">, <size = " << n << ", stride = 1>]) {burst_length = 0 : i32}\n";
              os << "        aie.end\n";
              os << "      } {repeat_count = 0 : i32}\n";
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
        for (int id : waitTasks) {
          os << "      aiex.dma_await_task(%t" << id << ")\n";
        }
        for (int id : freeTasks) {
          os << "      aiex.dma_free_task(%t" << id << ")\n";
        }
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
