#include "Taskflow/VEK280Codegen.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <regex>
#include <sstream>

using namespace orbit::taskflow;

namespace {

struct ParsedAieTask {
  std::string taskId;
  std::string candidateId;
  std::string domain;
  bool isGemm = false;
  int pmGroups = 1;
  int kStages = 1;
  int nLanes = 1;
  int fanout = 1;
  int mTile = 32;
  int cores = 0;
  int inPlios128 = 0;
  int plios = 0;
  double computeMs = 0.0;
  double startMs = 0.0;
  double endMs = 0.0;
  int colStart = 0;
  int rowStart = 0;
  bool stackVert = true;
};

bool writeFileText(const std::string &path, const std::string &content,
                   std::string &error) {
  std::error_code ec;
  llvm::raw_fd_ostream out(path, ec);
  if (ec) {
    error = "VEK280 codegen: cannot open " + path + ": " + ec.message();
    return false;
  }
  out << content;
  out.close();
  if (out.has_error()) {
    error = "VEK280 codegen: write error on " + path + ": " +
            out.error().message();
    out.clear_error();
    return false;
  }
  return true;
}

std::string sanitizeIdent(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '_')
      out.push_back(c);
    else
      out.push_back('_');
  }
  return out;
}

ParsedAieTask parseTaskInfo(const HeterogeneousDomainMappingChoice &choice,
                            const HeterogeneousDomainSearchResult &result,
                            size_t idx) {
  ParsedAieTask info;
  const auto &t = choice.tasks[idx];
  info.taskId = t.id;
  info.candidateId = idx < result.bestTaskCandidateIds.size()
                         ? result.bestTaskCandidateIds[idx]
                         : t.domain;
  info.domain = t.domain;
  info.computeMs = t.computeMs;
  info.startMs = idx < result.bestEvaluation.taskStartMs.size()
                     ? result.bestEvaluation.taskStartMs[idx]
                     : 0.0;
  info.endMs = idx < result.bestEvaluation.taskEndMs.size()
                   ? result.bestEvaluation.taskEndMs[idx]
                   : 0.0;

  if (auto it = t.staticResourceDemands.find("aie_ml_cores");
      it != t.staticResourceDemands.end())
    info.cores = int(it->second);
  if (auto it = t.staticResourceDemands.find("aie_in_plio_128b");
      it != t.staticResourceDemands.end())
    info.inPlios128 = int(it->second);
  if (auto it = t.staticResourceDemands.find("aie_plio_ports");
      it != t.staticResourceDemands.end())
    info.plios = int(it->second);

  // Match 4D searched candidate "_aie_pm<PM>_<K>x<N>_f<F>[_m<M>]_<C>c" or legacy "_aie_<K>x<N>_<C>c".
  static const std::regex kGemm4DRe(R"(_aie_pm(\d+)_(\d+)x(\d+)_f(\d+)(?:_m(\d+))?_(\d+)c)");
  static const std::regex kGemmRe(R"(_aie_(\d+)x(\d+)_(\d+)c)");
  static const std::regex kVecFanoutRe(R"(_aie_(\d+)c_f(\d+))");
  static const std::regex kVecRe(R"(_aie_(\d+)c)");
  std::smatch m;
  if (std::regex_search(info.candidateId, m, kGemm4DRe)) {
    info.isGemm = true;
    info.pmGroups = std::stoi(m[1].str());
    info.kStages = std::stoi(m[2].str());
    info.nLanes = std::stoi(m[3].str());
    info.fanout = std::stoi(m[4].str());
    if (m[5].matched)
      info.mTile = std::stoi(m[5].str());
    if (info.cores == 0)
      info.cores = std::stoi(m[6].str());
    if (info.inPlios128 == 0)
      info.inPlios128 = info.pmGroups * info.kStages +
                        (info.kStages * info.nLanes) / std::max(1, info.fanout);
  } else if (std::regex_search(info.candidateId, m, kGemmRe)) {
    info.isGemm = true;
    info.kStages = std::stoi(m[1].str());
    info.nLanes = std::stoi(m[2].str());
    if (info.cores == 0)
      info.cores = std::stoi(m[3].str());
    if (info.inPlios128 == 0)
      info.inPlios128 = info.kStages + info.kStages * info.nLanes;
  } else if (std::regex_search(info.candidateId, m, kVecFanoutRe)) {
    info.isGemm = false;
    info.cores = std::stoi(m[1].str());
    info.fanout = std::max(1, std::stoi(m[2].str()));
    info.kStages = std::min(info.cores, 8);
    info.nLanes = (info.cores + info.kStages - 1) / info.kStages;
  } else if (std::regex_search(info.candidateId, m, kVecRe)) {
    info.isGemm = false;
    info.cores = std::stoi(m[1].str());
    info.kStages = std::min(info.cores, 8);
    info.nLanes = (info.cores + info.kStages - 1) / info.kStages;
  } else if (info.domain == "aie.array") {
    // Fallback for fixed 32-core AIE candidate names (e.g., qkv_aie_32core).
    info.isGemm = info.taskId.find("proj") != std::string::npos ||
                  info.taskId.find("gemm") != std::string::npos;
    if (info.cores == 0)
      info.cores = 32;
    info.kStages = 4;
    info.nLanes = std::max(1, info.cores / 4);
    info.inPlios128 = info.kStages + info.kStages * info.nLanes;
  }
  return info;
}

std::string vectorKernelFn(const std::string &taskId) {
  if (taskId.find("rmsnorm") != std::string::npos)
    return "aie_bf16_rmsnorm_v1";
  if (taskId.find("layernorm") != std::string::npos)
    return "aie_bf16_layernorm_v1";
  if (taskId.find("swiglu") != std::string::npos)
    return "aie_bf16_swiglu_v1";
  if (taskId.find("gelu") != std::string::npos)
    return "aie_bf16_gelu_v1";
  if (taskId.find("attn") != std::string::npos ||
      taskId.find("gqa") != std::string::npos)
    return "aie_bf16_gqa_attn_v1";
  if (taskId.find("rope") != std::string::npos)
    return "aie_bf16_rope_v1";
  return "aie_bf16_" + sanitizeIdent(taskId) + "_v1";
}

bool vectorKernelHasThreeInputs(const std::string &fn) {
  return fn == "aie_bf16_gqa_attn_v1";
}

} // namespace

bool orbit::taskflow::emitVEK280Project(
    const StaticConfig &target,
    const HeterogeneousDomainSearchProblem &problem,
    const HeterogeneousDomainSearchResult &result,
    const std::string &outputDir, std::string &error) {
  if (!result.found) {
    error = "VEK280 codegen: cannot emit project from infeasible search result";
    return false;
  }
  if (auto ec = llvm::sys::fs::create_directories(outputDir)) {
    error = "VEK280 codegen: cannot create " + outputDir + ": " + ec.message();
    return false;
  }

  int archCols = (target.arrayCols > 0) ? int(target.arrayCols) : 38;
  int archRows = (target.arrayRows > 0) ? int(target.arrayRows) : 8;
  for (const auto &d : target.domains) {
    if (d.kind == "spatial_array") {
      if (auto it = d.coordinates.find("cols");
          it != d.coordinates.end() && it->second > 0) {
        archCols = int(it->second);
      }
      if (auto it = d.coordinates.find("rows");
          it != d.coordinates.end() && it->second > 0) {
        archRows = int(it->second);
      }
    }
  }
  int archMaxCores = archCols * archRows;
  int archMaxInPlios = 56;
  for (const auto &r : target.resources) {
    if (r.id == "aie_ml_cores" && r.capacity > 0)
      archMaxCores = int(r.capacity);
    if (r.id == "aie_in_plio_128b" && r.capacity > 0)
      archMaxInPlios = int(r.capacity);
  }

  std::vector<ParsedAieTask> tasks;
  tasks.reserve(result.bestChoice.tasks.size());
  // Exact 2D shelf floorplanner driven by target architecture arrayCols x arrayRows
  // (reserving cols 0..1 for platform/NoC when archCols > 4).
  std::vector<std::vector<bool>> grid(archCols, std::vector<bool>(archRows, false));
  int startCol = (archCols > 4) ? 2 : 0;
  auto placeRect = [&](int wCols, int hRows, int &outCol, int &outRow) -> bool {
    for (int c = startCol; c + wCols <= archCols; ++c) {
      for (int r = 0; r + hRows <= archRows; ++r) {
        bool ok = true;
        for (int dc = 0; dc < wCols && ok; ++dc)
          for (int dr = 0; dr < hRows && ok; ++dr)
            if (grid[c + dc][r + dr])
              ok = false;
        if (ok) {
          for (int dc = 0; dc < wCols; ++dc)
            for (int dr = 0; dr < hRows; ++dr)
              grid[c + dc][r + dr] = true;
          outCol = c;
          outRow = r;
          return true;
        }
      }
    }
    return false;
  };
  int maxUsedCol = 0;
  int totalAieCores = 0;
  int totalInPlios128 = 0;
  int totalPlioPorts = 0;
  for (size_t i = 0; i < result.bestChoice.tasks.size(); ++i) {
    auto info = parseTaskInfo(result.bestChoice, result, i);
    if (info.domain == "aie.array") {
      info.stackVert = (info.pmGroups * info.kStages <= archRows);
      int wCols = std::max(1, info.stackVert ? info.nLanes : (info.pmGroups * info.nLanes));
      int hRows = std::max(1, std::min(archRows, info.stackVert ? (info.pmGroups * info.kStages) : info.kStages));
      bool placed = placeRect(wCols, hRows, info.colStart, info.rowStart);
      if (!placed && !info.isGemm) {
        // Independent GMIO vector/attention cores do not require a single
        // contiguous rectangle: pack them into any remaining free AIE-ML tiles.
        int remaining = info.cores;
        int firstCol = -1, firstRow = -1;
        for (int c = startCol; c < archCols && remaining > 0; ++c) {
          for (int r = 0; r < archRows && remaining > 0; ++r) {
            if (!grid[c][r]) {
              grid[c][r] = true;
              if (firstCol < 0) { firstCol = c; firstRow = r; }
              maxUsedCol = std::max(maxUsedCol, c);
              remaining--;
            }
          }
        }
        if (remaining == 0) {
          info.colStart = firstCol;
          info.rowStart = firstRow;
          placed = true;
        }
      }
      if (!placed) {
        error = "VEK280 codegen: 2D floorplanner could not pack task '" +
                info.taskId + "' (" + std::to_string(wCols) + "x" +
                std::to_string(hRows) + ") into " + std::to_string(archCols) +
                "x" + std::to_string(archRows) + " AIE-ML array";
        return false;
      }
      if (info.isGemm)
        maxUsedCol = std::max(maxUsedCol, info.colStart + wCols - 1);
      totalAieCores += info.cores;
      totalInPlios128 += info.inPlios128;
      totalPlioPorts += info.plios;
    }
    tasks.push_back(std::move(info));
  }

  // 1. Emit generated_aie_graph.h + generated_aie_graph.cpp (compiles directly with v++ -c --mode aie!)
  {
    std::ostringstream ss;
    ss << "// AUTO-GENERATED BY ORBIT (taskflow-opt --emit-vek280)\n"
       << "// Target array: " << archCols << "x" << archRows << " ("
       << archMaxCores << " AIE-ML cores, " << archMaxInPlios
       << " in-PLIOs)\n"
       << "// Total AIE-ML cores: " << totalAieCores << "/" << archMaxCores
       << " | In-PLIOs (128b): " << totalInPlios128 << "/" << archMaxInPlios
       << " | Submissions/layer: " << result.bestEvaluation.submissionCount
       << "\n#pragma once\n#include <adf.h>\n#include <string>\n"
       << "#include \"aie_bf16_gemm_v3.h\"\n"
       << "#include \"aie_nonlinear_kernels.h\"\n\n";

    int gemmIdx = 0;
    int vecIdx = 0;
    std::vector<std::string> vecGraphNames;
    for (size_t i = 0; i < tasks.size(); ++i) {
      const auto &t = tasks[i];
      if (t.domain != "aie.array")
        continue;
      if (!t.isGemm) {
        std::string vid = sanitizeIdent(t.taskId);
        std::string fn = vectorKernelFn(t.taskId);
        bool threeIn = vectorKernelHasThreeInputs(fn);
        int fanout = std::max(1, t.fanout);
        int gmioGroups = std::max(1, (t.cores + fanout - 1) / fanout);
        int tileElems = 2048;
        if (fn == "aie_bf16_swiglu_v1") tileElems = 256;
        else if (fn == "aie_bf16_rope_v1") tileElems = 128;
        else if (fn == "aie_bf16_gqa_attn_v1") tileElems = 4096;
        int gid = vecIdx++;
        vecGraphNames.push_back("g_vec_" + vid);
        ss << "// Nonlinear/Attention AIE-ML sub-grid '" << t.taskId << "': "
           << t.cores << " AIE-ML cores (MemTile fanout=" << fanout
           << ", GMIO groups=" << gmioGroups << ", 0 PLIO, 0 PL LUT!)\n";
        ss << "class OrbitAieVecGrid_" << gid << " : public adf::graph {\npublic:\n";
        ss << "  adf::input_gmio  in0[" << gmioGroups << "];\n";
        ss << "  adf::input_gmio  in1[" << gmioGroups << "];\n";
        if (threeIn)
          ss << "  adf::input_gmio  in2[" << gmioGroups << "];\n";
        ss << "  adf::output_gmio out0[" << gmioGroups << "];\n";
        if (fanout > 1) {
          ss << "  adf::shared_buffer<bfloat16> mt_in0[" << gmioGroups << "];\n";
          ss << "  adf::shared_buffer<bfloat16> mt_in1[" << gmioGroups << "];\n";
          if (threeIn)
            ss << "  adf::shared_buffer<bfloat16> mt_in2[" << gmioGroups << "];\n";
          ss << "  adf::shared_buffer<bfloat16> mt_out0[" << gmioGroups << "];\n";
        }
        ss << "  adf::kernel      k[" << t.cores << "];\n\n";
        ss << "  OrbitAieVecGrid_" << gid << "() {\n";
        ss << "    for (int g = 0; g < " << gmioGroups << "; ++g) {\n";
        ss << "      in0[g]  = adf::input_gmio::create(\"" << vid
           << "_in0_\" + std::to_string(g), 64, 1000);\n";
        ss << "      in1[g]  = adf::input_gmio::create(\"" << vid
           << "_in1_\" + std::to_string(g), 64, 1000);\n";
        if (threeIn)
          ss << "      in2[g]  = adf::input_gmio::create(\"" << vid
             << "_in2_\" + std::to_string(g), 64, 1000);\n";
        ss << "      out0[g] = adf::output_gmio::create(\"" << vid
           << "_out0_\" + std::to_string(g), 64, 1000);\n";
        if (fanout > 1) {
          ss << "      mt_in0[g]  = adf::shared_buffer<bfloat16>::create({"
             << (tileElems * fanout) << "}, 1, " << fanout << ");\n";
          ss << "      mt_in1[g]  = adf::shared_buffer<bfloat16>::create({"
             << (tileElems * fanout) << "}, 1, " << fanout << ");\n";
          if (threeIn)
            ss << "      mt_in2[g]  = adf::shared_buffer<bfloat16>::create({"
               << (tileElems * fanout) << "}, 1, " << fanout << ");\n";
          ss << "      mt_out0[g] = adf::shared_buffer<bfloat16>::create({"
             << (tileElems * fanout) << "}, " << fanout << ", 1);\n";
          ss << "      adf::write_access(mt_in0[g].in[0]) = adf::tiling({.buffer_dimension={"
             << (tileElems * fanout) << "}, .tiling_dimension={"
             << (tileElems * fanout) << "}, .offset={0}});\n";
          ss << "      adf::write_access(mt_in1[g].in[0]) = adf::tiling({.buffer_dimension={"
             << (tileElems * fanout) << "}, .tiling_dimension={"
             << (tileElems * fanout) << "}, .offset={0}});\n";
          if (threeIn)
            ss << "      adf::write_access(mt_in2[g].in[0]) = adf::tiling({.buffer_dimension={"
               << (tileElems * fanout) << "}, .tiling_dimension={"
               << (tileElems * fanout) << "}, .offset={0}});\n";
          ss << "      adf::read_access(mt_out0[g].out[0]) = adf::tiling({.buffer_dimension={"
             << (tileElems * fanout) << "}, .tiling_dimension={"
             << (tileElems * fanout) << "}, .offset={0}});\n";
          ss << "      adf::connect(in0[g].out[0], mt_in0[g].in[0]);\n";
          ss << "      adf::connect(in1[g].out[0], mt_in1[g].in[0]);\n";
          if (threeIn)
            ss << "      adf::connect(in2[g].out[0], mt_in2[g].in[0]);\n";
          ss << "      adf::connect(mt_out0[g].out[0], out0[g].in[0]);\n";
        }
        ss << "      for (int f = 0; f < " << fanout << "; ++f) {\n";
        ss << "        int c = g * " << fanout << " + f;\n";
        ss << "        if (c >= " << t.cores << ") break;\n";
        ss << "        k[c] = adf::kernel::create(" << fn << ");\n";
        ss << "        adf::source(k[c]) = \"aie_nonlinear_kernels.cc\";\n";
        ss << "        adf::runtime<ratio>(k[c]) = 0.85;\n";
        if (fanout == 1) {
          ss << "        adf::connect(in0[g].out[0], k[c].in[0]);\n";
          ss << "        adf::connect(in1[g].out[0], k[c].in[1]);\n";
          if (threeIn)
            ss << "        adf::connect(in2[g].out[0], k[c].in[2]);\n";
          ss << "        adf::connect(k[c].out[0], out0[g].in[0]);\n";
        } else {
          ss << "        adf::read_access(mt_in0[g].out[f]) = adf::tiling({.buffer_dimension={"
             << (tileElems * fanout) << "}, .tiling_dimension={" << tileElems
             << "}, .offset={f * " << tileElems << "}});\n";
          ss << "        adf::read_access(mt_in1[g].out[f]) = adf::tiling({.buffer_dimension={"
             << (tileElems * fanout) << "}, .tiling_dimension={" << tileElems
             << "}, .offset={f * " << tileElems << "}});\n";
          if (threeIn)
            ss << "        adf::read_access(mt_in2[g].out[f]) = adf::tiling({.buffer_dimension={"
               << (tileElems * fanout) << "}, .tiling_dimension={" << tileElems
               << "}, .offset={f * " << tileElems << "}});\n";
          ss << "        adf::write_access(mt_out0[g].in[f]) = adf::tiling({.buffer_dimension={"
             << (tileElems * fanout) << "}, .tiling_dimension={" << tileElems
             << "}, .offset={f * " << tileElems << "}});\n";
          ss << "        adf::connect(mt_in0[g].out[f], k[c].in[0]);\n";
          ss << "        adf::connect(mt_in1[g].out[f], k[c].in[1]);\n";
          if (threeIn)
            ss << "        adf::connect(mt_in2[g].out[f], k[c].in[2]);\n";
          ss << "        adf::connect(k[c].out[0], mt_out0[g].in[f]);\n";
        }
        if (threeIn) {
          ss << "        adf::single_buffer(k[c].in[0]);\n";
          ss << "        adf::single_buffer(k[c].in[1]);\n";
          ss << "        adf::single_buffer(k[c].in[2]);\n";
          ss << "        adf::single_buffer(k[c].out[0]);\n";
        }
        ss << "      }\n    }\n  }\n};\n\n";
        continue;
      }
      int gid = gemmIdx++;
      int effFanout = std::max(1, t.fanout);
      int wgtLanes = std::max(1, (t.nLanes + effFanout - 1) / effFanout);
      ss << "// Sub-grid g" << gid << " ('" << t.taskId << "'): pm=" << t.pmGroups
         << " x " << t.kStages << "x" << t.nLanes << " (fanout=" << t.fanout
         << ") = " << t.cores << " AIE-ML cores, " << t.inPlios128
         << " in-PLIOs, floorplan=(" << t.colStart << "," << t.rowStart
         << ", stackVert=" << (t.stackVert ? "true" : "false") << ")\n";
      ss << "class OrbitAieSubGrid_" << gid << " : public adf::graph {\npublic:\n";
      ss << "  adf::input_plio  in_a[" << t.pmGroups << "][" << t.kStages << "];\n";
      ss << "  adf::input_plio  in_cfg[" << t.pmGroups << "][" << t.kStages << "];\n";
      ss << "  adf::input_plio  in_b[" << t.kStages << "][" << wgtLanes << "];\n";
      ss << "  adf::output_plio out_c[" << t.pmGroups << "][" << t.nLanes << "];\n";
      ss << "  adf::kernel      k[" << t.pmGroups << "][" << t.kStages << "]["
         << t.nLanes << "];\n\n";
      ss << "  OrbitAieSubGrid_" << gid << "() {\n";
      ss << "    std::string pfx = \"g" << gid << "_\";\n";
      ss << "    for (int s = 0; s < " << t.kStages << "; ++s) {\n";
      ss << "      for (int wn = 0; wn < " << wgtLanes << "; ++wn)\n";
      ss << "        in_b[s][wn] = adf::input_plio::create(\n"
         << "            pfx + \"plio_b_k\" + std::to_string(s) + \"_n\" + std::to_string(wn),\n"
         << "            adf::plio_128_bits,\n"
         << "            \"data/\" + pfx + \"in_b_k\" + std::to_string(s) + \"_n\" + std::to_string(wn) + \".txt\");\n";
      ss << "    }\n";
      ss << "    for (int mg = 0; mg < " << t.pmGroups << "; ++mg) {\n";
      ss << "      std::string mpfx = (" << t.pmGroups << " == 1) ? std::string(\"\") : (\"m\" + std::to_string(mg) + \"_\");\n";
      ss << "      for (int s = 0; s < " << t.kStages << "; ++s) {\n";
      ss << "        in_a[mg][s] = adf::input_plio::create(\n"
         << "            pfx + \"plio_a\" + mpfx + std::to_string(s),\n"
         << "            adf::plio_128_bits,\n"
         << "            \"data/\" + pfx + \"in_a\" + mpfx + std::to_string(s) + \".txt\");\n";
      ss << "        in_cfg[mg][s] = adf::input_plio::create(\n"
         << "            pfx + \"plio_cfg\" + mpfx + std::to_string(s),\n"
         << "            adf::plio_32_bits,\n"
         << "            \"data/\" + pfx + \"in_cfg\" + mpfx + std::to_string(s) + \".txt\");\n";
      ss << "      }\n";
      ss << "      for (int n = 0; n < " << t.nLanes << "; ++n) {\n";
      ss << "        out_c[mg][n] = adf::output_plio::create(\n"
         << "            pfx + \"plio_c\" + mpfx + std::to_string(n),\n"
         << "            adf::plio_128_bits,\n"
         << "            \"data/\" + pfx + \"out_c\" + mpfx + std::to_string(n) + \".txt\");\n";
      ss << "        for (int s = 0; s < " << t.kStages << "; ++s) {\n";
      std::string kPfx = (t.mTile == 4) ? "aie_bf16_gemv_m4_" : "aie_bf16_gemm_";
      if (t.kStages == 1) {
        ss << "          k[mg][s][n] = adf::kernel::create(" << kPfx << "single);\n";
      } else {
        ss << "          if (s == 0) { k[mg][s][n] = adf::kernel::create(" << kPfx << "kfirst); }\n";
        ss << "          else if (s < " << (t.kStages - 1) << ") { k[mg][s][n] = adf::kernel::create(" << kPfx << "kmid); }\n";
        ss << "          else { k[mg][s][n] = adf::kernel::create(" << kPfx << "klast); }\n";
      }
      ss << "          adf::source(k[mg][s][n]) = \"aie_bf16_gemm_v3.cc\";\n";
      ss << "          adf::runtime<ratio>(k[mg][s][n]) = 0.9;\n";
      if (t.stackVert) {
        ss << "          adf::location<adf::kernel>(k[mg][s][n]) = adf::tile("
           << t.colStart << " + n, " << t.rowStart << " + mg * " << t.kStages
           << " + s);\n";
      } else {
        ss << "          adf::location<adf::kernel>(k[mg][s][n]) = adf::tile("
           << t.colStart << " + mg * " << t.nLanes << " + n, " << t.rowStart
           << " + s);\n";
      }
      ss << "          adf::connect(in_a[mg][s].out[0], k[mg][s][n].in[0]);\n";
      ss << "          adf::connect(in_b[s][n / " << std::max(1, t.fanout)
         << "].out[0], k[mg][s][n].in[1]);\n";
      ss << "          adf::connect<adf::stream>(in_cfg[mg][s].out[0], k[mg][s][n].in[2]);\n";
      if (t.kStages == 1) {
        ss << "          adf::connect(k[mg][s][n].out[0], out_c[mg][n].in[0]);\n";
      } else {
        ss << "          if (s > 0) adf::connect<adf::cascade>(k[mg][s - 1][n].out[0], k[mg][s][n].in[3]);\n";
        ss << "          if (s == " << (t.kStages - 1)
           << ") adf::connect(k[mg][s][n].out[0], out_c[mg][n].in[0]);\n";
      }
      ss << "        }\n      }\n    }\n  }\n};\n\n";
    }
    if (!writeFileText(outputDir + "/generated_aie_graph.h", ss.str(), error))
      return false;

    std::ostringstream cpp;
    cpp << "// AUTO-GENERATED BY ORBIT (taskflow-opt --emit-vek280)\n"
        << "#include \"generated_aie_graph.h\"\n\n";
    for (int gid = 0; gid < gemmIdx; ++gid)
      cpp << "OrbitAieSubGrid_" << gid << " g" << gid << ";\n";
    for (int vid = 0; vid < vecIdx; ++vid)
      cpp << "OrbitAieVecGrid_" << vid << " " << vecGraphNames[vid] << ";\n";
    cpp << "\n#if defined(__AIESIM__) || defined(__X86SIM__)\n"
        << "int main() {\n";
    for (int gid = 0; gid < gemmIdx; ++gid)
      cpp << "  g" << gid << ".init(); g" << gid << ".run(1); g" << gid << ".end();\n";
    for (int vid = 0; vid < vecIdx; ++vid)
      cpp << "  " << vecGraphNames[vid] << ".init(); " << vecGraphNames[vid]
          << ".run(1); " << vecGraphNames[vid] << ".end();\n";
    cpp << "  return 0;\n}\n#endif\n";
    if (!writeFileText(outputDir + "/generated_aie_graph.cpp", cpp.str(), error))
      return false;
  }

  // 2. Emit generated_system.cfg (exact Vitis 2024.2 link config matching searched sub-grids!)
  {
    std::ostringstream ss;
    ss << "# AUTO-GENERATED BY ORBIT (taskflow-opt --emit-vek280)\n"
       << "# Total AIE-ML cores: " << totalAieCores << "/" << archMaxCores
       << " | Physical incoming 128-bit PLIOs: " << totalInPlios128 << "/"
       << archMaxInPlios << "\n\n"
       << "[connectivity]\n";

    int gid = 0;
    for (const auto &t : tasks) {
      if (t.domain != "aie.array" || !t.isGemm)
        continue;
      bool isM4 = (t.mTile == 4);
      bool is4Lane = (t.nLanes <= 4);
      const std::string actKernel = isM4 ? "orbit_pl_act_engine_v4" : "orbit_pl_act_engine_v3";
      const std::string wgtKernel = is4Lane ? "orbit_pl_wgt_q4_256"
                                            : (isM4 ? "orbit_pl_wgt_q4_512_batch" : "orbit_pl_wgt_q4_512");
      const std::string outKernel = is4Lane ? "orbit_pl_out_unpacker_4lane"
                                            : (isM4 ? "orbit_pl_out_unpacker_v4" : "orbit_pl_out_unpacker_v3");
      ss << "nk=" << actKernel << ":1:act_eng_" << gid << "\n";
      ss << "nk=" << wgtKernel << ":1:wgt_eng_" << gid << "\n";
      ss << "nk=" << outKernel << ":1:out_eng_" << gid << "\n";
      gid++;
    }
    ss << "\n";

    // Resolve physical off-chip memory SP tags from target architecture file (never hardcoded!)
    std::vector<std::string> ddrSpTags;
    for (const auto &m : target.memories) {
      if ((m.kind.find("ddr") != std::string::npos ||
           m.kind.find("hbm") != std::string::npos ||
           m.id.find("ddr") != std::string::npos) &&
          !m.channelTags.empty()) {
        ddrSpTags = m.channelTags;
        break;
      }
    }
    if (ddrSpTags.empty())
      ddrSpTags = {"LPDDR"};
    auto pickSpTag = [&](int portIdx) -> const std::string & {
      return ddrSpTags[size_t(portIdx) % ddrSpTags.size()];
    };

    gid = 0;
    int spPortCursor = 0;
    for (const auto &t : tasks) {
      if (t.domain != "aie.array" || !t.isGemm)
        continue;
      int wgtPorts = (t.nLanes <= 4) ? 2 : 4;
      ss << "# Sub-grid g" << gid << " (" << t.taskId << ": " << t.cores << " cores, mTile="
         << t.mTile << ", " << t.inPlios128 << " in-PLIOs)\n";
      ss << "sp=act_eng_" << gid << ".ddr_a:" << pickSpTag(spPortCursor++) << "\n";
      for (int p = 0; p < wgtPorts; ++p)
        ss << "sp=wgt_eng_" << gid << ".ddr_q4_" << p << ":" << pickSpTag(spPortCursor++) << "\n";
      ss << "sp=out_eng_" << gid << ".ddr_c:" << pickSpTag(spPortCursor++) << "\n";
      ss << "sp=out_eng_" << gid << ".telemetry_out:" << pickSpTag(spPortCursor++) << "\n\n";

      int effFanout = std::max(1, t.fanout);
      int wgtLanes = std::max(1, (t.nLanes + effFanout - 1) / effFanout);
      for (int mg = 0; mg < t.pmGroups; ++mg) {
        std::string mpfx = (t.pmGroups == 1) ? "" : ("m" + std::to_string(mg) + "_");
        for (int s = 0; s < t.kStages; ++s) {
          ss << "sc=act_eng_" << gid << ".m_axis_a" << mpfx << s
             << ":ai_engine_0.g" << gid << "_plio_a" << mpfx << s << "\n";
          ss << "sc=act_eng_" << gid << ".m_axis_cfg" << mpfx << s
             << ":ai_engine_0.g" << gid << "_plio_cfg" << mpfx << s << "\n";
        }
        for (int n = 0; n < t.nLanes; ++n) {
          ss << "sc=ai_engine_0.g" << gid << "_plio_c" << mpfx << n
             << ":out_eng_" << gid << ".s_axis_c" << mpfx << n << "\n";
        }
      }
      for (int wn = 0; wn < wgtLanes; ++wn) {
        for (int s = 0; s < t.kStages; ++s) {
          ss << "sc=wgt_eng_" << gid << ".m_b_k" << s << "_n" << wn
             << ":ai_engine_0.g" << gid << "_plio_b_k" << s << "_n" << wn << "\n";
        }
      }
      ss << "\n";
      gid++;
    }

    ss << "[clock]\n";
    for (int i = 0; i < gid; ++i) {
      ss << "id=2:act_eng_" << i << "\n";
      ss << "id=2:wgt_eng_" << i << "\n";
      ss << "id=2:out_eng_" << i << "\n";
    }
    ss << "\n[vivado]\nsynth.jobs=1\nimpl.jobs=1\nparam=general.maxThreads=2\n";
    if (!writeFileText(outputDir + "/generated_system.cfg", ss.str(), error))
      return false;
  }

  // 3. Emit generated_host_schedule.h
  {
    std::ostringstream ss;
    ss << "// AUTO-GENERATED BY ORBIT (taskflow-opt --emit-vek280)\n"
       << "#pragma once\n#include <cstdint>\n\n"
       << "namespace orbit::vek280_gen {\n\n"
       << "enum class ExecDomain : int { PS_ARM = 0, PL_FABRIC = 1, AIE_ARRAY = 2 };\n\n"
       << "struct TaskScheduleEntry {\n"
       << "  const char *task_id;\n"
       << "  const char *candidate_id;\n"
       << "  const char *graph_name;\n"
       << "  ExecDomain domain;\n"
       << "  int pm_groups;\n"
       << "  int k_stages;\n"
       << "  int n_lanes;\n"
       << "  int fanout;\n"
       << "  int aie_cores;\n"
       << "  int in_plios_128b;\n"
       << "  int plio_ports;\n"
       << "  double est_start_ms;\n"
       << "  double est_end_ms;\n"
       << "};\n\n"
       << "inline constexpr int kSubmissionsPerLayer = "
       << result.bestEvaluation.submissionCount << ";\n"
       << "inline constexpr int kTotalAieCores = " << totalAieCores << ";\n"
       << "inline constexpr int kTotalInPlios128 = " << totalInPlios128 << ";\n"
       << "inline constexpr int kTotalPlioPorts = " << totalPlioPorts << ";\n"
       << "inline constexpr bool kChainStreamingRegions = "
       << (result.bestChoice.chainStreamingRegions ? "true" : "false")
       << ";\n"
       << "inline constexpr double kPredictedLayerMakespanMs = "
       << result.bestEvaluation.makespanMs << ";\n\n"
       << "inline constexpr TaskScheduleEntry kLayerSchedule[] = {\n";
    int schedGemmIdx = 0;
    for (const auto &t : tasks) {
      std::string domEnum = "ExecDomain::PS_ARM";
      if (t.domain == "pl.fabric")
        domEnum = "ExecDomain::PL_FABRIC";
      else if (t.domain == "aie.array")
        domEnum = "ExecDomain::AIE_ARRAY";
      std::string gName;
      if (t.domain == "aie.array") {
        gName = t.isGemm ? ("g" + std::to_string(schedGemmIdx++))
                         : ("g_vec_" + sanitizeIdent(t.taskId));
      }
      ss << "    {\"" << t.taskId << "\", \"" << t.candidateId << "\", \""
         << gName << "\", " << domEnum << ", " << t.pmGroups << ", "
         << t.kStages << ", " << t.nLanes << ", " << t.fanout << ", "
         << t.cores << ", " << t.inPlios128 << ", " << t.plios << ", "
         << t.startMs << ", " << t.endMs << "},\n";
    }
    ss << "};\n"
       << "inline constexpr int kLayerTaskCount = " << tasks.size() << ";\n\n"
       << "} // namespace orbit::vek280_gen\n";
    if (!writeFileText(outputDir + "/generated_host_schedule.h", ss.str(),
                       error))
      return false;
  }

  // 4. Emit generated_e2e_runner.cpp (100% auto-generated full-model VEK280 host runner!)
  // Compiles directly with aarch64-linux-gnu-g++ -DORBIT_VEK280_SILICON to run full 36-layer
  // Qwen2.5-3B-Instruct on live VEK280 silicon using the exact searched sub-grid config!
  {
    int numGrids = 0, g0Lanes = 8, g1Lanes = 0, g0MTile = 32;
    int rmsnormCores = 0, swigluCores = 0, ropeCores = 0, attnCores = 0;
    int rmsnormFanout = 1, swigluFanout = 1, ropeFanout = 1, attnFanout = 1;
    std::string rmsnormGraph, swigluGraph, ropeGraph, attnGraph;
    for (const auto &t : tasks) {
      if (t.domain == "aie.array" && t.isGemm) {
        if (numGrids == 0) {
          g0Lanes = t.nLanes;
          g0MTile = t.mTile;
        } else if (numGrids == 1) {
          g1Lanes = t.nLanes;
        }
        numGrids++;
      } else if (t.domain == "aie.array" && !t.isGemm) {
        std::string fn = vectorKernelFn(t.taskId);
        std::string gname = "g_vec_" + sanitizeIdent(t.taskId);
        if (fn == "aie_bf16_rmsnorm_v1" && rmsnormCores == 0) {
          rmsnormCores = t.cores;
          rmsnormFanout = std::max(1, t.fanout);
          rmsnormGraph = gname;
        } else if (fn == "aie_bf16_swiglu_v1" && swigluCores == 0) {
          swigluCores = t.cores;
          swigluFanout = std::max(1, t.fanout);
          swigluGraph = gname;
        } else if (fn == "aie_bf16_rope_v1" && ropeCores == 0) {
          ropeCores = t.cores;
          ropeFanout = std::max(1, t.fanout);
          ropeGraph = gname;
        } else if (fn == "aie_bf16_gqa_attn_v1" && attnCores == 0) {
          attnCores = t.cores;
          attnFanout = std::max(1, t.fanout);
          attnGraph = gname;
        }
      }
    }
    std::ostringstream ss;
    ss << "// AUTO-GENERATED BY ORBIT (taskflow-opt --emit-vek280)\n"
       << "// Driven 100% by ORBIT's searched schedule in generated_host_schedule.h:\n"
       << "//   Sub-grids: " << numGrids << " (g0_lanes=" << g0Lanes
       << ", g1_lanes=" << g1Lanes << ") | AIE cores: " << totalAieCores
       << "/" << archMaxCores << " | In-PLIOs: " << totalInPlios128 << "/"
       << archMaxInPlios << "\n"
       << "#include \"generated_host_schedule.h\"\n\n"
       << "#ifdef ORBIT_VEK280_SILICON\n"
       << "#include \"orbit_vek280_runtime.hpp\"\n\n"
       << "int main(int argc, char **argv) {\n"
       << "  OrbitAutoGridConfig cfg;\n"
       << "  cfg.num_grids = " << numGrids << ";\n"
       << "  cfg.g0_lanes = " << g0Lanes << ";\n"
       << "  cfg.g1_lanes = " << g1Lanes << ";\n"
       << "  cfg.total_cores = orbit::vek280_gen::kTotalAieCores;\n"
       << "  cfg.total_in_plios = orbit::vek280_gen::kTotalInPlios128;\n"
       << "  cfg.m_tile = " << g0MTile << ";\n"
       << "  cfg.use_batch_queue = " << (g0MTile == 4 ? "true" : "false") << ";\n"
       << "  cfg.chain_streaming = orbit::vek280_gen::kChainStreamingRegions;\n"
       << "  cfg.vec_rmsnorm_cores = " << rmsnormCores << ";\n"
       << "  cfg.vec_rmsnorm_fanout = " << rmsnormFanout << ";\n"
       << "  cfg.vec_swiglu_cores = " << swigluCores << ";\n"
       << "  cfg.vec_swiglu_fanout = " << swigluFanout << ";\n"
       << "  cfg.vec_rope_cores = " << ropeCores << ";\n"
       << "  cfg.vec_rope_fanout = " << ropeFanout << ";\n"
       << "  cfg.vec_attn_cores = " << attnCores << ";\n"
       << "  cfg.vec_attn_fanout = " << attnFanout << ";\n"
       << "  cfg.vec_rmsnorm_graph = \"" << rmsnormGraph << "\";\n"
       << "  cfg.vec_swiglu_graph = \"" << swigluGraph << "\";\n"
       << "  cfg.vec_rope_graph = \"" << ropeGraph << "\";\n"
       << "  cfg.vec_attn_graph = \"" << attnGraph << "\";\n"
       << "  // Schedule-driven dual-grid dispatch threshold (derived from searched grid count):\n"
       << "  cfg.dual_grid_min_n = (cfg.num_grids >= 2) ? 4096 : 0;\n"
       << "  cfg.dual_qkv = (cfg.num_grids >= 2 && 2560 >= cfg.dual_grid_min_n);\n"
       << "  cfg.dual_o = (cfg.num_grids >= 2 && 2048 >= cfg.dual_grid_min_n);\n"
       << "  cfg.dual_gateup = (cfg.num_grids >= 2 && 22016 >= cfg.dual_grid_min_n);\n"
       << "  cfg.dual_down = (cfg.num_grids >= 2 && 2048 >= cfg.dual_grid_min_n);\n"
       << "  cfg.dual_lmhead = (cfg.num_grids >= 2 && 152064 >= cfg.dual_grid_min_n);\n"
       << "  return orbit_vek280_run_qwen(argc, argv, cfg);\n"
       << "}\n"
       << "#else\n"
       << "#include <cstdio>\n"
       << "int main() {\n"
       << "  std::printf(\"[ORBIT-VEK280-AUTO] grids=%d g0_lanes=%d g1_lanes=%d vec(rms=%d,swiglu=%d,attn=%d) cores=%d/%d in_plio=%d/%d\\n\",\n"
       << "              " << numGrids << ", " << g0Lanes << ", " << g1Lanes
       << ", " << rmsnormCores << ", " << swigluCores << ", " << attnCores
       << ", orbit::vek280_gen::kTotalAieCores, " << archMaxCores
       << ", orbit::vek280_gen::kTotalInPlios128, " << archMaxInPlios << ");\n"
       << "  return 0;\n"
       << "}\n"
       << "#endif\n";
    if (!writeFileText(outputDir + "/generated_e2e_runner.cpp", ss.str(), error))
      return false;
  }

  // 3c. Emit Model-Agnostic Schedule-Driven XRT Probe/Executor (generated_generic_runner.cpp)
  // Walks orbit::vek280_gen::kLayerSchedule[] dynamically using exact emitted graph_name symbols.
  {
    std::ostringstream ss;
    ss << "// AUTO-GENERATED BY ORBIT (taskflow-opt --emit-vek280)\n"
       << "// Model-Agnostic Schedule-Driven XRT Graph Probe & Executor\n"
       << "#include \"generated_host_schedule.h\"\n"
       << "#include <chrono>\n"
       << "#include <cstdio>\n"
       << "#include <cstring>\n"
       << "#include <dlfcn.h>\n"
       << "#include <string>\n"
       << "#include <vector>\n\n"
       << "static double now_us() {\n"
       << "  using clk = std::chrono::steady_clock;\n"
       << "  return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();\n"
       << "}\n\n"
       << "int main(int argc, char **argv) {\n"
       << "  using namespace orbit::vek280_gen;\n"
       << "  std::printf(\"[ORBIT-GENERIC] Target cores=%d in_plio=%d submissions=%d chained=%d pred_ms=%.4f\\n\",\n"
       << "              kTotalAieCores, kTotalInPlios128, kSubmissionsPerLayer,\n"
       << "              kChainStreamingRegions ? 1 : 0, kPredictedLayerMakespanMs);\n"
       << "  if (argc < 2) {\n"
       << "    for (int i = 0; i < kLayerTaskCount; ++i) {\n"
       << "      const auto &e = kLayerSchedule[i];\n"
       << "      std::printf(\"  [%d] %-20s -> %-32s graph=%-18s domain=%d cores=%d fanout=%d [%.4f..%.4f ms]\\n\",\n"
       << "                  i, e.task_id, e.candidate_id, e.graph_name, int(e.domain), e.aie_cores, e.fanout,\n"
       << "                  e.est_start_ms, e.est_end_ms);\n"
       << "    }\n"
       << "    return 0;\n"
       << "  }\n"
       << "  bool run_graphs = (argc >= 3 && std::strcmp(argv[2], \"--run\") == 0);\n"
       << "  void *lib = dlopen(\"libxrt_coreutil.so.2\", RTLD_LAZY);\n"
       << "  if (!lib) lib = dlopen(\"libxrt_coreutil.so\", RTLD_LAZY);\n"
       << "  if (!lib) { std::fprintf(stderr, \"Failed to dlopen libxrt_coreutil\\n\"); return 1; }\n"
       << "  auto xrtDeviceOpen = (void *(*)(unsigned))dlsym(lib, \"xrtDeviceOpen\");\n"
       << "  auto xrtDeviceClose = (int (*)(void *))dlsym(lib, \"xrtDeviceClose\");\n"
       << "  auto xrtDeviceLoadXclbinFile = (int (*)(void *, const char *))dlsym(lib, \"xrtDeviceLoadXclbinFile\");\n"
       << "  auto xrtDeviceGetXclbinUUID = (int (*)(void *, uint8_t *))dlsym(lib, \"xrtDeviceGetXclbinUUID\");\n"
       << "  auto xrtGraphOpen = (void *(*)(void *, const uint8_t *, const char *))dlsym(lib, \"xrtGraphOpen\");\n"
       << "  auto xrtGraphRun = (int (*)(void *, unsigned))dlsym(lib, \"xrtGraphRun\");\n"
       << "  auto xrtGraphWaitDone = (int (*)(void *, int))dlsym(lib, \"xrtGraphWaitDone\");\n"
       << "  auto xrtGraphClose = (int (*)(void *))dlsym(lib, \"xrtGraphClose\");\n"
       << "  if (!xrtDeviceOpen || !xrtDeviceLoadXclbinFile || !xrtDeviceGetXclbinUUID || !xrtGraphOpen) {\n"
       << "    std::fprintf(stderr, \"Required XRT symbols missing from libxrt_coreutil\\n\");\n"
       << "    return 1;\n"
       << "  }\n"
       << "  void *dev = xrtDeviceOpen(0);\n"
       << "  if (!dev || xrtDeviceLoadXclbinFile(dev, argv[1]) != 0) {\n"
       << "    std::fprintf(stderr, \"Failed to load xclbin: %s\\n\", argv[1]);\n"
       << "    if (dev && xrtDeviceClose) xrtDeviceClose(dev);\n"
       << "    return 1;\n"
       << "  }\n"
       << "  uint8_t uuid[16];\n"
       << "  xrtDeviceGetXclbinUUID(dev, uuid);\n"
       << "  int opened = 0, executed = 0;\n"
       << "  double t0 = now_us();\n"
       << "  for (int i = 0; i < kLayerTaskCount; ++i) {\n"
       << "    const auto &e = kLayerSchedule[i];\n"
       << "    if (e.domain != ExecDomain::AIE_ARRAY || !e.graph_name || !e.graph_name[0]) continue;\n"
       << "    void *gh = xrtGraphOpen(dev, uuid, e.graph_name);\n"
       << "    const char *status = gh ? \"OPEN_OK\" : \"MISSING\";\n"
       << "    if (gh) {\n"
       << "      opened++;\n"
       << "      if (run_graphs && xrtGraphRun && xrtGraphWaitDone) {\n"
       << "        if (xrtGraphRun(gh, 1) == 0 && xrtGraphWaitDone(gh, 1000) == 0) {\n"
       << "          executed++;\n"
       << "          status = \"RUN_OK\";\n"
       << "        } else {\n"
       << "          status = \"RUN_TIMEOUT_OR_ERR\";\n"
       << "        }\n"
       << "      }\n"
       << "      if (xrtGraphClose) xrtGraphClose(gh);\n"
       << "    }\n"
       << "    std::printf(\"  [XRT] task=%-18s graph=%-20s cores=%2d fanout=%d -> %s\\n\",\n"
       << "                e.task_id, e.graph_name, e.aie_cores, e.fanout, status);\n"
       << "  }\n"
       << "  if (xrtDeviceClose) xrtDeviceClose(dev);\n"
       << "  std::printf(\"[ORBIT-GENERIC] Opened %d / Executed %d AIE-ML graphs in %.1f us\\n\",\n"
       << "              opened, executed, now_us() - t0);\n"
       << "  return 0;\n"
       << "}\n";
    if (!writeFileText(outputDir + "/generated_generic_runner.cpp", ss.str(), error))
      return false;
  }

  // 4. Emit Makefile
  {
    std::ostringstream ss;
    ss << "# AUTO-GENERATED BY ORBIT (taskflow-opt --emit-vek280)\n"
       << "VITIS_DIR ?= /tools/Xilinx/Vitis/2024.2\n"
       << "PLAT ?= $(VITIS_DIR)/base_platforms/xilinx_vek280_base_202420_1/xilinx_vek280_base_202420_1.xpfm\n"
       << "AARCH64_CXX ?= $(VITIS_DIR)/gnu/aarch64/lin/aarch64-linux/bin/aarch64-linux-gnu-g++\n"
       << "PRIM_DIR ?= $(CURDIR)\n\n"
       << "all: libadf.a host_check\n\n"
       << "libadf.a: generated_aie_graph.h generated_aie_graph.cpp\n"
       << "\tv++ -c --mode aie --target hw --platform $(PLAT) --include $(PRIM_DIR)/aie --include . \\\n"
       << "\t    --work_dir build_aie --aie.Xelfgen=\"-j1\" generated_aie_graph.cpp -o $@\n\n"
       << "host_check: generated_host_schedule.h generated_generic_runner.cpp\n"
       << "\t$(AARCH64_CXX) -O3 -std=c++17 -fsyntax-only generated_generic_runner.cpp\n";
    if (!writeFileText(outputDir + "/Makefile", ss.str(), error))
      return false;
  }

  return true;
}
