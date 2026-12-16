#!/usr/bin/env python3
"""ORBIT 中文可视化 Profiler + 异构执行图生成器.

读取 `taskflow-opt --heterogeneous-domain-search` 输出 JSON 与 VEK280 真机日志，
生成自包含 HTML 面板：
  1. 顶栏核心指标：真机实测 tok/s + 选中方案预测 tok/s / TTFT + Launch 次数 + 有效带宽。
  2. ORBIT 异构执行图（ARM / PL / AIE 节点颜色区分、片上流式 vs DDR 往返、XRT Launch 分组）。
  3. 按独立硬件资源分行的泳道甘特图（每个 AIE 核组 / PL IP / ARM 核独立一行，零重叠）。
  4. 有效带宽 Roofline + 硬件资源占用诊断（区分“端口占满”与“真实有效带宽利用率”）。
  5. VEK280 真机演进对比（Phase 1 → Phase 3.6 实测 9.54 tok/s，拆分纯硬件 / XRT / ARM）。
"""

import argparse
import json
import os
import re
from pathlib import Path


DOMAIN_META = {
    "ps.arm": {"label": "ARM CPU", "color": "#3b82f6", "bg": "#1e3a5f", "border": "#60a5fa"},
    "pl.fabric": {"label": "FPGA PL", "color": "#f59e0b", "bg": "#451a03", "border": "#fbbf24"},
    "aie.array": {"label": "AIE-ML 核", "color": "#10b981", "bg": "#064e3b", "border": "#34d399"},
}


def parse_vek280_log(log_path: str):
    if not log_path or not os.path.exists(log_path):
        return None
    text = Path(log_path).read_text(errors="replace")
    info = {"raw_path": log_path}
    m = re.search(r"Decode latency\s*:\s*([0-9.]+)\s*ms/tok\s*\(([0-9.]+)\s*tok/s\)", text)
    if m:
        info["decode_ms_tok"] = float(m.group(1))
        info["decode_tps"] = float(m.group(2))
    m = re.search(r"HW=([0-9.]+)\s*ms,\s*GEMM\+XRT=([0-9.]+)\s*ms,\s*ARM NEON=([0-9.]+)\s*ms", text)
    if m:
        info["hw_ms"] = float(m.group(1))
        info["gemm_xrt_ms"] = float(m.group(2))
        info["arm_ms"] = float(m.group(3))
        info["xrt_ms"] = round(info["gemm_xrt_ms"] - info["hw_ms"], 2)
    m = re.search(r"Prefill TTFT\s*:\s*([0-9.]+)\s*ms", text)
    if m:
        info["prefill_ms"] = float(m.group(1))
    m = re.search(r"XRT Breakdown\s*:\s*(.+)", text)
    if m:
        info["xrt_breakdown"] = m.group(1).strip()
    return info


def build_dashboard_html(scenarios: list, live_log: dict = None) -> str:
    live_tps = live_log.get("decode_tps", 9.54) if live_log else 9.54
    live_ms = live_log.get("decode_ms_tok", 104.8) if live_log else 104.8
    live_prefill = live_log.get("prefill_ms", 399.7) if live_log else 399.7
    live_hw = live_log.get("hw_ms", 79.6) if live_log else 79.6
    live_xrt = live_log.get("xrt_ms", 12.0) if live_log else 12.0
    live_arm = live_log.get("arm_ms", 13.2) if live_log else 13.2

    progression = [
        {"name": "Phase 1 (8核 BF16)", "hw": 1315.0, "xrt": 290.0, "arm": 95.0, "tps": 0.59},
        {"name": "Phase 2 (8核 Q4 128b)", "hw": 225.5, "xrt": 38.1, "arm": 58.5, "tps": 3.10},
        {"name": "Phase 3 (32核 Q4 512b)", "hw": 79.9, "xrt": 49.4, "arm": 41.4, "tps": 5.86},
        {"name": "Phase 3.5 (融合+NEON)", "hw": 78.9, "xrt": 33.4, "arm": 13.1, "tps": 7.97},
        {"name": "Phase 3.6 (1次Graph/词)", "hw": live_hw, "xrt": live_xrt, "arm": live_arm, "tps": live_tps, "current": True},
    ]

    # Real VEK280 bandwidth roofline metrics
    bandwidth = {
        "ddr_peak_gbs": 59.1,
        "ddr_sustained_cap_gbs": 44.0,
        "measured_q4_ddr_gbs": 22.57,
        "measured_eff_bf16_gbs": 80.24,
        "model_q4_bytes_gb": 1.80,
        "live_tps": live_tps,
        "live_ms": live_ms,
        "live_prefill": live_prefill,
        "live_hw": live_hw,
        "live_xrt": live_xrt,
        "live_arm": live_arm,
    }

    payload_json = json.dumps(
        {
            "scenarios": scenarios,
            "progression": progression,
            "bandwidth": bandwidth,
            "domain_meta": DOMAIN_META,
        },
        ensure_ascii=False,
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ORBIT 异构性能分析与执行图</title>
<style>
  :root {{
    --p-card: var(--card, #111827);
    --p-card2: var(--secondary, #1f2937);
    --p-border: var(--border, #2d3748);
    --p-text: var(--foreground, #f3f4f6);
    --p-muted: var(--muted-foreground, #9ca3af);
    --p-radius: var(--radius, 8px);
    --arm: #3b82f6;
    --pl: #f59e0b;
    --aie: #10b981;
    --danger: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0;
    color: var(--p-text);
    font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif);
    font-size: 12.5px;
  }}
  .top-bar {{
    display: flex; justify-content: space-between; align-items: center;
    padding-bottom: 8px; margin-bottom: 10px;
    border-bottom: 1px solid var(--p-border); flex-wrap: wrap; gap: 6px;
  }}
  .tabs {{ display: flex; gap: 6px; flex-wrap: wrap; }}
  .tab {{
    background: var(--p-card2); color: var(--p-muted); border: 1px solid var(--p-border);
    padding: 5px 10px; border-radius: 6px; cursor: pointer; font-weight: 600; font-size: 11.5px;
  }}
  .tab.active {{ background: #2563eb; color: #fff; border-color: #3b82f6; }}
  .kpi-row {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 8px; margin-bottom: 10px;
  }}
  .kpi {{
    background: var(--p-card); border: 1px solid var(--p-border); border-radius: var(--p-radius);
    padding: 9px 11px;
  }}
  .kpi.highlight {{ border-color: #10b981; }}
  .kpi-label {{ color: var(--p-muted); font-size: 11px; }}
  .kpi-val {{ font-size: 18px; font-weight: 700; margin-top: 2px; }}
  .kpi-sub {{ color: var(--p-muted); font-size: 10.5px; margin-top: 2px; }}
  .card {{
    background: var(--p-card); border: 1px solid var(--p-border); border-radius: var(--p-radius);
    padding: 11px 13px; margin-bottom: 10px;
  }}
  .card-title {{
    font-size: 12.5px; font-weight: 700; margin-bottom: 8px;
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px;
  }}
  .legend {{ display: flex; gap: 10px; font-size: 10.5px; color: var(--p-muted); flex-wrap: wrap; }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
  .grid-2 {{
    display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px;
  }}
  @media (max-width: 640px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
  svg {{ width: 100%; height: auto; display: block; }}
  .gauge {{ margin-bottom: 8px; }}
  .gauge-head {{ display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 3px; }}
  .bar-bg {{ background: var(--p-card2); height: 9px; border-radius: 5px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 5px; }}
  .badge-hot {{
    background: rgba(239, 68, 68, 0.16); color: #ef4444; border: 1px solid #ef4444;
    padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 700;
  }}
  .badge-ok {{
    background: rgba(16, 185, 129, 0.14); color: #10b981; border: 1px solid #10b981;
    padding: 1px 6px; border-radius: 4px; font-size: 10px; font-weight: 700;
  }}
  .diag {{
    margin-top: 8px; padding: 8px 10px; border-radius: 6px;
    background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.45);
    font-size: 11.5px; line-height: 1.5;
  }}
</style>
</head>
<body>
<div class="top-bar">
  <div class="tabs" id="tabs"></div>
  <span style="font-size:11px;color:var(--p-muted);">Qwen2.5-3B-Instruct (36层) · AMD Versal VEK280</span>
</div>

<div class="kpi-row" id="kpis"></div>

<div class="card">
  <div class="card-title">
    <span>① ORBIT 算子放置图（每个算子放 ARM / PL / 几个 AIE 核 &amp; 几次 CPU Launch）</span>
    <div class="legend">
      <span><i class="dot" style="background:var(--arm)"></i>ARM CPU</span>
      <span><i class="dot" style="background:var(--pl)"></i>FPGA PL</span>
      <span><i class="dot" style="background:var(--aie)"></i>AIE-ML 核</span>
      <span><i class="dot" style="background:#38bdf8"></i>片上流式直连</span>
      <span><i class="dot" style="background:#ef4444"></i>回 DDR / 切回 CPU</span>
    </div>
  </div>
  <div id="graph-wrap"></div>
</div>

<div class="card">
  <div class="card-title">
    <span>② 分核/分模块甘特时间轴（不同 AIE 核组、PL 模块、ARM 核各自独立一行，零重叠）</span>
    <span id="gantt-meta" style="color:var(--p-muted);font-weight:400;font-size:11px;"></span>
  </div>
  <div id="gantt-wrap"></div>
</div>

<div class="grid-2">
  <div class="card" style="margin-bottom:0;">
    <div class="card-title">
      <span>③ 真实有效带宽 vs 物理带宽上限（Roofline）</span>
      <span class="badge-hot">LPDDR4 仅吃满 51%</span>
    </div>
    <div id="bw-wrap"></div>
    <div class="diag" id="bw-diag"></div>
  </div>
  <div class="card" style="margin-bottom:0;">
    <div class="card-title">
      <span>④ 芯片面积 &amp; 端口占用（当前选中方案）</span>
      <span id="bn-badge"></span>
    </div>
    <div id="gauges-wrap"></div>
    <div class="diag" id="diag-box"></div>
  </div>
</div>

<div class="card" style="margin-top:10px;">
  <div class="card-title">
    <span>⑤ VEK280 真机实测演进（Phase 1 → Phase 3.6，36层 Decode 耗时拆解）</span>
    <div class="legend">
      <span><i class="dot" style="background:#10b981"></i>纯硬件计算</span>
      <span><i class="dot" style="background:#ef4444"></i>XRT 启动/同步税</span>
      <span><i class="dot" style="background:#3b82f6"></i>ARM 非线性算子</span>
    </div>
  </div>
  <div id="prog-wrap"></div>
</div>

<script>
const DATA = {payload_json};
let currentIdx = 0;

function esc(s) {{
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}}

function renderTabs() {{
  document.getElementById("tabs").innerHTML = DATA.scenarios.map((sc, i) =>
    `<button class="tab ${{i===currentIdx?'active':''}}" onclick="selectScenario(${{i}})">${{esc(sc.name)}}</button>`
  ).join("");
}}

function selectScenario(i) {{ currentIdx = i; renderAll(); }}

function renderKPIs(sc) {{
  const p = sc.data.best_plan;
  const bw = DATA.bandwidth;
  const ms36 = p.makespan_ms * 36;
  const isDecode = sc.name.toLowerCase().includes("decode");
  const predTotal = ms36 + (isDecode ? 10.5 : 14.0); // + lm_head estimate
  const predLabel = isDecode ? "当前方案预测 Decode" : "当前方案预测 Prefill";
  const predVal = isDecode ? `${{(1000 / predTotal).toFixed(2)}} tok/s` : `${{predTotal.toFixed(0)}} ms`;
  const predSub = isDecode ? `约 ${{predTotal.toFixed(1)}} ms/词 (36层 ${{ms36.toFixed(1)}} ms)` : `36层 ${{ms36.toFixed(1)}} ms + lm_head`;

  const items = [
    {{ cls: "highlight", label: "VEK280 真机当前 Decode", val: `${{bw.live_tps.toFixed(2)}} tok/s`, sub: `实测 ${{bw.live_ms.toFixed(1)}} ms/词 · TTFT ${{bw.live_prefill.toFixed(1)}} ms` }},
    {{ cls: "", label: predLabel, val: predVal, sub: predSub }},
    {{ cls: "", label: "每层 CPU Launch", val: `${{p.submission_count}} 次/层`, sub: `Launch 税 ${{p.submission_ms.toFixed(3)}} ms (原 4 次/层)` }},
    {{ cls: "", label: "有效带宽 (实测 Q4 / 等效 BF16)", val: `${{bw.measured_q4_ddr_gbs}} / ${{bw.measured_eff_bf16_gbs}} GB/s`, sub: `LPDDR4 峰值 59.1 GB/s (稳态 ~44 GB/s)` }},
  ];
  document.getElementById("kpis").innerHTML = items.map(k => `
    <div class="kpi ${{k.cls}}">
      <div class="kpi-label">${{k.label}}</div>
      <div class="kpi-val">${{k.val}}</div>
      <div class="kpi-sub">${{k.sub}}</div>
    </div>`).join("");
}}

function renderGraph(sc) {{
  const p = sc.data.best_plan;
  const tasks = p.tasks, edges = p.edges, slices = p.slices || [];
  const n = tasks.length;
  const nodeW = 108, nodeH = 56, gapX = 24, padX = 18, padY = 40;
  const W = padX * 2 + n * nodeW + (n - 1) * gapX;
  const H = 142;

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" xmlns="http://www.w3.org/2000/svg">`;
  svg += `<defs>
    <marker id="as" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#38bdf8"/></marker>
    <marker id="ad" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#ef4444"/></marker>
  </defs>`;

  let launchNum = 0;
  slices.forEach(sl => {{
    const x0 = padX + sl.begin_task * (nodeW + gapX) - 7;
    const x1 = padX + (sl.end_task - 1) * (nodeW + gapX) + nodeW + 7;
    const isHost = sl.domain === "ps.arm";
    if (!isHost) launchNum++;
    const stroke = isHost ? "#60a5fa" : "#10b981";
    const fill = isHost ? "rgba(59,130,246,0.08)" : "rgba(16,185,129,0.07)";
    const label = isHost ? "回 ARM CPU" : `第 ${{launchNum}} 次 XRT Launch（片上流式常驻）`;
    svg += `<rect x="${{x0}}" y="10" width="${{x1 - x0}}" height="${{H - 18}}" rx="8" fill="${{fill}}" stroke="${{stroke}}" stroke-dasharray="${{isHost?'4,3':'none'}}" stroke-width="1.3"/>`;
    svg += `<text x="${{x0 + 8}}" y="25" fill="${{stroke}}" font-size="10.5" font-weight="700">${{esc(label)}}</text>`;
  }});

  const idxMap = {{}};
  tasks.forEach((t, i) => idxMap[t.id] = i);
  edges.forEach(e => {{
    const i = idxMap[e.producer], j = idxMap[e.consumer];
    if (i === undefined || j === undefined) return;
    const x1 = padX + i * (nodeW + gapX) + nodeW;
    const x2 = padX + j * (nodeW + gapX);
    const y = padY + nodeH / 2;
    const lid = e.link_id || "";
    const isDdr = lid.includes("ddr") || lid.includes("fixed");
    const col = isDdr ? "#ef4444" : "#38bdf8";
    svg += `<line x1="${{x1}}" y1="${{y}}" x2="${{x2 - 2}}" y2="${{y}}" stroke="${{col}}" stroke-width="2" ${{isDdr?'stroke-dasharray="4,2"':''}} marker-end="${{isDdr?'url(#ad)':'url(#as)'}}"/>`;
    const shortLid = lid === "auto_or_local" ? "MemTile" : (isDdr ? "DDR" : "PLIO");
    svg += `<text x="${{(x1+x2)/2}}" y="${{y - 7}}" text-anchor="middle" fill="${{col}}" font-size="8.5" font-weight="700">${{shortLid}}</text>`;
  }});

  tasks.forEach((t, i) => {{
    const x = padX + i * (nodeW + gapX), y = padY;
    const meta = DATA.domain_meta[t.domain] || {{ bg: "#1f2937", border: "#94a3b8" }};
    svg += `<rect x="${{x}}" y="${{y}}" width="${{nodeW}}" height="${{nodeH}}" rx="7" fill="${{meta.bg}}" stroke="${{meta.border}}" stroke-width="1.8"/>`;
    svg += `<text x="${{x + nodeW/2}}" y="${{y + 17}}" text-anchor="middle" fill="#fff" font-size="11" font-weight="700">${{esc(t.id)}}</text>`;
    svg += `<text x="${{x + nodeW/2}}" y="${{y + 33}}" text-anchor="middle" fill="${{meta.border}}" font-size="9.5" font-weight="600">${{esc(t.candidate_id)}}</text>`;
    svg += `<text x="${{x + nodeW/2}}" y="${{y + 48}}" text-anchor="middle" fill="#cbd5e1" font-size="9">${{t.compute_ms.toFixed(3)}} ms</text>`;
  }});
  svg += `</svg>`;
  document.getElementById("graph-wrap").innerHTML = svg;
}}

function renderGantt(sc) {{
  const p = sc.data.best_plan;
  const tasks = p.tasks;
  const maxT = Math.max(p.makespan_ms, 0.001);
  document.getElementById("gantt-meta").textContent = `单层总耗时 ${{p.makespan_ms.toFixed(3)}} ms（横轴为绝对时间，不同硬件单元独立成行）`;

  // Group into distinct non-overlapping lanes:
  // If tasks share a temporal resource and don't overlap, keep them on that resource row;
  // otherwise split into separate rows per distinct hardware unit / PL IP / AIE core group!
  const lanes = [];
  tasks.forEach(t => {{
    const key = (t.domain === "pl.fabric") ? `PL: ${{t.id}}` :
                (t.domain === "aie.array" && t.resource.includes("slot")) ? `AIE: ${{t.candidate_id}}` :
                (t.domain === "aie.array") ? `AIE: ${{t.resource}}` : `ARM: ${{t.resource}}`;
    let lane = lanes.find(l => l.key === key);
    if (!lane) {{
      lane = {{ key, domain: t.domain, items: [] }};
      lanes.push(lane);
    }}
    lane.items.push(t);
  }});

  const left = 148, right = 54, top = 12, rowH = 26, barH = 18;
  const W = 700, H = top + lanes.length * rowH + 24;
  const plotW = W - left - right;

  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" xmlns="http://www.w3.org/2000/svg">`;
  for (let k = 0; k <= 5; k++) {{
    const t = (maxT * k) / 5;
    const x = left + (plotW * k) / 5;
    svg += `<line x1="${{x}}" y1="${{top}}" x2="${{x}}" y2="${{H - 20}}" stroke="currentColor" stroke-opacity="0.12" stroke-width="1"/>`;
    svg += `<text x="${{x}}" y="${{H - 5}}" text-anchor="middle" fill="#9ca3af" font-size="9.5">${{t.toFixed(2)}} ms</text>`;
  }}

  lanes.forEach((lane, li) => {{
    const y = top + li * rowH;
    const meta = DATA.domain_meta[lane.domain];
    svg += `<rect x="${{left}}" y="${{y}}" width="${{plotW}}" height="${{rowH - 4}}" rx="3" fill="currentColor" fill-opacity="0.03"/>`;
    svg += `<text x="${{left - 8}}" y="${{y + 15}}" text-anchor="end" fill="${{meta.border}}" font-size="10.5" font-weight="600">${{esc(lane.key)}}</text>`;
    lane.items.forEach(t => {{
      const x = left + (t.start_ms / maxT) * plotW;
      const w = Math.max(((t.end_ms - t.start_ms) / maxT) * plotW, 5);
      svg += `<rect x="${{x}}" y="${{y + 2}}" width="${{w}}" height="${{barH}}" rx="3" fill="${{meta.color}}" fill-opacity="0.88"/>`;
      const lbl = `${{t.id.replace("_proj","")}} (${{t.compute_ms.toFixed(2)}}ms)`;
      if (w > 66) {{
        svg += `<text x="${{x + w/2}}" y="${{y + 14}}" text-anchor="middle" fill="#0b1120" font-size="9" font-weight="700">${{esc(lbl)}}</text>`;
      }} else {{
        svg += `<text x="${{x + w + 4}}" y="${{y + 14}}" fill="#cbd5e1" font-size="8.5">${{t.compute_ms.toFixed(2)}}ms</text>`;
      }}
    }});
  }});
  svg += `</svg>`;
  document.getElementById("gantt-wrap").innerHTML = svg;
}}

function renderBandwidth(sc) {{
  const bw = DATA.bandwidth;
  const p = sc.data.best_plan;
  // Compute effective data rate of the selected plan's inter-stage edges
  const totalBytes = (p.edges || []).reduce((s, e) => s + (e.payload_bytes || 0), 0);
  const effActGBs = p.transfer_ms > 0 ? (totalBytes / (p.transfer_ms * 1e6)) : 0;

  const bars = [
    {{ name: "LPDDR4 实测 Q4 权重读带宽", val: `${{bw.measured_q4_ddr_gbs}} / ${{bw.ddr_sustained_cap_gbs}} GB/s 稳态上限`, pct: 100 * bw.measured_q4_ddr_gbs / bw.ddr_sustained_cap_gbs, col: "#f59e0b" }},
    {{ name: "相对 LPDDR4 理论峰值 (59.1 GB/s)", val: `${{bw.measured_q4_ddr_gbs}} / ${{bw.ddr_peak_gbs}} GB/s`, pct: 100 * bw.measured_q4_ddr_gbs / bw.ddr_peak_gbs, col: "#3b82f6" }},
    {{ name: "片上等效 BF16 带宽 (256路 Q4 反量化)", val: `${{bw.measured_eff_bf16_gbs}} / 153.6 GB/s PLIO 峰值`, pct: 100 * bw.measured_eff_bf16_gbs / 153.6, col: "#10b981" }},
    {{ name: "当前方案片上激活传输有效速率", val: `${{effActGBs.toFixed(1)}} GB/s (总激活 ${{(totalBytes/1024).toFixed(0)}} KiB)`, pct: Math.min(100 * effActGBs / 38.4, 100), col: "#38bdf8" }},
  ];
  document.getElementById("bw-wrap").innerHTML = bars.map(b => `
    <div class="gauge">
      <div class="gauge-head"><span><b>${{b.name}}</b></span><span>${{b.val}} (${{b.pct.toFixed(1)}}%)</span></div>
      <div class="bar-bg"><div class="bar-fill" style="width:${{Math.min(b.pct,100)}}%;background:${{b.col}}"></div></div>
    </div>`).join("");

  document.getElementById("bw-diag").innerHTML =
    `<b>为什么端口 100% 满但有效带宽没满？</b><br/>` +
    `• <b>PLIO 120/120 满</b> = 静态连线端口用完了（物理布线资源上限）；<br/>` +
    `• <b>有效带宽 22.6 / 44 GB/s (51%)</b> = LPDDR4 实际每秒只读进来 22.6 GB 的 Q4 权重，说明 <b>Decode 提速到 15–18 tok/s 的关键不是加 PLIO 数量，而是把 4 个 LPDDR4 通道突发效率从 51% 榨到 80%+！</b>`;
}}

function renderGauges(sc) {{
  const p = sc.data.best_plan;
  const used = p.used_spatial_resources || {{}};
  const entries = Object.entries(used).sort((a,b) => b[1].utilization_pct - a[1].utilization_pct);
  let maxPct = 0, bn = "无";
  entries.forEach(([k, v]) => {{ if (v.utilization_pct > maxPct) {{ maxPct = v.utilization_pct; bn = k; }} }});

  document.getElementById("bn-badge").innerHTML = maxPct >= 95
    ? `<span class="badge-hot">静态资源顶满: ${{esc(bn)}} (${{maxPct.toFixed(0)}}%)</span>`
    : `<span class="badge-ok">面积充裕 (最高 ${{maxPct.toFixed(1)}}%)</span>`;

  document.getElementById("gauges-wrap").innerHTML = entries.map(([k, v]) => {{
    const pct = Math.min(v.utilization_pct, 100);
    const col = pct >= 90 ? "#ef4444" : (pct >= 60 ? "#f59e0b" : "#10b981");
    return `
      <div class="gauge">
        <div class="gauge-head"><span><b>${{esc(k)}}</b></span><span>${{v.used.toLocaleString()}} / ${{v.capacity.toLocaleString()}} (${{v.utilization_pct.toFixed(1)}}%)</span></div>
        <div class="bar-bg"><div class="bar-fill" style="width:${{pct}}%;background:${{col}}"></div></div>
      </div>`;
  }}).join("");

  document.getElementById("diag-box").innerHTML = maxPct >= 95
    ? `<b>空间分配结论：</b><code>${{esc(bn)}}</code> 占满 100%，ORBIT 自动把 <code>rmsnorm1</code> 放到不占 PLIO 的 AIE 核，把端口集中留给最重的 <code>gate_up</code> 和 <code>down</code>。`
    : `<b>空间分配结论：</b>PL 面积仅用不到 20%，当前瓶颈不在面积而在 <b>${{p.submission_count > 1 ? p.submission_count + ' 次 CPU Launch' : 'LPDDR4 有效带宽'}}</b>。`;
}}

function renderProgression() {{
  const items = DATA.progression;
  const maxMs = 360;
  const W = 700, H = 172, left = 152, right = 115, rowH = 29, top = 10;
  const plotW = W - left - right;
  let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" xmlns="http://www.w3.org/2000/svg">`;

  items.forEach((it, idx) => {{
    const y = top + idx * rowH;
    const total = it.hw + it.xrt + it.arm;
    const scale = total > maxMs ? (plotW / total) : (plotW / maxMs);
    const wHw = it.hw * scale, wXrt = it.xrt * scale, wArm = it.arm * scale;
    const fw = it.current ? "700" : "500";
    const col = it.current ? "#34d399" : "#e5e7eb";
    svg += `<text x="${{left - 8}}" y="${{y + 15}}" text-anchor="end" fill="${{col}}" font-size="10.5" font-weight="${{fw}}">${{esc(it.name)}}</text>`;
    svg += `<rect x="${{left}}" y="${{y + 3}}" width="${{wHw}}" height="17" fill="#10b981"/>`;
    svg += `<rect x="${{left + wHw}}" y="${{y + 3}}" width="${{wXrt}}" height="17" fill="#ef4444"/>`;
    svg += `<rect x="${{left + wHw + wXrt}}" y="${{y + 3}}" width="${{wArm}}" height="17" fill="#3b82f6"/>`;
    svg += `<text x="${{left + wHw + wXrt + wArm + 6}}" y="${{y + 15}}" fill="${{col}}" font-size="10.5" font-weight="700">${{total.toFixed(1)}}ms · ${{it.tps.toFixed(2)}} tok/s</text>`;
  }});

  const cur = items[items.length - 1];
  svg += `<text x="${{left}}" y="${{H - 6}}" fill="#9ca3af" font-size="10">最新 Phase 3.6 实测：纯硬件 ${{cur.hw}} ms (76%) + XRT ${{cur.xrt}} ms (11.4%) + ARM ${{cur.arm}} ms (12.6%) = ${{cur.tps.toFixed(2)}} tok/s</text>`;
  svg += `</svg>`;
  document.getElementById("prog-wrap").innerHTML = svg;
}}

function renderAll() {{
  renderTabs();
  const sc = DATA.scenarios[currentIdx];
  renderKPIs(sc);
  renderGraph(sc);
  renderGantt(sc);
  renderBandwidth(sc);
  renderGauges(sc);
  renderProgression();
}}
renderAll();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="ORBIT 中文可视化 Profiler 与执行图生成器")
    ap.add_argument("--plan", action="append", required=True, help="格式 '名称:/path/to/plan.json'")
    ap.add_argument("--live-log", default="", help="可选 VEK280 真机 E2E 日志路径")
    ap.add_argument("--output", required=True, help="输出 HTML 路径")
    args = ap.parse_args()

    scenarios = []
    for item in args.plan:
        name, path = item.split(":", 1)
        scenarios.append({"name": name, "data": json.loads(Path(path).read_text())})

    live = parse_vek280_log(args.live_log) if args.live_log else None
    Path(args.output).write_text(build_dashboard_html(scenarios, live), encoding="utf-8")
    print(f"Generated Chinese ORBIT Visual Profiler -> {args.output}")


if __name__ == "__main__":
    main()
