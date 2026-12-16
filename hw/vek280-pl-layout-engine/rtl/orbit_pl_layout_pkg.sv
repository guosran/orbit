// ORBIT VEK280 PL Hardware Layout Engine - Package Definitions
// Target: AMD Versal AI Edge VEK280 (XC2VE2802: AIE-ML + Programmable Logic)
// Connects Versal NoC AXI4-MM (LPDDR5) <-> PL Layout Engine <-> AIE-ML ShimPL PLIO.
package orbit_pl_layout_pkg;

  localparam int unsigned DATA_W       = 128;  // Native AIE-ML PLIO 128-bit beat (8 x BF16)
  localparam int unsigned STRB_W       = DATA_W / 8; // 16 bytes/beat
  localparam int unsigned BEAT_BYTES   = 16;
  localparam int unsigned BEAT_SHIFT   = 4;    // log2(16)
  localparam int unsigned ADDR_W       = 48;   // Versal NoC 48-bit physical address
  localparam int unsigned MAX_DIMS     = 4;    // 4 outer nested AG dims + contiguous inner burst
  localparam int unsigned MAX_LANES    = 8;    // Up to 8 parallel 128-bit PLIO channels
  localparam int unsigned LANE_W       = 3;    // log2(MAX_LANES)
  localparam int unsigned AXI_MAX_BURST = 256; // AXI4 max beats per burst (ARLEN <= 255)
  localparam int unsigned AXI_4K_BYTES = 4096;

  // Engine operating modes (programmed at runtime via AXI4-Lite CTRL[5:4]).
  typedef enum logic [1:0] {
    MODE_DIRECT_SG        = 2'd0, // 4D nested AG + contiguous burst -> PLIO lane fan-out
    MODE_PINGPONG_XPOSE   = 2'd1, // Double-buffered 8-bank BRAM BF16 tile transpose (II=1)
    MODE_PINGPONG_SWIZZLE = 2'd2, // Double-buffered F2 XOR bank-conflict-free swizzle (II=1)
    MODE_STREAM_ZEROPAD   = 2'd3  // On-the-fly decode M=1 -> M=32/64 zero padding
  } layout_mode_e;

  // Runtime descriptor packed from AXI4-Lite register file.
  typedef struct packed {
    layout_mode_e       mode;
    logic [ADDR_W-1:0]  base_addr;
    logic [15:0]        inner_beats;     // Contiguous 128-bit beats per innermost AG step
    logic [7:0]         active_lanes;    // Number of active PLIO output lanes (1..MAX_LANES)
    logic [3:0]         lane_dim_sel;    // AG dim index (0..3) mapped to PLIO lane ID
    logic [3:0][31:0]   dim_size;        // Nested AG extents (dim 0 = innermost outer dim)
    logic [3:0][47:0]   dim_stride;      // Full 48-bit byte strides (no 20-bit ShimNOC cap!)
    logic [15:0]        tile_rows;       // Ping-pong tile rows (or valid_rows in ZEROPAD)
    logic [15:0]        tile_cols_beats; // Ping-pong tile cols in 128b beats (or total_rows)
    logic [7:0]         swizzle_mask;    // Row bit mask for F2 XOR swizzle
    logic [7:0]         swizzle_shift;   // Column beat shift for F2 XOR swizzle
    logic [7:0]         elem_bytes;      // 2=BF16, 4=F32, 16=beat-level
  } layout_desc_t;

  // Hardware performance counters exposed over AXI4-Lite.
  typedef struct packed {
    logic [31:0] cycles_total;
    logic [31:0] axi_ar_bursts;
    logic [31:0] axi_r_beats;
    logic [31:0] plio_tx_beats;
    logic [31:0] plio_stall_cycles;
    logic [31:0] tile_swaps;
  } layout_perf_t;

  // AXI4-Lite register offsets (byte addresses).
  localparam logic [7:0] REG_CTRL            = 8'h00;
  localparam logic [7:0] REG_BASE_ADDR_LO    = 8'h04;
  localparam logic [7:0] REG_BASE_ADDR_HI    = 8'h08;
  localparam logic [7:0] REG_BURST_CFG       = 8'h0C;
  localparam logic [7:0] REG_DIM0_SIZE       = 8'h10;
  localparam logic [7:0] REG_DIM1_SIZE       = 8'h14;
  localparam logic [7:0] REG_DIM2_SIZE       = 8'h18;
  localparam logic [7:0] REG_DIM3_SIZE       = 8'h1C;
  localparam logic [7:0] REG_DIM0_STRIDE_LO  = 8'h20;
  localparam logic [7:0] REG_DIM0_STRIDE_HI  = 8'h24;
  localparam logic [7:0] REG_DIM1_STRIDE_LO  = 8'h28;
  localparam logic [7:0] REG_DIM1_STRIDE_HI  = 8'h2C;
  localparam logic [7:0] REG_DIM2_STRIDE_LO  = 8'h30;
  localparam logic [7:0] REG_DIM2_STRIDE_HI  = 8'h34;
  localparam logic [7:0] REG_DIM3_STRIDE_LO  = 8'h38;
  localparam logic [7:0] REG_DIM3_STRIDE_HI  = 8'h3C;
  localparam logic [7:0] REG_TILE_CFG        = 8'h40;
  localparam logic [7:0] REG_SWIZZLE_CFG     = 8'h44;
  localparam logic [7:0] REG_PERF_CYCLES     = 8'h60;
  localparam logic [7:0] REG_PERF_AR_BURSTS  = 8'h64;
  localparam logic [7:0] REG_PERF_R_BEATS    = 8'h68;
  localparam logic [7:0] REG_PERF_PLIO_BEATS = 8'h6C;
  localparam logic [7:0] REG_PERF_STALLS     = 8'h70;
  localparam logic [7:0] REG_PERF_SWAPS      = 8'h74;

endpackage
