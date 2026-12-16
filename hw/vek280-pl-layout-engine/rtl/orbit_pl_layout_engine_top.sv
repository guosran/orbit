// Top-Level VEK280 Programmable Logic (PL) Hardware Layout Engine
// Bridges Versal NoC AXI4-MM (LPDDR5) <-> AIE-ML ShimPL AXI4-Stream (PLIO).
//
// Features:
//  - AXI4-Lite runtime-programmable descriptor registers (no bitstream rebuild)
//  - 4D nested 48-bit hardware Address Generator (eliminates AIE2 20-bit BD limit)
//  - Outstanding AXI4-MM read transaction FIFO for full LPDDR5 latency hiding
//  - 4 hardware datapath modes:
//      0: Direct Scatter/Gather Stream (Qwen down_proj zero-copy 8-col PLIO)
//      1: Double-Buffered 8-Bank BRAM BF16 Tile Transpose (II=1)
//      2: Double-Buffered F2 XOR Bank-Conflict-Free Swizzle (II=1)
//      3: Decode On-The-Fly Zero-Padding (M=1 -> M=32/64, 32x less DDR reads)
//  - Full end-to-end AXI4 valid/ready backpressure across all PLIO lanes
module orbit_pl_layout_engine_top
  import orbit_pl_layout_pkg::*;
#(
  parameter int unsigned NUM_LANES     = MAX_LANES,
  parameter int unsigned OUTSTAND_BITS = 4,   // Up to 16 outstanding AXI4-MM AR bursts
  parameter int unsigned BANK_DEPTH    = 256  // Ping-pong bank depth (64 KiB total SRAM)
) (
  input  logic                       clk,
  input  logic                       rst_n,

  // AXI4-Lite Control Slave (from Versal PS / XRT)
  input  logic [7:0]                 s_axil_awaddr,
  input  logic                       s_axil_awvalid,
  output logic                       s_axil_awready,
  input  logic [31:0]                s_axil_wdata,
  input  logic [3:0]                 s_axil_wstrb,
  input  logic                       s_axil_wvalid,
  output logic                       s_axil_wready,
  output logic [1:0]                 s_axil_bresp,
  output logic                       s_axil_bvalid,
  input  logic                       s_axil_bready,
  input  logic [7:0]                 s_axil_araddr,
  input  logic                       s_axil_arvalid,
  output logic                       s_axil_arready,
  output logic [31:0]                s_axil_rdata,
  output logic [1:0]                 s_axil_rresp,
  output logic                       s_axil_rvalid,
  input  logic                       s_axil_rready,

  // AXI4-MM Read-Only Master (to Versal NoC / LPDDR5)
  output logic [ADDR_W-1:0]          m_axi_araddr,
  output logic [7:0]                 m_axi_arlen,
  output logic [2:0]                 m_axi_arsize,
  output logic [1:0]                 m_axi_arburst,
  output logic                       m_axi_arvalid,
  input  logic                       m_axi_arready,
  input  logic [DATA_W-1:0]          m_axi_rdata,
  input  logic [1:0]                 m_axi_rresp,
  input  logic                       m_axi_rlast,
  input  logic                       m_axi_rvalid,
  output logic                       m_axi_rready,

  // Parallel 128-bit AXI4-Stream Masters (to VEK280 AIE-ML ShimPL PLIO ports)
  output logic [NUM_LANES-1:0]              m_axis_tvalid,
  input  logic [NUM_LANES-1:0]              m_axis_tready,
  output logic [NUM_LANES-1:0][DATA_W-1:0]  m_axis_tdata,
  output logic [NUM_LANES-1:0]              m_axis_tlast
);

  localparam int unsigned META_DEPTH = (1 << OUTSTAND_BITS);

  // Control & descriptor wires
  logic         start_pulse;
  layout_desc_t desc;
  logic         engine_busy_q;
  logic         engine_done_pulse;
  logic         engine_err_q;
  layout_perf_t perf_q;

  orbit_pl_layout_ctrl u_ctrl (
    .clk               (clk),
    .rst_n             (rst_n),
    .s_axil_awaddr     (s_axil_awaddr),
    .s_axil_awvalid    (s_axil_awvalid),
    .s_axil_awready    (s_axil_awready),
    .s_axil_wdata      (s_axil_wdata),
    .s_axil_wstrb      (s_axil_wstrb),
    .s_axil_wvalid     (s_axil_wvalid),
    .s_axil_wready     (s_axil_wready),
    .s_axil_bresp      (s_axil_bresp),
    .s_axil_bvalid     (s_axil_bvalid),
    .s_axil_bready     (s_axil_bready),
    .s_axil_araddr     (s_axil_araddr),
    .s_axil_arvalid    (s_axil_arvalid),
    .s_axil_arready    (s_axil_arready),
    .s_axil_rdata      (s_axil_rdata),
    .s_axil_rresp      (s_axil_rresp),
    .s_axil_rvalid     (s_axil_rvalid),
    .s_axil_rready     (s_axil_rready),
    .start_pulse       (start_pulse),
    .desc_out          (desc),
    .engine_busy       (engine_busy_q),
    .engine_done_pulse (engine_done_pulse),
    .engine_err        (engine_err_q),
    .perf_in           (perf_q)
  );

  // --------------------------------------------------------------------------
  // Hardware Address Generator -> AXI4-MM AR Channel + Metadata FIFO
  // --------------------------------------------------------------------------
  logic              ag_valid, ag_ready, ag_busy, ag_done;
  logic [ADDR_W-1:0] ag_addr;
  logic [7:0]        ag_arlen;
  logic [LANE_W-1:0] ag_lane;
  logic              ag_last_chunk, ag_last_overall;

  orbit_pl_addr_gen u_addr_gen (
    .clk               (clk),
    .rst_n             (rst_n),
    .start             (start_pulse),
    .desc              (desc),
    .busy              (ag_busy),
    .done_pulse        (ag_done),
    .cmd_valid         (ag_valid),
    .cmd_ready         (ag_ready),
    .cmd_addr          (ag_addr),
    .cmd_arlen         (ag_arlen),
    .cmd_lane          (ag_lane),
    .cmd_last_in_chunk (ag_last_chunk),
    .cmd_last_overall  (ag_last_overall)
  );

  // Outstanding burst metadata FIFO (tracks lane + last_overall for in-flight R bursts).
  typedef struct packed {
    logic [LANE_W-1:0] lane;
    logic              last_overall;
  } burst_meta_t;

  burst_meta_t meta_mem [0:META_DEPTH-1];
  logic [OUTSTAND_BITS:0] meta_wr_q, meta_rd_q;
  logic meta_full, meta_empty;
  assign meta_full  = (meta_wr_q[OUTSTAND_BITS] != meta_rd_q[OUTSTAND_BITS]) &&
                      (meta_wr_q[OUTSTAND_BITS-1:0] == meta_rd_q[OUTSTAND_BITS-1:0]);
  assign meta_empty = (meta_wr_q == meta_rd_q);

  assign m_axi_arsize  = 3'd4;  // 16 bytes/beat (128-bit)
  assign m_axi_arburst = 2'b01; // INCR
  assign m_axi_araddr  = ag_addr;
  assign m_axi_arlen   = ag_arlen;
  assign m_axi_arvalid = ag_valid && !meta_full;
  assign ag_ready      = m_axi_arready && !meta_full;

  burst_meta_t cur_meta;
  assign cur_meta = meta_mem[meta_rd_q[OUTSTAND_BITS-1:0]];

  // --------------------------------------------------------------------------
  // Mode 1 & 2: Ping-Pong On-Chip BRAM Tile Repacker / F2 XOR Swizzler
  // --------------------------------------------------------------------------
  logic              use_repacker;
  assign use_repacker = (desc.mode == MODE_PINGPONG_XPOSE) ||
                        (desc.mode == MODE_PINGPONG_SWIZZLE);

  logic              rep_in_valid, rep_in_ready;
  logic              rep_out_valid, rep_out_ready;
  logic [DATA_W-1:0] rep_out_data;
  logic [LANE_W-1:0] rep_out_lane;
  logic              rep_out_last;
  logic              rep_busy, rep_swap_pulse;

  orbit_pl_tile_repacker #(
    .BANK_DEPTH (BANK_DEPTH)
  ) u_repacker (
    .clk              (clk),
    .rst_n            (rst_n),
    .start            (start_pulse),
    .mode             (desc.mode),
    .tile_rows        (desc.tile_rows),
    .tile_cols_beats  (desc.tile_cols_beats),
    .swizzle_mask     (desc.swizzle_mask),
    .swizzle_shift    (desc.swizzle_shift),
    .in_valid         (rep_in_valid),
    .in_ready         (rep_in_ready),
    .in_data          (m_axi_rdata),
    .in_lane          (cur_meta.lane),
    .in_last_overall  (cur_meta.last_overall && m_axi_rlast),
    .out_valid        (rep_out_valid),
    .out_ready        (rep_out_ready),
    .out_data         (rep_out_data),
    .out_lane         (rep_out_lane),
    .out_last_overall (rep_out_last),
    .busy             (rep_busy),
    .tile_swap_pulse  (rep_swap_pulse)
  );

  // --------------------------------------------------------------------------
  // Mode 3: Streaming Zero-Padding Generator (Decode M=1 -> M=32/64)
  // After valid DDR beats finish, emits (total_rows - valid_rows) * inner_beats
  // zero beats directly onto PLIO without touching LPDDR5!
  // Pipelined 3-stage DSP58 calculation on static descriptor registers so the
  // multiplier never sits on the hot 312.5 MHz PLIO/AXI4 datapath.
  // --------------------------------------------------------------------------
  logic        zpad_active_q;
  logic [31:0] zpad_rem_q;
  logic [LANE_W-1:0] zpad_lane_q;

  logic [15:0] zpad_pad_rows_q;
  logic [15:0] zpad_inner_q;
  logic [31:0] zpad_prod_q;
  logic [31:0] zpad_total_q;
  logic        zpad_nonzero_q;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      zpad_pad_rows_q <= 16'd0;
      zpad_inner_q    <= 16'd0;
      zpad_prod_q     <= 32'd0;
      zpad_total_q    <= 32'd0;
      zpad_nonzero_q  <= 1'b0;
    end else begin
      zpad_pad_rows_q <= (desc.tile_cols_beats > desc.tile_rows)
                             ? (desc.tile_cols_beats - desc.tile_rows)
                             : 16'd0;
      zpad_inner_q    <= desc.inner_beats;
      zpad_prod_q     <= {16'd0, zpad_pad_rows_q} * {16'd0, zpad_inner_q};
      zpad_total_q    <= zpad_prod_q;
      zpad_nonzero_q  <= (zpad_prod_q != 32'd0);
    end
  end

  // --------------------------------------------------------------------------
  // Unified PLIO Output Stream Mux & Multi-Lane Router
  // --------------------------------------------------------------------------
  logic              mux_valid;
  logic              mux_ready;
  logic [DATA_W-1:0] mux_data;
  logic [LANE_W-1:0] mux_lane;
  logic              mux_last;

  // Direct lane ready for repacker (breaks false timing path from meta_mem/meta_rd_q
  // into BRAM ENARDEN and slashes mux_lane fanout by >60x).
  assign rep_out_ready = use_repacker ? m_axis_tready[rep_out_lane] : 1'b0;

  always_comb begin
    rep_in_valid  = 1'b0;
    m_axi_rready  = 1'b0;

    if (use_repacker) begin
      rep_in_valid  = m_axi_rvalid && !meta_empty;
      m_axi_rready  = rep_in_ready && !meta_empty;

      mux_valid     = rep_out_valid;
      mux_data      = rep_out_data;
      mux_lane      = rep_out_lane;
      mux_last      = rep_out_last;
    end else if (desc.mode == MODE_STREAM_ZEROPAD && zpad_active_q) begin
      // Synthesizing zero-padded rows directly on PLIO (zero DDR activity!)
      m_axi_rready = 1'b0;
      mux_valid    = 1'b1;
      mux_data     = '0;
      mux_lane     = zpad_lane_q;
      mux_last     = (zpad_rem_q == 32'd1);
    end else begin
      // MODE_DIRECT_SG or valid-row prefix of MODE_STREAM_ZEROPAD
      mux_valid    = m_axi_rvalid && !meta_empty;
      mux_data     = m_axi_rdata;
      mux_lane     = cur_meta.lane;
      if (desc.mode == MODE_STREAM_ZEROPAD && zpad_nonzero_q)
        mux_last   = 1'b0; // Last comes after zero-pad suffix finishes
      else
        mux_last   = cur_meta.last_overall && m_axi_rlast;
      m_axi_rready = mux_ready && !meta_empty;
    end
  end

  // Demux to NUM_LANES parallel AIE-ML ShimPL PLIO AXI4-Stream ports.
  // Per AXI4-Stream spec, TDATA/TLAST are only valid when TVALID is high;
  // broadcasting TDATA/TLAST avoids 1024-bit gating fanout on mux_lane.
  always_comb begin
    mux_ready = m_axis_tready[mux_lane];
    for (int l = 0; l < NUM_LANES; l++) begin
      m_axis_tvalid[l] = mux_valid && (mux_lane == l[LANE_W-1:0]);
      m_axis_tdata[l]  = mux_data;
      m_axis_tlast[l]  = mux_last;
    end
  end

  // Engine completion pulse when the final PLIO beat completes handshake.
  assign engine_done_pulse = engine_busy_q && mux_valid && mux_ready && mux_last;

  // Sequential control, metadata FIFO, zero-pad FSM, and performance counters.
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      meta_wr_q     <= '0;
      meta_rd_q     <= '0;
      engine_busy_q <= 1'b0;
      engine_err_q  <= 1'b0;
      zpad_active_q <= 1'b0;
      zpad_rem_q    <= 32'd0;
      zpad_lane_q   <= '0;
      perf_q        <= '0;
    end else begin
      if (start_pulse) begin
        meta_wr_q     <= '0;
        meta_rd_q     <= '0;
        engine_busy_q <= 1'b1;
        engine_err_q  <= 1'b0;
        zpad_active_q <= 1'b0;
        zpad_rem_q    <= 32'd0;
        zpad_lane_q   <= '0;
        perf_q        <= '0;
      end else begin
        // Push metadata on AXI4-MM AR acceptance.
        if (m_axi_arvalid && m_axi_arready) begin
          meta_mem[meta_wr_q[OUTSTAND_BITS-1:0]] <= '{lane: ag_lane, last_overall: ag_last_overall};
          meta_wr_q            <= meta_wr_q + 1'b1;
          perf_q.axi_ar_bursts <= perf_q.axi_ar_bursts + 32'd1;
        end

        // Pop metadata on AXI4-MM RLAST acceptance.
        if (m_axi_rvalid && m_axi_rready) begin
          perf_q.axi_r_beats <= perf_q.axi_r_beats + 32'd1;
          if (m_axi_rresp != 2'b00)
            engine_err_q <= 1'b1;
          if (m_axi_rlast) begin
            meta_rd_q <= meta_rd_q + 1'b1;
            // Transition to zero-pad emission once valid DDR beats complete.
            if (desc.mode == MODE_STREAM_ZEROPAD && cur_meta.last_overall &&
                zpad_nonzero_q) begin
              zpad_active_q <= 1'b1;
              zpad_rem_q    <= zpad_total_q;
              zpad_lane_q   <= cur_meta.lane;
            end
          end
        end

        // Zero-pad countdown.
        if (zpad_active_q && mux_valid && mux_ready) begin
          if (zpad_rem_q <= 32'd1) begin
            zpad_active_q <= 1'b0;
            zpad_rem_q    <= 32'd0;
          end else begin
            zpad_rem_q <= zpad_rem_q - 32'd1;
          end
        end

        // Hardware performance counters.
        if (engine_busy_q) begin
          perf_q.cycles_total <= perf_q.cycles_total + 32'd1;
          if (mux_valid && mux_ready)
            perf_q.plio_tx_beats <= perf_q.plio_tx_beats + 32'd1;
          else if (mux_valid && !mux_ready)
            perf_q.plio_stall_cycles <= perf_q.plio_stall_cycles + 32'd1;
          if (rep_swap_pulse)
            perf_q.tile_swaps <= perf_q.tile_swaps + 32'd1;
        end

        if (engine_done_pulse)
          engine_busy_q <= 1'b0;
      end
    end
  end

  // Unused signal suppression for strict Verilator lint
  wire _unused_ok = &{1'b0, ag_busy, ag_done, ag_last_chunk, rep_busy};

endmodule
