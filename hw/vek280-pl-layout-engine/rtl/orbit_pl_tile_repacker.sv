// Simple Dual-Port Synchronous Block RAM primitive for guaranteed Versal
// RAMB36E5 inference (1 sync write port, 1 sync read port with read-enable).
/* verilator lint_off DECLFILENAME */
module orbit_pl_sdp_ram #(
  parameter int unsigned DATA_W = 128,
  parameter int unsigned DEPTH  = 512,
  parameter int unsigned ADDR_W = $clog2(DEPTH)
) (
  input  logic              clk,
  input  logic              we,
  input  logic [ADDR_W-1:0] waddr,
  input  logic [DATA_W-1:0] wdata,
  input  logic              re,
  input  logic [ADDR_W-1:0] raddr,
  output logic [DATA_W-1:0] rdata
);
  (* ram_style = "block" *) logic [DATA_W-1:0] mem [0:DEPTH-1];

  always_ff @(posedge clk) begin
    if (we)
      mem[waddr] <= wdata;
  end

  always_ff @(posedge clk) begin
    if (re)
      rdata <= mem[raddr];
  end
endmodule
/* verilator lint_on DECLFILENAME */

// Double-Buffered (Ping-Pong) 8-Way Row-Banked Synchronous BRAM Tile Repacker
// Uses 8 explicit SDP Block RAMs (each 2*BANK_DEPTH x 128-bit, storing both
// ping-pong sets via MSB address bit) + zero-multiplier running row offsets +
// 1-stage II=1 stall-safe synchronous read pipeline!
//   - MODE_PINGPONG_XPOSE:   16-bit BF16 element-level 2D tile transpose (II=1)
//   - MODE_PINGPONG_SWIZZLE: F2 XOR bank-conflict-free swizzle (II=1)
module orbit_pl_tile_repacker
  import orbit_pl_layout_pkg::*;
#(
  parameter int unsigned BANK_DEPTH = 256 // 2 ping-pong sets x 8 banks x 256 x 128b = 64 KiB
) (
  input  logic                clk,
  input  logic                rst_n,

  input  logic                start,
  input  layout_mode_e        mode,
  input  logic [15:0]         tile_rows,       // Rows in tile (multiple of 8 for XPOSE)
  input  logic [15:0]         tile_cols_beats, // 128-bit beats per row in tile
  input  logic [7:0]          swizzle_mask,
  input  logic [7:0]          swizzle_shift,

  // Input beat stream from AXI4-MM Read Engine
  input  logic                in_valid,
  output logic                in_ready,
  input  logic [DATA_W-1:0]   in_data,
  input  logic [LANE_W-1:0]   in_lane,
  input  logic                in_last_overall,

  // Output reordered beat stream to PLIO Router
  output logic                out_valid,
  input  logic                out_ready,
  output logic [DATA_W-1:0]   out_data,
  output logic [LANE_W-1:0]   out_lane,
  output logic                out_last_overall,

  output logic                busy,
  output logic                tile_swap_pulse
);

  localparam int unsigned SLOT_W    = $clog2(BANK_DEPTH);
  localparam int unsigned RAM_DEPTH = 2 * BANK_DEPTH;
  localparam int unsigned RAM_AW    = SLOT_W + 1;

  // Ping-pong state: full[b]=1 means set b holds a complete tile awaiting drain.
  logic              full_q [0:1];
  logic [LANE_W-1:0] set_lane_q [0:1];
  logic              set_last_q [0:1];
  logic              wr_set_q;
  logic              rd_set_q;

  // Latched config
  layout_mode_e mode_q;
  logic [15:0]  rows_q;
  logic [15:0]  cols_beats_q;
  logic [15:0]  xpose_row_groups_q;
  logic [7:0]   swiz_mask_q;
  logic [7:0]   swiz_shift_q;

  // Write-side coordinates + zero-multiplier running row-group base
  logic [15:0]       wr_r_q;
  logic [15:0]       wr_c_q;
  logic [SLOT_W-1:0] wr_rg_base_q;

  // Read-side Stage 0 coordinates + zero-multiplier running row-group base
  logic [15:0]       rd_r_q;
  logic [15:0]       rd_c_q;
  logic [2:0]        rd_sub_q;
  logic [SLOT_W-1:0] rd_rg_base_q;

  // Read-side Stage 1 pipeline registers (aligned with BRAM sync read output)
  logic              s1_valid_q;
  layout_mode_e      s1_mode_q;
  logic [2:0]        s1_sub_q;
  logic [2:0]        s1_bank_q;
  logic [LANE_W-1:0] s1_lane_q;
  logic              s1_last_q;

  // Write & Read BRAM control signals
  logic [7:0]        bank_we;
  logic [RAM_AW-1:0] bank_waddr;
  logic              bank_re;
  logic [RAM_AW-1:0] bank_raddr;
  logic [DATA_W-1:0] bram_rdata [0:7];

  assign in_ready = !full_q[wr_set_q];

  // Stage 1 elastic pipeline advance: free to issue new BRAM sync read whenever
  // Stage 1 is empty or downstream accepts Stage 1 on this cycle.
  logic pipe_advance;
  logic rd_issue;
  assign pipe_advance = !s1_valid_q || out_ready;
  assign rd_issue     = full_q[rd_set_q] && pipe_advance;

  // Combinational write address & per-bank write enable
  logic [SLOT_W-1:0] wr_slot;
  assign wr_slot    = wr_rg_base_q + wr_c_q[SLOT_W-1:0];
  assign bank_waddr = {wr_set_q, wr_slot};

  always_comb begin
    bank_we = 8'd0;
    if (in_valid && in_ready)
      bank_we[wr_r_q[2:0]] = 1'b1;
  end

  // Combinational read address (zero multiplier!)
  logic [15:0]       swiz_col;
  logic [SLOT_W-1:0] rd_slot;
  logic              rd_is_last_beat_of_tile;

  always_comb begin
    logic [15:0] swiz_xor;
    swiz_xor = ({8'd0, (rd_r_q[7:0] & swiz_mask_q)} << swiz_shift_q);
    swiz_col = rd_c_q ^ swiz_xor;

    if (mode_q == MODE_PINGPONG_XPOSE) begin
      rd_slot = rd_rg_base_q + rd_c_q[SLOT_W-1:0];
      rd_is_last_beat_of_tile = (rd_c_q + 16'd1 >= cols_beats_q) &&
                                (rd_sub_q == 3'd7) &&
                                (rd_r_q + 16'd1 >= xpose_row_groups_q);
    end else begin
      rd_slot = rd_rg_base_q + swiz_col[SLOT_W-1:0];
      rd_is_last_beat_of_tile = (rd_r_q + 16'd1 >= rows_q) &&
                                (rd_c_q + 16'd1 >= cols_beats_q);
    end
  end

  assign bank_re    = rd_issue;
  assign bank_raddr = {rd_set_q, rd_slot};

  // Instantiate 8 independent Simple Dual-Port synchronous Block RAMs!
  genvar g;
  generate
    for (g = 0; g < 8; g++) begin : gen_bank
      orbit_pl_sdp_ram #(
        .DATA_W (DATA_W),
        .DEPTH  (RAM_DEPTH),
        .ADDR_W (RAM_AW)
      ) u_ram (
        .clk   (clk),
        .we    (bank_we[g]),
        .waddr (bank_waddr),
        .wdata (in_data),
        .re    (bank_re),
        .raddr (bank_raddr),
        .rdata (bram_rdata[g])
      );
    end
  endgenerate

  // Stage 1 output mux (driven directly by registered BRAM outputs -> clean timing!)
  assign out_valid        = s1_valid_q;
  assign out_lane         = s1_lane_q;
  assign out_last_overall = s1_valid_q && s1_last_q;
  assign busy             = full_q[0] || full_q[1] || s1_valid_q ||
                            (wr_r_q != 16'd0) || (wr_c_q != 16'd0);

  always_comb begin
    out_data = '0;
    if (s1_mode_q == MODE_PINGPONG_XPOSE) begin
      for (int b = 0; b < 8; b++) begin
        out_data[b*16 +: 16] = bram_rdata[b][s1_sub_q*16 +: 16];
      end
    end else begin
      out_data = bram_rdata[s1_bank_q];
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      full_q[0]          <= 1'b0;
      full_q[1]          <= 1'b0;
      set_lane_q[0]      <= '0;
      set_lane_q[1]      <= '0;
      set_last_q[0]      <= 1'b0;
      set_last_q[1]      <= 1'b0;
      wr_set_q           <= 1'b0;
      rd_set_q           <= 1'b0;
      mode_q             <= MODE_PINGPONG_XPOSE;
      rows_q             <= 16'd8;
      cols_beats_q       <= 16'd1;
      xpose_row_groups_q <= 16'd1;
      swiz_mask_q        <= 8'd0;
      swiz_shift_q       <= 8'd0;
      wr_r_q             <= 16'd0;
      wr_c_q             <= 16'd0;
      wr_rg_base_q       <= '0;
      rd_r_q             <= 16'd0;
      rd_c_q             <= 16'd0;
      rd_sub_q           <= 3'd0;
      rd_rg_base_q       <= '0;
      s1_valid_q         <= 1'b0;
      s1_mode_q          <= MODE_PINGPONG_XPOSE;
      s1_sub_q           <= 3'd0;
      s1_bank_q          <= 3'd0;
      s1_lane_q          <= '0;
      s1_last_q          <= 1'b0;
      tile_swap_pulse    <= 1'b0;
    end else begin
      tile_swap_pulse <= 1'b0;

      if (start) begin
        logic [15:0] eff_rows;
        eff_rows           = (tile_rows == 16'd0) ? 16'd8 : tile_rows;
        full_q[0]          <= 1'b0;
        full_q[1]          <= 1'b0;
        wr_set_q           <= 1'b0;
        rd_set_q           <= 1'b0;
        mode_q             <= mode;
        rows_q             <= eff_rows;
        cols_beats_q       <= (tile_cols_beats == 16'd0) ? 16'd1 : tile_cols_beats;
        xpose_row_groups_q <= eff_rows >> 3;
        swiz_mask_q        <= swizzle_mask;
        swiz_shift_q       <= swizzle_shift;
        wr_r_q             <= 16'd0;
        wr_c_q             <= 16'd0;
        wr_rg_base_q       <= '0;
        rd_r_q             <= 16'd0;
        rd_c_q             <= 16'd0;
        rd_sub_q           <= 3'd0;
        rd_rg_base_q       <= '0;
        s1_valid_q         <= 1'b0;
      end else begin
        // --- Write side: fill wr_set_q at 1 beat/cycle ---
        if (in_valid && in_ready) begin
          logic wr_tile_done;
          wr_tile_done = (wr_r_q + 16'd1 >= rows_q) && (wr_c_q + 16'd1 >= cols_beats_q);
          if (wr_tile_done) begin
            full_q[wr_set_q]     <= 1'b1;
            set_lane_q[wr_set_q] <= in_lane;
            set_last_q[wr_set_q] <= in_last_overall;
            wr_set_q             <= ~wr_set_q;
            wr_r_q               <= 16'd0;
            wr_c_q               <= 16'd0;
            wr_rg_base_q         <= '0;
            tile_swap_pulse      <= 1'b1;
          end else if (wr_c_q + 16'd1 >= cols_beats_q) begin
            wr_c_q <= 16'd0;
            wr_r_q <= wr_r_q + 16'd1;
            // Every 8 rows, advance row-group slot offset by cols_beats_q
            if (wr_r_q[2:0] == 3'd7)
              wr_rg_base_q <= wr_rg_base_q + cols_beats_q[SLOT_W-1:0];
          end else begin
            wr_c_q <= wr_c_q + 16'd1;
          end
        end

        // --- Read side Stage 0 -> Stage 1 (II=1 synchronous BRAM pipeline) ---
        if (pipe_advance) begin
          if (rd_issue) begin
            s1_valid_q <= 1'b1;
            s1_mode_q  <= mode_q;
            s1_sub_q   <= rd_sub_q;
            s1_bank_q  <= rd_r_q[2:0];
            s1_lane_q  <= set_lane_q[rd_set_q];
            s1_last_q  <= rd_is_last_beat_of_tile && set_last_q[rd_set_q];

            if (rd_is_last_beat_of_tile) begin
              full_q[rd_set_q] <= 1'b0;
              rd_set_q         <= ~rd_set_q;
              rd_r_q           <= 16'd0;
              rd_c_q           <= 16'd0;
              rd_sub_q         <= 3'd0;
              rd_rg_base_q     <= '0;
            end else if (mode_q == MODE_PINGPONG_XPOSE) begin
              if (rd_r_q + 16'd1 < xpose_row_groups_q) begin
                rd_r_q       <= rd_r_q + 16'd1;
                rd_rg_base_q <= rd_rg_base_q + cols_beats_q[SLOT_W-1:0];
              end else if (rd_sub_q < 3'd7) begin
                rd_r_q       <= 16'd0;
                rd_rg_base_q <= '0;
                rd_sub_q     <= rd_sub_q + 3'd1;
              end else begin
                rd_r_q       <= 16'd0;
                rd_rg_base_q <= '0;
                rd_sub_q     <= 3'd0;
                rd_c_q       <= rd_c_q + 16'd1;
              end
            end else begin
              if (rd_c_q + 16'd1 < cols_beats_q) begin
                rd_c_q <= rd_c_q + 16'd1;
              end else begin
                rd_c_q <= 16'd0;
                rd_r_q <= rd_r_q + 16'd1;
                if (rd_r_q[2:0] == 3'd7)
                  rd_rg_base_q <= rd_rg_base_q + cols_beats_q[SLOT_W-1:0];
              end
            end
          end else begin
            s1_valid_q <= 1'b0;
          end
        end
      end
    end
  end

endmodule
