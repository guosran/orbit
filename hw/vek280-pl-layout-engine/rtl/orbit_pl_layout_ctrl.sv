// AXI4-Lite Control & Runtime-Programmable Descriptor Register File
// Allows VEK280 ARM64 PS / XRT to reconfigure shapes, 48-bit strides, tiling,
// and XOR swizzle modes per layer/invocation without re-synthesizing PL.
module orbit_pl_layout_ctrl
  import orbit_pl_layout_pkg::*;
#(
  parameter int unsigned AXIL_ADDR_W = 8
) (
  input  logic                   clk,
  input  logic                   rst_n,

  // AXI4-Lite Slave Interface
  input  logic [AXIL_ADDR_W-1:0] s_axil_awaddr,
  input  logic                   s_axil_awvalid,
  output logic                   s_axil_awready,
  input  logic [31:0]            s_axil_wdata,
  input  logic [3:0]             s_axil_wstrb,
  input  logic                   s_axil_wvalid,
  output logic                   s_axil_wready,
  output logic [1:0]             s_axil_bresp,
  output logic                   s_axil_bvalid,
  input  logic                   s_axil_bready,

  input  logic [AXIL_ADDR_W-1:0] s_axil_araddr,
  input  logic                   s_axil_arvalid,
  output logic                   s_axil_arready,
  output logic [31:0]            s_axil_rdata,
  output logic [1:0]             s_axil_rresp,
  output logic                   s_axil_rvalid,
  input  logic                   s_axil_rready,

  // Engine Control & Status
  output logic                   start_pulse,
  output layout_desc_t           desc_out,
  input  logic                   engine_busy,
  input  logic                   engine_done_pulse,
  input  logic                   engine_err,
  input  layout_perf_t           perf_in
);

  logic        aw_seen, w_seen;
  logic [7:0]  aw_addr_q;
  logic [31:0] w_data_q;
  logic [3:0]  w_strb_q;
  logic        done_sticky;
  logic        err_sticky;
  layout_desc_t desc_q;

  assign desc_out = desc_q;
  assign s_axil_bresp = 2'b00; // OKAY
  assign s_axil_rresp = 2'b00; // OKAY

  // Write channel handshake (supports simultaneous or staggered AW/W).
  assign s_axil_awready = !aw_seen && !s_axil_bvalid;
  assign s_axil_wready  = !w_seen  && !s_axil_bvalid;

  logic do_write;
  logic [7:0]  wr_addr;
  logic [31:0] wr_data;
  logic [3:0]  wr_strb;

  assign wr_addr  = aw_seen ? aw_addr_q : s_axil_awaddr;
  assign wr_data  = w_seen  ? w_data_q  : s_axil_wdata;
  assign wr_strb  = w_seen  ? w_strb_q  : s_axil_wstrb;
  assign do_write = !s_axil_bvalid &&
                    ((aw_seen || s_axil_awvalid) && (w_seen || s_axil_wvalid));

  // Read channel handshake.
  assign s_axil_arready = !s_axil_rvalid;

  function automatic logic [31:0] apply_strb(input logic [31:0] old_v,
                                             input logic [31:0] new_v,
                                             input logic [3:0]  strb);
    logic [31:0] res;
    res = old_v;
    if (strb[0]) res[7:0]   = new_v[7:0];
    if (strb[1]) res[15:8]  = new_v[15:8];
    if (strb[2]) res[23:16] = new_v[23:16];
    if (strb[3]) res[31:24] = new_v[31:24];
    return res;
  endfunction

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      aw_seen       <= 1'b0;
      w_seen        <= 1'b0;
      aw_addr_q     <= '0;
      w_data_q      <= '0;
      w_strb_q      <= '0;
      s_axil_bvalid <= 1'b0;
      s_axil_rvalid <= 1'b0;
      s_axil_rdata  <= '0;
      start_pulse   <= 1'b0;
      done_sticky   <= 1'b0;
      err_sticky    <= 1'b0;
      desc_q        <= '0;
      desc_q.active_lanes <= 8'd1;
      desc_q.inner_beats  <= 16'd1;
      desc_q.dim_size[0]  <= 32'd1;
      desc_q.dim_size[1]  <= 32'd1;
      desc_q.dim_size[2]  <= 32'd1;
      desc_q.dim_size[3]  <= 32'd1;
      desc_q.elem_bytes   <= 8'd2;
    end else begin
      start_pulse <= 1'b0;

      if (engine_done_pulse)
        done_sticky <= 1'b1;
      if (engine_err)
        err_sticky <= 1'b1;

      if (s_axil_bvalid && s_axil_bready)
        s_axil_bvalid <= 1'b0;

      if (do_write) begin
        aw_seen       <= 1'b0;
        w_seen        <= 1'b0;
        s_axil_bvalid <= 1'b1;

        case (wr_addr)
          REG_CTRL: begin
            if (wr_strb[0]) begin
              desc_q.mode <= layout_mode_e'(wr_data[5:4]);
              if (wr_data[0] && !engine_busy) begin
                start_pulse <= 1'b1;
                done_sticky <= 1'b0;
                err_sticky  <= 1'b0;
              end
            end
          end
          REG_BASE_ADDR_LO:
            desc_q.base_addr[31:0] <= apply_strb(desc_q.base_addr[31:0], wr_data, wr_strb);
          REG_BASE_ADDR_HI: begin
            logic [31:0] tmp;
            tmp = apply_strb({16'd0, desc_q.base_addr[47:32]}, wr_data, wr_strb);
            desc_q.base_addr[47:32] <= tmp[15:0];
          end
          REG_BURST_CFG: begin
            logic [31:0] cur, nxt;
            cur = {4'd0, desc_q.lane_dim_sel, desc_q.active_lanes, desc_q.inner_beats};
            nxt = apply_strb(cur, wr_data, wr_strb);
            desc_q.inner_beats  <= nxt[15:0];
            desc_q.active_lanes <= nxt[23:16];
            desc_q.lane_dim_sel <= nxt[27:24];
          end
          REG_DIM0_SIZE: desc_q.dim_size[0] <= apply_strb(desc_q.dim_size[0], wr_data, wr_strb);
          REG_DIM1_SIZE: desc_q.dim_size[1] <= apply_strb(desc_q.dim_size[1], wr_data, wr_strb);
          REG_DIM2_SIZE: desc_q.dim_size[2] <= apply_strb(desc_q.dim_size[2], wr_data, wr_strb);
          REG_DIM3_SIZE: desc_q.dim_size[3] <= apply_strb(desc_q.dim_size[3], wr_data, wr_strb);
          REG_DIM0_STRIDE_LO: desc_q.dim_stride[0][31:0] <= apply_strb(desc_q.dim_stride[0][31:0], wr_data, wr_strb);
          REG_DIM0_STRIDE_HI: begin
            logic [31:0] tmp;
            tmp = apply_strb({16'd0, desc_q.dim_stride[0][47:32]}, wr_data, wr_strb);
            desc_q.dim_stride[0][47:32] <= tmp[15:0];
          end
          REG_DIM1_STRIDE_LO: desc_q.dim_stride[1][31:0] <= apply_strb(desc_q.dim_stride[1][31:0], wr_data, wr_strb);
          REG_DIM1_STRIDE_HI: begin
            logic [31:0] tmp;
            tmp = apply_strb({16'd0, desc_q.dim_stride[1][47:32]}, wr_data, wr_strb);
            desc_q.dim_stride[1][47:32] <= tmp[15:0];
          end
          REG_DIM2_STRIDE_LO: desc_q.dim_stride[2][31:0] <= apply_strb(desc_q.dim_stride[2][31:0], wr_data, wr_strb);
          REG_DIM2_STRIDE_HI: begin
            logic [31:0] tmp;
            tmp = apply_strb({16'd0, desc_q.dim_stride[2][47:32]}, wr_data, wr_strb);
            desc_q.dim_stride[2][47:32] <= tmp[15:0];
          end
          REG_DIM3_STRIDE_LO: desc_q.dim_stride[3][31:0] <= apply_strb(desc_q.dim_stride[3][31:0], wr_data, wr_strb);
          REG_DIM3_STRIDE_HI: begin
            logic [31:0] tmp;
            tmp = apply_strb({16'd0, desc_q.dim_stride[3][47:32]}, wr_data, wr_strb);
            desc_q.dim_stride[3][47:32] <= tmp[15:0];
          end
          REG_TILE_CFG: begin
            logic [31:0] cur, nxt;
            cur = {desc_q.tile_cols_beats, desc_q.tile_rows};
            nxt = apply_strb(cur, wr_data, wr_strb);
            desc_q.tile_rows       <= nxt[15:0];
            desc_q.tile_cols_beats <= nxt[31:16];
          end
          REG_SWIZZLE_CFG: begin
            logic [31:0] cur, nxt;
            cur = {8'd0, desc_q.elem_bytes, desc_q.swizzle_shift, desc_q.swizzle_mask};
            nxt = apply_strb(cur, wr_data, wr_strb);
            desc_q.swizzle_mask  <= nxt[7:0];
            desc_q.swizzle_shift <= nxt[15:8];
            desc_q.elem_bytes    <= nxt[23:16];
          end
          default: ;
        endcase
      end else begin
        if (s_axil_awvalid && s_axil_awready) begin
          aw_seen   <= 1'b1;
          aw_addr_q <= s_axil_awaddr;
        end
        if (s_axil_wvalid && s_axil_wready) begin
          w_seen   <= 1'b1;
          w_data_q <= s_axil_wdata;
          w_strb_q <= s_axil_wstrb;
        end
      end

      // AXI4-Lite Read response
      if (s_axil_rvalid && s_axil_rready) begin
        s_axil_rvalid <= 1'b0;
      end else if (s_axil_arvalid && s_axil_arready) begin
        s_axil_rvalid <= 1'b1;
        case (s_axil_araddr)
          REG_CTRL:            s_axil_rdata <= {26'd0, desc_q.mode, err_sticky, engine_busy, done_sticky, 1'b0};
          REG_BASE_ADDR_LO:    s_axil_rdata <= desc_q.base_addr[31:0];
          REG_BASE_ADDR_HI:    s_axil_rdata <= {16'd0, desc_q.base_addr[47:32]};
          REG_BURST_CFG:       s_axil_rdata <= {4'd0, desc_q.lane_dim_sel, desc_q.active_lanes, desc_q.inner_beats};
          REG_DIM0_SIZE:       s_axil_rdata <= desc_q.dim_size[0];
          REG_DIM1_SIZE:       s_axil_rdata <= desc_q.dim_size[1];
          REG_DIM2_SIZE:       s_axil_rdata <= desc_q.dim_size[2];
          REG_DIM3_SIZE:       s_axil_rdata <= desc_q.dim_size[3];
          REG_DIM0_STRIDE_LO:  s_axil_rdata <= desc_q.dim_stride[0][31:0];
          REG_DIM0_STRIDE_HI:  s_axil_rdata <= {16'd0, desc_q.dim_stride[0][47:32]};
          REG_DIM1_STRIDE_LO:  s_axil_rdata <= desc_q.dim_stride[1][31:0];
          REG_DIM1_STRIDE_HI:  s_axil_rdata <= {16'd0, desc_q.dim_stride[1][47:32]};
          REG_DIM2_STRIDE_LO:  s_axil_rdata <= desc_q.dim_stride[2][31:0];
          REG_DIM2_STRIDE_HI:  s_axil_rdata <= {16'd0, desc_q.dim_stride[2][47:32]};
          REG_DIM3_STRIDE_LO:  s_axil_rdata <= desc_q.dim_stride[3][31:0];
          REG_DIM3_STRIDE_HI:  s_axil_rdata <= {16'd0, desc_q.dim_stride[3][47:32]};
          REG_TILE_CFG:        s_axil_rdata <= {desc_q.tile_cols_beats, desc_q.tile_rows};
          REG_SWIZZLE_CFG:     s_axil_rdata <= {8'd0, desc_q.elem_bytes, desc_q.swizzle_shift, desc_q.swizzle_mask};
          REG_PERF_CYCLES:     s_axil_rdata <= perf_in.cycles_total;
          REG_PERF_AR_BURSTS:  s_axil_rdata <= perf_in.axi_ar_bursts;
          REG_PERF_R_BEATS:    s_axil_rdata <= perf_in.axi_r_beats;
          REG_PERF_PLIO_BEATS: s_axil_rdata <= perf_in.plio_tx_beats;
          REG_PERF_STALLS:     s_axil_rdata <= perf_in.plio_stall_cycles;
          REG_PERF_SWAPS:      s_axil_rdata <= perf_in.tile_swaps;
          default:             s_axil_rdata <= 32'hDEAD_BEEF;
        endcase
      end
    end
  end

endmodule
