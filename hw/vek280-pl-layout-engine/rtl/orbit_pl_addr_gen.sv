// Multi-Dimensional Nested Hardware Address Generator (4D Outer + Contiguous Inner)
// Zero-division, zero-modulo odometer counter with full 48-bit DDR byte strides.
// Automatically splits inner bursts at AXI4 4KB boundary and ARLEN <= 255.
module orbit_pl_addr_gen
  import orbit_pl_layout_pkg::*;
(
  input  logic                clk,
  input  logic                rst_n,

  input  logic                start,
  input  layout_desc_t        desc,
  output logic                busy,
  output logic                done_pulse,

  // Generated AXI4-MM Read Command Stream (1 burst command per handshake)
  output logic                cmd_valid,
  input  logic                cmd_ready,
  output logic [ADDR_W-1:0]   cmd_addr,
  output logic [7:0]          cmd_arlen,      // beats - 1 (AXI4 ARLEN)
  output logic [LANE_W-1:0]   cmd_lane,       // Target PLIO lane ID
  output logic                cmd_last_in_chunk,
  output logic                cmd_last_overall
);

  typedef enum logic [1:0] {
    ST_IDLE = 2'd0,
    ST_RUN  = 2'd1
  } state_e;

  state_e state_q;

  // Latched descriptor parameters
  logic [15:0]        inner_beats_q;
  logic [3:0]         lane_dim_sel_q;
  logic [7:0]         active_lanes_q;
  logic [3:0][31:0]   sz_q;
  logic [3:0][47:0]   st_q;

  // Odometer counters and incremental 48-bit base pointers per dimension level
  logic [3:0][31:0]   idx_q;
  logic [3:0][ADDR_W-1:0] lvl_addr_q;

  // Current chunk sub-burst splitting state (for 4KB boundary & ARLEN <= 255)
  logic [ADDR_W-1:0]  cur_addr_q;
  logic [15:0]        rem_beats_q;

  // Combinational burst length calculation respecting AXI4 4KB & 256-beat caps.
  logic [15:0] beats_to_4k;
  logic [15:0] max_axi_beats;
  logic [15:0] issue_beats;
  logic        chunk_finishes;
  logic        is_last_odometer;

  always_comb begin
    // Remaining 16-byte beats before next 4KB boundary: (4096 - addr[11:0]) >> 4
    logic [12:0] bytes_to_4k;
    bytes_to_4k   = 13'd4096 - {1'b0, cur_addr_q[11:0]};
    beats_to_4k   = {7'd0, bytes_to_4k[12:4]};
    if (beats_to_4k == 16'd0)
      beats_to_4k = 16'd1;

    max_axi_beats = (beats_to_4k < 16'd256) ? beats_to_4k : 16'd256;
    issue_beats   = (rem_beats_q < max_axi_beats) ? rem_beats_q : max_axi_beats;
    chunk_finishes = (issue_beats == rem_beats_q);

    is_last_odometer = (idx_q[0] + 32'd1 >= sz_q[0]) &&
                       (idx_q[1] + 32'd1 >= sz_q[1]) &&
                       (idx_q[2] + 32'd1 >= sz_q[2]) &&
                       (idx_q[3] + 32'd1 >= sz_q[3]);

    // Select target PLIO lane from configured AG dimension (mod active_lanes).
    case (lane_dim_sel_q)
      4'd0:    cmd_lane = idx_q[0][LANE_W-1:0];
      4'd1:    cmd_lane = idx_q[1][LANE_W-1:0];
      4'd2:    cmd_lane = idx_q[2][LANE_W-1:0];
      4'd3:    cmd_lane = idx_q[3][LANE_W-1:0];
      default: cmd_lane = '0;
    endcase
    if (active_lanes_q <= 8'd1)
      cmd_lane = '0;
  end

  assign busy              = (state_q != ST_IDLE);
  assign cmd_valid         = (state_q == ST_RUN);
  assign cmd_addr          = cur_addr_q;
  assign cmd_arlen         = issue_beats[7:0] - 8'd1;
  assign cmd_last_in_chunk = chunk_finishes;
  assign cmd_last_overall  = chunk_finishes && is_last_odometer;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      state_q        <= ST_IDLE;
      done_pulse     <= 1'b0;
      inner_beats_q  <= 16'd1;
      lane_dim_sel_q <= 4'd0;
      active_lanes_q <= 8'd1;
      sz_q           <= '0;
      st_q           <= '0;
      idx_q          <= '0;
      lvl_addr_q     <= '0;
      cur_addr_q     <= '0;
      rem_beats_q    <= 16'd0;
    end else begin
      done_pulse <= 1'b0;

      case (state_q)
        ST_IDLE: begin
          if (start) begin
            inner_beats_q  <= (desc.inner_beats == 16'd0) ? 16'd1 : desc.inner_beats;
            lane_dim_sel_q <= desc.lane_dim_sel;
            active_lanes_q <= (desc.active_lanes == 8'd0) ? 8'd1 : desc.active_lanes;
            for (int d = 0; d < MAX_DIMS; d++) begin
              sz_q[d]       <= (desc.dim_size[d] == 32'd0) ? 32'd1 : desc.dim_size[d];
              st_q[d]       <= desc.dim_stride[d];
              idx_q[d]      <= 32'd0;
              lvl_addr_q[d] <= desc.base_addr;
            end
            cur_addr_q  <= desc.base_addr;
            rem_beats_q <= (desc.inner_beats == 16'd0) ? 16'd1 : desc.inner_beats;
            state_q     <= ST_RUN;
          end
        end

        ST_RUN: begin
          if (cmd_valid && cmd_ready) begin
            if (!chunk_finishes) begin
              // Continue remaining beats of current contiguous inner chunk.
              cur_addr_q  <= cur_addr_q + ({32'd0, issue_beats} << BEAT_SHIFT);
              rem_beats_q <= rem_beats_q - issue_beats;
            end else if (is_last_odometer) begin
              state_q    <= ST_IDLE;
              done_pulse <= 1'b1;
            end else begin
              // Advance 4D zero-division odometer (dim 0 fastest -> dim 3 slowest).
              if (idx_q[0] + 32'd1 < sz_q[0]) begin
                idx_q[0]      <= idx_q[0] + 32'd1;
                lvl_addr_q[0] <= lvl_addr_q[0] + st_q[0];
                cur_addr_q    <= lvl_addr_q[0] + st_q[0];
              end else if (idx_q[1] + 32'd1 < sz_q[1]) begin
                logic [ADDR_W-1:0] nxt1;
                nxt1           = lvl_addr_q[1] + st_q[1];
                idx_q[0]      <= 32'd0;
                idx_q[1]      <= idx_q[1] + 32'd1;
                lvl_addr_q[1] <= nxt1;
                lvl_addr_q[0] <= nxt1;
                cur_addr_q    <= nxt1;
              end else if (idx_q[2] + 32'd1 < sz_q[2]) begin
                logic [ADDR_W-1:0] nxt2;
                nxt2           = lvl_addr_q[2] + st_q[2];
                idx_q[0]      <= 32'd0;
                idx_q[1]      <= 32'd0;
                idx_q[2]      <= idx_q[2] + 32'd1;
                lvl_addr_q[2] <= nxt2;
                lvl_addr_q[1] <= nxt2;
                lvl_addr_q[0] <= nxt2;
                cur_addr_q    <= nxt2;
              end else begin
                logic [ADDR_W-1:0] nxt3;
                nxt3           = lvl_addr_q[3] + st_q[3];
                idx_q[0]      <= 32'd0;
                idx_q[1]      <= 32'd0;
                idx_q[2]      <= 32'd0;
                idx_q[3]      <= idx_q[3] + 32'd1;
                lvl_addr_q[3] <= nxt3;
                lvl_addr_q[2] <= nxt3;
                lvl_addr_q[1] <= nxt3;
                lvl_addr_q[0] <= nxt3;
                cur_addr_q    <= nxt3;
              end
              rem_beats_q <= inner_beats_q;
            end
          end
        end

        default: state_q <= ST_IDLE;
      endcase
    end
  end

endmodule
