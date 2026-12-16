# Out-of-Context (OOC) Vivado 2024.2.2 Synthesis & Timing Check for VEK280
# Target device: AMD Versal AI Edge VEK280 (xcve2802-vsvh1760-2MP-e-S)
set script_dir [file dirname [file normalize [info script]]]
set rtl_dir [file normalize "$script_dir/../rtl"]
set out_dir [file normalize "$script_dir/synth_rtl_out"]
file mkdir $out_dir

set part "xcve2802-vsvh1760-2MP-e-S"
set_part $part

read_verilog -sv [list \
  "$rtl_dir/orbit_pl_layout_pkg.sv" \
  "$rtl_dir/orbit_pl_layout_ctrl.sv" \
  "$rtl_dir/orbit_pl_addr_gen.sv" \
  "$rtl_dir/orbit_pl_tile_repacker.sv" \
  "$rtl_dir/orbit_pl_layout_engine_top.sv" \
]

# Write OOC 312.5 MHz clock constraint so synth_design optimizes for 3.2 ns
set xdc_file "$out_dir/ooc_312p5mhz.xdc"
set fp [open $xdc_file w]
puts $fp "create_clock -name clk -period 3.200 \[get_ports clk\]"
close $fp
read_xdc -mode out_of_context $xdc_file

# Synthesize out-of-context at 312.5 MHz (3.2 ns period, native VEK280 PLIO clock)
synth_design -top orbit_pl_layout_engine_top -part $part -mode out_of_context

report_utilization -file "$out_dir/utilization.rpt"
report_utilization -hierarchical -file "$out_dir/utilization_hier.rpt"
report_timing_summary -delay_type max -max_paths 10 -file "$out_dir/timing_summary.rpt"
write_checkpoint -force "$out_dir/post_synth.dcp"

puts "=== VIVADO OOC SYNTHESIS COMPLETE ==="
exit
