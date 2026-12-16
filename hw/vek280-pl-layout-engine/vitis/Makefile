# VEK280 (XC2VE2802) PL Layout Engine Build & Verilator Simulation Makefile
VERILATOR ?= $(shell if [ -x /home/shiran/.local/verilator-5.020/usr/bin/verilator ]; then echo /home/shiran/.local/verilator-5.020/usr/bin/verilator; else which verilator; fi)
VERILATOR_ROOT ?= $(shell if [ -d /home/shiran/.local/verilator-5.020/usr/share/verilator ]; then echo /home/shiran/.local/verilator-5.020/usr/share/verilator; fi)

ROOT := $(abspath ..)
RTL_DIR := $(ROOT)/rtl
SIM_DIR := $(ROOT)/sim
HLS_DIR := $(ROOT)/hls
ORBIT_ROOT := $(abspath ../../..)

RTL_SRCS := \
	$(RTL_DIR)/orbit_pl_layout_pkg.sv \
	$(RTL_DIR)/orbit_pl_layout_ctrl.sv \
	$(RTL_DIR)/orbit_pl_addr_gen.sv \
	$(RTL_DIR)/orbit_pl_tile_repacker.sv \
	$(RTL_DIR)/orbit_pl_layout_engine_top.sv

PLATFORM ?= /tools/Xilinx/Vitis/2024.2/base_platforms/xilinx_vek280_base_202420_1/xilinx_vek280_base_202420_1.xpfm
PART     ?= xcve2802-vsvh1760-2MP-e-S
FREQ_HZ  ?= 312500000

.PHONY: lint sim hls-xo synth-rtl clean

lint:
	VERILATOR_ROOT=$(VERILATOR_ROOT) $(VERILATOR) --lint-only -Wall -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM --sv $(RTL_SRCS) --top-module orbit_pl_layout_engine_top

sim:
	mkdir -p $(SIM_DIR)/obj_dir
	VERILATOR_ROOT=$(VERILATOR_ROOT) $(VERILATOR) --cc --exe --build -j 4 \
		-Wall -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM --sv --Mdir $(SIM_DIR)/obj_dir \
		--top-module orbit_pl_layout_engine_top \
		-CFLAGS "-std=c++17 -O3 -I$(ORBIT_ROOT)/include" \
		$(RTL_SRCS) \
		$(SIM_DIR)/tb_orbit_pl_layout_engine.cpp \
		$(ORBIT_ROOT)/lib/Taskflow/LinearLayout.cpp \
		$(ORBIT_ROOT)/lib/Taskflow/PhysicalLayout.cpp \
		$(ORBIT_ROOT)/lib/Taskflow/AccessPatternLayout.cpp \
		$(ORBIT_ROOT)/lib/Taskflow/DataLayoutSearch.cpp \
		$(ORBIT_ROOT)/lib/Taskflow/LayoutEngine.cpp \
		-LDFLAGS "-pthread" \
		-o Vsim_orbit_pl_layout_engine
	$(SIM_DIR)/obj_dir/Vsim_orbit_pl_layout_engine

# Build Vitis HLS PL kernel (.xo) targeting VEK280 @ 312.5 MHz
hls-xo:
	v++ -c -t hw --platform $(PLATFORM) --freqhz $(FREQ_HZ) \
		-k orbit_pl_layout_engine_hls \
		$(HLS_DIR)/orbit_pl_layout_engine_hls.cpp \
		-o $(ROOT)/vitis/orbit_pl_layout_engine_hls.xo

# Out-of-context Vivado 2024.2.2 synthesis & timing check on xcve2802 @ 312.5 MHz
synth-rtl:
	vivado -mode batch -nojournal -nolog -source $(ROOT)/vitis/synth_rtl_vek280.tcl

clean:
	rm -rf $(SIM_DIR)/obj_dir $(ROOT)/vitis/*.xo
