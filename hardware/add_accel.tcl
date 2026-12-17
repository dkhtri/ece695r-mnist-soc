# Adds the INT8 dense accelerator, an AXI DMA and an interrupt controller to the
# block design.  Run from anywhere:
#   vivado -mode batch -source hardware/add_accel.tcl
# Needs the HLS IP packaged first (hls/dense, see software2/README.md).
set root [file normalize [file join [file dirname [info script]] ..]]
if {[catch {current_project}]} {open_project $root/hardware/soc/soc.xpr}

# Make the HLS IP visible
set repos [get_property ip_repo_paths [current_project]]
lappend repos $root/hls/dense/build/hls/impl/ip
set_property ip_repo_paths $repos [current_project]
update_ip_catalog -rebuild

open_bd_design [get_files system.bd]
if {[llength [get_bd_cells -quiet axi_dma_0]]} { error "accelerator already added" }

# New blocks
create_bd_cell -type ip -vlnv xilinx.com:hls:mac_dense:1.0 mac_dense_0
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma axi_dma_0
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_intc axi_intc_0
set_property -dict [list \
    CONFIG.c_include_sg 0 \
    CONFIG.c_sg_length_width 23 \
    CONFIG.c_m_axi_mm2s_data_width 64 \
    CONFIG.c_m_axis_mm2s_tdata_width 64 \
    CONFIG.c_m_axi_s2mm_data_width 32 \
    CONFIG.c_s_axis_s2mm_tdata_width 32 \
    CONFIG.c_mm2s_burst_size 16] [get_bd_cells axi_dma_0]   ;# short bursts: see fix_hdmi.tcl
set_property CONFIG.C_USE_INTERRUPT 1 [get_bd_cells microblaze_0]   ;# standard interrupts
set_property -dict [list CONFIG.NUM_SI 6 CONFIG.NUM_MI 8] [get_bd_cells axi_smc]
# 100 MHz fails timing at 83% LUT use. 89.888 MHz (1000 MHz VCO / 11.125) keeps the other clocks exact.
set_property CONFIG.CLKOUT1_REQUESTED_OUT_FREQ 89.888 [get_bd_cells clk_wiz_0]

# The DMA reads and writes DDR through the SmartConnect
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_MM2S] [get_bd_intf_pins axi_smc/S04_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_S2MM] [get_bd_intf_pins axi_smc/S05_AXI]
# MicroBlaze controls the DMA, the accelerator and the interrupt controller
connect_bd_intf_net [get_bd_intf_pins axi_smc/M05_AXI] [get_bd_intf_pins axi_dma_0/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins axi_smc/M06_AXI] [get_bd_intf_pins mac_dense_0/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins axi_smc/M07_AXI] [get_bd_intf_pins axi_intc_0/s_axi]
# Data path
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S] [get_bd_intf_pins mac_dense_0/in_r]
connect_bd_intf_net [get_bd_intf_pins mac_dense_0/out_r] [get_bd_intf_pins axi_dma_0/S_AXIS_S2MM]
# Interrupt: DMA done -> controller -> MicroBlaze
connect_bd_net [get_bd_pins axi_dma_0/s2mm_introut] [get_bd_pins axi_intc_0/intr]
connect_bd_intf_net [get_bd_intf_pins axi_intc_0/interrupt] [get_bd_intf_pins microblaze_0/INTERRUPT]

# 100 MHz clock and reset, the same as the other peripherals
foreach p {axi_dma_0/s_axi_lite_aclk axi_dma_0/m_axi_mm2s_aclk axi_dma_0/m_axi_s2mm_aclk \
           mac_dense_0/ap_clk axi_intc_0/s_axi_aclk} {
    connect_bd_net [get_bd_pins clk_wiz_0/clk_out1] [get_bd_pins $p]
}
foreach p {axi_dma_0/axi_resetn mac_dense_0/ap_rst_n axi_intc_0/s_axi_aresetn} {
    connect_bd_net [get_bd_pins rst_clk_wiz_0_100M/peripheral_aresetn] [get_bd_pins $p]
}

# Keep the accelerator's registers with the other peripherals; Vivado assigns the rest
foreach space {Data Instruction} {
    assign_bd_address -offset 0x44A10000 -range 64K \
        -target_address_space [get_bd_addr_spaces microblaze_0/$space] \
        [get_bd_addr_segs mac_dense_0/s_axi_control/Reg]
}
assign_bd_address
validate_bd_design
save_bd_design
puts "add_accel.tcl: done"
