# Replaces mac_dense_0 with mac_tile_0 (TILE = 4: four conv patches per call) in the
# existing block design. Same connections, clock, reset and address (0x44A10000); the
# register map only adds n_pos at 0x20. Needs the IP packaged first:
#   cd hls/dense/tile && vitis-run --mode hls --package --config hls_config.cfg --work_dir build
# Then, from the project root (or source both in the GUI Tcl console):
#   vivado -mode batch -source hardware/swap_tile.tcl
#   vivado -mode batch -source hardware/build_accel.tcl
# The software must match: ACC_TILE 4 in software2/kann/kautodiff.c (1 for mac_dense).
set root [file normalize [file join [file dirname [info script]] ..]]
if {[catch {current_project}]} {open_project $root/hardware/soc/soc.xpr}

# Make the tiled IP visible next to the old one
set repos [get_property ip_repo_paths [current_project]]
set tile_ip $root/hls/dense/tile/build/hls/impl/ip
set have 0
foreach r $repos { if {[file normalize $r] eq [file normalize $tile_ip]} { set have 1 } }
if {!$have} {
    lappend repos $tile_ip
    set_property ip_repo_paths $repos [current_project]
}
update_ip_catalog -rebuild

open_bd_design [get_files system.bd]
if {[llength [get_bd_cells -quiet mac_tile_0]]} { error "mac_tile_0 is already in the design" }
if {![llength [get_bd_cells -quiet mac_dense_0]]} { error "mac_dense_0 not found" }

delete_bd_objs [get_bd_cells mac_dense_0]
create_bd_cell -type ip -vlnv xilinx.com:hls:mac_tile:1.0 mac_tile_0

connect_bd_intf_net [get_bd_intf_pins axi_smc/M06_AXI] [get_bd_intf_pins mac_tile_0/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S] [get_bd_intf_pins mac_tile_0/in_r]
connect_bd_intf_net [get_bd_intf_pins mac_tile_0/out_r] [get_bd_intf_pins axi_dma_0/S_AXIS_S2MM]
connect_bd_net [get_bd_pins clk_wiz_0/clk_out1] [get_bd_pins mac_tile_0/ap_clk]
connect_bd_net [get_bd_pins rst_clk_wiz_0_100M/peripheral_aresetn] [get_bd_pins mac_tile_0/ap_rst_n]

foreach space {Data Instruction} {
    assign_bd_address -offset 0x44A10000 -range 64K \
        -target_address_space [get_bd_addr_spaces microblaze_0/$space] \
        [get_bd_addr_segs mac_tile_0/s_axi_control/Reg]
}
assign_bd_address ;# the other masters' maps, as add_accel.tcl does
validate_bd_design
save_bd_design
generate_target all [get_files system.bd]
puts "swap_tile.tcl: mac_dense_0 replaced by mac_tile_0"
