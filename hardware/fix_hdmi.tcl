# HDMI goes blank during CNN inference on the accelerator.
#
# The frame reader (v_frmbuf_rd_0) and the DMA's MM2S channel share one
# SmartConnect port into DDR, which takes turns one burst at a time. The frame
# reader asks for 16 beats (128 bytes) per burst; the DMA asked for 256 beats
# (2 KB). While weights stream, the frame reader gets about 1 burst in 17, the
# video output FIFO (1024 pixels) runs dry, v_axi4s_vid_out_0 loses lock and
# stops the timing generator (vtg_ce -> v_tc_0/gen_clken), and HSYNC/VSYNC stop.
#
# Fix: MM2S bursts of 16 beats, the same as the frame reader, so each gets an
# equal turn. Changes only axi_dma_0 in the existing design. Then build:
#   vivado -mode batch -source hardware/fix_hdmi.tcl
#   vivado -mode batch -source hardware/build_accel.tcl
# or, in the GUI Tcl console:  source <path>/fix_hdmi.tcl ; source <path>/build_accel.tcl
set root [file normalize [file join [file dirname [info script]] ..]]
if {[catch {current_project}]} {open_project $root/hardware/soc/soc.xpr}
open_bd_design [get_files system.bd]

puts "fix_hdmi.tcl: MM2S burst was [get_property CONFIG.c_mm2s_burst_size [get_bd_cells axi_dma_0]]"
set_property CONFIG.c_mm2s_burst_size 16 [get_bd_cells axi_dma_0]
puts "fix_hdmi.tcl: MM2S burst is now [get_property CONFIG.c_mm2s_burst_size [get_bd_cells axi_dma_0]]"

validate_bd_design
save_bd_design
generate_target all [get_files system.bd]
