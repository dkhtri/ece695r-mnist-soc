# Implements the design, and exports it only if timing is met.  Run after add_accel.tcl:
#   vivado -mode batch -source hardware/build_accel.tcl
set root [file normalize [file join [file dirname [info script]] ..]]
if {[catch {current_project}]} {open_project $root/hardware/soc/soc.xpr}

reset_run synth_1
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1

set wns [get_property STATS.WNS [get_runs impl_1]]
puts "build_accel.tcl: worst negative slack = $wns ns"
if {$wns < 0} { error "timing not met: WNS = $wns ns; nothing exported" }

write_hw_platform -fixed -include_bit -force $root/hardware/soc/system_wrapper.xsa
open_bd_design [get_files system.bd]
write_bd_tcl -force $root/hardware/system_bd.tcl   ;# the design as a Tcl script
puts "build_accel.tcl: done"
