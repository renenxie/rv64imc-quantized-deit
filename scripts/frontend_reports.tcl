# frontend_reports.tcl — extra timing reports on a synthesized CV-Wally core (run in $WALLY/synthDC)
# usage: dc_shell-xg-t -64bit -x "set DDC <mapped ddc>; set OUT <report dir>" -f frontend_reports.tcl
read_ddc $DDC
link
echo "current design: [get_object_name [current_design]]"
set report_default_significant_digits 3

# 1. top paths, one per endpoint
redirect $OUT/top20_endpoints.rep { report_timing -max_paths 20 -nworst 1 -path_type end }
redirect $OUT/top5_full.rep       { report_timing -max_paths 5  -nworst 1 }

# 2. worst path through each unit of interest (full path), plus a one-line summary
set units {
  qmac   ieu/dp/xqmac.qmacunit
  rqnt   mdu.mdu/xrqnt.rqntunit
  mul    mdu.mdu/mul
  alu    ieu/dp/alu
  regf   ieu/dp/regf
  hzu    hzu
}
set sumf [open $OUT/through_summary.txt w]
puts $sumf [format "%-6s %-28s %10s %10s" unit cell arrival slack]
foreach {tag cell} $units {
  set c [get_cells -quiet $cell]
  if {[sizeof_collection $c] == 0} { set c [get_cells -quiet -hierarchical -filter "full_name=~*$cell"] }
  set pins [get_pins -quiet -of_objects $c]
  if {[sizeof_collection $pins] == 0} { puts $sumf [format "%-6s %-28s %s" $tag $cell "(not in this design)"]; continue }
  redirect $OUT/through_$tag.rep { report_timing -through $pins -max_paths 1 -nworst 1 }
  set p [get_timing_paths -through $pins -max_paths 1 -nworst 1]
  puts $sumf [format "%-6s %-28s %10.3f %10.3f" $tag $cell [get_attribute $p arrival] [get_attribute $p slack]]
}
close $sumf

# 3. clock / constraint summary
redirect $OUT/clock.rep { report_clock }
redirect $OUT/qor_fe.rep { report_qor }
exit
