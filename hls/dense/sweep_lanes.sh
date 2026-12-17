#!/bin/bash
# LANES sweep for mac_dense: C simulation and C synthesis for each lane count,
# then one table of II, depth, clock estimate, resources and cycles per call.
#   cd hls/dense && ./sweep_lanes.sh            (all of 1 2 4 8 16 32)
#   ./sweep_lanes.sh 4 8 16                     (only these)
# Each run is in sweep/L<n>/; the default build in build/ is not touched.
# The table goes to ../../results/hls/lanes_sweep.md and lanes_sweep.csv.
set -u
cd "$(dirname "$0")"
here=$(pwd)
lanes=${*:-1 2 4 8 16 32}

for L in $lanes; do
	d=sweep/L$L
	mkdir -p $d
	cat > $d/hls_config.cfg <<EOF
part=xc7s50csga324-1

[hls]
flow_target=vivado
syn.top=mac_dense
syn.file=$here/mac_dense.cpp
syn.file=$here/mac_dense.h
syn.cflags=-DLANES=$L
tb.file=$here/mac_dense_tb.cpp
tb.cflags=-DLANES=$L
clock=100MHz
EOF
	echo "=== LANES=$L: C simulation"
	(cd $d && vitis-run --mode hls --csim --config hls_config.cfg --work_dir build > csim.log 2>&1)
	grep -hE "TEST (PASSED|FAILED)" $d/csim.log $d/build/hls/csim/report/*.log 2>/dev/null | head -1
	echo "=== LANES=$L: C synthesis"
	(cd $d && v++ -c --mode hls --config hls_config.cfg --work_dir build > csynth.log 2>&1) \
		|| echo "    synthesis failed, see $d/csynth.log"
done

python3 - $lanes <<'EOF'
import sys, os, glob, xml.etree.ElementTree as ET

def get(path, tag):
    try:
        e = ET.parse(path).getroot().find('.//' + tag)
        return e.text.strip() if e is not None else ''
    except Exception:
        return ''

# (name, n_in, n_out): the calls the models make
calls = [('conv 1', 16, 32), ('conv 2', 288, 32), ('MLP dense 1', 784, 64), ('CNN dense 1', 4608, 128)]
rows = []
for L in map(int, sys.argv[1:]):
    rep = 'sweep/L%d/build/hls/syn/report/' % L
    top, mac, load = rep + 'csynth.xml', rep + 'mac_dense_Pipeline_mac_csynth.xml', rep + 'mac_dense_Pipeline_load_csynth.xml'
    if not os.path.exists(top):
        rows.append([L] + ['failed'] * 9 + [''] * len(calls)); continue
    csim = 'not run'
    for f in ['sweep/L%d/csim.log' % L] + glob.glob('sweep/L%d/build/hls/csim/report/*.log' % L):
        t = open(f, errors='ignore').read()
        if 'TEST PASSED' in t: csim = 'PASS'; break
        if 'TEST FAILED' in t: csim = 'FAIL'; break
    ii, dm = get(mac, 'PipelineII'), get(mac, 'PipelineDepth')
    dl = get(load, 'PipelineDepth')
    period = get(top, 'EstimatedClockPeriod')
    res = [get(top, 'AreaEstimates/Resources/' + r) for r in ('DSP', 'LUT', 'FF', 'BRAM_18K')]
    fmax = '%.0f' % (1000 / float(period)) if period else ''
    # Estimate from the report: load x, then each row is beats + pipeline depth (+1 to restart).
    cyc = []
    for _, n_in, n_out in calls:
        beats = -(-n_in // L)
        try: cyc.append(str(beats + int(dl) + n_out * (beats * int(ii) + int(dm) + 1)))
        except ValueError: cyc.append('')
    rows.append([L, csim, ii, dm, period, fmax] + res + cyc)

head = ['LANES', 'C sim', 'mac II', 'mac depth', 'est. period (ns)', 'est. Fmax (MHz)', 'DSP', 'LUT', 'FF', 'BRAM18'] + \
       ['cycles: %s (%dx%d)' % c for c in calls]
os.makedirs('../../results/hls', exist_ok=True)
with open('../../results/hls/lanes_sweep.csv', 'w') as f:
    for r in [head] + rows: f.write(','.join(map(str, r)) + '\n')
with open('../../results/hls/lanes_sweep.md', 'w') as f:
    f.write('mac_dense LANES sweep: Vitis HLS 2023.2 C synthesis, xc7s50csga324-1, 100 MHz target.\n'
            'Cycles per call are estimated from the reported II and pipeline depths, not co-simulated.\n\n')
    f.write('| ' + ' | '.join(head) + ' |\n|' + ' --- |' * len(head) + '\n')
    for r in rows: f.write('| ' + ' | '.join(map(str, r)) + ' |\n')
print(open('../../results/hls/lanes_sweep.md').read())
EOF
