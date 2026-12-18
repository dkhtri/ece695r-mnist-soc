#!/bin/bash
# Output-position tiling sweep for mac_tile (LANES = 8): C simulation and C synthesis
# for each TILE (patches per call), then a table of resources, kernel cycles and an
# estimated accelerator time per CNN image.
#   cd hls/dense && ./sweep_tile.sh             (all of 1 2 4 8 16)
#   ./sweep_tile.sh 2 4                         (only these)
# Each run is in sweep/T<n>/ (not tracked by git); the table goes to
# ../../results/hls/tile_sweep.md and tile_sweep.csv.
set -u
cd "$(dirname "$0")"
here=$(pwd)
tiles=${*:-1 2 4 8 16}

for T in $tiles; do
	d=sweep/T$T
	mkdir -p $d
	cat > $d/hls_config.cfg <<EOF
part=xc7s50csga324-1

[hls]
flow_target=vivado
syn.top=mac_tile
syn.file=$here/mac_tile.cpp
syn.file=$here/mac_tile.h
syn.file=$here/mac_dense.h
syn.cflags=-DTILE=$T
tb.file=$here/mac_tile_tb.cpp
tb.cflags=-DTILE=$T
clock=100MHz
EOF
	echo "=== TILE=$T: C simulation"
	(cd $d && vitis-run --mode hls --csim --config hls_config.cfg --work_dir build > csim.log 2>&1)
	grep -hE "TEST (PASSED|FAILED)" $d/csim.log $d/build/hls/csim/report/*.log 2>/dev/null | head -1
	echo "=== TILE=$T: C synthesis"
	(cd $d && v++ -c --mode hls --config hls_config.cfg --work_dir build > csynth.log 2>&1) \
		|| echo "    synthesis failed, see $d/csynth.log"
done

python3 - $tiles <<'EOF'
import sys, os, glob, xml.etree.ElementTree as ET

def get(path, tag):
    try:
        e = ET.parse(path).getroot().find('.//' + tag)
        return e.text.strip() if e is not None else ''
    except Exception:
        return ''

LANES = 8
# Per-call costs outside the kernel, measured on the board (CNN, conv 1 + conv 2, burst 16):
# setup 1,559 + send input 735 + read back 1,547, plus weights + MACs (1,567) minus the
# kernel's own estimate for the average call (807), which is DMA start and polling.
FIXED = 1559 + 735 + 1547 + (1567 - 807)
MHZ = 89.888
# CNN calls per image: (n_in, n_out, output positions). The dense layers take one patch.
conv = [(16, 32, 676), (288, 32, 576)]
dense = [(4608, 128), (128, 10)]

def kernel(n_in, n_out, np, dl, dm, de):
    beats = n_in // LANES
    return np * beats + dl + n_out * (beats + dm + 1 + np + de + 1)

rows = []
for T in map(int, sys.argv[1:]):
    rep = 'sweep/T%d/build/hls/syn/report/' % T
    top = rep + 'csynth.xml'
    if not os.path.exists(top):
        rows.append([T, 'failed']); continue
    csim = 'not run'
    for f in ['sweep/T%d/csim.log' % T] + glob.glob('sweep/T%d/build/hls/csim/report/*.log' % T):
        t = open(f, errors='ignore').read()
        if 'TEST PASSED' in t: csim = 'PASS'; break
        if 'TEST FAILED' in t: csim = 'FAIL'; break
    dep = {}
    for name in ('load', 'mac', 'emit'):
        f = glob.glob(rep + 'mac_tile_Pipeline_%s_csynth.xml' % name)
        dep[name] = (get(f[0], 'PipelineII'), get(f[0], 'PipelineDepth')) if f else ('', '')
    period = get(top, 'EstimatedClockPeriod')
    dsp, lut, ff, bram = [get(top, 'AreaEstimates/Resources/' + r) for r in ('DSP', 'LUT', 'FF', 'BRAM_18K')]
    try:
        dl, dm, de = int(dep['load'][1]), int(dep['mac'][1]), int(dep['emit'][1] or 1)
        c2 = kernel(288, 32, T, dl, dm, de)
        calls = sum(-(-pos // T) for _, _, pos in conv) + len(dense)
        kcyc = sum(-(-pos // T) * kernel(n_in, n_out, min(T, pos), dl, dm, de) for n_in, n_out, pos in conv) \
             + sum(kernel(n_in, n_out, 1, dl, dm, de) for n_in, n_out in dense)
        total = kcyc + calls * FIXED
        rows.append([T, csim, dep['mac'][0], dm, period, '%.0f' % (1000 / float(period)), dsp, lut, ff, bram,
                     c2, '%d' % (c2 / T), calls, '%.2f' % (kcyc / 1e6), '%.2f' % (total / 1e6),
                     '%.1f' % (total * 100 / MHZ / 1e6)])
    except (ValueError, ZeroDivisionError):
        rows.append([T, csim, dep['mac'][0], dep['mac'][1], period, '', dsp, lut, ff, bram])

head = ['TILE', 'C sim', 'mac II', 'mac depth', 'est. period (ns)', 'est. Fmax (MHz)', 'DSP', 'LUT', 'FF', 'BRAM18',
        'conv 2 call cycles', 'conv 2 cycles per position', 'calls per image', 'kernel Mcycles per image',
        'est. accel Mcycles per image', 'est. accel time for 100 images (s)']
os.makedirs('../../results/hls', exist_ok=True)
with open('../../results/hls/tile_sweep.csv', 'w') as f:
    for r in [head] + rows: f.write(','.join(map(str, r)) + '\n')
with open('../../results/hls/tile_sweep.md', 'w') as f:
    f.write('mac_tile TILE sweep (LANES = 8): Vitis HLS 2023.2 C synthesis, xc7s50csga324-1, 100 MHz target.\n'
            'Kernel cycles are estimated from the reported pipeline depths, not co-simulated. The per-image\n'
            'estimate adds %d cycles per call measured on the board (setup, send input, read back, DMA start\n'
            'and polling) and assumes a driver that sends TILE patches per call; that driver does not exist yet.\n\n' % FIXED)
    f.write('| ' + ' | '.join(head) + ' |\n|' + ' --- |' * len(head) + '\n')
    for r in rows: f.write('| ' + ' | '.join(map(str, r)) + ' |\n')
print(open('../../results/hls/tile_sweep.md').read())
EOF
