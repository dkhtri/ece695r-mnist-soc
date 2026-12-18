#!/usr/bin/env python3
"""Pareto plot for the TILE sweep: estimated accelerator time against DSPs and LUTs.
Reads ../../results/hls/tile_sweep.csv, writes tile_pareto.svg (and .png with rsvg-convert)."""
import csv, os, subprocess

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../results/hls')
rows = list(csv.DictReader(open(os.path.join(RES, 'tile_sweep.csv'))))
pts = [(int(r['TILE']), int(r['DSP']), int(r['LUT']), float(r['est. accel time for 100 images (s)'])) for r in rows]

# Room for the kernel in the current design: everything except mac_dense itself (8 DSP, 1,027 LUT).
DSP_BUDGET = 120 - (15 - 8)
LUT_BUDGET = 32600 - (27175 - 1027)
KNEE = 4
# Measured on the board (CNN, 100 images, burst 16): accelerator calls with P = 4
MEASURED = {1: 7.546, 4: 3.048}  # P = 1 is mac_dense
ORANGE = '#f47230'

SURF, INK, INK2, GRID, AXIS, BLUE = '#ffffff', '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#257de0'
W, H = 1100, 470
PW, PH, TOP, LEFT0 = 430, 300, 90, 90
FONT = 'font-family="Helvetica, Arial, sans-serif"'

def text(x, y, s, size=13, fill=INK2, anchor='start', weight='normal'):
    return '<text x="%.1f" y="%.1f" font-size="%d" fill="%s" text-anchor="%s" font-weight="%s" %s>%s</text>' % (
        x, y, size, fill, anchor, weight, FONT, s)

def panel(x0, xi, xmax, xticks, xlabel, budget, budget_label):
    ymax = 8.0
    sx = lambda v: x0 + v / xmax * PW
    sy = lambda v: TOP + PH - v / ymax * PH
    o = []
    for t in range(0, 9, 2):  # y grid
        o.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="%s" stroke-width="1"/>' % (x0, x0 + PW, sy(t), sy(t), GRID))
        o.append(text(x0 - 10, sy(t) + 4, '%d' % t, 12, INK2, 'end'))
    for t in xticks:
        o.append(text(sx(t), TOP + PH + 20, '{:,}'.format(t), 12, INK2, 'middle'))
    o.append('<line x1="%d" x2="%d" y1="%d" y2="%d" stroke="%s" stroke-width="1"/>' % (x0, x0 + PW, TOP + PH, TOP + PH, AXIS))
    o.append(text(x0 + PW / 2, TOP + PH + 44, xlabel, 13, INK2, 'middle'))
    # budget: what is left in the current design
    bx = sx(budget)
    o.append('<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="%s" stroke-width="1.5" stroke-dasharray="5 4"/>' % (bx, bx, TOP, TOP + PH, INK2))
    o.append(text(bx - 6, TOP + 14, budget_label, 12, INK2, 'end'))
    # Pareto line through the points, in order of resource
    p = sorted(pts, key=lambda q: q[xi])
    o.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (
        BLUE, ' '.join('%.1f,%.1f' % (sx(q[xi]), sy(q[3])) for q in p)))
    for q in p:
        cx, cy = sx(q[xi]), sy(q[3])
        fits = q[1] <= DSP_BUDGET and q[2] <= LUT_BUDGET
        if fits:
            o.append('<circle cx="%.1f" cy="%.1f" r="6" fill="%s" stroke="%s" stroke-width="2"/>' % (cx, cy, BLUE, SURF))
        else:
            o.append('<circle cx="%.1f" cy="%.1f" r="6" fill="%s" stroke="%s" stroke-width="2"/>' % (cx, cy, SURF, BLUE))
        if q[0] == KNEE:
            o.append('<circle cx="%.1f" cy="%.1f" r="11" fill="none" stroke="%s" stroke-width="1.5"/>' % (cx, cy, INK))
        if q[0] in MEASURED:
            my = sy(MEASURED[q[0]])
            o.append('<rect x="%.1f" y="%.1f" width="12" height="12" fill="%s" stroke="%s" stroke-width="2" transform="rotate(45 %.1f %.1f)"/>' % (
                cx - 6, my - 6, ORANGE, SURF, cx, my))
            o.append(text(cx + 12, my + 4, 'measured %.1f s' % MEASURED[q[0]], 12, INK))
        label = 'P=%d%s' % (q[0], '' if fits else ' (does not fit)')
        o.append(text(cx + 10, cy - 10, label, 12, INK, 'start', 'bold' if q[0] == KNEE else 'normal'))
    return o

svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (W, H, W, H),
       '<rect width="100%%" height="100%%" fill="%s"/>' % SURF,
       text(LEFT0 - 60, 34, 'Output-position tiling (P patches per call, 8 lanes): faster with more DSPs and LUTs', 17, INK, 'start', 'bold'),
       text(LEFT0 - 60, 58, 'Estimated accelerator time for 100 CNN images (s). Filled: fits the current design. Ringed: knee (P=4). Blue: HLS estimate plus measured per-call overhead. Orange diamond: measured on the board.', 12, INK2),
       '<g transform="translate(%d,%d) rotate(-90)">%s</g>' % (LEFT0 - 45, TOP + PH / 2, text(0, 0, 'Accelerator time (s)', 13, INK2, 'middle'))]
svg += panel(LEFT0, 1, 140, [0, 20, 40, 60, 80, 100, 120, 140], 'DSPs used by the kernel', DSP_BUDGET, '%d DSPs free' % DSP_BUDGET)
svg += panel(LEFT0 + PW + 110, 2, 7000, [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000], 'LUTs used by the kernel (HLS estimate)',
             LUT_BUDGET, '{:,} LUTs free'.format(LUT_BUDGET))
svg.append('</svg>')

out = os.path.join(RES, 'tile_pareto.svg')
open(out, 'w').write('\n'.join(svg))
try:
    subprocess.run(['rsvg-convert', '-z', '2', '-o', out[:-4] + '.png', out], check=True)
except Exception as e:
    print('PNG not written:', e)
print('wrote', out)
