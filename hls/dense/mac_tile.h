#ifndef MAC_TILE_H
#define MAC_TILE_H

/*
 * mac_dense with output-position tiling: up to TILE input vectors (conv patches)
 * share each weight beat, so one weight byte feeds TILE multipliers.
 * TILE = 1 is the same computation as mac_dense.
 */
#include "mac_dense.h" /* LANES, LANE_SUM_BITS, MAX_IN, in_t, out_t */

#ifndef TILE
#define TILE 4       /* patches per call; sweep_tile.sh sets other values */
#endif
#define MAX_TILE_IN 512 /* longest vector for patches 2..TILE (conv 2 needs 288); patch 1 takes MAX_IN */

/*
 * out[j][p] = sum over i of x_p[i] * w[j][i], for p < n_pos, j < n_out.
 * Stream in:  x_0 .. x_{n_pos-1} (n_in values each), then the n_out weight rows.
 * Stream out: for each row j, the n_pos sums, TLAST on the very last.
 * n_pos 0 is taken as 1. n_pos > 1 needs n_in <= MAX_TILE_IN.
 */
void mac_tile(hls::stream<in_t> &in, hls::stream<out_t> &out, int n_in, int n_out, int n_pos);

#endif
