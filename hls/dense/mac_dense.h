#ifndef MAC_DENSE_H
#define MAC_DENSE_H

#include <ap_int.h>
#include <ap_axi_sdata.h>
#include <hls_stream.h>

#ifndef LANES
#define LANES  8     /* INT8 multiply-accumulates per cycle; sweep_lanes.sh sets other values */
#endif
/* Bits for the sum of LANES products of two INT8 values: 16 + log2(LANES) (19 for 8) */
#define LANE_SUM_BITS (16 + (LANES > 1) + (LANES > 2) + (LANES > 4) + (LANES > 8) + (LANES > 16) + (LANES > 32))
#define MAX_IN 4608  /* longest input: the CNN's first dense layer */

typedef hls::axis<ap_uint<8 * LANES>, 0, 0, 0> in_t; /* LANES INT8 values per beat */
typedef hls::axis<ap_int<32>, 0, 0, 0> out_t;        /* one INT32 sum per output */

/*
 * out[j] = sum over i of x[i] * w[j][i]
 * Stream order: x (n_in values), then the n_out weight rows (n_in values each),
 * first value in the lowest byte. n_in must be a multiple of LANES.
 */
void mac_dense(hls::stream<in_t> &in, hls::stream<out_t> &out, int n_in, int n_out);

#endif
