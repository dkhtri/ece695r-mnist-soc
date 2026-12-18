/* Tiled INT8 kernel: TILE patches per weight beat. Software reference: kad_dot_int8(). */
#include "mac_tile.h"

#define TB (MAX_TILE_IN / LANES) /* words per small patch buffer (64 for 8 lanes) */

void mac_tile(hls::stream<in_t> &in, hls::stream<out_t> &out, int n_in, int n_out, int n_pos)
{
#pragma HLS INTERFACE mode=axis port=in
#pragma HLS INTERFACE mode=axis port=out
#pragma HLS INTERFACE mode=s_axilite port=n_in
#pragma HLS INTERFACE mode=s_axilite port=n_out
#pragma HLS INTERFACE mode=s_axilite port=n_pos
#pragma HLS INTERFACE mode=s_axilite port=return

	/* Patch 0 can be a full dense input; the others only conv patches, so they are small. */
	static ap_uint<8 * LANES> x0[MAX_IN / LANES];
	static ap_uint<8 * LANES> xt[TILE > 1 ? TILE - 1 : 1][TB];
#pragma HLS ARRAY_PARTITION variable=xt dim=1 complete
	int beats = n_in / LANES;
	int np = n_pos < 1 ? 1 : n_pos > TILE ? TILE : n_pos;

	int p = 0, b = 0; /* patch and word being loaded: counters, no divider */
load:
	for (int i = 0; i < np * beats; ++i) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=2 max=576
		ap_uint<8 * LANES> v = in.read().data;
		if (p == 0) x0[b] = v;
		else xt[p - 1][b % TB] = v;
		if (++b == beats) b = 0, ++p;
	}

rows:
	for (int j = 0; j < n_out; ++j) {
#pragma HLS LOOP_TRIPCOUNT min=10 max=128
		ap_int<32> acc[TILE];
#pragma HLS ARRAY_PARTITION variable=acc complete
		for (int p = 0; p < TILE; ++p) {
#pragma HLS UNROLL
			acc[p] = 0;
		}
mac:
		for (int b = 0; b < beats; ++b) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=2 max=576
			ap_uint<8 * LANES> w = in.read().data; /* one weight beat, used by every patch */
patches:
			for (int p = 0; p < TILE; ++p) {
#pragma HLS UNROLL
				/* Patches 2..TILE are short; past their end (n_pos 1 only) they compute unused values. */
				ap_uint<8 * LANES> v = p == 0 ? x0[b] : xt[p > 0 ? p - 1 : 0][b % TB];
				ap_int<LANE_SUM_BITS> sum = 0;
lanes:
				for (int i = 0; i < LANES; ++i) {
#pragma HLS UNROLL
					ap_int<8> wi = w.range(8 * i + 7, 8 * i);
					ap_int<8> xi = v.range(8 * i + 7, 8 * i);
					ap_int<16> prod = wi * xi;
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
					sum += prod;
				}
				acc[p] += sum;
			}
		}
emit:
		for (int p = 0; p < np; ++p) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=1 max=16
			out_t o;
			o.data = acc[p];
			o.keep = -1;
			o.strb = -1;
			o.last = j == n_out - 1 && p == np - 1; /* ends the DMA transfer */
			out.write(o);
		}
	}
}
