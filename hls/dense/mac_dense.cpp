/* Dense (cmul) INT8 kernel. Software reference: kad_dot_int8() in kautodiff.c. */
#include "mac_dense.h"

void mac_dense(hls::stream<in_t> &in, hls::stream<out_t> &out, int n_in, int n_out)
{
#pragma HLS INTERFACE mode=axis port=in
#pragma HLS INTERFACE mode=axis port=out
#pragma HLS INTERFACE mode=s_axilite port=n_in
#pragma HLS INTERFACE mode=s_axilite port=n_out
#pragma HLS INTERFACE mode=s_axilite port=return

	/* Each word holds LANES values, so one read per cycle feeds every lane. */
	static ap_uint<8 * LANES> x[MAX_IN / LANES];
	int beats = n_in / LANES;

load:
	for (int b = 0; b < beats; ++b) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=8 max=576
		x[b] = in.read().data;
	}

rows:
	for (int j = 0; j < n_out; ++j) {
#pragma HLS LOOP_TRIPCOUNT min=10 max=128
		ap_int<32> acc = 0; /* integer add takes one cycle, so II=1 holds */
mac:
		for (int b = 0; b < beats; ++b) {
#pragma HLS PIPELINE II=1
#pragma HLS LOOP_TRIPCOUNT min=8 max=576
			ap_uint<8 * LANES> w = in.read().data, v = x[b];
			ap_int<LANE_SUM_BITS> sum = 0; /* LANES products of two INT8 values */
lanes:
			for (int i = 0; i < LANES; ++i) {
#pragma HLS UNROLL
				ap_int<8> wi = w.range(8 * i + 7, 8 * i);
				ap_int<8> xi = v.range(8 * i + 7, 8 * i);
				ap_int<16> prod = wi * xi;
#pragma HLS BIND_OP variable=prod op=mul impl=dsp
				sum += prod;
			}
			acc += sum;
		}
		out_t o;
		o.data = acc;
		o.keep = -1;
		o.strb = -1;
		o.last = j == n_out - 1; /* ends the DMA transfer */
		out.write(o);
	}
}
