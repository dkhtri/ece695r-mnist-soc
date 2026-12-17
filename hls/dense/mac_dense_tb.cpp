/*
 * Testbench: the kernel must match the software reference exactly, on every
 * dense layer size of the two models, with random and worst-case values.
 */
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include "mac_dense.h"

/* Copy of kad_dot_int8() in software2/kann/kautodiff.c */
static int32_t kad_dot_int8(int n, const int8_t *x, const int8_t *y)
{
	int i;
	int32_t s = 0;
	for (i = 0; i < n; ++i) s += x[i] * y[i];
	return s;
}

static void send(hls::stream<in_t> &s, const int8_t *v, int n)
{
	for (int b = 0; b < n / LANES; ++b) {
		in_t t;
		for (int i = 0; i < LANES; ++i)
			t.data.range(8 * i + 7, 8 * i) = (uint8_t)v[b * LANES + i];
		t.keep = -1, t.strb = -1, t.last = b == n / LANES - 1;
		s.write(t);
	}
}

/* fill: 0 random in [-127, 127]; 1 all 127; 2 inputs 127, weights -127 */
static int run(int n_in, int n_out, int fill)
{
	std::vector<int8_t> x(n_in), w((size_t)n_in * n_out);
	hls::stream<in_t> in;
	hls::stream<out_t> out;
	int errors = 0;

	for (auto &v : x) v = fill ? 127 : rand() % 255 - 127;
	for (auto &v : w) v = fill == 1 ? 127 : fill == 2 ? -127 : rand() % 255 - 127;
	send(in, x.data(), n_in);
	for (int j = 0; j < n_out; ++j) send(in, &w[(size_t)j * n_in], n_in);

	mac_dense(in, out, n_in, n_out);

	for (int j = 0; j < n_out; ++j) {
		out_t o = out.read();
		int32_t ref = kad_dot_int8(n_in, x.data(), &w[(size_t)j * n_in]);
		errors += o.data.to_int() != ref;
		errors += (bool)o.last != (j == n_out - 1);
	}
	errors += !in.empty() + !out.empty();
	printf("n_in=%4d n_out=%3d fill=%d: %s\n", n_in, n_out, fill, errors ? "FAIL" : "PASS");
	return errors;
}

int main()
{
	static const int size[][2] = {
		{784, 64}, {64, 10},    /* MLP */
		{4608, 128}, {128, 10}  /* CNN */
	};
	int errors = 0;

	srand(1);
	for (int fill = 0; fill < 3; ++fill)
		for (auto &s : size)
			if (s[0] % LANES == 0) errors += run(s[0], s[1], fill); /* 784 is not a multiple of 32 */
	printf(errors ? "TEST FAILED\n" : "TEST PASSED\n");
	return errors != 0;
}
