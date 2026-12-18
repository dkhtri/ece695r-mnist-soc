/*
 * Testbench for mac_tile: every sum must match the software reference exactly,
 * for the conv calls with 1..TILE patches and for the dense layers (1 patch).
 */
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include "mac_tile.h"

/* Copy of kad_dot_int8() in software2/kann/kautodiff.c */
static int32_t kad_dot_int8(int n, const int8_t *x, const int8_t *y)
{
	int32_t s = 0;
	for (int i = 0; i < n; ++i) s += x[i] * y[i];
	return s;
}

static void send(hls::stream<in_t> &s, const int8_t *v, int n)
{
	for (int b = 0; b < n / LANES; ++b) {
		in_t t;
		for (int i = 0; i < LANES; ++i)
			t.data.range(8 * i + 7, 8 * i) = (uint8_t)v[b * LANES + i];
		t.keep = -1, t.strb = -1, t.last = 0;
		s.write(t);
	}
}

/* fill: 0 random in [-127, 127]; 1 all 127; 2 inputs 127, weights -127 */
static int run(int n_in, int n_out, int n_pos, int fill)
{
	std::vector<int8_t> x((size_t)n_in * n_pos), w((size_t)n_in * n_out);
	hls::stream<in_t> in;
	hls::stream<out_t> out;
	int errors = 0;

	for (auto &v : x) v = fill ? 127 : rand() % 255 - 127;
	for (auto &v : w) v = fill == 1 ? 127 : fill == 2 ? -127 : rand() % 255 - 127;
	send(in, x.data(), n_in * n_pos);
	send(in, w.data(), n_in * n_out);

	mac_tile(in, out, n_in, n_out, n_pos);

	for (int j = 0; j < n_out; ++j)
		for (int p = 0; p < n_pos; ++p) {
			out_t o = out.read();
			int32_t ref = kad_dot_int8(n_in, &x[(size_t)p * n_in], &w[(size_t)j * n_in]);
			errors += o.data.to_int() != ref;
			errors += (bool)o.last != (j == n_out - 1 && p == n_pos - 1);
		}
	errors += !in.empty() + !out.empty();
	printf("n_in=%4d n_out=%3d n_pos=%2d fill=%d: %s\n", n_in, n_out, n_pos, fill, errors ? "FAIL" : "PASS");
	return errors;
}

int main()
{
	static const int conv[][2] = { {16, 32}, {288, 32} };          /* conv 1 (padded), conv 2 */
	static const int dense[][2] = { {784, 64}, {64, 10}, {4608, 128}, {128, 10} };
	int errors = 0;

	srand(1);
	for (int fill = 0; fill < 3; ++fill) {
		for (auto &s : conv)
			for (int p = 1; p <= TILE; p = p < TILE && 2 * p > TILE ? TILE : 2 * p) /* 1, 2, 4, .., TILE */
				if (s[0] % LANES == 0) errors += run(s[0], s[1], p, fill);
		if (TILE > 2) errors += run(288, 32, TILE - 1, fill); /* a partial last tile */
		for (auto &s : dense)
			if (s[0] % LANES == 0) errors += run(s[0], s[1], 1, fill);
	}
	printf(errors ? "TEST FAILED\n" : "TEST PASSED\n");
	return errors != 0;
}
