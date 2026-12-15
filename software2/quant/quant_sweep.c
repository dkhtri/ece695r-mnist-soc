/*
 * Host-side precision sweep for the cmul and conv2d kernels (inference only).
 * Runs the FP32 model and a quantized copy side by side on the same images and
 * reports accuracy and the error against FP32.
 *
 *   quant_sweep <model.kan> <test.knd> [<out.csv> <model name>]
 *
 * With a CSV file given, one row per bit width is appended to it.
 */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <assert.h>
#include "kann.h"
#include "kann_data.h"

#define MAX_NODES 64
#define STATIC_INT8 (-1) /* integer kernels, static scales */
#define NUM_CALIB 10

static int argmax(const float *y, int n)
{
	int i, best = 0;
	for (i = 1; i < n; ++i)
		if (y[i] > y[best]) best = i;
	return best;
}

int main(int argc, char *argv[])
{
	static const int sweep[] = { 0, 16, 12, 10, 8, 7, 6, 5, 4, 3, 2, STATIC_INT8 };
	int s, i, j, k, n_out;
	kann_t *ref, *ann; /* FP32 reference and the quantized copy */
	kann_data_t *in;
	FILE *csv = 0;

	if (argc != 3 && argc != 5) {
		fprintf(stderr, "Usage: %s <model.kan> <test.knd> [<out.csv> <model name>]\n", argv[0]);
		return 1;
	}
	ref = kann_load(argv[1]);
	ann = kann_load(argv[1]);
	in = kann_data_read(argv[2]);
	assert(ref && ann && in && in->n_col == kann_dim_in(ref));
	assert(ann->n <= MAX_NODES);
	kann_switch(ref, 0);
	kann_switch(ann, 0);
	n_out = kann_dim_out(ref);
	if (argc == 5 && !(csv = fopen(argv[3], "a"))) {
		perror(argv[3]);
		return 1;
	}

	printf("%s, %d images\n", argv[1], in->n_row);
	printf("bits  accuracy  differ_from_fp32  mean_abs_err  max_abs_err  relative L2 error per kernel\n");
	for (s = 0; s < (int)(sizeof(sweep) / sizeof(sweep[0])); ++s) {
		int correct = 0, differ = 0;
		double sum_abs = 0.0, max_abs = 0.0;
		double err2[MAX_NODES] = {0}, ref2[MAX_NODES] = {0};

		/* the static row calibrates on the first images and is scored on the rest */
		int first = sweep[s] == STATIC_INT8? NUM_CALIB : 0, used = in->n_row - first;
		if (sweep[s] == STATIC_INT8) {
			kad_quant_bits = 0, kad_int8 = 1;
			for (i = 0; i < NUM_CALIB; ++i) kann_apply1(ann, in->x[i]);
		}

		for (i = first; i < in->n_row; ++i) {
			const float *y0, *y;
			int label = in->rname[i][strlen(in->rname[i]) - 1] - '0';

			kad_quant_bits = 0, kad_int8 = 0;
			y0 = kann_apply1(ref, in->x[i]);
			if (sweep[s] == STATIC_INT8) kad_int8 = 2;
			else kad_quant_bits = sweep[s];
			y = kann_apply1(ann, in->x[i]);

			correct += argmax(y, n_out) == label;
			differ += argmax(y, n_out) != argmax(y0, n_out);
			for (j = 0; j < n_out; ++j) {
				double e = fabs((double)y[j] - y0[j]);
				sum_abs += e;
				if (e > max_abs) max_abs = e;
			}
			for (k = 0; k < ann->n; ++k) {
				const kad_node_t *p = ann->v[k];
				if (p->op != 3 && p->op != 16) continue;
				for (j = 0; j < kad_len(p); ++j) {
					double e = (double)p->x[j] - ref->v[k]->x[j];
					err2[k] += e * e;
					ref2[k] += (double)ref->v[k]->x[j] * ref->v[k]->x[j];
				}
			}
		}

		if (sweep[s] == STATIC_INT8) printf("int8s");
		else if (sweep[s]) printf("%4d", sweep[s]);
		else printf("FP32");
		printf("  %7.2f%%  %16d  %12.3e  %11.3e ", 100.0 * correct / used, differ,
				sum_abs / ((double)used * n_out), max_abs);
		for (k = 0; k < ann->n; ++k)
			if (ann->v[k]->op == 3 || ann->v[k]->op == 16)
				printf(" %s=%.3f%%", kad_op_name[ann->v[k]->op], 100.0 * sqrt(err2[k] / ref2[k]));
		printf("\n");

		if (!csv) continue;
		fprintf(csv, "%s,%d,", argv[4], used);
		if (sweep[s] == STATIC_INT8) fprintf(csv, "int8s");
		else if (sweep[s]) fprintf(csv, "%d", sweep[s]);
		else fprintf(csv, "FP32");
		fprintf(csv, ",%.2f,%d,%.3e,%.3e", 100.0 * correct / used, differ,
				sum_abs / ((double)used * n_out), max_abs);
		/* two conv2d columns, then two cmul columns; empty if the model has none */
		for (j = 0; j < 2; ++j) {
			int op = j == 0? 16 : 3, found = 0;
			for (k = 0; k < ann->n && found < 2; ++k)
				if (ann->v[k]->op == op) {
					fprintf(csv, ",%.3f", 100.0 * sqrt(err2[k] / ref2[k]));
					++found;
				}
			for (; found < 2; ++found) fprintf(csv, ",");
		}
		fprintf(csv, "\n");
	}
	if (csv) fclose(csv);

	kann_delete(ref);
	kann_delete(ann);
	kann_data_free(in);
	return 0;
}
