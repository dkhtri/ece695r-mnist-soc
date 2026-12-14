/*
 * ECE695R: Shared baseline + quantization evaluation harness for MNIST MLP and CNN.
 *
 * Runs:
 *   1. Golden FP32 baseline (kad_quantize_bits = 0) and caches output vectors ref_y.
 *   2. Parameterized integer quantization passes (e.g. INT8, INT6, INT4), comparing
 *      classification accuracy and numerical error (max_abs_err, MAE, RMSE) against
 *      the FP32 golden reference, along with cycle-accurate kernel profiling.
 */
#ifndef ECE695R_EVAL_H
#define ECE695R_EVAL_H

#include <math.h>
#include <stdio.h>
#include <string.h>
#include "kann/kann.h"
#include "kann/kann_data.h"

#define ECE695R_MAX_EVAL_IMAGES 100
#define ECE695R_MAX_OUT_CLASSES 10

static float ece695r_ref_y[ECE695R_MAX_EVAL_IMAGES][ECE695R_MAX_OUT_CLASSES];
static int   ece695r_ref_cls[ECE695R_MAX_EVAL_IMAGES];

static void ece695r_eval_pass(const char *model_name, kann_t *ann, kann_data_t *data,
                              int n_images, int n_out, int n_bits,
                              int use_hdmi, int cols_per_row)
{
	int i, j;
	int num_correct = 0;
	int class_match = 0;
	float max_abs_err = 0.0f;
	double sum_abs_err = 0.0;
	double sum_sq_err = 0.0;

#if ECE695R
	unsigned long long t_infer = 0, t_begin, t_end;
	kad_prof_reset();
	t_begin = ece695r_timer_read();
#endif

	kad_quantize_bits = n_bits;

	if (n_bits > 0) {
		printf("\n[EVAL] %s: Running INT%d (Option A) on %d images...\n", model_name, n_bits, n_images);
	} else {
		printf("\n[EVAL] %s: Running FP32 golden baseline on %d images...\n", model_name, n_images);
	}

	for (i = 0; i < n_images; ++i) {
		const float *y;
#if ECE695R
		unsigned long long t0 = ece695r_timer_read();
#endif
		y = kann_apply1(ann, data->x[i]);
#if ECE695R
		unsigned long long t1 = ece695r_timer_read();
		t_infer += (t1 - t0);
#endif

		int golden = data->rname[i][strlen(data->rname[i]) - 1] - '0';
		int inferred = 0;
		float max_val = y[0];
		for (j = 1; j < n_out; ++j) {
			if (y[j] > max_val) {
				inferred = j;
				max_val = y[j];
			}
		}
		if (inferred == golden) num_correct++;

		if (n_bits == 0) {
			for (j = 0; j < n_out; ++j) ece695r_ref_y[i][j] = y[j];
			ece695r_ref_cls[i] = inferred;
		} else {
			if (inferred == ece695r_ref_cls[i]) class_match++;
			for (j = 0; j < n_out; ++j) {
				float err = fabsf(y[j] - ece695r_ref_y[i][j]);
				if (err > max_abs_err) max_abs_err = err;
				sum_abs_err += (double)err;
				sum_sq_err  += (double)err * (double)err;
			}
		}

		printf("[INFO] Image[%d] classified as %d (should be %d)\n", i, inferred, golden);
#if USE_HDMI_DISPLAY
		if (use_hdmi && cols_per_row > 0) {
			int col = i % cols_per_row;
			int row = i / cols_per_row;
			video_draw_label(col, row, 1, 'P', (unsigned)inferred,
			                 inferred != golden ? 255 : 0,
			                 inferred == golden ? 255 : 0, 0);
		}
#else
		(void)use_hdmi;
		(void)cols_per_row;
#endif
	}

#if ECE695R
	t_end = ece695r_timer_read();
#endif

	if (n_bits > 0) {
		printf("[RESULT] %s (INT%d): %d out of %d images (%.2f%%) classified correctly\n",
		       model_name, n_bits, num_correct, n_images,
		       (float)num_correct / (float)n_images * 100.0f);
		double denom = (double)n_images * (double)n_out;
		double mae = sum_abs_err / denom;
		double rmse = sqrt(sum_sq_err / denom);
		printf("[QERR]   %s (INT%d vs FP32): class_match=%d/%d (%.2f%%), max_abs_err=%.6f, mae=%.6f, rmse=%.6f\n",
		       model_name, n_bits, class_match, n_images,
		       (float)class_match / (float)n_images * 100.0f,
		       max_abs_err, mae, rmse);
	} else {
		printf("[RESULT] %s (FP32): %d out of %d images (%.2f%%) classified correctly\n",
		       model_name, num_correct, n_images,
		       (float)num_correct / (float)n_images * 100.0f);
	}

#if ECE695R
	ece695r_timer_report("inference_pure", t_infer);
	ece695r_timer_report("inference_loop_total", t_end - t_begin);
	kad_prof_print_summary();
	fflush(stdout);
#endif
}

static void ece695r_run_baseline_and_quant(const char *model_name, kann_t *ann, kann_data_t *data,
                                           int n_images, int n_out,
                                           const int *quant_bits_list, int n_quant_configs,
                                           int use_hdmi, int cols_per_row)
{
	int q;
	if (n_images > ECE695R_MAX_EVAL_IMAGES) n_images = ECE695R_MAX_EVAL_IMAGES;
	if (n_out > ECE695R_MAX_OUT_CLASSES) n_out = ECE695R_MAX_OUT_CLASSES;

	/* Pass 1: Golden FP32 baseline */
	ece695r_eval_pass(model_name, ann, data, n_images, n_out, 0, use_hdmi, cols_per_row);

	/* Pass 2+: Quantized passes compared against FP32 golden reference */
	for (q = 0; q < n_quant_configs; ++q) {
		if (quant_bits_list[q] > 0) {
			ece695r_eval_pass(model_name, ann, data, n_images, n_out,
			                  quant_bits_list[q], use_hdmi, cols_per_row);
		}
	}
}

#endif
