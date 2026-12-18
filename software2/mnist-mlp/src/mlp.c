#include <stdlib.h>
#include <unistd.h>
#include <assert.h>
#include <string.h>  /* ECE695R: strlen(), used on the row names */
#include <stdio.h>
#include "kann/kann.h"
#include "kann/kann_data.h"

#ifndef ECE695R        /* build for the host with -DECE695R=0 */
#define ECE695R 1
#endif

#define NUM_TEST_IMAGES 100

#if ECE695R
#include "ece695r/ece695r_timer.h"
#include "ece695r/ece695r_video.h"
#include "ece695r/ece695r_files.h"
#include "xil_cache.h"
#include "calib_scales.h"
#define USE_HDMI_DISPLAY 1
#define USE_ACCEL 1    /* 1: dense layers on the FPGA accelerator (needs USE_INT8 1) */
#define ACCEL_TIMERS 1 /* 1: split the accelerator time into transfer and compute; 0 for final timings */
#define ACCEL_IRQ 1    /* 1: the DMA done interrupt ends each accelerator call; 0: poll the DMA status */
#define USE_INT8 1     /* 0: FP32 baseline */
#define NUM_CALIB 10   /* images used to fix the static INT8 scales (on the board, when CALIB_OFFLINE is 0) */
#define FUSE 1         /* 1: fuse conv2d + ReLU (+ max pooling) + requantization into one INT8 pass */
#define CALIB_OFFLINE 1 /* 1: scales from calib_scales.h, made on the host by quant/calib.sh; 0: calibrate here */
#define DCACHE_ON 1    /* 0: rerun without the D-cache to see which kernels are memory-bound */
/* Golden reference: classes predicted by the x86 host build (-DECE695R=0) of this C code. */
static const char golden_ref[] =
	"72104149590690159734966540740131347271211742351244"
	"63556041957893746430702917329776278473613693141769";
#endif

static kann_t *model_gen(int n_in, int n_out, int loss_type, int n_h_layers, int n_h_neurons, float h_dropout)
{
	int i;
	kad_node_t *t;
	t = kann_layer_input(n_in);
	for (i = 0; i < n_h_layers; ++i)
		t = kann_layer_dropout(kad_relu(kann_layer_dense(t, n_h_neurons)), h_dropout);
	return kann_new(kann_layer_cost(t, n_out, loss_type), 0);
}

int main(int argc, char *argv[])
{
	int max_epoch = 50, mini_size = 64, max_drop_streak = 10, loss_type = KANN_C_CEB;
	int i, j, c, n_h_neurons = 64, n_h_layers = 1, seed = 11, n_threads = 1;
	kann_data_t *in = 0;
	kann_t *ann = 0;
	char *out_fn = 0, *in_fn = 0;
	float lr = 0.001f, frac_val = 0.1f, h_dropout = 0.0f;

#if ECE695R
	/* The MicroBlaze comes out of reset with its caches off, and everything
	   here runs from DDR. Without this the filter runs several times slower. */
	Xil_ICacheEnable();
#if DCACHE_ON
	Xil_DCacheEnable();
#else
	Xil_DCacheDisable();
#endif

	unsigned long long t_begin, t_end;
	unsigned long long t0, t_apply = 0, t_calib = 0; /* t_calib stays 0 for FP32 */
	int mismatches = 0;

	video_clear();
	if (ece695r_timer_start() != XST_SUCCESS) {
		printf("[ERROR] Cannot start the AXI timer\n");
		return 1;
	}

#else
	while ((c = getopt(argc, argv, "n:l:s:r:m:B:o:i:d:v:Mt:")) >= 0) {
		if (c == 'n') n_h_neurons = atoi(optarg);
		else if (c == 'l') n_h_layers = atoi(optarg);
		else if (c == 's') seed = atoi(optarg);
		else if (c == 'i') in_fn = optarg;
		else if (c == 'o') out_fn = optarg;
		else if (c == 'r') lr = atof(optarg);
		else if (c == 'm') max_epoch = atoi(optarg);
		else if (c == 'B') mini_size = atoi(optarg);
		else if (c == 'd') h_dropout = atof(optarg);
		else if (c == 'v') frac_val = atof(optarg);
		else if (c == 'M') loss_type = KANN_C_CEM;
		else if (c == 't') n_threads = atoi(optarg);
	}
	if (argc - optind < 1) {
		FILE *fp = stdout;
		fprintf(fp, "Usage: mlp [options] <in.knd> [truth.knd]\n");
		fprintf(fp, "Options:\n");
		fprintf(fp, "  Model construction:\n");
		fprintf(fp, "    -i FILE     read trained model from FILE []\n");
		fprintf(fp, "    -o FILE     save trained model to FILE []\n");
		fprintf(fp, "    -s INT      random seed [%d]\n", seed);
		fprintf(fp, "    -l INT      number of hidden layers [%d]\n", n_h_layers);
		fprintf(fp, "    -n INT      number of hidden neurons per layer [%d]\n", n_h_neurons);
		fprintf(fp, "    -d FLOAT    dropout at the hidden layer(s) [%g]\n", h_dropout);
		fprintf(fp, "    -M          use multi-class cross-entropy (binary by default)\n");
		fprintf(fp, "  Model training:\n");
		fprintf(fp, "    -r FLOAT    learning rate [%g]\n", lr);
		fprintf(fp, "    -m INT      max number of epochs [%d]\n", max_epoch);
		fprintf(fp, "    -B INT      mini-batch size [%d]\n", mini_size);
		fprintf(fp, "    -v FLOAT    fraction of data used for validation [%g]\n", frac_val);
		fprintf(fp, "    -t INT      number of threads [%d]\n", n_threads);
		return 1;
	}
	
	if (argc - optind == 1 && in_fn == 0) {
		fprintf(stderr, "ERROR: please specify a trained model with option '-i'.\n");
		return 1;
	}
#endif

	kad_trap_fe();
	kann_srand(seed);
#if ECE695R
	/* There is no filesystem on the board. lscript.ld links the model
	   file into the executable, and fmemopen hands those bytes to KANN's
	   own loader as if they had been read from disk. */
	printf("[INFO] Loading the embedded model...\n");
	FILE *mp = fmemopen((void *)kan_file, kan_file_size, "rb");
	ann = kann_load_fp(mp);
	fclose(mp);
	assert(kann_dim_in(ann) == 28 * 28);
#else
	if (in_fn) {
		printf("[INFO] Loading model from %s...\n", in_fn);
		ann = kann_load(in_fn);
		assert(kann_dim_in(ann) == 28 * 28);
	}
#endif
#if ECE695R
	printf("[INFO] Loading the embedded test images...\n");
	FILE *dp = fmemopen((void *)knd_file, knd_file_size, "r");
	in = kann_data_read_fp(dp);
	fclose(dp);
	assert(in->n_col == 28 * 28);
#else
	printf("[INFO] Loading test images from %s...\n", argv[optind]);
	in = kann_data_read(argv[optind]);
	assert(in->n_col == 28 * 28);
#endif

#if USE_HDMI_DISPLAY
	int image_row, image_col;
	int images_per_row = VIDEO_COLS;
	int images_per_col = VIDEO_ROWS;
	for (image_col = 0; image_col < images_per_col; image_col++) {
		for (image_row = 0; image_row < images_per_row; image_row++) {
			int image_index = (image_col * images_per_row) + image_row;
			if (image_index >= in->n_row) break;
			video_draw_digit(image_row, image_col, in->x[image_index]);
			/* The true label, where the character buffer used to put it. */
			video_draw_label(image_row, image_col, 0, 'L',
					in->rname[image_index][strlen(in->rname[image_index])-1] - '0',
					255, 255, 255);
		}
	}
	/* Start scanning out now, so predictions appear as they are made. The
	   reader re-reads this buffer from DDR continuously once started, which
	   measures at about 0.2% on inference -- worth it for a live display. */
	video_show();
#endif

	if (0) { // train
		kann_data_t *out;
		out = kann_data_read(argv[optind+1]);
		assert(in->n_row == out->n_row);
		if (ann) assert(kann_dim_out(ann) == out->n_col);
		else ann = model_gen(in->n_col, out->n_col, loss_type, n_h_layers, n_h_neurons, h_dropout);
		if (n_threads > 1) kann_mt(ann, n_threads, mini_size);
		kann_train_fnn1(ann, lr, mini_size, max_epoch, max_drop_streak, frac_val, in->n_row, in->x, out->x);
		if (out_fn) kann_save(out_fn, ann);
		kann_data_free(out);
	} else { // apply
		int num_correct_classifications = 0;
		int n_out;
		kann_switch(ann, 0);
		n_out = kann_dim_out(ann);

		int number_of_images_to_process = (NUM_TEST_IMAGES < in->n_row)? NUM_TEST_IMAGES : in->n_row;
#if USE_HDMI_DISPLAY
		int number_of_images_on_screen = images_per_row * images_per_col;
		number_of_images_to_process = (number_of_images_to_process < number_of_images_on_screen)? number_of_images_to_process : number_of_images_on_screen;
#endif
		printf("[INFO] Starting classification of %d test images...\n", number_of_images_to_process);

#if ECE695R
		kad_clock = ece695r_timer_read; /* turn on per-kernel profiling */
		kad_accel = USE_ACCEL;
		kad_accel_timing = ACCEL_TIMERS;
		kad_accel_irq = ACCEL_IRQ;
#if USE_INT8
		t0 = ece695r_timer_read();
#if CALIB_OFFLINE
		/* Static scales computed offline on the host; only the weights are quantized here, once. */
		memcpy(kad_q_max, calib_max, sizeof(calib_max));
		kad_int8 = 2;
		kad_fuse = FUSE;
		kad_int8_prepare(ann->n, ann->v);
#else
		/* Fix the static scales on the first images; the weights are quantized here, once. */
		kad_int8 = 1;
		for (i = 0; i < NUM_CALIB; i++) kann_apply1(ann, in->x[i]);
		kad_int8 = 2;
		kad_fuse = FUSE;
		kad_int8_prepare(ann->n, ann->v);
#endif
		printf("[INT8] fusion %s: %d float nodes skipped\n", FUSE? "on" : "off", kad_fuse_layers());
		t_calib = ece695r_timer_read() - t0;
		printf("[INT8] input maxima (%s):", CALIB_OFFLINE? "offline" : "calibrated here");
		for (i = 0; i < CALIB_N_LAYERS; i++) printf(" %.9g", kad_q_max[i]);
		printf("\n");
		memset(kad_op_ticks, 0, sizeof(kad_op_ticks)); /* do not count calibration */
#endif
		t_begin = ece695r_timer_read();
#endif

#if USE_HDMI_DISPLAY
		for (image_col = 0; image_col < images_per_col; image_col++) {
			for (image_row = 0; image_row < images_per_row; image_row++) {
				const float *y;
				int image_index = (image_col * images_per_row) + image_row;
				if (number_of_images_to_process <= image_index) break;
				t0 = ece695r_timer_read();
				y = kann_apply1(ann, in->x[image_index]); // in->x[i]: each image as an array of float
				t_apply += ece695r_timer_read() - t0;
				int golden = in->rname[image_index][strlen(in->rname[image_index])-1] - '0'; // golden label parsed from in->rname[i]
				int inferred = 0; // class which has the max score
				float max = y[0];
				for (j = 1; j < n_out; j++) {
					if (y[j] > max) {
						inferred = j;
						max = y[j];
					}
				}
				if (golden == inferred) num_correct_classifications++;
				if (inferred != golden_ref[image_index] - '0') mismatches++;
				printf("[INFO] Image[%d] classified as %d (should be %d)\n", image_index, inferred, golden);
				video_draw_label(image_row, image_col, 1, 'P', inferred,
						inferred != golden ? 255 : 0,
						inferred == golden ? 255 : 0, 0);
			}
		}
#else
		for (i = 0; i < number_of_images_to_process; i++) {
			const float *y;
			y = kann_apply1(ann, in->x[i]); // in->x[i]: each image as an array of float
			int golden = in->rname[i][strlen(in->rname[i])-1] - '0'; // golden label parsed from in->rname[i]
			int inferred = 0; // class which has the max score
			float max = y[0];
			for (j = 1; j < n_out; j++) {
				if (y[j] > max) {
					inferred = j;
					max = y[j];
				}
			}
			if (golden == inferred) num_correct_classifications++;
			printf("[INFO] Image[%d] classified as %d (should be %d)\n", i, inferred, golden);
		}
#endif

#if ECE695R
		t_end = ece695r_timer_read();
#endif
		printf("[RESULT] %d out of %d images (%0.2f%%) classified correctly\n", num_correct_classifications, number_of_images_to_process, (float) num_correct_classifications / (float) number_of_images_to_process * 100.0f);

#if ECE695R
		ece695r_timer_report("inference", t_end - t_begin);
#if USE_INT8
		ece695r_timer_report(CALIB_OFFLINE? "weight quantization (scales computed offline)" : "calibration (includes weight quantization)", t_calib);
#endif
		/* The timer starts at zero before the model is loaded, so t_end is the whole run:
		   loading, drawing, calibration and weight quantization, and the inference loop. */
		ece695r_timer_report("end to end", t_end);
		ece695r_timer_report(CALIB_OFFLINE? "total compute (weight quantization + inference kernels)" : "total compute (calibration + weight quantization + inference kernels)", t_calib + t_apply);
		ece695r_timer_report("compute (kann_apply1)", t_apply);
		ece695r_timer_breakdown(kad_op_name, kad_op_ticks, KAD_MAX_OP, t_apply);
#if USE_INT8
		printf("[INFO] INT8 phases inside cmul and conv2d:\n");
		ece695r_timer_report(kad_q_name[0], kad_q_ticks[0]);
		ece695r_timer_breakdown(kad_q_name + 1, kad_q_ticks + 1, 3, t_apply);
#endif
#if USE_ACCEL
		printf("[ACCEL] %d dense layers fell back to the CPU, %d outputs differed from the CPU\n", kad_accel_fail, kad_accel_bad);
		if (kad_accel_timing && kad_a_calls) {
			unsigned long long sum = kad_a_ticks[0] + kad_a_ticks[1] + kad_a_ticks[2] + kad_a_ticks[3];
			printf("[INFO] Driver time in the %lu accelerator calls:\n", (unsigned long)kad_a_calls);
			for (i = 0; i < 4; ++i) {
				unsigned share = (unsigned)(kad_a_ticks[i] * 1000u / sum);
				ece695r_timer_report(kad_a_name[i], kad_a_ticks[i]);
				printf("[ACCEL] %s: %u.%u%% of call time, %lu cycles per call\n", kad_a_name[i],
						share / 10, share % 10, (unsigned long)(kad_a_ticks[i] / kad_a_calls));
			}
			ece695r_timer_report("all accelerator calls", sum);
			if (kad_a_busy) { /* overlap: how much of the accelerator's time the CPU spent waiting */
				unsigned share = (unsigned)(kad_a_ticks[2] * 1000u / kad_a_busy);
				ece695r_timer_report("accelerator busy (start to done interrupt)", kad_a_busy);
				printf("[ACCEL] CPU stalled for %u.%u%% of the accelerator's busy time; the rest overlapped CPU work\n",
						share / 10, share % 10);
			}
		}
#endif
		printf("[CHECK] %s: %d of %d predictions differ from the golden reference\n",
				mismatches? "FAIL" : "PASS", mismatches, number_of_images_to_process);
#endif
	}

	kann_delete(ann);
	kann_data_free(in);
#if ECE695R
	/* The display keeps scanning DDR after main() returns, so the last
	   predictions stay on screen. Disabling the write-back D-cache flushes
	   it first (microblaze_disable_dcache calls microblaze_flush_dcache),
	   which both pushes out anything still dirty and stops stale lines
	   landing on the next program the debugger downloads. */
	Xil_DCacheDisable();
	Xil_ICacheDisable();
#endif
	return 0;
}
