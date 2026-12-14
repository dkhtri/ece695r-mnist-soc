#include <unistd.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>  /* ECE695R: strlen(), used on the row names */
#include "kann/kann_data.h"
#include "kann/kann.h"
#ifndef ECE695R        /* build for the host with -DECE695R=0 */
#define ECE695R 1
#endif

#define NUM_TEST_IMAGES 100

#if ECE695R
#include "ece695r/ece695r_timer.h"
#include "ece695r/ece695r_video.h"
#include "ece695r/ece695r_files.h"
#include "xil_cache.h"
#define USE_HDMI_DISPLAY 1
#endif
#include "ece695r/ece695r_eval.h"

int main(int argc, char *argv[])
{
	kann_t *ann;
	kann_data_t *x, *y;
	char *fn_in = 0, *fn_out = 0;
	int c, mini_size = 64, max_epoch = 20, max_drop_streak = 10, seed = 131, n_h_fc = 128, n_h_flt = 32, n_threads = 1;
	int host_qbits = 8;
	float lr = 0.001f, dropout = 0.2f, frac_val = 0.1f;

#if ECE695R
	/* The MicroBlaze comes out of reset with its caches off, and everything
	   here runs from DDR. Without this inference is several times slower. */
	Xil_ICacheEnable();
	Xil_DCacheEnable();

	video_clear();
	if (ece695r_timer_start() != XST_SUCCESS) {
		printf("[ERROR] Cannot start the AXI timer\n");
		return 1;
	}
	(void)argc; (void)argv; (void)c; (void)host_qbits;
#else
	while ((c = getopt(argc, argv, "i:o:m:h:f:d:s:t:v:q:")) >= 0) {
		if (c == 'i') fn_in = optarg;
		else if (c == 'o') fn_out = optarg;
		else if (c == 'm') max_epoch = atoi(optarg);
		else if (c == 'h') n_h_fc = atoi(optarg);
		else if (c == 'f') n_h_flt = atoi(optarg);
		else if (c == 'd') dropout = atof(optarg);
		else if (c == 's') seed = atoi(optarg);
		else if (c == 't') n_threads = atoi(optarg);
		else if (c == 'v') frac_val = atof(optarg);
		else if (c == 'q') host_qbits = atoi(optarg);
	}

	if (argc - optind == 0 || (argc - optind == 1 && fn_in == 0)) {
		FILE *fp = stdout;
		fprintf(fp, "Usage: mnist-cnn [-i model] [-o model] [-t nThreads] <x.knd> [y.knd]\n");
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
#else
	if (fn_in) {
		printf("[INFO] Loading model from %s...\n", fn_in);
		ann = kann_load(fn_in);
	} else {
		kad_node_t *t;
		t = kad_feed(4, 1, 1, 28, 28), t->ext_flag |= KANN_F_IN;
		t = kad_relu(kann_layer_conv2d(t, n_h_flt, 3, 3, 1, 1, 0, 0)); // 3x3 kernel; 1x1 stride; 0x0 padding
		t = kad_relu(kann_layer_conv2d(t, n_h_flt, 3, 3, 1, 1, 0, 0));
		t = kad_max2d(t, 2, 2, 2, 2, 0, 0); // 2x2 kernel; 2x2 stride; 0x0 padding
		t = kann_layer_dropout(t, dropout);
		t = kann_layer_dense(t, n_h_fc);
		t = kad_relu(t);
		t = kann_layer_dropout(t, dropout);
		ann = kann_new(kann_layer_cost(t, 10, KANN_C_CEB), 0);
	}
#endif

#if ECE695R
	printf("[INFO] Loading the embedded test images...\n");
	FILE *dp = fmemopen((void *)knd_file, knd_file_size, "r");
	x = kann_data_read_fp(dp);
	fclose(dp);
	assert(x->n_col == 28 * 28);
	y = 0; // force-run inference

#if USE_HDMI_DISPLAY
	int image_row, image_col;
	int images_per_row = VIDEO_COLS;
	int images_per_col = VIDEO_ROWS;
	for (image_col = 0; image_col < images_per_col; image_col++) {
		for (image_row = 0; image_row < images_per_row; image_row++) {
			int image_index = (image_col * images_per_row) + image_row;
			if (image_index >= x->n_row) break;
			video_draw_digit(image_row, image_col, x->x[image_index]);
			/* The true label, where the character buffer used to put it. */
			video_draw_label(image_row, image_col, 0, 'L',
					x->rname[image_index][strlen(x->rname[image_index])-1] - '0',
					255, 255, 255);
		}
	}
	/* Start scanning out now, so predictions appear as they are made. The
	   reader re-reads this buffer from DDR continuously once started, which
	   measures at about 0.2% on inference -- worth it for a live display. */
	video_show();
#endif

#else
	x = kann_data_read(argv[optind]); // kann_data_t x;
	assert(x->n_col == 28 * 28);
	y = argc - optind >= 2? kann_data_read(argv[optind+1]) : 0;
#endif

	if (y) { // training
		assert(y->n_col == 10);
		if (n_threads > 1) kann_mt(ann, n_threads, mini_size);
		kann_train_fnn1(ann, lr, mini_size, max_epoch, max_drop_streak, frac_val, x->n_row, x->x, y->x);
		if (fn_out) kann_save(fn_out, ann);
		kann_data_free(y);
	} else { // inference
		int n_out;
		kann_switch(ann, 0);
		n_out = kann_dim_out(ann); // n_out: num_classes (0-9)
		assert(n_out == 10);

#if ECE695R
		int number_of_images_to_process = (NUM_TEST_IMAGES < x->n_row)? NUM_TEST_IMAGES : x->n_row;
#if USE_HDMI_DISPLAY
		int number_of_images_on_screen = images_per_row * images_per_col;
		number_of_images_to_process = (number_of_images_to_process < number_of_images_on_screen)? number_of_images_to_process : number_of_images_on_screen;
		int use_hdmi = 1, cols_per_row = images_per_row;
#else
		int use_hdmi = 0, cols_per_row = 0;
#endif
		/* Run FP32 golden baseline followed by INT8 (add e.g. 6, 4 to sweep more bit-widths). */
		static const int quant_bits[] = {8};
		ece695r_run_baseline_and_quant("CNN", ann, x, number_of_images_to_process, n_out,
		                               quant_bits, (int)(sizeof(quant_bits) / sizeof(quant_bits[0])),
		                               use_hdmi, cols_per_row);
#else
		int number_of_images_to_process = (NUM_TEST_IMAGES < x->n_row)? NUM_TEST_IMAGES : x->n_row;
		ece695r_run_baseline_and_quant("CNN", ann, x, number_of_images_to_process, n_out,
		                               &host_qbits, host_qbits > 0 ? 1 : 0,
		                               0, 0);
#endif
	}

	kann_data_free(x);
	kann_delete(ann);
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
