/*
 * ECE695R: data files that live inside the executable.
 *
 * There is no filesystem on the board, so the data files the programs need
 * are built into the program itself. lscript.ld does it -- see the
 * TARGET(binary) and INPUT lines at the top -- and defines the symbols
 * below to mark where each one starts and ends. That is why there is no
 * .c file here: nothing in C declares this data, the linker places it.
 *
 * Because the linker gives you addresses rather than values, a file's length
 * is the distance between its two symbols.
 *
 * To read one, wrap it in a stream and hand that to whatever expects a file:
 *
 *     FILE *fp = fmemopen((void *)kan_file, kan_file_size, "rb");
 *     kann_t *ann = kann_load_fp(fp);
 *     fclose(fp);
 */
#ifndef ECE695R_FILES_H
#define ECE695R_FILES_H

#include <stddef.h>

/*
 * The MNIST programs.
 */

/* mnist-mlp.kan or mnist-cnn.kan: the trained network. */
extern const unsigned char kan_file[];
extern const unsigned char kan_file_end[];

/* mnist-test-100.knd: 100 test images, as tab-separated text. This is the
   course release archive's file, unmodified, and both MNIST programs read
   the same copy. */
extern const char knd_file[];
extern const char knd_file_end[];

#define kan_file_size ((size_t)(kan_file_end - kan_file))
#define knd_file_size ((size_t)(knd_file_end - knd_file))

/*
 * The JPEG decoder. All three stills and the animation are linked in;
 * djpeg.c picks what to decode.
 */

/* frames.pack: the frames of an animation, each one its own JPEG, with a
   table at the front saying where each starts. make_frames.py builds it and
   describes the layout. */
extern const unsigned char frames_file[];
extern const unsigned char frames_file_end[];

extern const unsigned char house_file[];
extern const unsigned char house_file_end[];
extern const unsigned char sea_file[];
extern const unsigned char sea_file_end[];
extern const unsigned char colours_file[];
extern const unsigned char colours_file_end[];

#define frames_file_size  ((size_t)(frames_file_end - frames_file))
#define house_file_size   ((size_t)(house_file_end - house_file))
#define sea_file_size     ((size_t)(sea_file_end - sea_file))
#define colours_file_size ((size_t)(colours_file_end - colours_file))

#endif
