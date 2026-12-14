/*
 * ECE695R: drawing on the board's display.
 *
 * The board drives a 640x480 HDMI output from a framebuffer in DDR, scanned
 * out continuously by a Video Frame Buffer Read core. Write into that
 * framebuffer and the picture changes. There is no character generator in
 * the design, so even text is drawn pixel by pixel, using the small font in
 * ece695r_video.c.
 *
 * The MNIST programs treat the screen as a grid of 64x48 cells, one per test
 * image: the 28x28 digit on the left, its true label and the prediction to
 * the right. The JPEG decoder ignores that grid and writes rows of colour
 * pixels directly.
 */
#ifndef ECE695R_VIDEO_H
#define ECE695R_VIDEO_H

#define VIDEO_WIDTH   640U
#define VIDEO_HEIGHT  480U
#define VIDEO_BYTES   3U                               /* 24-bit RGB */
#define VIDEO_STRIDE  (VIDEO_WIDTH * VIDEO_BYTES)
#define VIDEO_SIZE    (VIDEO_STRIDE * VIDEO_HEIGHT)

/* The grid the digits are laid out in. */
#define VIDEO_BOX_W   64
#define VIDEO_BOX_H   48
#define VIDEO_COLS    (VIDEO_WIDTH / VIDEO_BOX_W)      /* 10 */
#define VIDEO_ROWS    (VIDEO_HEIGHT / VIDEO_BOX_H)     /* 10 */

/* Clear the framebuffer. Call before drawing anything. */
void video_clear(void);

/* One greyscale pixel, 0.0 to 1.0, at an absolute position. */
void video_draw_pixel(unsigned x, unsigned y, float intensity);

/* A 28x28 image at the top-left of cell (col,row). */
void video_draw_digit(unsigned col, unsigned row, const float *image);

/* 'L:<digit>' (the true label) or 'P:<digit>' (the prediction) beside the
   image in that cell. line 0 is the upper of the two, line 1 the lower. */
void video_draw_label(unsigned col, unsigned row, int line,
                      char prefix, unsigned digit,
                      unsigned char r, unsigned char g, unsigned char b);

/* A run of RGB pixels starting at (x,y), three bytes per pixel in R,G,B
   order, as a JPEG decoder hands them over. Flushes the row it touched, so
   the picture fills in as it is decoded. */
void video_draw_rgb_row(unsigned x, unsigned y,
                        const unsigned char *rgb, unsigned count);

/* Push what has been drawn out to the display. Safe to call repeatedly:
   it flushes the framebuffer out of the D-cache, and starts the frame buffer
   reader the first time. Returns XST_SUCCESS or XST_FAILURE. */
int video_show(void);

#endif
