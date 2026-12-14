/*
 * ECE695R: display output through the Video Frame Buffer Read core.
 * See ece695r_video.h for the layout this draws.
 */
#include <string.h>

#include "ece695r_video.h"
#include "xil_cache.h"
#include "xil_io.h"
#include "xparameters.h"
#include "xstatus.h"
#include "xv_frmbufrd_l2.h"
#include "xvidc.h"

#define FRMBUF_BASE XPAR_XV_FRMBUF_RD_0_BASEADDR

/* The core reads this straight out of DDR, so it has to be flushed from the
   D-cache before it can be seen, and aligned for the core's burst reads. */
static unsigned char frame[VIDEO_SIZE] __attribute__((aligned(64)));
static XV_FrmbufRd_l2 frmbuf;
static int video_running;

/*
 * Byte order in the framebuffer is R, B, G, not R, G, B. That is not a typo;
 * it is the order this video path expects, and swapping the last two sends
 * the wrong colours to the display. Greyscale comes out the same either way,
 * since all three bytes are equal, so only the coloured labels show it.
 */
static void put_pixel(unsigned x, unsigned y,
                      unsigned char r, unsigned char g, unsigned char b)
{
    unsigned offset;

    if (x >= VIDEO_WIDTH || y >= VIDEO_HEIGHT) return;
    offset = y * VIDEO_STRIDE + x * VIDEO_BYTES;
    frame[offset]     = r;
    frame[offset + 1] = b;
    frame[offset + 2] = g;
}

/*
 * The frame buffer reader fetches straight from DDR and never sees the
 * D-cache, which is write-back. Anything drawn has to be flushed before it
 * appears. Flushing the whole 900 KB buffer costs about a millisecond, so
 * each draw pushes out only the rows it touched.
 */
static void flush_rows(unsigned y0, unsigned rows)
{
    unsigned y1 = y0 + rows;

    if (y0 >= VIDEO_HEIGHT) return;
    if (y1 > VIDEO_HEIGHT) y1 = VIDEO_HEIGHT;
    Xil_DCacheFlushRange((UINTPTR)&frame[y0 * VIDEO_STRIDE],
                         (y1 - y0) * VIDEO_STRIDE);
}

void video_clear(void)
{
    memset(frame, 0, sizeof(frame));
}

void video_draw_pixel(unsigned x, unsigned y, float intensity)
{
    unsigned char v;

    if (intensity <= 0.0f)      v = 0;
    else if (intensity >= 1.0f) v = 255;
    else                        v = (unsigned char)(intensity * 255.0f);

    put_pixel(x, y, v, v, v);
}

/*
 * A whole row at once. This does what put_pixel does, but with the bounds
 * check and the address arithmetic hoisted out of the loop: a 640-pixel row
 * is 640 calls otherwise, and at -O0 that overhead costs more than the nine
 * byte accesses per pixel that actually do the work.
 */
void video_draw_rgb_row(unsigned x, unsigned y,
                        const unsigned char *rgb, unsigned count)
{
    unsigned char *dst;
    unsigned i;

    if (y >= VIDEO_HEIGHT || x >= VIDEO_WIDTH) return;
    if (x + count > VIDEO_WIDTH) count = VIDEO_WIDTH - x;

    dst = &frame[y * VIDEO_STRIDE + x * VIDEO_BYTES];
    for (i = 0; i < count; ++i) {
        dst[0] = rgb[0];        /* R */
        dst[1] = rgb[2];        /* B, see the note on byte order above */
        dst[2] = rgb[1];        /* G */
        dst += VIDEO_BYTES;
        rgb += 3;
    }

    flush_rows(y, 1);
}

void video_draw_digit(unsigned col, unsigned row, const float *image)
{
    unsigned x0 = col * VIDEO_BOX_W, y0 = row * VIDEO_BOX_H;
    unsigned px, py;

    for (py = 0; py < 28; ++py)
        for (px = 0; px < 28; ++px)
            video_draw_pixel(x0 + px, y0 + py, image[py * 28 + px]);

    flush_rows(y0, 28);
}

/*
 * A 3x5 font drawn at 2x scale, so each character is 6x10 pixels and a label
 * is 22x10. Only the glyphs these two programs need: the ten digits, 'L', 'P'
 * and a colon. Each row of a glyph is three bits, left pixel in bit 2.
 */
void video_draw_label(unsigned col, unsigned row, int line,
                      char prefix, unsigned digit,
                      unsigned char r, unsigned char g, unsigned char b)
{
    static const unsigned char digits[10][5] = {
        {7,5,5,5,7}, {2,6,2,2,7}, {7,1,7,4,7}, {7,1,7,1,7},
        {5,5,7,1,1}, {7,4,7,1,7}, {7,4,7,5,7}, {7,1,1,1,1},
        {7,5,7,5,7}, {7,5,7,1,7}
    };
    static const unsigned char letter_l[5] = {4,4,4,4,7};
    static const unsigned char letter_p[5] = {7,5,7,4,4};
    static const unsigned char colon[5]    = {0,2,0,2,0};
    const unsigned char *glyphs[3];
    unsigned x0, y0, c, gr, gc, dx, dy;

    if (digit > 9) return;
    glyphs[0] = (prefix == 'L') ? letter_l : letter_p;
    glyphs[1] = colon;
    glyphs[2] = digits[digit];

    /* To the right of the 28-pixel image, one line above the other. */
    x0 = col * VIDEO_BOX_W + 30;
    y0 = row * VIDEO_BOX_H + 2 + (unsigned)line * 14;

    for (c = 0; c < 3; ++c)
        for (gr = 0; gr < 5; ++gr)
            for (gc = 0; gc < 3; ++gc) {
                int lit = (glyphs[c][gr] & (4U >> gc)) != 0;
                if (!lit) continue;
                for (dy = 0; dy < 2; ++dy)
                    for (dx = 0; dx < 2; ++dx)
                        put_pixel(x0 + c * 8 + gc * 2 + dx,
                                  y0 + gr * 2 + dy, r, g, b);
            }

    flush_rows(y0, 10);
}

int video_show(void)
{
    XVidC_VideoStream stream;
    int status;

    /* The core reads DDR directly and never sees the D-cache. */
    Xil_DCacheFlushRange((UINTPTR)frame, sizeof(frame));
    if (video_running) return XST_SUCCESS;

    memset(&stream, 0, sizeof(stream));
    stream.PixPerClk       = XVIDC_PPC_1;
    stream.ColorDepth      = XVIDC_BPC_8;
    stream.ColorFormatId   = XVIDC_CSF_RGB;
    stream.Timing.HActive  = VIDEO_WIDTH;
    stream.Timing.VActive  = VIDEO_HEIGHT;

    status = XVFrmbufRd_Initialize(&frmbuf, FRMBUF_BASE);
    if (status != XST_SUCCESS) return XST_FAILURE;
    status = XVFrmbufRd_SetMemFormat(&frmbuf, VIDEO_STRIDE,
                                     XVIDC_CSF_MEM_RGB8, &stream);
    if (status != XST_SUCCESS) return status;
    status = XVFrmbufRd_SetBufferAddr(&frmbuf, (UINTPTR)frame);
    if (status != XST_SUCCESS) return status;

    Xil_Out32(FRMBUF_BASE, 0x81U);   /* ap_start with auto_restart */
    video_running = 1;
    return XST_SUCCESS;
}
