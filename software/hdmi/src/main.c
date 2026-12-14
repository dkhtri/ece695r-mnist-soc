#include <xil_cache.h>
#include <xil_io.h>
#include <xparameters.h>

#define FB  XPAR_V_FRMBUF_RD_0_BASEADDR
#define BUF 0x84000000

int main(void)
{
    unsigned char *fb = (unsigned char *) BUF;
    int x, y;

    Xil_ICacheEnable();
    Xil_DCacheEnable();

    /* A pixel is three bytes, in R-B-G order. */
    for (y = 0; y < 480; y++)
        for (x = 0; x < 640; x++) {
            fb[y * 1920 + x * 3 + 0] = x;    /* red ramps across */
            fb[y * 1920 + x * 3 + 1] = y;    /* blue ramps down  */
            fb[y * 1920 + x * 3 + 2] = 0;    /* green            */
        }

    /* Make sure the frame buffer can be read by the video subsystem. */
    Xil_DCacheFlush();

    Xil_Out32(FB + 0x10, 640);          /* width                */
    Xil_Out32(FB + 0x18, 480);          /* height               */
    Xil_Out32(FB + 0x20, 1920);         /* stride, in bytes     */
    Xil_Out32(FB + 0x28, 20);           /* video format: RGB8   */
    Xil_Out32(FB + 0x30, BUF);          /* framebuffer address  */
    Xil_Out32(FB + 0x00, 0x81);         /* start, auto-restart  */

    return 0;
}
