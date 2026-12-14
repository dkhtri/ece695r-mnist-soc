/*
 * ECE695R: a free-running cycle counter on the AXI timer.
 *
 * The AXI timer in this design has two 32-bit counters (C_ONE_TIMER_ONLY=0)
 * and supports cascade mode, which joins them into a single 64-bit counter.
 * That matters if you ever time anything yourself: one 32-bit counter at
 * 100 MHz wraps after 43 seconds, and a wrapped counter does not report an
 * error, it reports a smaller number that looks entirely reasonable. The CNN
 * takes about 340 seconds for 100 images, so it would wrap seven times.
 */
#ifndef ECE695R_TIMER_H
#define ECE695R_TIMER_H

#include <stdio.h>
#include "xparameters.h"
#include "xstatus.h"
#include "xtmrctr.h"

#define ECE695R_TIMER_BASE XPAR_XTMRCTR_0_BASEADDR
#define ECE695R_TIMER_HZ   XPAR_XTMRCTR_0_CLOCK_FREQUENCY

static XTmrCtr ece695r_tmr;

/* Start counting from zero. Counter 1 is cascaded on as the high word. */
static inline int ece695r_timer_start(void)
{
    XTmrCtr_Config *cfg = XTmrCtr_LookupConfig(ECE695R_TIMER_BASE);

    if (cfg == NULL) return XST_FAILURE;
    XTmrCtr_CfgInitialize(&ece695r_tmr, cfg, ECE695R_TIMER_BASE);
    XTmrCtr_SetOptions(&ece695r_tmr, 0, XTC_CASCADE_MODE_OPTION);
    XTmrCtr_SetResetValue(&ece695r_tmr, 0, 0);
    XTmrCtr_SetResetValue(&ece695r_tmr, 1, 0);
    XTmrCtr_Reset(&ece695r_tmr, 0);
    XTmrCtr_Start(&ece695r_tmr, 0);
    return XST_SUCCESS;
}

/*
 * Read the cascaded pair. The two halves cannot be read in one access, so
 * re-read the high word and try again if the low word wrapped in between.
 */
static inline unsigned long long ece695r_timer_read(void)
{
    u32 hi, lo, hi_again;

    do {
        hi       = XTmrCtr_ReadReg(ECE695R_TIMER_BASE, 1, XTC_TCR_OFFSET);
        lo       = XTmrCtr_ReadReg(ECE695R_TIMER_BASE, 0, XTC_TCR_OFFSET);
        hi_again = XTmrCtr_ReadReg(ECE695R_TIMER_BASE, 1, XTC_TCR_OFFSET);
    } while (hi != hi_again);

    return ((unsigned long long)hi << 32) | lo;
}

static inline unsigned long long ece695r_timer_ms(unsigned long long ticks)
{
    return ticks / (ECE695R_TIMER_HZ / 1000u);
}

/* Print one timed region: how many cycles it took, and how long that is. */
static inline void ece695r_timer_report(const char *name, unsigned long long ticks)
{
    printf("[PERF] %s: %llu cycles, %llu ms (at %u Hz)\n",
           name, ticks, ece695r_timer_ms(ticks), (unsigned)ECE695R_TIMER_HZ);
}

#endif
