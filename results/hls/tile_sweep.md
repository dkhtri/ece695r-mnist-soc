mac_tile TILE sweep (LANES = 8): Vitis HLS 2023.2 C synthesis, xc7s50csga324-1, 100 MHz target.
Kernel cycles are estimated from the reported pipeline depths, not co-simulated. The per-image
estimate adds 4601 cycles per call measured on the board (setup, send input, read back, DMA start
and polling) and assumes a driver that sends TILE patches per call; that driver does not exist yet.

| TILE | C sim | mac II | mac depth | est. period (ns) | est. Fmax (MHz) | DSP | LUT | FF | BRAM18 | conv 2 call cycles | conv 2 cycles per position | calls per image | kernel Mcycles per image | est. accel Mcycles per image | est. accel time for 100 images (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | PASS | 1 | 6 | 8.097 | 124 | 8 | 1375 | 954 | 4 | 1509 | 1509 | 1254 | 1.21 | 6.98 | 7.8 |
| 2 | PASS | 1 | 6 | 8.097 | 124 | 16 | 1799 | 1276 | 6 | 1609 | 804 | 628 | 0.69 | 3.58 | 4.0 |
| 4 | PASS | 1 | 6 | 8.097 | 124 | 32 | 2127 | 1541 | 10 | 1745 | 436 | 315 | 0.42 | 1.86 | 2.1 |
| 8 | PASS | 1 | 6 | 8.097 | 124 | 64 | 2810 | 2005 | 18 | 2017 | 252 | 159 | 0.28 | 1.01 | 1.1 |
| 16 | PASS | 1 | 6 | 8.097 | 124 | 130 | 4122 | 2924 | 34 | 2561 | 160 | 81 | 0.21 | 0.58 | 0.6 |
