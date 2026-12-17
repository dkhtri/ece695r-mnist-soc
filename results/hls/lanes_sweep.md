mac_dense LANES sweep: Vitis HLS 2023.2 C synthesis, xc7s50csga324-1, 100 MHz target.
Cycles per call are estimated from the reported II and pipeline depths, not co-simulated.

| LANES | C sim | mac II | mac depth | est. period (ns) | est. Fmax (MHz) | DSP | LUT | FF | BRAM18 | cycles: conv 1 (16x32) | cycles: conv 2 (288x32) | cycles: MLP dense 1 (784x64) | cycles: CNN dense 1 (4608x128) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | PASS | 1 | 5 | 8.402 | 119 | 1 | 701 | 388 | 4 | 721 | 9697 | 51345 | 595201 |
| 2 | PASS | 1 | 5 | 8.402 | 119 | 2 | 872 | 538 | 4 | 457 | 4945 | 25865 | 297985 |
| 4 | PASS | 1 | 6 | 8.375 | 119 | 4 | 923 | 649 | 4 | 357 | 2601 | 13189 | 149505 |
| 8 | PASS | 1 | 6 | 8.348 | 120 | 8 | 1027 | 777 | 4 | 291 | 1413 | 6819 | 75201 |
| 16 | PASS | 1 | 6 | 8.321 | 120 | 16 | 1252 | 1177 | 4 | 258 | 819 | 3634 | 38049 |
| 32 | PASS | 1 | 7 | 8.294 | 121 | 32 | 1709 | 2003 | 8 | 290 | 554 | 2138 | 19601 |
