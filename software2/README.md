# MNIST on MicroBlaze: profiling, quantization and accelerator plan

This file records the changes made to the baseline MLP and CNN inference code, what was measured, and what is still open. Work dates from 14 December 2026.

## Status

| Item | State |
| --- | --- |
| Per-kernel cycle profiling on the board | Implemented |
| Golden-reference self-check | Implemented |
| D-cache on/off experiment | Switch implemented, comparison not recorded here |
| Precision sweep (inference only) | Done on the host, results below |
| INT8 integer kernels with static scales (stage 1) | Implemented and measured on the board |
| Conversion inside the accelerator (stage 2) | Not started, needs the accelerator |
| HLS dense kernel (phase 1) | Passes C simulation and RTL co-simulation |
| Block design with DMA and accelerator | Built on `hardware/soc` with timing met at 89.888 MHz; DMA bursts of 16 beats so HDMI stays on |
| Software driver for the accelerator | Working on the board after fixing the BSP cache-flush bug; dense and both `conv2d` layers accelerated, convolutions tiled 4 patches per call, scales calibrated offline. conv2d + ReLU + max pooling + requantization fused in software. Conv calls pipelined with the CPU, interrupt completion. Total compute vs FP32: MLP 8.0x, CNN 20.9x |

Platform: Spartan-7 `xc7s50`, classic MicroBlaze with FPU (100 MHz for the baseline results; 89.888 MHz in the accelerator build) and 32 KB data cache, Vivado and Vitis 2023.2.

## Changes

### 1. Repository cleanup

The root [.gitignore](../.gitignore) keeps sources, block design, `.xsa` and bitstream, and leaves out Vivado and Vitis generated files. It also has rules for a future `hls/` folder.

### 2. Per-kernel profiling

| File | Change |
| --- | --- |
| [kann/kautodiff.c](kann/kautodiff.c), [kann/kautodiff.h](kann/kautodiff.h) | `kad_eval_marked()` times each kernel. `kad_clock` is a function pointer to the cycle counter; while it is null, profiling is off |
| [ece695r/ece695r_timer.h](ece695r/ece695r_timer.h) | `ece695r_timer_breakdown()` prints cycles, percentage and Amdahl limit per kernel |
| [mlp.c](mnist-mlp/src/mlp.c), [mnist-cnn.c](mnist-cnn/src/mnist-cnn.c) | Turn profiling on, time `kann_apply1`, check predictions, add the `DCACHE_ON` switch |

Output after the last image:

```
[PERF] compute (kann_apply1): <cycles> ...
[PERF] <kernel>: <cycles> ...
[AMDAHL] <kernel>: <share>% of compute, max speedup <N>x
[PERF] other: <cycles> ...
[AMDAHL] other: <share>% of compute
[CHECK] PASS: 0 of 100 predictions differ from the golden reference
```

- **Percentages** are of the time inside `kann_apply1`, so serial printing and HDMI drawing are excluded.
- **Grouping** is by kernel type. Both CNN convolution layers count under `conv2d`, and both dense layers of each model under `cmul`.
- **`select`** is the dropout bypass. In inference it only copies an array.
- **Golden reference:** the 100 classes predicted by an x86 build of the same C code. It checks classes, not exact output values.
- **Optimization level:** both applications build at `-O0`. `-O2` was considered and deliberately not applied.

### 3. Precision sweep

| File | Purpose |
| --- | --- |
| [kann/kautodiff.c](kann/kautodiff.c) | `kad_forward_quant()` rounds the inputs and weights of `cmul` and `conv2d` when `kad_quant_bits` is above 0 |
| [quant/quant_sweep.c](quant/quant_sweep.c) | Runs an FP32 copy and a quantized copy of the model side by side |
| [quant/run.sh](quant/run.sh) | Builds and runs the sweep for both models |
| [quant/results.csv](quant/results.csv) | Results, rewritten on every run |

`kad_quant_bits` is 0 by default, so the board applications still run FP32.

Run it from the repository root (needs `gcc` and zlib, no board):

```bash
./software2/quant/run.sh
```

### 4. INT8 kernels on the board (stage 1)

The CPU quantizes, the MACs run in integers (INT8 inputs, INT32 sums), and the CPU converts the results back to FP32. Biases and other kernels stay FP32.

- **Weights** are quantized once. Convolution kernels are rotated by 180 degrees and reordered to channels-last at the same time.
- **Inputs** are quantized on every call with a static scale, taken from the largest value seen on the first 10 images (`NUM_CALIB`).
- **Switch:** `USE_INT8` in [mlp.c](mnist-mlp/src/mlp.c) and [mnist-cnn.c](mnist-cnn/src/mnist-cnn.c). It is 1; set 0 for the FP32 baseline.
- **Replaceable part:** `kad_dot_int8()` and the loops that call it, in [kann/kautodiff.c](kann/kautodiff.c), are what an accelerator takes over.

Added timing lines, all measured inside `cmul` and `conv2d`:

| Line | Meaning |
| --- | --- |
| `total compute` | Calibration, weight quantization and every `kann_apply1` call, including conversions. **Use this to compare INT8 with FP32**, where it equals `compute` |
| `calibration (includes weight quantization)` | One-time cost before the inference loop |
| `end to end` | Timer start to the last image: model and data loading, drawing, calibration and inference. Also printed for FP32 |
| `quantize weights (once)` | One-time cost, part of the calibration time |
| `quantize inputs (CPU)` | FP32 to INT8, including reordering for convolution |
| `int8 MACs` | Integer dot products |
| `convert outputs (CPU)` | INT32 back to FP32 |
| `other` (after these) | All compute outside the three phases above |

On the board, the 10 calibration images are also among the 100 scored.

Host results for the same kernels, calibrated on images 0-9 and scored on images 10-99 (`int8s` in the CSV):

| Model | Accuracy | Differ from FP32 | Layer errors |
| --- | --- | --- | --- |
| MLP | 100% | 0 of 90 | `cmul` 0.65% and 1.87% |
| CNN | 100% | 0 of 90 | `conv2d` 0.75% and 0.70%, `cmul` 0.68% and 1.10% |

The rest of this file's sweep results use dynamic scales.

## Quantization method

The bit-width sweep uses the following. Stage 1 uses static scales and integer MACs instead.

**Post-training, symmetric, uniform, per-tensor quantization with dynamic scaling, simulated in floating point.**

| Term | Meaning |
| --- | --- |
| Post-training | The trained model is used as is, with no retraining |
| Symmetric | No zero-point. At 8 bits the range is -127 to 127 |
| Uniform | Levels are evenly spaced |
| Per-tensor | One scale each for a layer's weights and its input |
| Dynamic | Each scale is the largest absolute value, found again on every call |
| Simulated | Values are rounded, then multiplied and accumulated in FP32 |

For each tensor:

```
qmax    = 2^(bits-1) - 1                  127 at 8 bits
scale   = max(|x|) / qmax
x_quant = round(x / scale) * scale
```

The kernel runs on the rounded copies and the originals are restored afterwards. Biases, outputs and all other kernels stay FP32.

## Results

100 MNIST test images. Error is the relative L2 error after `cmul` or `conv2d`, showing the range across the two layers of each type.

| Bits | MLP accuracy | MLP `cmul` error | CNN accuracy | CNN `conv2d` error | CNN `cmul` error |
| --- | --- | --- | --- | --- | --- |
| FP32 | 100% | 0 | 100% | 0 | 0 |
| 16 | 100% | 0.003% | 100% | 0.003% | 0.002% |
| 12 | 100% | 0.04–0.05% | 100% | 0.04% | 0.03% |
| 10 | 100% | 0.16–0.17% | 100% | 0.16–0.18% | 0.10–0.13% |
| **8** | **100%** | **0.66–0.69%** | **100%** | **0.70–0.76%** | **0.60–0.69%** |
| 7 | 100% | 1.3–1.5% | 100% | 1.4–1.6% | 0.8–1.1% |
| 6 | 100% | 2.6–2.8% | 100% | 2.6–2.9% | 1.6–2.3% |
| 5 | 100% | 5.2–5.8% | 100% | 5.6–6.3% | 3.3–4.9% |
| 4 | 99% | 12–14% | 100% | 11–13% | 7–10% |
| 3 | 95% | 31–34% | 100% | 25–28% | 19–31% |
| 2 | 5% | 90–95% | 6% | 89–97% | about 100% |

### Columns in `results.csv`

| Column | Meaning |
| --- | --- |
| `accuracy_pct` | Digits classified correctly |
| `differ_from_fp32` | Predictions that differ from FP32 |
| `mean_abs_err`, `max_abs_err` | Error in the final outputs compared with FP32 |
| `conv2d_1`, `conv2d_2` `_rel_l2_pct` | Error after each convolution layer (blank for the MLP) |
| `cmul_1`, `cmul_2` `_rel_l2_pct` | Error after the first and final dense layer |

`rel_l2_pct = 100 * sqrt(sum((quant - fp32)^2)) / sqrt(sum(fp32^2))`, summed over all images. It is measured before the bias is added. Errors carry forward, so a later layer's figure includes the error from earlier ones.

### What this supports

- **INT8 is the chosen bit width.** It matched every FP32 prediction on both models and leaves a margin above the first accuracy loss (4 bits for the MLP, 2 bits for the CNN).
- **Cross-check:** the earlier integer kernel (`QUANT_BITS`, commit `2a677a2`), run on the host, gave the same MLP accuracy at 8, 6, 5, 4, 3 and 2 bits.

### Limits

- One error is 1% on 100 images, so this does not establish accuracy on MNIST in general.
- Static scales were tested at 8 bits only, and power-of-two scales not at all.
- The sweep says nothing about speed or FPGA resources.
- A 94% figure for the MLP at INT4 from earlier work could not be reproduced; this code and data give 99%.

## HLS dense kernel (phase 1, 15 December 2026)

[hls/dense/](../hls/dense/) holds an INT8 `cmul` kernel: 8 MACs per cycle, AXI4-Stream in (64-bit) and out (32-bit INT32 sums), AXI4-Lite control. The input vector is kept in BRAM and the weights are streamed. It is not yet in the block design.

| Result | Value |
| --- | --- |
| C simulation and RTL co-simulation | Exact match with `kad_dot_int8()` |
| Initiation interval | 1 in both pipelined loops |
| Estimated resources | 1,027 LUT, 777 FF, 8 DSP, 2 BRAM36 |
| Estimated clock period | 8.35 ns. Under 10 ns, but over the 7.3 ns HLS allows after its 2.7 ns margin |
| Cycles, MLP layers (784x64, 64x10) | 6,924 and 215 |
| Cycles, CNN dense layers (4608x128, 128x10) | 75,375 and 303 |

Resources and timing are synthesis estimates, and the cycle counts assume streams that never stall.

```bash
cd hls/dense
source /package/eda/xilinx/Vitis/2023.2/settings64.sh
vitis-run --mode hls --csim --config hls_config.cfg --work_dir build
v++ -c --mode hls --config hls_config.cfg --work_dir build
vitis-run --mode hls --cosim --config hls_config.cfg --work_dir build
vitis-run --mode hls --package --config hls_config.cfg --work_dir build
```

### LANES sweep (17 December 2026)

[hls/dense/sweep_lanes.sh](../hls/dense/sweep_lanes.sh) runs C simulation and C synthesis for LANES = 1, 2, 4, 8, 16 and 32, each in `hls/dense/sweep/L<n>/` (not tracked by git), and writes [results/hls/lanes_sweep.md](../results/hls/lanes_sweep.md) and `.csv`. `LANES` defaults to 8 in [mac_dense.h](../hls/dense/mac_dense.h) and can be set with `-DLANES=n`; the lane sum width follows it (16 + log2(LANES) bits, 19 for 8), and the testbench skips sizes that are not a multiple of LANES (784 for 32). The LANES = 8 row is identical to the default build.

| LANES | C sim | II | Depth | Est. Fmax | DSP | LUT | FF | BRAM18 | Conv 2 call (288x32) | CNN dense 1 (4608x128) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | PASS | 1 | 5 | 119 MHz | 1 | 701 | 388 | 4 | 9,697 | 595,201 |
| 2 | PASS | 1 | 5 | 119 MHz | 2 | 872 | 538 | 4 | 4,945 | 297,985 |
| 4 | PASS | 1 | 6 | 119 MHz | 4 | 923 | 649 | 4 | 2,601 | 149,505 |
| **8** | PASS | 1 | 6 | 120 MHz | 8 | 1,027 | 777 | 4 | 1,413 | 75,201 |
| 16 | PASS | 1 | 6 | 120 MHz | 16 | 1,252 | 1,177 | 4 | 819 | 38,049 |
| 32 | PASS | 1 | 7 | 121 MHz | 32 | 1,709 | 2,003 | 8 | 554 | 19,601 |

Cycles are estimated from the reported II and pipeline depths: `beats + load depth + n_out × (beats + mac depth + 1)`. For LANES = 8 they are within 1.5% of co-simulation (6,819 against 6,924 for 784x64; 75,201 against 75,375 for 4608x128).

- **Parallelism is clean.** II = 1 at every width, DSPs equal LANES, the clock estimate does not change (about 120 MHz), and LUTs grow slowly (701 to 1,709 for 32x the MACs). The only loop-carried dependency is the accumulator, one integer add per cycle, so it does not limit II; the lane products are summed inside the pipeline (depth 5 to 7).
- **More than 8 lanes cannot be fed.** Each lane eats one weight byte per cycle, all from DDR. At 89.9 MHz, 8 lanes need 719 MB/s, which is exactly what the 64-bit DMA delivers. 16 lanes need 1.44 GB/s: a 128-bit DMA, and more than the board's 16-bit DDR3 can supply at its peak (about 1.33 GB/s at 667 MT/s, before refresh and the frame reader). Beyond 8 lanes the kernel is memory-bound.
- **More lanes would not show in the total anyway.** Even if fed, 16 lanes save about 600 cycles per conv 2 call: about 0.4 s of the CNN's 67.5 s (0.6%). Per-call overhead (about 3,800 cycles) and CPU work dominate.
- **Choice:** 8 lanes matches one 64-bit beat to one cycle of MACs, uses 8 of 120 DSPs and 1,027 of 32,600 LUTs, and is the widest the memory system can keep busy.

### Output-position tiling sweep (17 December 2026)

The LANES sweep shows the kernel is fed by one weight byte per lane per cycle, so it cannot go wider. Tiling reuses each weight byte instead: one call takes **P conv patches**, and every weight beat is multiplied against all P of them. P times the MACs per cycle from the same DDR traffic, and P times fewer calls, so P times less of the per-call overhead that the call timers showed dominates.

[hls/dense/mac_tile.cpp](../hls/dense/mac_tile.cpp) is a separate HLS top (`mac_tile`), so the IP on the board is unchanged. Patch 0 uses the full 4,608-input buffer, so dense layers still run with one patch; patches 2 to P use 512-input buffers (conv 2 needs 288). A new AXI4-Lite register, `n_pos`, gives the number of patches in a call (0 is taken as 1). Output order: for each filter, the P sums. [mac_tile_tb.cpp](../hls/dense/mac_tile_tb.cpp) checks conv calls with 1 to P patches, a partial last tile and all dense layers against `kad_dot_int8()`. [sweep_tile.sh](../hls/dense/sweep_tile.sh) runs C simulation and C synthesis for P = 1, 2, 4, 8, 16 and writes [results/hls/tile_sweep.md](../results/hls/tile_sweep.md); [plot_tile.py](../hls/dense/plot_tile.py) draws [results/hls/tile_pareto.png](../results/hls/tile_pareto.png).

| P | C sim | II | DSP | LUT | FF | BRAM18 | Conv 2 call (cycles) | Per output position | Calls per image | Est. accelerator time, 100 images |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | PASS | 1 | 8 | 1,375 | 954 | 4 | 1,509 | 1,509 | 1,254 | 7.8 s (measured: 7.5 s) |
| 2 | PASS | 1 | 16 | 1,799 | 1,276 | 6 | 1,609 | 804 | 628 | 4.0 s |
| **4** | PASS | 1 | 32 | 2,127 | 1,541 | 10 | 1,745 | 436 | 315 | **2.1 s** |
| 8 | PASS | 1 | 64 | 2,810 | 2,005 | 18 | 2,017 | 252 | 159 | 1.1 s |
| 16 | PASS | 1 | 130 | 4,122 | 2,924 | 34 | 2,561 | 160 | 81 | 0.6 s, does not fit (120 DSPs) |

All five have the same estimated clock period, 8.1 ns (about 124 MHz).

![Tiling Pareto plot](../results/hls/tile_pareto.png)

**How the time is estimated.** Kernel cycles per call come from the reported pipeline depths. Each call also pays 4,601 cycles measured on the board: setup 1,559, send input 735, read back 1,547, and DMA start and polling (weights + MACs 1,567 minus the kernel's own 807 for the average call). Calls per image: conv 1 is 676 positions, conv 2 is 576, plus the two dense layers. At P = 1 the estimate is 7.8 s against 7.5 s measured, so the model is about 3% high.

**Reading the trade-off.**
- **Every point is on the Pareto front.** More P always costs more DSPs, LUTs and BRAM, and always saves time. None is dominated, so the choice is set by the budget and by diminishing returns.
- **P = 4 is the knee.** Going from 1 to 4 saves 5.7 s for 24 more DSPs and about 750 LUTs. Going from 4 to 8 saves only 1.0 s more for 32 more DSPs and about 680 LUTs. P = 16 needs 130 DSPs, more than the chip has.
- **Budget in the current design:** 113 DSPs, about 6,450 LUTs and 93 BRAM18 are left for the kernel. P = 4 and P = 8 fit. P = 8 would put the design at about 89% LUT use, where timing at 89.9 MHz is already close, so P = 4 is the safer pick.
- **Effect on the whole CNN.** Estimated: about 61.8 s total compute with P = 4, against 67.5 s now (about 8% less). The calibration (39 s) and the CPU steps are unchanged.
- **P = 1 costs about 350 LUTs more than `mac_dense`.** That is the extra patch buffer and the output loop, which exist even when unused.

### Tiled kernel P = 4 on the board (17 December 2026)

| Step | State |
| --- | --- |
| IP: [hls/dense/tile/hls_config.cfg](../hls/dense/tile/hls_config.cfg) (`TILE=4`), packaged to `hls/dense/tile/build/hls/impl/ip` | Done. C simulation and RTL co-simulation pass (CNN dense 1: 75,624 cycles). Registers as `mac_dense`, plus `n_pos` at 0x20 |
| Block design: [hardware/swap_tile.tcl](../hardware/swap_tile.tcl) replaces `mac_dense_0` with `mac_tile_0`, same connections and address | Tested on a copy of the project: no errors or critical warnings |
| Driver: `ACC_TILE 4` in [kautodiff.c](kann/kautodiff.c). `kad_dense_accel()` takes `n_pos` patches (dense layers pass 1); `kad_conv_accel()` builds up to 4 patches per call and scatters the 4 × 32 sums | Done. Host test against the CPU loops: 0 of 21,632 (conv 1) and 0 of 18,432 (conv 2) outputs differ, 169 and 144 calls |
| Rebuild | Done. Timing met: WNS +0.123 ns, WHS +0.029 ns |
| Board run (CNN) | 100/100, golden check PASS, 0 outputs differ from the CPU |

`ACC_TILE` must match the bitstream: 4 with `mac_tile`, 1 with `mac_dense`. With 4 on the old bitstream, conv calls hang until the DMA wait times out and then fall back to the CPU.

**Results** ([results/cnn/cnn_hls_int8_tile4.txt](../results/cnn/cnn_hls_int8_tile4.txt), timers on in both runs):

| Metric | FP32 CPU @ 100 MHz | `mac_dense` (P = 1) | `mac_tile` (P = 4) | Change | Speedup vs FP32 |
| --- | --- | --- | --- | --- | --- |
| Total compute (incl. calibration) | 338,063 ms | 67,513 ms | **62,405 ms** | −5.1 s (7.6%) | **5.4x** |
| Inference kernels (`kann_apply1`) | 338,063 ms | 28,355 ms | 23,247 ms | 1.22x | 14.5x |
| `conv2d` | 295,268 ms | 22,506 ms | 17,398 ms | 1.29x | 17.0x |
| End to end | 339,501 ms | 69,079 ms | 63,972 ms | | 5.3x |
| INT8 MACs (calls + patches + scatter) | – | 11,748 ms | 6,640 ms | 1.77x | – |
| Accelerator calls | – | 125,400 | 31,500 | 4x fewer | – |
| Time inside the calls | – | 7,546 ms | 3,048 ms | 2.5x | – |

Cycles per call:

| Part | P = 1 | P = 4 | Why it changed |
| --- | --- | --- | --- |
| Setup | 1,559 | 1,955 | Flushes 4 patches instead of 1 |
| Send input | 735 | 781 | 4 patches per DMA transfer, still mostly fixed cost |
| Weights + MACs | 1,567 | 1,917 | Kernel does 4x the MACs per weight beat; about 1,745 cycles of kernel time per conv 2 call |
| Read back | 1,547 | 4,045 | Copies 4 x 32 sums instead of 32; after the invalidate each line is read from DDR (likely cause, not measured separately) |
| Total per call | 5,408 | 8,698 | 1.6x the cost for 4x the work |

- **The estimate held for the total, not the parts.** The model predicted about 61.8 s total and 2.1 s in the calls; the board gave 62.4 s and 3.0 s. It assumed fixed costs per call, but read back grew 2.6x with the 4x larger result.
- **Hardware cost: 24 DSPs, 449 LUTs, 455 FFs and 3 BRAM tiles** over the burst-16 build, against 1,100 LUTs estimated by HLS. Timing margin is unchanged (+0.123 ns).
- **Read back is now the largest part of each call (46.5%).** Invalidating and copying only the `n_out × n_pos` sums that were written, instead of the whole 512-byte buffer, is the next small driver fix.
- The measured points (P = 1 and P = 4) are on the Pareto plot as orange diamonds.

**MLP on the tiled bitstream** ([results/mlp/mlp_hls_int8_tile4.txt](../results/mlp/mlp_hls_int8_tile4.txt)): dense layers send one patch (`n_pos = 1`), so the MLP should behave as on `mac_dense`. It does: 100/100, golden check PASS, no fallback to the CPU.

| MLP, timers on | `mac_dense` | `mac_tile` |
| --- | --- | --- |
| Total compute | 723 ms | 725 ms |
| All accelerator calls (200) | 19 ms | 19 ms |
| Setup, cycles per call | 1,823 | 1,917 |
| Send input | 762 | 776 |
| Weights + MACs | 4,253 | 4,304 |
| Read back | 1,898 | 1,716 |

The differences are within run-to-run noise plus the extra `n_pos` register write and the 1-patch output loop. Tiling has nothing to share in the MLP (each weight is used once per image), so no gain was expected.

## Block design with the accelerator (phase 2, 15 December 2026)

[hardware/add_accel.tcl](../hardware/add_accel.tcl) adds `mac_dense_0`, `axi_dma_0` and `axi_intc_0` to the block design, turns on MicroBlaze interrupts, widens the SmartConnect to 6 slaves and 8 masters, and pins the accelerator at 0x44A10000. [hardware/build_accel.tcl](../hardware/build_accel.tcl) runs implementation to bitstream, fails if WNS is negative, and exports the `.xsa` and `system_bd.tcl`.

The scripts were first tested on a copy of the project, imported as `~/project_1`, and then applied to the real `hardware/soc` project. A first synthesis in `project_1` was killed for lack of memory (8 parallel jobs next to the GUI); a rerun with 2 jobs finished.

| Address | Block |
| --- | --- |
| 0x41E00000 | AXI DMA registers |
| 0x41200000 | Interrupt controller |
| 0x44A10000 | `mac_dense` control (`mac_tile` in the current build) |
| 0x80000000 | DDR, visible to the DMA |

### Timing closure on the real project

| Build | CPU clock | WNS | Result |
| --- | --- | --- | --- |
| `project_1` copy, default directives | 100 MHz | +0.058 ns | Met |
| `hardware/soc`, default directives | 100 MHz | -0.151 ns, 9 endpoints | Failed |
| `hardware/soc`, `ExtraTimingOpt` placement, `Explore` routing, `phys_opt` | 100 MHz | -0.162 ns, 6 endpoints | Failed |
| `hardware/soc`, clock lowered | 89.888 MHz | **+0.157 ns** (WHS +0.010 ns, 0 of 107,707 endpoints failing) | **Met** |
| `hardware/soc`, DMA MM2S burst 16 (HDMI fix, 17 December) | 89.888 MHz | **+0.120 ns** (WHS +0.021 ns, 0 of 107,479 endpoints failing) | **Met** |
| `hardware/soc`, tiled kernel `mac_tile` P = 4 (17 December) | 89.888 MHz | **+0.123 ns** (WHS +0.029 ns, 0 of 110,714 endpoints failing) | **Met**, current bitstream |

- The failures were in the original logic, not in the accelerator: the DDR memory controller calibration (-0.151 ns) in the first run, and the MicroBlaze MMU/TLB paths (-0.162 ns) in the second. At 83% LUT use the placement is crowded, so existing marginal paths tipped over.
- Requesting exactly 90 MHz made the clock wizard move its VCO to 990 MHz, which shifted the DDR clocks to 198 and 330 MHz and the HDMI clocks to 24.75 and 123.75 MHz. That build was not used.
- Requesting 89.888 MHz keeps the VCO at 1000 MHz (divide 11.125). The other outputs stay at 200, 333.333, 25 and 125 MHz.
- The CPU, DMA, accelerator, interrupt controller and other peripherals all run on `clk_out1`, so the whole system is at 89.888 MHz.
- Reports: [results/builds/accel_build_reports_90MHz.txt](../results/builds/accel_build_reports_90MHz.txt) (real project) and [results/builds/accel_build_reports_100MHz_project_1.txt](../results/builds/accel_build_reports_100MHz_project_1.txt).

### Utilization

| Resource | Baseline | With accelerator | DMA burst 16 | Tiled kernel, P = 4 (current) | Available | Used (current) |
| --- | --- | --- | --- | --- | --- | --- |
| Slice LUTs | 20,506 | 27,182 | 27,175 | 27,624 | 32,600 | 84.7% |
| Slice registers | not recorded | 33,126 | 33,076 | 33,531 | 65,200 | 51.4% |
| Block RAM tiles | not recorded | 33.5 | 30.5 | 33.5 | 75 | 44.7% |
| DSPs | 7 | 15 | 15 | 39 | 120 | 32.5% |

Reports: [results/builds/accel_build_reports_90MHz.txt](../results/builds/accel_build_reports_90MHz.txt) (burst 256) and [results/builds/accel_build_reports_90MHz_burst16.txt](../results/builds/accel_build_reports_90MHz_burst16.txt) (burst 16, the HDMI fix) and [results/builds/accel_build_reports_90MHz_tile4.txt](../results/builds/accel_build_reports_90MHz_tile4.txt) (tiled kernel). The shorter bursts also free 3 BRAM tiles: the DMA's MM2S read buffer is sized to hold bursts, so it shrinks with them.

- About 5,400 LUTs remain. The accelerator, DMA, larger SmartConnect and interrupt controller add about 6,700 LUTs, well above the 1,027 LUT HLS estimate for the kernel alone.
- DSPs rose by 8, matching the 8 MAC lanes.
- A faster clock or a wider accelerator is unlikely to fit.
- The log shows CRITICAL WARNINGs from the course `Urbana.xdc` (lines 12, 54, 55: `set_property expects at least one object`). They come from that file, not from these changes. Check that the baseline build log shows the same ones.

### Consequences for the software

- **Baselines must be rerun.** The FP32 and INT8 board results in `results/` were measured at 100 MHz. Compare the accelerator against FP32 and INT8 runs on the 89.888 MHz bitstream.
- The timer reads `XPAR_XTMRCTR_0_CLOCK_FREQUENCY`, so millisecond values follow the new clock once the Vitis platform is regenerated from the new `.xsa`.
- The exported `hardware/soc/system_wrapper.xsa` has no bitstream. Program the board with `hardware/soc/soc.runs/impl_1/system_wrapper.bit` separately.

## Software driver and board results (phase 3, 15 December 2026)

### Driver

`USE_ACCEL` in `mlp.c` and `mnist-cnn.c` (needs `USE_INT8 1`) sets `kad_accel`:

| Value | Behaviour |
| --- | --- |
| 0 | All INT8 MACs on the CPU |
| 1 | Dense (`cmul`) layers on the accelerator; `conv2d` stays on the CPU |
| 2 | As 1, then every accelerator output is checked against the CPU and the CPU value is kept (debug only, timings not valid) |

`kad_dense_accel()` in `kann/kautodiff.c` runs one dense layer:
1. Write the quantized input and the result buffer back from the D-cache, then `mbar(1)`.
2. Write `n_in` and `n_out` to the accelerator and start it.
3. Arm the DMA S2MM channel on the result buffer.
4. Send the input vector on MM2S, wait, then send all weight rows as a second transfer.
5. Wait for S2MM done, invalidate the result buffer and copy the INT32 sums out.

- Weights are written back from the cache once, when they are quantized.
- The registers are written directly at 0x41E00000 (DMA) and 0x44A10000 (accelerator). Completion is polled; the interrupt controller is wired in hardware but not used yet.
- A failed or timed-out transfer falls back to the CPU and is counted in the `[ACCEL]` line.

### Cache flush problem (had to be solved before any result was valid)

The first board run was fast but wrong: 95 of 100 correct and `[CHECK] FAIL` with 5 differences from the golden reference ([results/mlp/mlp_hls_int8_fail.txt](../results/mlp/mlp_hls_int8_fail.txt)). The CPU INT8 path on the same images was 100% correct.

| Step | Finding |
| --- | --- |
| Verify mode (`USE_ACCEL 2`) | 1,063 of 7,400 outputs differed. The 64→10 layer was wrong on every image; the 784→64 layer only on the first call. Wrong values were close to the right ones, so a few input bytes were stale, not a broken stream. |
| Buffer addresses | All 8-byte aligned, so not a DMA alignment problem. |
| `mbar(1)` after the flush | Fixed the first-call error in layer 1, not layer 2. |
| `DCACHE_ON 0` | **0 of 7,400 outputs differed.** Accelerator, DMA and register sequence are correct; the fault is cache coherence. |
| Retry the same call, then retry after `Xil_DCacheFlush()` | Layer 2: still 10 of 10 wrong on a plain retry, 0 wrong after the whole-cache flush. The range flush was not writing the data back. |
| Disassembly of `libxilstandalone.a` | `microblaze_flush_dcache_range` loops while `line < last line`, so it **never writes back the last cache line** of the range. `microblaze_invalidate_dcache_range` loops while `offset > 0`, so it **never invalidates the first line**. |

This explains every symptom. The last 8 bytes of the 64-byte layer-2 input sit in the skipped line, so the DMA read the previous image's values every time. For the 784-byte layer-1 input, the skipped bytes are bottom-right border pixels, which are 0 in almost every image, so only the first call (leftover heap data) was wrong. With the cache off nothing needs writing back, and `Xil_DCacheFlush()` uses a different routine.

**Fix** (in `kautodiff.c`, no BSP change):
- `kad_flush()` asks the BSP to flush one extra line past the data, so the skipped line is never ours. Used for inputs, weights and the result buffer.
- The result buffer is invalidated from one line before it, so the skipped first line is not ours either.
- The result buffer has a spare 16-byte line on each side, so if the BSP is fixed later the extra lines touched hold nothing else.
- `mbar(1)` before starting the DMA is kept.

After the fix, verify mode reports 0 differing outputs with the D-cache on, and the golden check passes for both models.

Anyone using DMA with the Vitis 2023.2 standalone BSP for MicroBlaze (SDT flow) should check this: `Xil_DCacheFlushRange` and `Xil_DCacheInvalidateRange` each miss one line of the range.

### Results

The accelerator runs at 89.888 MHz; the CPU baselines were measured at 100 MHz. Cycle counts remove the clock difference, milliseconds include it. All runs pass the golden check.

**MLP** (dense layers are 98.6% of compute; [results/mlp/mlp_hls_int8_lanes_passing.txt](../results/mlp/mlp_hls_int8_lanes_passing.txt)):

| Metric | FP32 CPU @ 100 MHz | INT8 CPU @ 100 MHz | INT8 accelerator @ 89.9 MHz | Speedup vs FP32 | Speedup vs INT8 CPU |
| --- | --- | --- | --- | --- | --- |
| Total compute (incl. calibration) | 3,077 ms | 2,665 ms | **717 ms** | **4.3x** | 3.7x |
| Inference kernels (`kann_apply1`) | 3,077 ms | 2,220 ms | 228 ms | 13.5x | 9.7x |
| `cmul` | 3,043 ms | 2,188 ms | 196 ms | 15.5x | 11.2x |
| INT8 MACs only | – | 2,027 ms | 18 ms | – | 113x |

After acceleration the CPU-side steps dominate: quantizing the inputs (156 ms) and quantizing the weights once (147 ms) are each larger than the MACs.

**CNN** (dense layers are only 9% of compute):

| Metric | INT8 CPU @ 100 MHz | INT8 accelerator @ 89.9 MHz | Change in cycles | Change in time |
| --- | --- | --- | --- | --- |
| `cmul` | 2,468 M cycles / 24,677 ms | 87 M / 967 ms | 28x fewer | 25.5x faster |
| `conv2d` (CPU) | 24,000 M / 239,996 ms | 23,959 M / 266,551 ms | same | 11% slower |
| Inference kernels | 26,911 M / 269,105 ms | 24,484 M / 272,384 ms | 1.10x fewer | 1.2% slower |
| Total compute | 304,588 ms | 311,560 ms | | 2.3% slower |

- By Amdahl's law, accelerating only `cmul` (9.2% of CNN compute) can give at most 1 / (1 − 0.092) = 1.10x. The cycle count shows exactly that 1.10x.
- Lowering the clock from 100 to 89.9 MHz costs the same 10% on everything left on the CPU, so the wall-clock time is unchanged.
- The CNN needs `conv2d` on the accelerator. Log: [results/cnn/cnn_hls_int8_lanes_passing(no-conv).txt](../results/cnn/).

### `conv2d` on the same accelerator

`kad_conv_accel()` runs a convolution as one dense call per output position: the input patch (kh, kw, ci) is copied into an aligned buffer as `x`, and the filters, already stored in that order, are the weight rows. For the second convolution (32 to 32 channels, 3x3) that is `n_in = 288`, `n_out = 32`, 576 calls per image. No hardware change. The first convolution (1 input channel, 9 values, not a multiple of 8) stayed on the CPU in this run; it was moved later (see below). The indexing was checked on the host against the CPU loops (18,432 of 18,432 outputs equal), and on the board verify mode reports 0 differing outputs.

**CNN** ([results/cnn/cnn_hls_int8_lanes_conv2d.txt](../results/cnn/cnn_hls_int8_lanes_conv2d.txt)):

| Metric | FP32 CPU @ 100 MHz | INT8 CPU @ 100 MHz | Dense only @ 89.9 MHz | Dense + `conv2d` @ 89.9 MHz | Speedup vs FP32 | Speedup vs INT8 CPU |
| --- | --- | --- | --- | --- | --- | --- |
| Total compute (incl. calibration) | 338,063 ms | 304,588 ms | 311,560 ms | **83,081 ms** | **4.1x** | 3.7x |
| Inference kernels (`kann_apply1`) | 338,063 ms | 269,105 ms | 272,384 ms | 43,909 ms | 7.7x | 6.1x |
| `conv2d` | 295,268 ms | 239,996 ms | 266,551 ms | 38,076 ms | 7.8x | 6.3x |
| End to end | 339,501 ms | 305,962 ms | 313,126 ms | 84,647 ms | 4.0x | 3.6x |

Where the 83 s now goes:

| Part | Time | Share |
| --- | --- | --- |
| Calibration (10 images in FP32, plus weight quantization) | 39,171 ms | 47% |
| INT8 MACs: first convolution on the CPU, and the accelerator calls | 27,262 ms | 33% |
| Convert outputs and quantize inputs (CPU) | 11,614 ms | 14% |
| ReLU and max pooling (CPU) | 4,698 ms | 6% |

- An earlier estimate here (first convolution about 8 s, so about 30,000 cycles of driver overhead per call) was wrong. The call timers below measured about 6,500 cycles per call, and the first convolution on the CPU took about 20 s.
- Calibration is now the largest single cost, because it runs the full FP32 network on 10 images.

### Timers inside each accelerator call (17 December 2026)

`ACCEL_TIMERS 1` in [mlp.c](mnist-mlp/src/mlp.c) and [mnist-cnn.c](mnist-cnn/src/mnist-cnn.c) splits every `kad_dense_accel()` call into four parts, using five cycle-counter readings in [kautodiff.c](kann/kautodiff.c):

| Part | What it covers |
| --- | --- |
| Setup | Flush the input and the 512-byte result buffer, `mbar`, write `n_in`, `n_out`, `ap_start`, arm the S2MM channel |
| Send input | MM2S DMA of `x` into the accelerator's BRAM, wait |
| Weights + MACs | MM2S DMA of all weight rows, the MACs, the S2MM write of the sums to DDR, wait for both |
| Read back | Invalidate the result buffer, `memcpy` the sums (the CPU reads them from DDR) |

Outside the timed calls: patch copies and scattering results into output channels (`kad_conv_accel`), quantizing inputs and converting outputs. The timers add about 1% (84,087 ms against 83,081 ms total compute).

Cycles per call:

| Part | MLP, 200 calls | CNN conv 2, 57,800 calls | CNN conv 1 + conv 2, 125,400 calls |
| --- | --- | --- | --- |
| Setup | 1,823 | 1,700 | 1,558 |
| Send input | 762 | 782 | 735 |
| Weights + MACs | 4,253 | 2,330 | 1,566 |
| Read back | 1,898 | 1,703 | 1,547 |
| Total per call | 8,736 | 6,515 | 5,406 |
| All calls | 19 ms | 4,190 ms | 7,544 ms |

- Only "weights + MACs" depends on the layer size. Setup and read back are about 1,500 to 1,900 cycles whatever the layer, because they always flush or invalidate the full 512-byte result buffer.
- In the CNN, about half of each call is cache maintenance, and the accelerator's own work is a minority.

### First convolution on the accelerator (17 December 2026)

The first convolution has 9 values per patch (3x3, one channel), and the accelerator needs `n_in` in multiples of 8. Each patch and each filter row is now padded with zeros to 16; the extra products are 0 and do not change the sums.

| File | Change |
| --- | --- |
| [kann/kautodiff.c](kann/kautodiff.c) | `kad_pad8()`; `kad_int8_weights()` stores conv filters with rows padded to a multiple of 8 (zeros), one copy used by both the CPU loop and the accelerator; `kad_conv_accel()` zeroes the patch padding and sends the padded length; the `n_k % 8` check that kept conv 1 on the CPU is gone |

Conv 1 is 676 calls per image (26 x 26 output positions, `n_in = 16`, `n_out = 32`), so 67,600 more calls. Checked on the host against the CPU loops (21,632 of 21,632 outputs equal for conv 1, 18,432 of 18,432 for conv 2); on the board 0 outputs differ and the golden check passes. Log: [results/cnn/cnn_hls_int8_conv1_conv2_timers.txt](../results/cnn/cnn_hls_int8_conv1_conv2_timers.txt). Both accelerator runs below have the timers on.

| Metric | FP32 CPU @ 100 MHz | INT8 CPU @ 100 MHz | Conv 2 on accel @ 89.9 MHz | Conv 1 + conv 2 on accel @ 89.9 MHz | Speedup vs FP32 | Speedup vs INT8 CPU |
| --- | --- | --- | --- | --- | --- | --- |
| Total compute (incl. calibration) | 338,063 ms | 304,588 ms | 84,087 ms | **67,511 ms** | **5.0x** | 4.5x |
| Inference kernels (`kann_apply1`) | 338,063 ms | 269,105 ms | 44,938 ms | 28,353 ms | 11.9x | 9.5x |
| `conv2d` | 295,268 ms | 239,996 ms | 39,099 ms | 22,504 ms | 13.1x | 10.7x |
| INT8 MACs | – | – | 28,289 ms | 11,746 ms | – | – |
| End to end | 339,501 ms | 305,962 ms | 85,654 ms | 69,078 ms | 4.9x | 4.4x |

- Moving conv 1 saved 16.5 s of INT8 MAC time for 3.4 s more accelerator calls, so conv 1 cost about 20 s on the CPU.
- Of the 11.7 s of INT8 MAC time, 7.5 s is inside the accelerator calls; the other 4.2 s is patch copies, result scatter and loop overhead on the CPU.

Where the 67.5 s now goes:

| Part | Time | Share |
| --- | --- | --- |
| Calibration (10 images in FP32, plus weight quantization) | 39,157 ms | 58% |
| INT8 MACs (7,544 ms of it inside accelerator calls) | 11,746 ms | 17% |
| Quantize inputs and convert outputs (CPU) | 11,562 ms | 17% |
| ReLU and max pooling (CPU) | 4,708 ms | 7% |

### Why the results are not sent straight to the CPU

The accelerator writes its sums to DDR with the S2MM DMA, and the CPU reads them back. The alternative is to stream them into the CPU directly (a MicroBlaze AXI4-Stream link, read with `get` instructions), skipping DDR and the cache invalidate. This is not worth doing, by the measurements above:

- **The most it could save is small.** Read back is 1,547 cycles per call, 2,158 ms in total: 3.2% of total compute (7.6% of the inference kernels). Removing it completely would take total compute from 67.5 s to 65.4 s, 1.03x.
- **It would not remove all of that.** The CPU still has to take the 32 sums one word at a time with a blocking `get`, in a loop at `-O0`, so the real saving is less than 2.2 s.
- **It costs a hardware change.** The MicroBlaze is built without stream links (`C_FSL_LINKS = 0`). Adding one means editing the block design, routing the accelerator's output to the CPU instead of the DMA, and rebuilding at 83% LUT use, where 100 MHz already failed timing and 89.9 MHz meets it by 0.120 ns.
- **A software change gets part of it for free.** Most of read back (and of setup) is cache maintenance on the full 512-byte result buffer. Flushing and invalidating only `n_out × 4` bytes (128 bytes for a convolution call) needs no hardware change. The saving is not measured yet.
- **Larger costs remain elsewhere.** Calibration is 39 s (58%), and quantizing and converting on the CPU is 11.6 s (17%). Each is several times larger than all of read back.

### HDMI blank during CNN inference: DMA bursts starved the frame reader (17 December 2026)

**Symptom.** With `conv2d` on the accelerator, the HDMI output flashed and then went fully blank during CNN inference. It stayed on during calibration and in the CPU-only runs, which use no DMA.

**Cause.** The frame reader (`v_frmbuf_rd_0`) and the DMA's MM2S channel reach DDR through the same SmartConnect, which takes turns one burst at a time. The frame reader asks for 16 beats (128 bytes) per burst; the DMA asked for 256 beats (2 KB). While weights stream, the frame reader got about 1 burst in 17, the video output core's FIFO (1,024 pixels) ran dry, and `v_axi4s_vid_out_0` lost lock. Its `vtg_ce` output drives the timing generator's enable (`v_tc_0/gen_clken`), so losing lock stops HSYNC and VSYNC and the monitor drops the signal. With 125,400 calls back to back the monitor never resynchronized.

**Fix.** MM2S burst size 16 beats, the same as the frame reader, so each gets an equal turn. One setting on `axi_dma_0` (Read Channel, Max Burst Size), in [hardware/fix_hdmi.tcl](../hardware/fix_hdmi.tcl) for the existing design and in [hardware/add_accel.tcl](../hardware/add_accel.tcl) for a rebuild. The S2MM burst was already 16.

**Result.** The screen stays on through inference. Timing still met: WNS +0.120 ns (was +0.157), WHS +0.021 ns. No performance cost, since the accelerator's 8 bytes per cycle is the limit, not the burst length. It also frees 3 BRAM tiles (33.5 to 30.5); see Utilization. Log: [results/cnn/cnn_hls_int8_burst16.txt](../results/cnn/cnn_hls_int8_burst16.txt).

| CNN, conv 1 + conv 2 on the accelerator | Burst 256 | Burst 16 |
| --- | --- | --- |
| Weights + MACs, cycles per call | 1,566 | 1,567 |
| Send input, cycles per call | 735 | 735 |
| All accelerator calls | 7,544 ms | 7,546 ms |
| Total compute | 67,511 ms | 67,513 ms |
| Accuracy, golden check | 100/100, PASS | 100/100, PASS |

This is the "bus contention" the integration goal warns about: the accelerator and the display share one DDR port, and long bursts let one master lock out another. Short bursts make the sharing fair without costing throughput.

### Offline calibration (17 December 2026)

The static scales are constants: one per quantized layer, set by the largest |input| seen on the first 10 images. They depend on the model and the calibration images, never on the image being classified, so recomputing them at every start-up (10 FP32 inferences, 37.4 s of the CNN's 39.2 s "calibration") only cost time. Standard post-training quantization calibrates once, offline, and ships the scales.

| File | Change |
| --- | --- |
| [quant/calib.c](quant/calib.c), [quant/calib.sh](quant/calib.sh) | Host tool: runs the same calibration code (`kad_int8 = 1`, first 10 images, FP32), writes the maxima to `calib_scales.h`, then runs INT8 on all 100 images with them as a check |
| `mnist-mlp/src/calib_scales.h`, `mnist-cnn/src/calib_scales.h` | Generated: `calib_max[]`, the input maxima in evaluation order |
| [kann/kautodiff.c](kann/kautodiff.c) | `kad_q_max[]` is no longer static; `kad_int8_prepare()` quantizes all weights up front, numbered as `kad_eval_marked()` numbers the layers |
| [mlp.c](mnist-mlp/src/mlp.c), [mnist-cnn.c](mnist-cnn/src/mnist-cnn.c) | `CALIB_OFFLINE 1`: copy `calib_max` into `kad_q_max`, quantize the weights, skip the 10 FP32 runs. 0 keeps calibration on the board. Both print the maxima they used (`[INT8] input maxima`) |

| Model | Input maxima (host, offline) | Host INT8 check |
| --- | --- | --- |
| MLP | 1, 8.04757118 | 100/100, predictions equal to the golden reference |
| CNN | 1, 2.70006061, 6.55359411, 12.8779078 | 100/100, predictions equal to the golden reference |

The host and the MicroBlaze both compute in single-precision float, but the host build may sum in a different order, so the maxima can differ in the last bits from what the board computed. The board prints the maxima it uses, and the golden check covers the predictions.

To regenerate after retraining: `software2/quant/calib.sh`.

**Board results** (tiled bitstream, `USE_ACCEL 1`, timers on; [results/cnn/cnn_hls_int8_tile4_offline_calib.txt](../results/cnn/cnn_hls_int8_tile4_offline_calib.txt), [results/mlp/mlp_hls_int8_tile4_offline_calib.txt](../results/mlp/mlp_hls_int8_tile4_offline_calib.txt)). Both pass the golden check with 100/100, and the board printed the same maxima as the host, to all 9 digits.

| Model | Metric | FP32 CPU @ 100 MHz | Calibrated on the board | Calibrated offline | Speedup vs FP32 |
| --- | --- | --- | --- | --- | --- |
| CNN | Calibration / weight quantization | – | 39,158 ms | 1,759 ms (weights only) | – |
| CNN | Total compute | 338,063 ms | 62,405 ms | **24,992 ms** | **13.5x** |
| CNN | Inference kernels (`kann_apply1`) | 338,063 ms | 23,247 ms | 23,233 ms | 14.6x |
| CNN | End to end | 339,501 ms | 63,972 ms | 26,562 ms | 12.8x |
| MLP | Calibration / weight quantization | – | 489 ms | 148 ms (weights only) | – |
| MLP | Total compute | 3,077 ms | 725 ms | **384 ms** | **8.0x** |
| MLP | Inference kernels (`kann_apply1`) | 3,077 ms | 235 ms | 235 ms | 13.1x |
| MLP | End to end | 4,342 ms | 2,098 ms | 1,759 ms | 2.5x |

- The inference itself is unchanged (same scales, same kernels); only the start-up work went away, as estimated (25.0 s and 384 ms predicted).
- The FP32 baseline never paid for calibration, so the earlier INT8 totals understated the speedup.
- The MLP's end-to-end time is now mostly not compute: 1,759 ms against 384 ms of compute. The rest is loading, drawing the 100 digits on the HDMI frame and printing over the UART.
- Where the CNN's 25 s now goes: quantize inputs and convert outputs on the CPU 11.6 s, INT8 MACs 6.7 s (3.0 s inside accelerator calls), ReLU and max pooling 4.7 s, weight quantization 1.8 s. The first three are what the planned fused requantization targets.

### Software fusion of requantization, ReLU and max pooling (17 December 2026)

Between two quantized layers the unfused INT8 path does: INT32 sums → float (convert) → ReLU → max pooling → select (dropout switch) → quantize to INT8 for the next layer. Only the INT8 values are used by the next layer, so a conv2d now writes them directly from its INT32 sums, with the next layer's scale.

| Fused chain (CNN) | Float nodes skipped | Next layer's INT8 input |
| --- | --- | --- |
| conv1 → ReLU → conv2 | ReLU (node 3) | channels-last, 26×26×32, as conv2's patches read it |
| conv2 → ReLU → max2d → select → dense1 | ReLU (6), max2d (7), select (10) | flattened NCHW, 32×12×12 = 4,608, as the cmul reads it |

The MLP has no conv2d, so nothing is fused there (its hidden layer goes through a bias `add` before the ReLU).

**Why the results are the same bit for bit.** Example: the sums in one 2×2 pool window are 50, −20, 310, 7 and `f = scale_in × scale_w` is positive. Unfused: 50f, −20f, 310f, 7f → ReLU → max = 310f → quantize. Fused: max of the integers = 310 → 310f → ReLU → quantize. Multiplying by a positive number and ReLU never change which value is largest, and the float product `310 × f` is the same instruction either way. The next layer's scale is computed with the same expression the next layer uses.

| File | Change |
| --- | --- |
| [kann/kautodiff.c](kann/kautodiff.c) | `kad_fuse`; `kad_int8_prepare()` also plans the fusion: for each conv2d whose only user is a ReLU, follow single users through an optional max2d (no padding) and an optional select that picks the non-dropout input, to the next cmul or conv2d. `kad_fuse_out()` does ReLU, pooling and quantization on the INT32 sums into a buffer the next layer uses as its input; `kad_eval_marked()` skips the planned float nodes |
| [mlp.c](mnist-mlp/src/mlp.c), [mnist-cnn.c](mnist-cnn/src/mnist-cnn.c) | `#define FUSE 1`, set before `kad_int8_prepare()` (now also called after on-board calibration). Prints `[INT8] fusion on: N float nodes skipped` |

The fused work is timed in the existing "convert or requantize outputs (CPU)" timer; the "quantize inputs" timer now only covers conv1's input image. INT8 inference only: calibration (`kad_int8 = 1`) and FP32 run unfused.

**Host check** (gcc, 100 images, fused against unfused INT8, both with the same scales): CNN 0 of 1,000 output values differ bitwise, 4 float nodes skipped, 100/100; MLP 0 of 1,000 differ, 0 nodes skipped, 100/100. `mb-gcc -O0` compiles both apps.

**Board results** (tiled bitstream, offline scales, `FUSE 1`, timers on; [results/cnn/cnn_hls_int8_tile4_fused.txt](../results/cnn/cnn_hls_int8_tile4_fused.txt), [results/mlp/mlp_hls_int8_tile4_fused.txt](../results/mlp/mlp_hls_int8_tile4_fused.txt)). Both pass the golden check with 100/100. The CNN printed "4 float nodes skipped", the MLP "0".

| Model | Metric | FP32 CPU @ 100 MHz | Offline scales, unfused | Offline scales, fused | Speedup vs FP32 |
| --- | --- | --- | --- | --- | --- |
| CNN | Total compute | 338,063 ms | 24,992 ms | **16,556 ms** | **20.4x** |
| CNN | Inference kernels (`kann_apply1`) | 338,063 ms | 23,233 ms | 14,796 ms | 22.8x |
| CNN | End to end | 339,501 ms | 26,562 ms | 18,057 ms | 18.8x |
| MLP | Total compute | 3,077 ms | 384 ms | 388 ms | 7.9x |

Where the CNN's 8.4 s went (inference kernels, 100 images):

| Part | Unfused | Fused | Change |
| --- | --- | --- | --- |
| Quantize inputs (CPU) | 5,427 ms | 181 ms (conv1's input image only) | −5,246 ms |
| Convert outputs / fused ReLU + pool + requantize (CPU) | 6,180 ms | 7,899 ms | +1,719 ms |
| ReLU | 2,546 ms | 7 ms (dense1's ReLU only) | −2,539 ms |
| Max pooling | 2,144 ms | not run | −2,144 ms |
| INT8 MACs | 6,650 ms | 6,492 ms | −158 ms |

- The saving is 8.4 s, below the 13 to 15 s estimated. The estimate assumed the fused pass would cost little more than a ReLU. It does not: the per-value quantization (multiply, `rintf`, clip) did not go away, it moved from the next layer's input into the fused pass. What fusion removed is the extra float passes: writing and re-reading the float maps, ReLU, max pooling, and the separate quantize loop.
- The fused pass costs about 180 cycles per value at `-O0` (7.9 s over about 40,000 values per image). The MicroBlaze has no float-to-integer rounding instruction, so `rintf` is a library call. This step is now 53% of the CNN's compute; the INT8 MACs are 44%.
- The MLP is unchanged (388 against 384 ms, within run-to-run noise), as expected: it has no conv2d to fuse.
- Doing the same step in the accelerator (stage 2) would remove most of the remaining 7.9 s. It would also send back one byte per output instead of four, which shrinks the read back, now 46% of each call.

### Pipelined conv driver with interrupt completion (17 December 2026)

Before: every accelerator call was start, spin on the DMA status register, read back. The CPU did nothing while the accelerator ran (2,698 of about 18,600 cycles per conv tile), and the accelerator did nothing while the CPU built the next patches.

Now, for conv2d (31,300 of the 31,500 CNN calls):

```
CPU:   build tile 1 (A) | start A | build tile 2 (B) | wait | start B | copy out A, build tile 3 (A) | wait | start A ...
Accel:                  |---- A computes ----|              |---- B computes ----|                       |---- ...
```

| Change | How |
| --- | --- |
| Two buffers, A and B | `kad_int8_weights()` makes two copies of each conv layer's buffer, laid out `[patch space \| weights]`. The CPU fills one while the DMA reads the other. Two result buffers likewise |
| One DMA transfer per call | The patches are written so they end where the weights start, so one MM2S transfer sends both. This works with no hardware change because the kernel counts beats and ignores TLAST on its input. Before, the CPU had to wait for the patches before starting the weights |
| Interrupt instead of polling | The DMA's S2MM done interrupt was already wired (`s2mm_introut` → `axi_intc_0` → MicroBlaze). The handler clears the DMA flag, acknowledges the interrupt controller and sets `kad_acc_done`. The CPU waits on that variable, in its cache, instead of reading a bus register in a loop |
| Less work per call | The result buffers are flushed once at start-up, not on every call (the CPU only reads them). The size registers are written only when they change. Results are copied straight from the DMA buffer into place, without the extra `memcpy` |

Dense layers (200 calls) keep two transfers, because x and the weights are in different places, but they also wait on the interrupt.

The BSP's `microblaze_register_handler()` was compiled as C++ (its symbol is mangled), so C code cannot link to it. The driver uses `Xil_ExceptionRegisterHandler(XIL_EXCEPTION_ID_INT, ...)`, which sets the same table entry.

| Switch | Meaning |
| --- | --- |
| `ACCEL_IRQ 1` | Interrupt completion (default). 0 polls the DMA status register; the conv pipeline stays on |

**Timers** (with `ACCEL_TIMERS 1`) are renamed to match: setup (flush input, registers, start), wait for the input DMA (dense only), wait for the results (the CPU stall), read back (invalidate, copy out). New: "accelerator busy (start to done interrupt)", measured from the start in the driver to the interrupt handler, and the stall as a share of it. Building the patches is outside the driver timers, in "int8 MACs".

**Host check.** A register-level model of the DMA, `mac_tile` (TILE 4) and the interrupt controller (scratch test, not in the repo) runs the real driver code with `__MICROBLAZE__` defined:

| Model | Accelerator calls | MM2S transfers | Interrupts | Outputs differing from the CPU |
| --- | --- | --- | --- | --- |
| CNN, `ACCEL_IRQ` 1 / 0 | 31,500 | 31,700 (one per conv call, two per dense) | 31,500 / 0 | 0 of 1,000 / 0 of 1,000 |
| MLP, `ACCEL_IRQ` 1 / 0 | 200 | 400 | 200 / 0 | 0 of 1,000 / 0 of 1,000 |

All buffers sent by DMA are 8-byte aligned (the DMA has no realignment engine). In the model the accelerator finishes instantly, so the overlap itself is only checked on the board. `mb-gcc -O0` compiles both apps; every symbol the driver needs from the BSP exists as a C symbol.

**Expected on the board:** about 1 to 1.5 s less for the CNN (16.6 s now): about 2,700 cycles per call of accelerator time hidden behind patch building, plus the removed flush and `memcpy`, minus the interrupt handler. The ceiling from overlap alone is the 0.94 s the accelerator is busy in total. The MLP changes little.

**Board results** (`ACCEL_IRQ 1`, timers on; [results/cnn/cnn_hls_int8_tile4_pipelined_irq.txt](../results/cnn/cnn_hls_int8_tile4_pipelined_irq.txt), [results/mlp/mlp_hls_int8_tile4_pipelined_irq.txt](../results/mlp/mlp_hls_int8_tile4_pipelined_irq.txt)). Both pass with 100/100, no fallbacks; the interrupt works.

| Model | Metric | FP32 CPU @ 100 MHz | Fused, polled | Fused, pipelined + interrupt | Speedup vs FP32 |
| --- | --- | --- | --- | --- | --- |
| CNN | Total compute | 338,063 ms | 16,556 ms | **16,213 ms** | **20.9x** |
| CNN | Inference kernels (`kann_apply1`) | 338,063 ms | 14,796 ms | 14,450 ms | 23.4x |
| CNN | End to end | 339,501 ms | 18,057 ms | 17,780 ms | 19.1x |
| CNN | int8 MACs (driver + patch building) | – | 6,492 ms | 6,189 ms | – |
| MLP | Total compute | 3,077 ms | 388 ms | 386 ms | 8.0x |

| Overlap (CNN, 31,500 calls) | Value |
| --- | --- |
| Accelerator busy, start to done interrupt | 794 ms, 2,268 cycles per call |
| CPU stalled waiting for it | 204 ms, 582 cycles per call: 25.7% of the busy time |
| Hidden behind CPU work | 74% of the accelerator's time, about 590 ms |
| DMA register reads while waiting | none (the loop reads `kad_acc_done`) |

- **Overlap and interrupt completion work; the gain is small: 0.34 s (2%), below the 1 to 1.5 s estimated.** The accelerator is busy only 794 ms in total, so overlap could hide at most that, and it hid about 590 ms. The other savings did not show up: setup only went from 1,853 to 1,802 cycles per call, so the per-call result-buffer flush was cheap. The interrupt handler's cost is not in any driver timer: it runs in the middle of whatever the CPU is doing, and eats into the saving.
- **The remaining conv stall is probably mostly measurement.** Between starting a call and waiting for it, the CPU copies out the previous tile and builds the next one, about 15,000 cycles, against 2,268 for the accelerator. The 582 cycles are probably mostly the two timer reads around the wait (likely, not measured separately).
- **Dense layers cannot overlap** (MLP: stalled for 85.7% of the busy time). The next layer needs the result, and there is no other CPU work to do meanwhile.
- **Read back is now the largest driver cost: 11,718 cycles per call, 4.1 s.** It now includes copying the 4 × 32 results into the NCHW accumulator array, which used to be outside the timers. Consecutive results land `n_hw × 4` bytes apart (2,304 for conv2), so each of the 128 writes probably touches a different cache line (likely, not measured).

## Accelerator plan

### Where the time goes

Shares reported from the `-O0` board runs:

| Model | Dominant kernel | Share | Best possible speedup | If the kernel is 20x faster |
| --- | --- | --- | --- | --- |
| MLP | `cmul` | 98.9% | 91x | about 16x |
| CNN | `conv2d` | 87% | 7.7x | about 5.8x |

`cmul` is a dot product per output neuron and `conv2d` is a dot product over a sliding window, so one MAC accelerator with two modes can serve both.

### Design direction

- **Arithmetic:** INT8 inputs and weights with static, symmetric, per-tensor scales, and INT32 accumulation.
- **Parallelism:** start with 8 MAC lanes, `PIPELINE II=1`, `UNROLL` and cyclic `ARRAY_PARTITION` by 8.
- **Memory:** dense inputs in BRAM and weights streamed from DDR; line buffers and BRAM weights for convolution. KANN rotates each kernel by 180 degrees, which the hardware must match.
- **Integration:** AXI DMA bursts with AXI4-Stream data and AXI4-Lite control, interrupts instead of polling, cache flush and invalidate around transfers.
- **Order:** dense mode, then convolution mode, then CPU and accelerator overlap.

### Resource budget

Before the accelerator was added (the result with it is in the phase 2 section):

| Resource | Used | Free |
| --- | --- | --- |
| LUT (before the accelerator) | 20,506 of 32,600 (63%) | about 12,000 |
| BRAM36 | 26 of 75 | 49 |
| DSP | 7 of 120 | 113 |

Timing slack at 100 MHz was 0.058 ns before the accelerator. DMA and interconnect also use the free LUTs.

## Open items

- [ ] Rerun FP32 and INT8 baselines at 89.888 MHz.
- [ ] Commit the hardware changes and `results/`.
- [x] Write the MicroBlaze driver and update the Vitis platform from the new `.xsa`.
- [x] Run `conv2d` on the accelerator.
- [x] Save the CNN accelerator log in `results/`.
- [x] Compute the calibration scales offline (`CALIB_OFFLINE`, quant/calib.sh): CNN 25.0 s (13.5x vs FP32), MLP 384 ms (8.0x), both PASS.
- [x] Fuse requantization, ReLU and max pooling in software (`FUSE 1`): bit-exact on the host; CNN 16.6 s (20.4x vs FP32), MLP unchanged, both PASS.
- [ ] Fuse requantization and ReLU into the accelerator's output (stage 2).
- [x] First convolution on the accelerator (pad 9 values to 16).
- [x] Time the parts of each accelerator call (`ACCEL_TIMERS`).
- [x] LANES sweep in HLS (1 to 32): 8 lanes chosen, wider is memory-bound.
- [x] Output-position tiling sweep in HLS (P = 1 to 16), with a Pareto plot: P = 4 is the knee.
- [x] Put the tiled kernel (P = 4) on the board: CNN 62.4 s (was 67.5 s), PASS.
- [x] Rerun the MLP on the tiled bitstream: 725 ms (was 723 ms), PASS.
- [ ] Flush and invalidate only `n_out × 4` bytes of the result buffer per call.
- [ ] Set `ACCEL_TIMERS 0` for the final timings.
- [x] Rebuild the bitstream with 16-beat MM2S bursts: HDMI stays on during CNN inference, no performance cost.
- [x] Decided against sending results straight to the CPU over a stream link: not worth it (at most 3% of total compute, needs a hardware rebuild).
- [x] Use the interrupt instead of polling, and pipeline the conv calls with the CPU (`ACCEL_IRQ`): 74% of accelerator time hidden, CNN 16.2 s (20.9x), both PASS.
- [ ] Remove the retry diagnostics from verify mode.
- [x] Record FP32 and INT8 board timings.
- [ ] Add power-of-two scales to the sweep.
- [ ] Run the sweep on a larger MNIST test set.
- [ ] Record the `DCACHE_ON` 0 and 1 runs to assess memory sensitivity.
- [ ] Measure an `-O2` software baseline before quoting hardware speedup.
- [ ] Confirm whether the project requires MicroBlaze V. This design uses classic MicroBlaze.
- [ ] Move conversion into the accelerator (stage 2), if the stage 1 timings justify it.
- [ ] Update the root [README.md](../README.md), which still refers to `software/`.
