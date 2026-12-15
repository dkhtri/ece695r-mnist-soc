# MNIST on MicroBlaze: profiling, quantization and accelerator plan

This file records the changes made to the baseline MLP and CNN inference code, what was measured, and what is still open. Work dates from 14 December 2026.

## Status

| Item | State |
| --- | --- |
| Per-kernel cycle profiling on the board | Implemented |
| Golden-reference self-check | Implemented |
| D-cache on/off experiment | Switch implemented, comparison not recorded here |
| Precision sweep (inference only) | Done on the host, results below |
| INT8 integer kernels with static scales (stage 1) | Implemented, board timings not recorded here |
| Conversion inside the accelerator (stage 2) | Not started, needs the accelerator |
| HLS dense kernel (phase 1) | Passes C simulation and RTL co-simulation |
| Block design with DMA and accelerator | Built on `hardware/soc` with timing met at 89.888 MHz |
| Software driver for the accelerator | Written (polling), compiles, not yet run on the board |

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

## Block design with the accelerator (phase 2, 15 December 2026)

[hardware/add_accel.tcl](../hardware/add_accel.tcl) adds `mac_dense_0`, `axi_dma_0` and `axi_intc_0` to the block design, turns on MicroBlaze interrupts, widens the SmartConnect to 6 slaves and 8 masters, and pins the accelerator at 0x44A10000. [hardware/build_accel.tcl](../hardware/build_accel.tcl) runs implementation to bitstream, fails if WNS is negative, and exports the `.xsa` and `system_bd.tcl`.

The scripts were first tested on a copy of the project, imported as `~/project_1`, and then applied to the real `hardware/soc` project. A first synthesis in `project_1` was killed for lack of memory (8 parallel jobs next to the GUI); a rerun with 2 jobs finished.

| Address | Block |
| --- | --- |
| 0x41E00000 | AXI DMA registers |
| 0x41200000 | Interrupt controller |
| 0x44A10000 | `mac_dense` control |
| 0x80000000 | DDR, visible to the DMA |

### Timing closure on the real project

| Build | CPU clock | WNS | Result |
| --- | --- | --- | --- |
| `project_1` copy, default directives | 100 MHz | +0.058 ns | Met |
| `hardware/soc`, default directives | 100 MHz | -0.151 ns, 9 endpoints | Failed |
| `hardware/soc`, `ExtraTimingOpt` placement, `Explore` routing, `phys_opt` | 100 MHz | -0.162 ns, 6 endpoints | Failed |
| `hardware/soc`, clock lowered | 89.888 MHz | **+0.157 ns** (WHS +0.010 ns, 0 of 107,707 endpoints failing) | **Met** |

- The failures were in the original logic, not in the accelerator: the DDR memory controller calibration (-0.151 ns) in the first run, and the MicroBlaze MMU/TLB paths (-0.162 ns) in the second. At 83% LUT use the placement is crowded, so existing marginal paths tipped over.
- Requesting exactly 90 MHz made the clock wizard move its VCO to 990 MHz, which shifted the DDR clocks to 198 and 330 MHz and the HDMI clocks to 24.75 and 123.75 MHz. That build was not used.
- Requesting 89.888 MHz keeps the VCO at 1000 MHz (divide 11.125). The other outputs stay at 200, 333.333, 25 and 125 MHz.
- The CPU, DMA, accelerator, interrupt controller and other peripherals all run on `clk_out1`, so the whole system is at 89.888 MHz.
- Reports: [results/accel_build_reports_90MHz.txt](../results/accel_build_reports_90MHz.txt) (real project) and [results/accel_build_reports_100MHz_project_1.txt](../results/accel_build_reports_100MHz_project_1.txt).

### Utilization

| Resource | Baseline | With accelerator | Available | Used |
| --- | --- | --- | --- | --- |
| Slice LUTs | 20,506 | 27,182 | 32,600 | 83.4% |
| Slice registers | not recorded | 33,139 (`project_1`) | 65,200 | 50.8% |
| Block RAM tiles | not recorded | 33.5 | 75 | 44.7% |
| DSPs | 7 | 15 | 120 | 12.5% |

- About 5,400 LUTs remain. The accelerator, DMA, larger SmartConnect and interrupt controller add about 6,700 LUTs, well above the 1,027 LUT HLS estimate for the kernel alone.
- DSPs rose by 8, matching the 8 MAC lanes.
- A faster clock or a wider accelerator is unlikely to fit.
- The log shows CRITICAL WARNINGs from the course `Urbana.xdc` (lines 12, 54, 55: `set_property expects at least one object`). They come from that file, not from these changes. Check that the baseline build log shows the same ones.

### Consequences for the software

- **Baselines must be rerun.** The FP32 and INT8 board results in `results/` were measured at 100 MHz. Compare the accelerator against FP32 and INT8 runs on the 89.888 MHz bitstream.
- The timer reads `XPAR_XTMRCTR_0_CLOCK_FREQUENCY`, so millisecond values follow the new clock once the Vitis platform is regenerated from the new `.xsa`.
- The exported `hardware/soc/system_wrapper.xsa` has no bitstream. Program the board with `hardware/soc/soc.runs/impl_1/system_wrapper.bit` separately.

## Software driver (phase 3, 15 December 2026)

`USE_ACCEL` in `mlp.c` and `mnist-cnn.c` (default 0, needs `USE_INT8 1`) sets `kad_accel`. When it is on, `kad_forward_int8()` in `kann/kautodiff.c` sends each `cmul` (dense) layer to the accelerator through `kad_dense_accel()`. `conv2d` still runs on the CPU.

Per dense layer:
1. Flush the quantized input from the D-cache, and flush the result buffer.
2. Write `n_in` and `n_out` to the accelerator and start it.
3. Arm the DMA S2MM channel on an aligned 128-word result buffer.
4. Send the input vector on MM2S, wait, then send all weight rows as a second transfer.
5. Wait for S2MM done, invalidate the result buffer and copy the INT32 sums out.

- Weights are flushed from the cache once, when they are quantized.
- The code writes the DMA and accelerator registers directly, at 0x41E00000 and 0x44A10000, so it doesn't depend on the regenerated BSP's `xparameters.h` names. Completion is polled. The interrupt controller is wired in hardware but not used yet.
- If a transfer fails or times out, that layer falls back to the CPU and `kad_accel_fail` counts it. The `[ACCEL]` line prints the count, so a silent fallback is visible. The golden check still checks the outputs.
- Compiled with `mb-gcc` (only the existing warnings). Not yet run on the board.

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
- [ ] Write the MicroBlaze driver (cache flush and invalidate, DMA, interrupt) and update the Vitis platform from the new `.xsa`.
- [ ] Record FP32 and INT8 board timings.
- [ ] Add power-of-two scales to the sweep.
- [ ] Run the sweep on a larger MNIST test set.
- [ ] Record the `DCACHE_ON` 0 and 1 runs to assess memory sensitivity.
- [ ] Measure an `-O2` software baseline before quoting hardware speedup.
- [ ] Confirm whether the project requires MicroBlaze V. This design uses classic MicroBlaze.
- [ ] Move conversion into the accelerator (stage 2), if the stage 1 timings justify it.
- [ ] Update the root [README.md](../README.md), which still refers to `software/`.
