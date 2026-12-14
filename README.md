# MNIST inference on a MicroBlaze SoC

MLP and CNN inference on MNIST, running bare-metal on a MicroBlaze soft processor, with test results drawn over HDMI.

- **Part:** `xc7s50csga324-1` (Spartan-7)
- **Tools:** Vivado and Vitis 2023.2

## Layout

| Path | Contents |
| --- | --- |
| `hardware/src/bd/system/` | Vivado block design (`system.bd`), IP configurations and MIG project files |
| `hardware/src/imports/hdl/` | Top-level HDL wrapper |
| `hardware/export/` | Prebuilt bitstream (`system_wrapper.bit`) and hardware handoff (`system_wrapper.xsa`) |
| `software/mnist-mlp/` | MLP host application |
| `software/mnist-cnn/` | CNN host application |
| `software/hdmi/` | HDMI framebuffer test pattern |
| `software/ece695r/` | Timer, video and evaluation support code, and the 100-image test set |
| `software/kann/` | [KANN](software/kann/README.md) neural network library (MIT license) |
| `software/results.txt` | Recorded cycle counts for a baseline and an INT8 run |

The application folders use symlinks to `ece695r/` and `kann/`, so clone on a filesystem that supports them.

## Building the software

1. In Vitis 2023.2, create a platform from `hardware/export/system_wrapper.xsa` (standalone, `microblaze_0`).
2. Create an empty application for that platform.
3. Copy the contents of one application's `src/` folder into it, replacing symlinks with the files they point to (`cp -rL`).
4. Build. The linker script embeds the model (`.kan`) and test set (`.knd`) in the executable.
5. Program the FPGA with `hardware/export/system_wrapper.bit`, then run the ELF.

For the MLP, set `QUANT_BITS` in `software/mnist-mlp/src/mlp.c` (0 for FP32, 2 to 8 for integer).

## Hardware dependencies not in this repository

Rebuilding the bitstream also needs:

- The `realdigital.org:realdigital:hdmi_tx:1.1` IP
- The board constraints file `Urbana.xdc`

The prebuilt files in `hardware/export/` can be used without either.
