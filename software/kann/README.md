# KANN

The neural network library the MNIST projects are built on, from the course
release archive. Both applications symlink these files, so an optimization
made here is picked up by both the MLP and the CNN the next time each builds.

| file | state |
| --- | --- |
| `kann.c`, `kann.h` | unmodified |
| `kautodiff.c`, `kautodiff.h` | unmodified |
| `kann_data.c`, `kann_data.h` | one addition, marked `ECE695R`: `kann_data_read_fp()`, which is the body of `kann_data_read()` split out so the test set can be read from a stream instead of a named file. The parsing is unchanged, and `kann_data_read()` still works for host builds. |

This is where the time goes. Both models funnel nearly all of their
arithmetic through `kad_sdot()` and `kad_saxpy_inlined()` in `kautodiff.c`,
measured at roughly 55-60 cycles per multiply-accumulate on this board.

Everything specific to running on the board lives in `../ece695r` instead.
