#!/bin/sh
# Offline calibration for both models: writes mnist-mlp/src/calib_scales.h and
# mnist-cnn/src/calib_scales.h, which the board programs use when CALIB_OFFLINE is 1.
# Same images as the board used (the first 10 of mnist-test-100.knd).
set -e
cd "$(dirname "$0")"
mkdir -p build
gcc -O2 -Wall -I../kann calib.c ../kann/kann.c ../kann/kautodiff.c ../kann/kann_data.c \
    -o build/calib -lm -lz
for net in mlp cnn; do
	./build/calib ../mnist-$net/src/mnist-$net.kan ../ece695r/mnist-test-100.knd 10 ../mnist-$net/src/calib_scales.h
	echo
done
