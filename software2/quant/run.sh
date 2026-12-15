#!/bin/sh
# Build the sweep for this host and run it on both trained models.
set -e
cd "$(dirname "$0")"
mkdir -p build
gcc -O2 -Wall -I../kann quant_sweep.c ../kann/kann.c ../kann/kautodiff.c ../kann/kann_data.c \
    -o build/quant_sweep -lm -lz
# The CSV is rewritten on every run: header here, rows from the sweep.
csv=results.csv
echo "model,images,bits,accuracy_pct,differ_from_fp32,mean_abs_err,max_abs_err,conv2d_1_rel_l2_pct,conv2d_2_rel_l2_pct,cmul_1_rel_l2_pct,cmul_2_rel_l2_pct" > $csv
for net in mlp cnn; do
	./build/quant_sweep ../mnist-$net/src/mnist-$net.kan ../ece695r/mnist-test-100.knd $csv $(echo $net | tr a-z A-Z)
	echo
done
echo "Saved $(pwd)/$csv"
