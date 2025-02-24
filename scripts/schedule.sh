#!/bin/bash
# Schedule execution of many runs
# Run from root folder with: bash scripts/schedule.sh

V_X="Velocity Ux (m/s)"  # particle velocity in x direction [m/s]
V_Y="Velocity Uy (m/s)"  # particle velocity in y direction [m/s]
V_Z="Velocity Uz (m/s)"  # particle velocity in z direction [m/s]
V_TOTAL="Total velocity (m/s)"  # total particle velocity [m/s]
T="Temperature (K)"  # Total particle temperature [K] 

target_values=("$V_X" "$V_Y" "$V_Z" "$V_TOTAL" "$T")
svr_kernels=("linear" "sgd")

for target in "${target_values[@]}"; do
    for kernel in "${svr_kernels[@]}"; do
        echo "Running target: $target with kernel: $kernel"
        python notebooks/train_svm.py --target "$target" --kernel "$kernel"
    done
done
