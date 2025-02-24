#!/bin/bash
# Schedule execution of many runs
# Run from root folder with: bash scripts/schedule.sh

# Define target values
target_values=("Velocity Ux (m/s)" "Velocity Uy (m/s)" "Velocity Uz (m/s)" "Total velocity (m/s)" "Temperature (K)")

# Define SVR kernels
svr_kernels=("linear" "sgd")

# Loop through target values
for target in "${target_values[@]}"; do
    for kernel in "${svr_kernels[@]}"; do
        echo "Running target: $target with kernel: $kernel"
        python ./notebooks/train_svm.py --target "$target" --kernel "$kernel"
    done
done