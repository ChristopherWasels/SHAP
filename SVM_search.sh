#!/usr/bin/zsh
### Cluster Partition
#SBATCH --partition=c23ms
#SBATCH -J SVM_hparam
#SBATCH -o Logs/SVM_hparam_search_T_%J.log
 
#SBATCH --time=15:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48

source ~/.bashrc
module load GCCcore/.12.2.0
###module load CUDA/11.8.0
###module load Python/3.10.8

export CONDA_ROOT=$HOME/miniconda3
source $CONDA_ROOT/etc/profile.d/conda.sh
export PATH="$CONDA_ROOT/bin:$PATH"
conda activate AutoKi
echo "conda enviroment activated"

V_X="Velocity Ux (m/s)"  # particle velocity in x direction [m/s]
T="Temperature (K)"  # Total particle temperature [K] 

#target_values=("$V_X" "$T")
target_values=("$T")

svr_kernels=("rbf")

for target in "${target_values[@]}"; do
    for kernel in "${svr_kernels[@]}"; do
        echo "Running target: $target with kernel: $kernel"
        python ./notebooks/svm_hparam.py kernel="'$kernel'" target="'$target'" 
    done
done
wait
echo "model finished"
