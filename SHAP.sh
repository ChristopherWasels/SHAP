#!/usr/bin/zsh
### Cluster Partition
#SBATCH --partition=c23ms
#SBATCH -J SHAP
#SBATCH -o Logs/SHAP_Computation_%J.log
 
#SBATCH --time=15:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1

source ~/.bashrc
module load GCCcore/.12.2.0

export CONDA_ROOT=$HOME/miniconda3
source $CONDA_ROOT/etc/profile.d/conda.sh
export PATH="$CONDA_ROOT/bin:$PATH"
conda activate AutoKi
echo "conda enviroment activated"
python ./src/SHAP_SVM.py
echo "finished computing SHAP values. Great Fun"
