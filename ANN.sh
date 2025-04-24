#!/usr/bin/zsh
#SBATCH --partition=c23ms
#SBATCH -J SHAP
#SBATCH -o Logs/ANN_netsearch_temperature_%J.log
#SBATCH --time=02:00:00
#SBATCH --mem=5G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1



source ~/.bashrc
module load GCCcore/.12.2.0
module load CUDA/11.8.0
#module load CUDA
export CONDA_ROOT=$HOME/miniconda3
source $CONDA_ROOT/etc/profile.d/conda.sh
export PATH="$CONDA_ROOT/bin:$PATH"
conda activate AutoKi
echo "conda enviroment activated"
time python ./src/train.py -m hparams_search=ANN_netsize experiment=ANN
echo "model finished"
