<div align="center">

# SHAP Values

</div>

<br>

## 📌  Introduction

This repository includes the codebase for the project Simulation CGS + AI + SHAP Values.

The [Lightning-Hydra-Template](https://github.com/ashleve/lightning-hydra-template) is used to structure the codebase. 

## 🚀  Quickstart

```bash
# clone project
git clone https://git.rwth-aachen.de/wasels.chr/SHAP.git
cd lightning-hydra-template

# [OPTIONAL] create conda environment
conda create -n myenv python=3.9
conda activate myenv

# install pytorch according to instructions
# https://pytorch.org/get-started/

# install requirements
pip install -r requirements.txt
```

## Data
The simulation data is stored in the folder [data/particle_data](data/particle_data). For training the models the CSV files and the Excel file are combined to a pandas data frame. The whole dataset is stored in [particle_data.pkl](data/particle_data.pkl) and a smaller dataset where 1000 samples are randomly selected  is stored in [particle_data_small.pkl](data/particle_data_small.pkl). 
These datasets are created with the notebook [Create_Trainingsdata](notebooks/Create_Trainingsdata.ipynb).
<br>
The figures used in the presentation can be found in the figures folder.

## SVM
The SVMs are trained using the Python script [train_svm.py](src/train_svm.py), which uses the configuration file [svm.yaml](configs/svm.yaml). To train an SVM execute the following command:
```bash
# activate the env
conda activate myenv

# Go to the root repository
cd lightning-hydra-template


# run the script
python src/train_svm.py
```
Two trained SVMs for Temperature and Velocity U are stored in [data](data/).
To evaluate the performance of an SVM. Use the notebook [eval_SVM.ipynb](notebooks/eval_SVM.ipynb)

## ANN
The feedforward neural network is trained using the hydra lightning template. The code consists of two main parts. One is the dataloader, which provides the data during training. It can be found here [datamodule](src/data/SHAP_datamodule.py). The corresponding configuration file is [here](configs/data/SHAP.yaml). The other one is the neural network, which can be found here [SHAP_module](src/models/SHAP_module.py). The corresponding configuration file is [here](configs/model/ANN.yaml). Alternatively, both can be configured in an [experiment](configs/experiment/ANN.yaml) which overwrites the other configuration files. To train the ANN, run the  following commands: 
```bash
# activate the env
conda activate myenv

# Go to the root repository
cd lightning-hydra-template


# run the script
python ./src/train.py -m  experiment=ANN
```
The ANN can be evaluated using the notebook [eval_ANN.ipynb](notebooks/eval_ANN.ipynb). The logs are stored in the [logs](logs/) folder. The logs can evaluated using [tensorboard](https://www.tensorflow.org/tensorboard/get_started)
## Hyperparameter Tuning
Hyperparameter tuning for the  SVM is done with Bayesian Optimization. For the SVM execute the script using the Python script [svm_hparam.py](src/svm_hparam.py), which uses the configuration file [svm_hparam.yaml](configs/svm_hparam.yaml). To run the hyperparameter optimization, run the following command:
```bash
# activate the env
conda activate myenv

# Go to the root repository
cd lightning-hydra-template


# run the script
python src/svm_hparam.py
```
The Hyperparameter tuning for the ANN utilizes the lightning hydra framework. The search can configured in the file [ANN_netsize.yaml](configs/hparams_search/ANN_netsize.yaml).
To run the hyperparameter optimization, run the following command:
```bash
# activate the env
conda activate myenv

# Go to the root repository
cd lightning-hydra-template


# run the script
python ./src/train.py -m hparams_search=ANN_netsize experiment=ANN
```
## SHAP Computation
SHAP (Shapley Additive explanations) values are a method to explain the output of machine learning models by attributing the contribution of each feature to the prediction. They provide insights into how individual features influence the model's decisions, making the model's behavior more interpretable.

For the SHAP computation, the [Kernel Explainer](https://shap.readthedocs.io/en/latest/generated/shap.KernelExplainer.html) is used. From each simulation, a certain number of samples are used as background data. The source code is located in [SHAP_SVM.py](src/SHAP_SVM.py) and uses the configuration file [shap_svm](configs/shap_svm.yaml). To start the SHAP computation:
```bash
# activate the env
conda activate myenv

# Go to the root repository
cd lightning-hydra-template


# run the script
python ./src/SHAP_SVM.py
```
The results of the SHAP analysis can be evaluated in the notebook [eval_SHAP.ipynb](notebooks/eval_SHAP.ipynb).

## RWTH Cluster
The bash scripts ANN.sh, SVM_search.sh, and SHAP.sh that were used to run the code on the [HPC Cluster](https://help.itc.rwth-aachen.de/service/rhr4fjjutttf/) are included. They will not work out of the box and have to be configured accordingly.

