import numpy as np
import pandas as pd
from sklearn.svm import SVR
from joblib import dump
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error as rmse
from sklearn.metrics import mean_absolute_percentage_error as mape
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score as R2
from sklearn.pipeline import Pipeline
import time
import os
import sys
import rootutils
from omegaconf import DictConfig
import hydra


rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
# ------------------------------------------------------------------------------------ #
# the setup_root above is equivalent to:
# - adding project root dir to PYTHONPATH
#       (so you don't need to force user to install project as a package)
#       (necessary before importing any local modules e.g. `from src import utils`)
# - setting up PROJECT_ROOT environment variable
#       (which is used as a base for paths in "configs/paths/default.yaml")
#       (this way all filepaths are the same no matter where you run the code)
# - loading environment variables from ".env" in root dir
#
# you can remove it if you:
# 1. either install project as a package or move entry files to project root dir
# 2. set `root_dir` to "." in "configs/paths/default.yaml"
#
# more info: https://github.com/ashleve/rootutils
# ------------------------------------------------------------------------------------ #


from src.utils import (
    RankedLogger,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)


# Init Abbreviations for the columns in the sim data
DIAMETER = "Particle diameters (um)"  # Particle diameter []
V_X = "Velocity Ux (m/s)"  # particle velocity in x direction [m/s]
V_Y = "Velocity Uy (m/s)"  # particle velocity in y direction [m/s]
V_Z = "Velocity Uz (m/s)"  # particle velocity in z direction [m/s]
V_TOTAL = "Total velocity (m/s)"  # total particle velocity [m/s]
T = "Temperature (K)"  # Total particle temperature [K]
SIM_ID = "ID"  # Simulation ID
G_P = "GasPressure_bar"  # Gas pressure of the Simulation [bar]
G_T = "GasTemperature_K"  # Gas temperature of the Simulation [K]
PFR = "PowderFeedRate_g_per_min"  # Powder feed rate of the Simulation [g/min]
SOD = "StandoffDistance_mm"  # Standoff distance of the Simulation [mm]
C_DEPTH = "CavityDepth_mm"  # Cavity depth of defects in simulation [mm]
C_RADIUS = "CavityRadius_mm"  # Cavity radius of defects in simulation [mm]

@task_wrapper
def train_svm(cfg: DictConfig):

    kernel = cfg.get("kernel") # get kernel from config
    target_variable = cfg.get("target") # which variable to predict

    log.info(f"Start training {kernel} SVR for {target_variable}")

    if kernel == "rbf":
        svr = SVR(kernel='rbf', C=cfg.get("C"), gamma=cfg.get("gamma"), epsilon=cfg.get("epsilon"))
   
    else:
        raise ValueError(f"Invalid kernel {kernel}")

    rand_seed = np.random.randint(0, 10000)
    print(f"Random seed for train_test_split: {rand_seed}")

    log.info(f"Start training {kernel} SVR for {target_variable}")

    if kernel != "rbf":
        raise ValueError(f"Invalid kernel {kernel}. Only 'rbf' kernel is supported for hyperparameter search.")


    particle_data = pd.read_pickle(os.path.join(cfg.get("data_dir"),cfg.get('file'))) # load the particle data

    input_variables = [DIAMETER, G_P, G_T, PFR, SOD, C_DEPTH, C_RADIUS]
    simulations = particle_data[SIM_ID].unique()
    
    train_simulations, test_simulations = train_test_split(simulations, test_size=0.2, random_state=rand_seed)
    train_data = particle_data[particle_data[SIM_ID].isin(train_simulations)]
    test_data = particle_data[particle_data[SIM_ID].isin(test_simulations)]

    svm_input_train = train_data[input_variables].values
    svm_input_test = test_data[input_variables].values
    

    scaler = StandardScaler()
    scaler.fit(svm_input_train)
    print(f'Scaler mean: {scaler.mean_}\nScaler var: {scaler.var_}')
    svm_input_train = scaler.transform(svm_input_train)
    svm_input_test = scaler.transform(svm_input_test)

    
    svm_output_test = test_data[target_variable].values
    svm_output_train = train_data[target_variable].values


    start_time = time.time()
    svr.fit(svm_input_train, svm_output_train) # Fit  regressor to the data
    svr_time = time.time() - start_time
    log.info(f'Finished training {kernel} SVR for {target_variable}')
    log.info(f'Training score: {svr.score(svm_input_test, svm_output_test)}')
    svm_prediction = svr.predict(svm_input_test)

    r2_score = R2(svm_prediction, svm_output_test)
    rmse_score = rmse(svm_prediction, svm_output_test)
    mape_score = mape(svm_prediction, svm_output_test)
    
    return {"SVR": kernel, "Target": target_variable, "R2": r2_score, "RMSE": rmse_score, "MAPE": mape_score, "Time": svr_time},{"SVR": svr, "seed": rand_seed,"input_variables": input_variables, "scaler": scaler, "target_variable": target_variable}


@hydra.main(version_base="1.3", config_path="../configs", config_name="svm.yaml")
def main(cfg: DictConfig):
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    valid_kernels = ["rbf",]
    valid_target_variables = [V_X, T]

    if cfg.get("kernel") not in valid_kernels:
        log.error(f"Invalid kernel. Choose from {valid_kernels}")
        sys.exit(1)
    if cfg.get("target") not in valid_target_variables:
        log.error(f"Invalid target variable. Choose from {valid_target_variables}")
        sys.exit(1)

    #extras(cfg)

    # train the model
    results,opt_dict = train_svm(cfg)
    log.info(f"""
    Scores for {cfg.get("kernel")} SVR for {cfg.get("target")}:
    R2: {results["R2"]}
    RMSE: {results["RMSE"]}
    MAPE: {results["MAPE"]}
    Training Duration: {results["Time"]} seconds
    """)

    unique_name = time.strftime("%Y%m%d_%H")
    # Save the opt object and rand_seed to a pickle file
    file_name = f"./data/SVM_{unique_name}_{cfg.get('target').split(' ')[0]}.pkl"
    with open(file_name, "wb") as f:
        dump(opt_dict, f)

if __name__ == "__main__":
    main()