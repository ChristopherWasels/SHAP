import numpy as np
import pandas as pd
from sklearn.svm import LinearSVR, SVR
from sklearn.linear_model import SGDRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error as mse
from sklearn.metrics import mean_absolute_percentage_error as mape
import time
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

    if kernel == "sgd": # Linear svm using stochastic gradient descent
        svr = SGDRegressor(max_iter=10000, tol=1e-05)
    elif kernel == "linear":
        svr = LinearSVR(random_state=0, tol=1e-05)
    elif kernel == "poly":
        svr = SVR(kernel='poly', C=1.0, degree=3)
    elif kernel == "rbf":
        svr = SVR(kernel='rbf', C=1.0, gamma='scale')
    elif kernel == "sigmoid":
        svr = SVR(kernel='sigmoid',
                  C=1.0,
                  gamma='scale',
                  coef0=0.0)
    else:
        raise ValueError(f"Invalid kernel {kernel}")

    regr = make_pipeline(StandardScaler(), svr) # Standardize the data before training

    particle_data = pd.read_pickle("data/particle_data.pkl")

    input_variables = [DIAMETER, G_P, G_T, PFR, SOD, C_DEPTH, C_RADIUS]
    svm_input = particle_data[input_variables].values  # Convert to NumPy array
    svm_target = particle_data[target_variable].values  # Convert to NumPy array

    start_time = time.time()
    regr.fit(svm_input, svm_target) # Fit  regressor to the data
    svr_time = time.time() - start_time

    log.info(f'Finished training {kernel} SVR for {target_variable}')

    svr_prediction = regr.predict(svm_input)
    r2_score = regr.score(svm_input, svm_target) # compute metrics
    mse_score = mse(svr_prediction, svm_target)
    mape_score = mape(svr_prediction, svm_target)
    
    return {"SVR": kernel, "Target": target_variable, "R2": r2_score, "MSE": mse_score, "MAPE": mape_score, "Time": svr_time}, regr


@hydra.main(version_base="1.3", config_path="../configs", config_name="svm.yaml")
def main(cfg: DictConfig):
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    valid_kernels = ["sgd", "linear", "poly", "rbf", "sigmoid"]
    valid_target_variables = [V_X, V_Y, V_Z, V_TOTAL, T]

    if cfg.get("kernel") not in valid_kernels:
        log.error(f"Invalid kernel. Choose from {valid_kernels}")
        sys.exit(1)
    if cfg.get("target") not in valid_target_variables:
        log.error(f"Invalid target variable. Choose from {valid_target_variables}")
        sys.exit(1)

    #extras(cfg)

    # train the model
    results,_ = train_svm(cfg)

    log.info(f"""
    Scores for {cfg.get("kernel")} SVR for {cfg.get("target")}:
    R2: {results["R2"]}
    MSE: {results["MSE"]}
    MAPE: {results["MAPE"]}
    Training Duration: {results["Time"]}
    """)

if __name__ == "__main__":
    main()