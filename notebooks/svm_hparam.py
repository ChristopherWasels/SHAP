import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_percentage_error as mape
from sklearn.metrics import root_mean_squared_error as rmse

from sklearn.model_selection import train_test_split
from skopt import BayesSearchCV
from skopt.space import Real
import time
import sys
import rootutils
from omegaconf import DictConfig
import hydra
import pickle

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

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

    if kernel != "rbf":
        raise ValueError(f"Invalid kernel {kernel}. Only 'rbf' kernel is supported for hyperparameter search.")

    svr = SVR(kernel=kernel)

    regr = make_pipeline(StandardScaler(), svr) # Standardize the data before training

    particle_data = pd.read_pickle("data/particle_data.pkl")

    input_variables = [DIAMETER, G_P, G_T, PFR, SOD, C_DEPTH, C_RADIUS]
    svm_input = particle_data[input_variables].values  # Convert to NumPy array
    svm_target = particle_data[target_variable].values  # Convert to NumPy array

    X_train, X_test, y_train, y_test = train_test_split(svm_input, svm_target, test_size=0.2, random_state=42)

    param_space = {
        'svr__C': Real(1e-6, 1e+6, prior='log-uniform'),
        'svr__gamma': Real(1e-6, 1e+1, prior='log-uniform'),
        'svr__epsilon': Real(1e-6, 1e+1, prior='log-uniform')
    }

    opt = BayesSearchCV(
        estimator=regr,
        search_spaces=param_space,
        n_iter=50,  # Number of iterations to perform
        cv=5,  # 5-fold cross-validation
        n_jobs=-1,  # Use all available cores
        verbose=0,
        random_state=42
    )

    start_time = time.time()
    opt.fit(X_train, y_train)
    svr_time = time.time() - start_time

    log.info(f'Finished training {kernel} SVR for {target_variable}')

    svr_prediction = opt.predict(X_test)
    r2_score = opt.best_score_
    rmse_score = rmse(svr_prediction, y_test)
    mape_score = mape(svr_prediction, y_test)
    print("Best parameters found: ", opt.best_params_)
    print("Best cross-validation score: ", opt.best_score_)
    
    return {"SVR": kernel, "Target": target_variable, "R2": r2_score, "RMSE": rmse_score, "MAPE": mape_score, "Time": svr_time}, opt


@hydra.main(version_base="1.3", config_path="../configs", config_name="svm.yaml")
def main(cfg: DictConfig):
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    valid_kernels = ["rbf"]
    valid_target_variables = [V_X, V_Y, V_Z, V_TOTAL, T]

    if cfg.get("kernel") not in valid_kernels:
        log.error(f"Invalid kernel. Choose from {valid_kernels}")
        sys.exit(1)
    if cfg.get("target") not in valid_target_variables:
        log.error(f"Invalid target variable. Choose from {valid_target_variables}")
        sys.exit(1)

    # train the model
    results, opt = train_svm(cfg)
    log.info(f"""
    Scores for {cfg.get("kernel")} SVR for {cfg.get("target")}:
    R2: {results["R2"]}
    RMSE: {results["RMSE"]}
    MAPE: {results["MAPE"]}
    Training Duration: {results["Time"]}
    """)

    log.info(f"Best parameters found: {opt.best_params_}")
    log.info(f"Best cross-validation score: {opt.best_score_}")

    # Save the opt object to a pickle file
    with open("./svm_opt.pkl", "wb") as f:
        pickle.dump(opt, f)

if __name__ == "__main__":
    main()