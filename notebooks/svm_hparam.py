import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_percentage_error as mape
from sklearn.metrics import root_mean_squared_error as rmse
from sklearn.metrics import r2_score as R2

from sklearn.model_selection import train_test_split
from skopt import BayesSearchCV
from skopt.space import Real
import time
import sys
import rootutils
from omegaconf import DictConfig
import hydra
import pickle
import os
from joblib import dump, load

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
    # train the model
    rand_seed = np.random.randint(0, 10000)
    print(f"Random seed for train_test_split: {rand_seed}")

    log.info(f"Start training {kernel} SVR for {target_variable}")

    if kernel != "rbf":
        raise ValueError(f"Invalid kernel {kernel}. Only 'rbf' kernel is supported for hyperparameter search.")


    particle_data = pd.read_pickle("data/particle_data.pkl")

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

    #svr = SVR(kernel=kernel)

    scaler = StandardScaler()
    scaler.fit(svm_input_train)
    svm_input_train = scaler.transform(svm_input_train)
    svm_input_test = scaler.transform(svm_input_test)
    #regr = make_pipeline(scaler, svr) # Standardize the data before training

    opt = BayesSearchCV(
        estimator=SVR(kernel=kernel),
        search_spaces=
        {
            'C': Real(1e+1, 1e+6, prior='log-uniform'),
            'gamma': Real(1e-4, 1e+1, prior='log-uniform'),
            'epsilon': Real(1e-6, 1e-2, prior='log-uniform'),

        },
        n_iter=150,  # Number of iterations to perform
        cv=5,  # 5-fold cross-validation
        n_jobs=-1,  # Use all available cores
        verbose=0,
        random_state=rand_seed
    )

    start_time = time.time()
    _=opt.fit(svm_input_train, svm_output_train)
    svr_time = (time.time() - start_time)/60 # time in minutes

    log.info(f'Finished training {kernel} SVR for {target_variable}')
    log.info(f'Training score: {opt.score(svm_input_test, svm_output_test)}')
    svm_prediction = opt.predict(svm_input_test)

    r2_score = R2(svm_prediction, svm_output_test)
    rmse_score = rmse(svm_prediction, svm_output_test)
    mape_score = mape(svm_prediction, svm_output_test)
    
    print("Best parameters found: ", opt.best_params_)
    print("Best cross-validation score on traning data: ", opt.best_score_)
    
    return {"SVR": kernel, "Target": target_variable, "R2": r2_score, "RMSE": rmse_score, "MAPE": mape_score, "Time": svr_time},{"Optimizer": opt, "seed": rand_seed,"input_variables": input_variables, "scaler": scaler, "target_variable": target_variable}


@hydra.main(version_base="1.3", config_path="../configs", config_name="svm.yaml")
def main(cfg: DictConfig):
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    valid_kernels = ["rbf"]
    valid_target_variables = [V_X,T]

    if cfg.get("kernel") not in valid_kernels:
        log.error(f"Invalid kernel. Choose from {valid_kernels}")
        sys.exit(1)
    if cfg.get("target") not in valid_target_variables:
        log.error(f"Invalid target variable. Choose from {valid_target_variables}")
        sys.exit(1)


    results, opt_dict= train_svm(cfg)
    log.info(f"""
    Scores for {cfg.get("kernel")} SVR for {cfg.get("target")}:
    R2: {results["R2"]}
    RMSE: {results["RMSE"]}
    MAPE: {results["MAPE"]}
    Training Duration: {results["Time"]} minutes
    """)

    unique_name = time.strftime("%Y%m%d_%H")
    # Save the opt object and rand_seed to a pickle file
    file_name = f"./data/svm_opt_{unique_name}_{cfg.get('target').split(' ')[0]}.pkl"
    with open(file_name, "wb") as f:
        dump(opt_dict, f)

if __name__ == "__main__":
    main()