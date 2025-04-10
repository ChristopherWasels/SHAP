import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import time
import rootutils
from omegaconf import DictConfig
import hydra
from shap import KernelExplainer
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
T = "Temperature (K)"  # Total particle temperature [K]
SIM_ID = "ID"  # Simulation ID
G_P = "GasPressure_bar"  # Gas pressure of the Simulation [bar]
G_T = "GasTemperature_K"  # Gas temperature of the Simulation [K]
PFR = "PowderFeedRate_g_per_min"  # Powder feed rate of the Simulation [g/min]
SOD = "StandoffDistance_mm"  # Standoff distance of the Simulation [mm]
C_DEPTH = "CavityDepth_mm"  # Cavity depth of defects in simulation [mm]
C_RADIUS = "CavityRadius_mm"  # Cavity radius of defects in simulation [mm]

@task_wrapper
def calc_shap(cfg: DictConfig):
    with open(os.path.join(cfg["data_dir"],cfg["svm_name"]), "rb") as f:
        opt = load(f) # load the optimization results
    svm = opt["Optimizer"].best_estimator_
    random_seed = opt["seed"]
    target_variable = opt["target_variable"]
    np.random.seed(random_seed)
    print(f' Starting SHAP analysis for {target_variable}')
    print(f' Random seed: {random_seed}')
    particle_data = pd.read_pickle(os.path.join(cfg["data_dir"],"particle_data.pkl"))

    input_variables = opt["input_variables"]
    simulations = particle_data[SIM_ID].unique()

    train_simulations, test_simulations = train_test_split(simulations, test_size=0.2, random_state=random_seed)

    train_data = particle_data[particle_data[SIM_ID].isin(train_simulations)]
    test_data = particle_data[particle_data[SIM_ID].isin(test_simulations)]

    svm_input_train = train_data[input_variables].values
    svm_input_test = test_data[input_variables].values

    scaler = opt["scaler"]
    print(f'Scaler mean: {scaler.mean_}\n Scaler var: {scaler.var_}')
    svm_input_train = scaler.transform(svm_input_train)
    svm_input_test = scaler.transform(svm_input_test)


    #svm_output_test = test_data[target_variable].values
    #svm_output_train = train_data[target_variable].values

    background_train =np.zeros((cfg["sample_per_sim"] * train_simulations.shape[0], len(input_variables)))
    #background_test=np.zeros((cfg["sample_per_sim"] * test_simulations.shape[0], len(input_variables)))
    for idx,sim in enumerate(train_simulations):
        simulation = particle_data[particle_data[SIM_ID]==sim][input_variables] # select a simulation
        simulation.sort_values(by=DIAMETER, inplace=True) # sort them by the diameter, only parameter which varies in the simulation
        sim_array = simulation.values # convert to numpy array
        split= np.array_split(sim_array, cfg["sample_per_sim"],axis=0) # split in cfg["sample_per_sim"] parts
        samples = [np.mean(sim_section, axis=0) for sim_section in split] # compute mean of each part
        samples =np.stack(samples) # stack them together
        samples = scaler.transform(samples) # apply standard scaler
        background_train[idx*cfg["sample_per_sim"]:(idx+1)*cfg["sample_per_sim"]] = samples
    # for idx,sim in enumerate(test_simulations):
    #     simulation = particle_data[particle_data[SIM_ID]==sim][input_variables] # select a simulation
    #     simulation.sort_values(by=DIAMETER, inplace=True) # sort them by the diameter, only parameter which varies in the simulation
    #     sim_array = simulation.values
    #     split= np.array_split(sim_array, cfg["sample_per_sim"],axis=0)
    #     samples = [np.mean(sim_section, axis=0) for sim_section in split] # select every step_size-th row
    #     samples =np.stack(samples)
    #     samples = scaler.transform(samples)             
    #     background_test[idx*cfg["sample_per_sim"]:(idx+1)*cfg["sample_per_sim"]] = samples
    
    start_time = time.time()
    explainer_train = KernelExplainer(svm.predict, background_train, feature_names=input_variables)
    shap_values = explainer_train.shap_values(svm_input_test, silent=True)
    explainer_file = os.path.join(cfg["data_dir"], f"explainer_{time.strftime('%Y%m%d_%H%M%S')}_{target_variable}.pkl")
   
    # Save SHAP values to a file using numpy
    shap_values_file = os.path.join(cfg["data_dir"], f"shap_values_{time.strftime('%Y%m%d_%H%M%S')}_{target_variable}.npy")
    np.save(shap_values_file, shap_values)
    print(f"SHAP values saved to {shap_values_file}")
    with open(explainer_file, "wb") as f:
        dump(explainer_train, f)
    print(f"Explainer saved to {explainer_file}")
    duration = time.time()-start_time
    print(f"Duration of SHAP analysis: {duration}")
    return {"SHAP_values":shap_values, "explainer":explainer_train, "SHAP_time":duration},{}


@hydra.main(version_base="1.3", config_path="../configs", config_name="shap_svm.yaml")
def main(cfg: DictConfig):
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    shap, _ = calc_shap(cfg)
    # unique_name = time.strftime("%Y%m%d_%H")
    # # Save the opt object and rand_seed to a pickle file
    # shap_file_name = f"./data/shap_values_{unique_name}_{cfg.get('target').split(' ')[0]}.pkl"
    # with open(shap_file_name, "wb") as f:
    #     dump({"SHAP_values": shap["SHAP_values"], "SHAP_time": shap["SHAP_time"]}, f)

    # # Save the explainer separately
    # explainer_file_name = f"./data/explainer_{unique_name}_{cfg.get('target').split(' ')[0]}.pkl"
    # with open(explainer_file_name, "wb") as f:
    #     dump(shap["explainer"], f)

if __name__ == "__main__":
    main()