import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error as mse
import time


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

Particle_columns = [DIAMETER, V_X, V_Y, V_Z, V_TOTAL, T]  # All columns that are present in the particle data csv files
Sim_columns = [SIM_ID, G_P, G_T, PFR, SOD, C_DEPTH, C_RADIUS]  # All columns that are used form the process parameter file for the simulations
Data_columns = Particle_columns + Sim_columns  # All columns that will be used for the ML model

def main():
    particle_data = pd.read_pickle("data/particle_data.pkl")
    print("data loaded")
    svr_rbf = SVR(kernel="rbf", C=100, gamma=0.1, epsilon=0.1)
    svr_lin = SVR(kernel="linear", C=100, gamma="auto")
    svr_poly = SVR(kernel="poly", C=100, gamma="auto", degree=3, epsilon=0.1, coef0=1)
    
    input_variables = [DIAMETER, G_P, G_T, PFR, SOD, C_DEPTH, C_RADIUS]
    target_variables = [V_X, V_Y, V_Z, V_TOTAL, T]
    
    svm_input = particle_data[input_variables]
    result_df = pd.DataFrame(columns=["SVR", "Target", "R2", "MSE", "Time"])
    
    for target in target_variables:
        print(f'Fitting SVR for {target}')
        svm_target = particle_data[target]
        
        start_time = time.time()
        svr_rbf.fit(svm_input, svm_target)
        rbf_time = time.time() - start_time
        
        start_time = time.time()
        svr_lin.fit(svm_input, svm_target)
        lin_time = time.time() - start_time
        
        start_time = time.time()
        svr_poly.fit(svm_input, svm_target)
        poly_time = time.time() - start_time
        
        result_df = result_df.append({"SVR": "RBF", "Target": target, "R2": svr_rbf.score(svm_input, svm_target), "MSE": mse(svr_rbf.predict(svm_input), svm_target), "Time": rbf_time}, ignore_index=True)
        result_df = result_df.append({"SVR": "Linear", "Target": target, "R2": svr_lin.score(svm_input, svm_target), "MSE": mse(svr_lin.predict(svm_input), svm_target), "Time": lin_time}, ignore_index=True)
        result_df = result_df.append({"SVR": "Poly", "Target": target, "R2": svr_poly.score(svm_input, svm_target), "MSE": mse(svr_poly.predict(svm_input), svm_target), "Time": poly_time}, ignore_index=True)
    
    result_df.to_pickle("data/svr_results.pkl")
    print(result_df)

if __name__ == "__main__":
    main()