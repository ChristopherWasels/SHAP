
from torch.utils.data import Dataset
import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


class SHAP_dataset(Dataset):
    def __init__(self, particle_data,input_variables,target_variables,scaler_input=None,scaler_target=None):
        self.part_data = particle_data
        self.input = input_variables
        self.target = target_variables
        self.scaler_input = scaler_input
        self.scaler_target = scaler_target
  

        if not isinstance(self.part_data, pd.DataFrame):
            raise TypeError("particle_data must be a pandas DataFrame")
        
        missing_input_cols = [col for col in self.input if col not in self.part_data.columns]
        missing_target_cols = [col for col in self.target if col not in self.part_data.columns]
        
        if missing_input_cols:
            raise ValueError(f"Input variables columns missing in particle_data: {missing_input_cols}")
        if missing_target_cols:
            raise ValueError(f"Target variables columns missing in particle_data: {missing_target_cols}")


    def __len__(self):
        #if self.input ==None or self.target == None:
        #    raise ValueError("Input/Target not initalized")
        return self.part_data.shape[0]
    
    def get_scaler_input(self):
        return self.scaler_input
    
    def get_scaler_target(self):
        return self.scaler_target
    
    def __getitem__(self, idx):
        #print(f'request idx {idx}')
        input = self.part_data[self.input].iloc[idx].values
        input = np.atleast_2d(input) # make sure it is 2D, else if idx is a scaler that input would be only 1D

        if self.scaler_input is not None:
            input = self.scaler_input.transform(input).flatten()
        input = torch.from_numpy(input,).float()

        target = self.part_data[self.target].iloc[idx].values
        target = np.atleast_2d(target)
        if self.scaler_target is not None:
            target = self.scaler_target.transform(target).flatten()
        #print(f'shape before {target.shape}')
        #target = np.atleast_2d(target)
        #print(f'shape after {target.shape}')
    
        target = torch.from_numpy(target).float()
        #print(f'shape after {target.shape}')
        return input, target
