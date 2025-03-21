from typing import Any, Dict, Optional, Tuple
from src.data.components.SHAP_dataset import SHAP_dataset
import torch
import json
from lightning import LightningDataModule
from torch.utils.data import  DataLoader, Dataset, random_split
import pandas as pd
import os
import numpy as np
from sklearn.preprocessing import StandardScaler



class SHAP_datamodule(LightningDataModule):
    """
    ```python
        def prepare_data(self):
        # Things to do on 1 GPU/TPU (not on every GPU/TPU in DDP).
        # Download data, pre-process, split, save to disk, etc...

        def setup(self, stage):
        # Things to do on every process in DDP.
        # Load data, set variables, etc...

        def train_dataloader(self):
        # return train dataloader

        def val_dataloader(self):
        # return validation dataloader

        def test_dataloader(self):
        # return test dataloader

        def predict_dataloader(self):
        # return predict dataloader

        def teardown(self, stage):
        # Called on every process in DDP.
        # Clean up after fit or test.
    ```

    This allows you to share a full dataset without explaining how to download,
    split, transform and process the data.

    Read the docs:
        https://lightning.ai/docs/pytorch/latest/data/datamodule.html
    """
    
    def __init__(
        self,
        data_file: str,
        input_variables: list,
        target_variables: list,
        data_dir: str = "data/",
        train_val_test_split: Tuple[float,float,float] = (0.8, 0.1, 0.1),
        batch_size: int = 512,
        num_workers: int = 0,
        pin_memory: bool = False,

    ) -> None:
        """Initialize a `SHAP_datamodule`.

        :param data_name: name of the data file to be loaded
        :param input_variables: list of input variable names
        :param target_variables: list of target variable names
        :param data_dir: The data directory. Defaults to `"data/"`.
        :param train_val_test_split: The train, validation and test split. Defaults to `(55_000, 5_000, 10_000)`.
        :param batch_size: The batch size. Defaults to `64`.
        :param num_workers: The number of workers. Defaults to `0`.
        :param pin_memory: Whether to pin memory. Defaults to `False`.
        """
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

        self.data_dir = data_dir
        self.path_to_data = os.path.join(self.data_dir,data_file)
        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        self.scaler_input = StandardScaler()
        self.scaler_target = StandardScaler()

        self.dataset: Optional[Dataset] = None

        self.batch_size_per_device = batch_size

    def prepare_data(self) -> None:
        """Download data if needed. Lightning ensures that `self.prepare_data()` is called only
        within a single process on CPU, so you can safely add your downloading logic within. In
        case of multi-node training, the execution of this hook depends upon
        `self.prepare_data_per_node()`.

        Do not use it to assign state (self.x = y).
        """
        pass

    def setup(self, stage: Optional[str] = None) -> None:
        """Load data. Set variables: `self.data_train`, `self.data_val`, `self.data_test`.

        This method is called by Lightning before `trainer.fit()`, `trainer.validate()`, `trainer.test()`, and
        `trainer.predict()`, so be careful not to execute things like random split twice! Also, it is called after
        `self.prepare_data()` and there is a barrier in between which ensures that all the processes proceed to
        `self.setup()` once the data is prepared and available for use.

        :param stage: The stage to setup. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`. Defaults to ``None``.
        """
        # Divide batch size by the number of devices.
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by the number of devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

       
        # load and split datasets only if not loaded already
        if not self.data_train and not self.data_val and not self.data_test:   
            print(f"Loading data from {self.path_to_data}")
            particle_data = pd.read_pickle(self.path_to_data) # read the particle data
            simulations = particle_data["ID"].unique()
            simulations = np.random.permutation(simulations)

            train_idx = int(self.hparams.train_val_test_split[0] * len(simulations))
            val_idx = train_idx + int(self.hparams.train_val_test_split[1] * len(simulations))
            print(f"Train, Val, Test split: {train_idx}, {val_idx}")

            train_sims,val_sims,test_sims=np.split(simulations,[train_idx,val_idx])
            train_data = particle_data[particle_data["ID"].isin(train_sims)]
            val_data = particle_data[particle_data["ID"].isin(val_sims)]
            test_data = particle_data[particle_data["ID"].isin(test_sims)]
            self.scaler_input.fit(train_data[self.hparams.input_variables].values)
            self.scaler_target.fit(train_data[self.hparams.target_variables].values)

            self.data_train= SHAP_dataset(particle_data=train_data,input_variables=self.hparams.input_variables, target_variables=self.hparams.target_variables,scaler_input=self.scaler_input,scaler_target=self.scaler_target)
            self.data_val= SHAP_dataset(particle_data=val_data,input_variables=self.hparams.input_variables, target_variables=self.hparams.target_variables,scaler_input=self.scaler_input,scaler_target=self.scaler_target)
            self.data_test= SHAP_dataset(particle_data=test_data,input_variables=self.hparams.input_variables, target_variables=self.hparams.target_variables,scaler_input=self.scaler_input,scaler_target=self.scaler_target)

            # p_data= p_data[self.hparams.input_variables + self.hparams.target_variables] # select the input and target variables

            # #fit the scalers:
            # self.scaler_input.fit(p_data[self.hparams.input_variables].values)
            # self.scaler_target.fit(p_data[self.hparams.target_variables].values)
            
            # split_size = [int(p * p_data.shape[0]) for p in self.hparams.train_val_test_split]
            
            # split_size[-1] = p_data.shape[0] - sum(split_size[:-1])  # Ensure the sum matches the total number of samples
            # # Create dataset
            # self.dataset = SHAP_dataset(particle_data=p_data,input_variables=self.hparams.input_variables, target_variables=self.hparams.target_variables,scaler_input=self.scaler_input,scaler_target=self.scaler_target)

            # self.data_train, self.data_val, self.data_test = random_split(
            #     dataset=self.dataset,
            #     lengths=split_size,
            #     generator=torch.Generator(),
            # )

    def train_dataloader(self) -> DataLoader[Any]:
        """Create and return the train dataloader.

        :return: The train dataloader.
        """
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            persistent_workers=True
        )

    def val_dataloader(self) -> DataLoader[Any]:
        """Create and return the validation dataloader.

        :return: The validation dataloader.
        """
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            persistent_workers=True
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Create and return the test dataloader.

        :return: The test dataloader.
        """
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            persistent_workers=True
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        """Lightning hook for cleaning up after `trainer.fit()`, `trainer.validate()`,
        `trainer.test()`, and `trainer.predict()`.

        :param stage: The stage being torn down. Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
            Defaults to ``None``.
        """
        pass

    def state_dict(self) -> Dict[Any, Any]:
        """Called when saving a checkpoint. Implement to generate and save the datamodule state.

        :return: A dictionary containing the datamodule state that you want to save.
        """
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Called when loading a checkpoint. Implement to reload datamodule state given datamodule
        `state_dict()`.

        :param state_dict: The datamodule state returned by `self.state_dict()`.
        """
        pass


 
if __name__ == "__main__":
    _ = SHAP_datamodule()
