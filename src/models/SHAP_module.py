from typing import Any, Dict, Tuple

import torch
from lightning import LightningModule
from src.models.components.Logger import Logger
from torch.optim.lr_scheduler import LambdaLR
import numpy as np

class SHAP_module(LightningModule):
    """Example of a `LightningModule` for predicting velocity and temperature given process parameters  for PVD.

    A `LightningModule` implements 8 key methods:

    ```python
    def __init__(self):
    # Define initialization code here.

    def setup(self, stage):
    # Things to setup before each stage, 'fit', 'validate', 'test', 'predict'.
    # This hook is called on every process when using DDP.

    def training_step(self, batch, batch_idx):
    # The complete training step.

    def validation_step(self, batch, batch_idx):
    # The complete validation step.

    def test_step(self, batch, batch_idx):
    # The complete test step.

    def predict_step(self, batch, batch_idx):
    # The complete predict step.

    def configure_optimizers(self):
    # Define and configure optimizers and LR schedulers.
    ```

    Docs:
        https://lightning.ai/docs/pytorch/latest/common/lightning_module.html
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        compile: bool,
    ) -> None:
        """Initialize a `Autoschicht_Module`.

        :param model: The model to train.
        :param optimizer: The optimizer to use for training.
        :param scheduler: The learning rate scheduler to use for training.
        """
        super().__init__()

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt

        # loss function
        self.criterion = torch.nn.MSELoss()
        self.model = model
        self.save_hyperparameters(logger=False,ignore=['model'])

        # metric objects for calculating and averaging accuracy across batches
        self.metric_logger = Logger()
        #self.save_hyperparameters(ignore=['model'],logger=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass through the model `self.model`.

        :param x: A tensor of images.
        :return: A tensor of mask.
        """
        return self.model(x)

    def on_epoch_start(self) -> None:
        """
        Called in the training loop at the very beginning of the epoch.
        """
        # do something when the epoch starts
        pass

    def on_train_start(self) -> None:
        """Lightning hook that is called when training begins."""
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks
        self.metric_logger.reset_train_metrics()
        if self.trainer.global_step == 0: # init the metric so the hparam schedular can find it
            self.log("train/mse", 0.0, sync_dist=True)
            self.log("train/mape", 0.0, sync_dist=True)
            self.log("train/r2", 0.0, sync_dist=True)
            self.log("val/mse", 0.0, sync_dist=True)
            self.log("val/mape", 0.0, sync_dist=True)
            self.log("val/r2", 0.0, sync_dist=True)
            self.log("test/mse", 0.0, sync_dist=True)
            self.log("test/mape", 0.0, sync_dist=True)
            self.log("test/r2", 0.0, sync_dist=True)
    def model_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perform a single model step on a batch of data.

        :param batch: A batch of data (a tuple) containing the input tensor of images and target labels.

        :return: A tuple containing (in order):
            - A tensor of losses.
            - A tensor of predictions.
            - A tensor of target labels.
        """
        input, target = batch
        #print(f'input shape {input.shape}, target shape {target.shape}')
        prediction = self.forward(input)
        loss = self.criterion(prediction.to(torch.float32), target.to(torch.float32))
        return loss, prediction, target

    def training_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        """Perform a single training step on a batch of data from the training set.

        :param batch: A batch of data (a tuple) containing the input tensor of images and target
            labels.
        :param batch_idx: The index of the current batch.
        :return: A tensor of losses between model predictions and targets.
        """
        
        loss, preds, targets = self.model_step(batch)

        if torch.isnan(loss).item():
            raise Exception("Training diverged")
        else:
            self.log("train_loss",loss,sync_dist=True)
        # update and log metrics
        preds = np.atleast_2d(preds.detach().cpu().numpy())
        targets = np.atleast_2d(targets.detach().cpu().numpy()) # make sure the shape is correct

        scaler = self.trainer.datamodule.scaler_target
        
        if self.trainer.datamodule.scaler_input is not None:
            preds = scaler.inverse_transform(preds) # reverse the transformation
        if self.trainer.datamodule.scaler_target is not None:
            targets= scaler.inverse_transform(targets) # reverse the transformation
        self.metric_logger.log_train_metrics(preds, targets)
        # return loss or backpropagation will fail

        return loss

    def on_train_epoch_end(self) -> None:
        """Lightning hook that is called when a training epoch ends."""
        # do something with all training_step outputs, for example:
        epoch_metric_training = self.metric_logger.get_train_metrics()
        print(f'epoch{self.current_epoch + 1} MSE training score: {epoch_metric_training["MSE"]}, training MAPE: {epoch_metric_training["MAPE"]}, training R2: {epoch_metric_training["R2"]}')  

        self.log_dict({"train/mse": epoch_metric_training["MSE"],
                    "train/mape": epoch_metric_training["MAPE"],
                    "train/r2": epoch_metric_training["R2"],
                    "step": self.current_epoch + 1},sync_dist=True)

        self.metric_logger.reset_train_metrics()

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        """Perform a single validation step on a batch of data from the validation set.

        :param batch: A batch of data (a tuple) containing the input tensor of images and target
            labels.
        :param batch_idx: The index of the current batch.
        """
        loss, preds, targets = self.model_step(batch)
        if torch.isnan(loss).item():
            raise Exception("Validation diverged")
        else:
            self.log("val_loss",loss,sync_dist=True)

        preds = np.atleast_2d(preds.detach().cpu().numpy())
        targets = np.atleast_2d(targets.detach().cpu().numpy()) # make sure the shape is correct

        scaler = self.trainer.datamodule.scaler_target
        
        if self.trainer.datamodule.scaler_input is not None:
            preds = scaler.inverse_transform(preds) # reverse the transformation
        if self.trainer.datamodule.scaler_target is not None:
            targets= scaler.inverse_transform(targets) # reverse the transformation
       #print(f'preds shape {preds.shape}, targets shape {targets.shape}')
        self.metric_logger.log_val_metrics(preds, targets)

    def on_validation_epoch_end(self) -> None:
        """
        Lightning hook that is called when a validation epoch ends.
        """
        epoch_metric_validation = self.metric_logger.get_val_metrics()
        print(f'epoch{self.current_epoch + 1} MSE validation score: {epoch_metric_validation["MSE"]}, validation MAPE: {epoch_metric_validation["MAPE"]}, validation R2: {epoch_metric_validation["R2"]}')  

        self.log_dict({"val/mse": epoch_metric_validation["MSE"],
                    "val/mape": epoch_metric_validation["MAPE"],
                    "val/r2": epoch_metric_validation["R2"],
                    "step": self.current_epoch + 1},sync_dist=True)

        self.metric_logger.reset_val_metrics()


    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        """Perform a single test step on a batch of data from the test set.

        :param batch: A batch of data (a tuple) containing the input tensor of images and target
            labels.
        :param batch_idx: The index of the current batch.
        """
        loss, preds, targets = self.model_step(batch)
        if torch.isnan(loss).item():
            raise Exception("Testing diverged")
        else:
            self.log("test_loss", loss, sync_dist=True) 

        preds = np.atleast_2d(preds.detach().cpu().numpy())
        targets = np.atleast_2d(targets.detach().cpu().numpy()) # make sure the shape is correct

        scaler = self.trainer.datamodule.scaler_target
        
        if self.trainer.datamodule.scaler_input is not None:
            preds = scaler.inverse_transform(preds) # reverse the transformation
        if self.trainer.datamodule.scaler_target is not None:
            targets= scaler.inverse_transform(targets) # reverse the transformation
        self.metric_logger.log_test_metrics(preds, targets)
    
    def on_test_epoch_end(self) -> None:
        """Lightning hook that is called when a test epoch ends."""
        """
        Lightning hook that is called at the beginning of fit (train + validate), validate,
        test, or predict.
        test, or predict.
    
        This is a good hook when you need to build models dynamically or adjust something about
        them. This hook is called on every process when using DDP.
    
        """
        print("retrieve test score")
        epoch_metric_testing = self.metric_logger.get_test_metrics()
        print(f'epoch{self.current_epoch + 1} MSE testing score: {epoch_metric_testing["MSE"]}, testing MAPE: {epoch_metric_testing["MAPE"]}, testing R2: {epoch_metric_testing["R2"]}')  

        self.log_dict({"test/mse": epoch_metric_testing["MSE"],
                "test/mape": epoch_metric_testing["MAPE"],
                "test/r2": epoch_metric_testing["R2"],
                "step": self.current_epoch + 1},sync_dist=True)
        self.metric_logger.reset_test_metrics()


    def lr_encoder(self, epoch): # freeze the encoder weights for the first epochs
        if epoch < self.hparams.freeze_epochs:
            return 0.0
        else:
            return self.hparams.optimizer.lr
    def configure_optimizers(self) -> Dict[str, Any]:
        """Choose what optimizers and learning-rate schedulers to use in your optimization.
        Normally you'd need one. But in the case of GANs or similar you might have multiple.

        Examples:
            https://lightning.ai/docs/pytorch/latest/common/lightning_module.html#configure-optimizers

        :return: A dict containing the configured optimizers and learning-rate schedulers to be used for training.
        """

        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())

        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/mse",
                    "interval": "epoch",
                    "frequency": 1,
                    "patience": 20,
                },
            }
        return {"optimizer": optimizer}


if __name__ == "__main__":
    _ = SHAP_module(None, None, None, None)
