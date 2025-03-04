from torchmetrics import MeanMetric
import torch
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error


class Logger():
    def __init__(self) -> None:
        # Initialize metric loggers for train, val, and test
        self.train_metrics = self._initialize_metrics()
        self.val_metrics = self._initialize_metrics()
        self.test_metrics = self._initialize_metrics()

    def _initialize_metrics(self):
        # Initialize metrics for logging
        return {
            'MSE': MeanMetric(),
            'MAPE': MeanMetric(),
            'R2': MeanMetric(),
        }

    def log_train_metrics(self, prediction, target):
        self._log_metrics(self.train_metrics, prediction, target)

    def log_val_metrics(self, prediction, target):
        self._log_metrics(self.val_metrics, prediction, target)

    def log_test_metrics(self, prediction, target):
        self._log_metrics(self.test_metrics, prediction, target)

    def _log_metrics(self, metrics, prediction, target):
        mse_score = mean_squared_error(target, prediction)
        mape_score = mean_absolute_percentage_error(target, prediction)
        r2_score_value = r2_score(target, prediction)
        metrics['MSE'].update(torch.tensor(mse_score))
        metrics['MAPE'].update(torch.tensor(mape_score))
        metrics['R2'].update(torch.tensor(r2_score_value))

    def get_train_metrics(self):
        return self._get_metrics(self.train_metrics)

    def get_val_metrics(self):
        return self._get_metrics(self.val_metrics)

    def get_test_metrics(self):
        return self._get_metrics(self.test_metrics)

    def _get_metrics(self, metrics):
        return {
            'MSE': metrics['MSE'].compute().item(),
            'MAPE': metrics['MAPE'].compute().item(),
            'R2': metrics['R2'].compute().item(),
        }

    def reset_train_metrics(self):
        self._reset_metrics(self.train_metrics)

    def reset_val_metrics(self):
        self._reset_metrics(self.val_metrics)

    def reset_test_metrics(self):
        self._reset_metrics(self.test_metrics)

    def _reset_metrics(self, metrics):
        metrics['MSE'].reset()
        metrics['MAPE'].reset()
        metrics['R2'].reset()

if __name__ == "__main__":
    _ = Logger()
