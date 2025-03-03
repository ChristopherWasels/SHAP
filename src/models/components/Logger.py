from torchmetrics import MeanMetric
import torch


class Logger():
    def __init__(self, MSE, MAPE, R2) -> None:
        self.mse_metric = MSE
        self.mape_metric = MAPE
        self.r2_metric = R2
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
        mse_score = self.mse_metric(prediction, target)
        mape_score = self.mape_metric(prediction, target)
        r2_score = self.r2_metric(prediction, target)
        metrics['MSE'].update(mse_score)
        metrics['MAPE'].update(mape_score)
        metrics['R2'].update(r2_score)

    def get_train_metrics(self):
        return self._get_metrics(self.train_metrics)

    def get_val_metrics(self):
        return self._get_metrics(self.val_metrics)

    def get_test_metrics(self):
        return self._get_metrics(self.test_metrics)

    def _get_metrics(self, metrics):
        return {
            'MSE': metrics['MSE'].compute(),
            'MAPE': metrics['MAPE'].compute(),
            'R2': metrics['R2'].compute(),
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