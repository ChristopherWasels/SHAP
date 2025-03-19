import torch
from torch import nn


class ANN(nn.Module):
    """A simple fully-connected neural net for computing predictions."""

    def __init__(
        self,
        input_size: int = 7,
        num_layers: int = 3, # number of hidden layers
        layer_size: int = 200, # number of neurons in each hidden layer

        output_size: int = 3,
    ) -> None:
        """Initialize a `SimpleDenseNet` module.

        :param input_size: The number of input features.
        :param h_layer_sizes: A list containing the number of neurons in each hidden layer.
        :param output_size: The number of output features.
        """
        super().__init__()

        if num_layers < 1:
            raise ValueError("There must be at least one hidden layer.")
        self.num_layers = num_layers # number  of hidden layer
        self.layer_size = layer_size # size of the hidden layers
        self.output_size = output_size
        self.input_size = input_size

        self.model = self._build_model()
  

    def _build_model(self) -> nn.Sequential:
        """Build the model architecture.

        :return: The model architecture.
        """
        def nn_sequence(in_features, out_features, dropout=0.5):
            # combines linear layer with dropout, batch normalization, and ReLU activation
            return nn.Sequential(
                nn.Linear(in_features, out_features),
                nn.Dropout(dropout),
                nn.BatchNorm1d(out_features),
                nn.ReLU(),
            )

        layers = []
        #Add input layer
        layers.append(nn_sequence(self.input_size, self.layer_size))

        #Add hidden layers
        for idx in range(self.num_layers):
            in_features = self.layer_size
            out_features = self.layer_size if idx < self.num_layers - 1 else self.output_size
            block = nn_sequence(in_features, out_features) if idx < self.num_layers - 1 else nn.Linear(in_features, out_features) # For hiddenlayer add [Linear, Dropout, BatchNorm, ReLU], but for output layer add only Linear
            layers.append(block)
  

        return nn.Sequential(*layers)
    
    def forward(self, process_params: torch.Tensor) -> torch.Tensor:
        """Perform a single forward pass through the network.

        :param process_params: The input tensor.
        :return: A tensor of predictions.
        """

        return self.model(process_params)


if __name__ == "__main__":
    _ = ANN()
