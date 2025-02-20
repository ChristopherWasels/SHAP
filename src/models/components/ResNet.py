import torch
from torch import nn

class FCResNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_blocks=3, output_dim=5):
        super(FCResNet, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.output_dim = output_dim
        self.input_dim = input_dim
        self.fc_in = nn.Linear(input_dim, hidden_dim)
        self.res_blocks = nn.Sequential(*[self._res_block(hidden_dim) for _ in range(num_blocks)])
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        def _res_block(self, dim):
            return nn.Sequential(
                nn.Linear(dim, dim),
                nn.Dropout(0.5),
                nn.BatchNorm1d(dim),
                nn.ReLU(),
                nn.Linear(dim, dim),
                nn.Dropout(0.5),
                nn.ReLU(),
                nn.BatchNorm1d(dim),
            )

        def _build_model(self):
            layers = [nn.Linear(self.input_dim, self.hidden_dim), nn.BatchNorm1d(self.hidden_dim), nn.ReLU()]
            for _ in range(self.num_blocks):
                layers.append(self._res_block(self.hidden_dim))
            layers.append(nn.Linear(self.hidden_dim, self.output_dim))
            return nn.Sequential(*layers)

        def __init__(self, input_dim, hidden_dim=256, num_blocks=3, output_dim=5):
            super(FCResNet, self).__init__()
            self.hidden_dim = hidden_dim
            self.num_blocks = num_blocks
            self.output_dim = output_dim
            self.input_dim = input_dim
            self.model = self._build_model()

    def forward(self, x):
        x = nn.Linear(self.input_dim, self.hidden_dim)(x)

        x = torch.relu(self.fc_in(x))
        x = self.res_blocks(x) + x  # Residual connection
        x = self.fc_out(x)
        return x

# Example usage:
if __name__ == "__main__":
    _ = FCResNet()