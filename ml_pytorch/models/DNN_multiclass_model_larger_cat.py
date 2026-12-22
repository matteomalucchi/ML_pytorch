"""DNN_multiclass_model_larger plus a one-hot of the joint cell of discrete
inputs (e.g. leading 5-WP index x subleading rescaled WP index).

The config key ``categorical_inputs`` maps input column names to their
[min, max] integer range; train.py turns the names into input positions.
The one-hot of the joint cell (one entry per value combination) is appended
to the normalised inputs before the first layer. The discrete inputs also
stay ordinary (normalised) inputs. Everything is computed in ``forward``, so
the exported ONNX takes the same inputs as the model without it.
"""

import math

from torch import nn
import torch

from ml_pytorch.models.DNN_multiclass_model_larger import DNN as BaseDNN
from ml_pytorch.utils.learning_rate_schedules import get_lr_scheduler


class DNN(BaseDNN):
    def __init__(
        self,
        dim_in: int,
        num_classes: int,
        pad_value: float = -999.0,
        pad_fill_value=0.0,
        pad_indicators: bool = True,
        categorical_inputs=(),
    ):
        super().__init__(
            dim_in,
            num_classes,
            pad_value=pad_value,
            pad_fill_value=pad_fill_value,
            pad_indicators=pad_indicators,
        )
        # [(position, min, max), ...]
        self.cat = [(int(p), int(lo), int(hi)) for p, lo, hi in categorical_inputs]
        for p, lo, hi in self.cat:
            if not 0 <= p < dim_in or hi < lo:
                raise ValueError(f"bad categorical input {(p, lo, hi)} (dim_in {dim_in})")
        self.n_cells = math.prod(hi - lo + 1 for _, lo, hi in self.cat) if self.cat else 0
        self.register_buffer("cells", torch.arange(self.n_cells, dtype=torch.float32))
        self.net[0] = nn.Linear(self.input_norm.num_features_out + self.n_cells, 254)

    def cell_onehot(self, x):
        idx = torch.zeros_like(x[:, 0])
        valid = torch.ones_like(x[:, 0], dtype=torch.bool)
        for p, lo, hi in self.cat:
            v = torch.round(x[:, p]) - lo
            valid = valid & (v >= 0) & (v <= hi - lo)
            idx = idx * (hi - lo + 1) + v
        # values outside the range (e.g. padding) give an all-zero row
        onehot = (idx.unsqueeze(1) == self.cells.unsqueeze(0)) & valid.unsqueeze(1)
        return onehot.to(x.dtype)

    def forward(self, x):
        h = self.input_norm(x)
        if self.n_cells:
            h = torch.cat([h, self.cell_onehot(x)], dim=1)
        return self.net(h)


def get_model(
    input_size,
    num_classes,
    device,
    lr,
    lr_schedule,
    n_epochs,
    pad_value=-999.0,
    pad_fill_value=0.0,
    pad_indicators=True,
    categorical_inputs=(),
):
    model = DNN(
        input_size,
        num_classes,
        pad_value=pad_value,
        pad_fill_value=pad_fill_value,
        pad_indicators=pad_indicators,
        categorical_inputs=categorical_inputs,
    ).to(device)
    print(model)

    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = get_lr_scheduler(lr_schedule, optimizer, n_epochs)

    return model, loss_fn, optimizer, scheduler
