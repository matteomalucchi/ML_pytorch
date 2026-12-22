"""Larger model for the background morphing, with a numerical embedding of the
inputs and residual blocks (12_01_16).

Same inputs, MaskedBatchNorm1d, pad indicators, softmax ONNX export and
per-fold log-weight export (export_logdiff_model, <model>_logdiff.onnx) as
DNN_softmax_reweight_model_maskedBN1D_logdiff. Differences:
  - every normalised input x is given to the network together with N_BINS
    smooth steps tanh(s * (x - c)), with learnable centres c (initialised
    equally spaced between -2.5 and 2.5) and slopes s. A plain MLP learns
    sharp features of a single input slowly, e.g. the step of the 4b/2b ratio
    at |eta| = 2.5 of the VBF jets or the turn-on of the Higgs-jet masses, which
    are the worst closing variables of 12_01_13;
  - hidden size 512, 3 residual blocks, dropout 0.1.
"""
import torch
from torch import nn

from ml_pytorch.models.DNN_softmax_reweight_model_maskedBN1D_logdiff import (
    MaskedBatchNorm1d,
)
from ml_pytorch.models.DNN_softmax_reweight_model_maskedBN1D_logdiff import (
    DNN as BaseDNN,
)
from ml_pytorch.utils.learning_rate_schedules import get_lr_scheduler
from ml_pytorch.utils.optimizers import get_optimizer

N_BINS = 12
HIDDEN = 512
N_BLOCKS = 3
DROPOUT = 0.1


class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return x + self.block(x)


class DNN(nn.Module):
    def __init__(
        self,
        dim_in: int,
        pad_value: float = -999.0,
        pad_fill_value=0.0,
        pad_indicators: bool = True,
    ):
        super().__init__()
        self.dim_in = dim_in
        self.pad_value = float(pad_value)
        self.input_norm = MaskedBatchNorm1d(
            dim_in,
            pad_value=pad_value,
            pad_fill_value=pad_fill_value,
            pad_indicators=pad_indicators,
        )
        centres = torch.linspace(-2.5, 2.5, N_BINS)
        self.centres = nn.Parameter(centres.repeat(dim_in, 1))
        # slope = 1 / distance between the centres
        self.slopes = nn.Parameter(torch.full((dim_in, N_BINS), (N_BINS - 1) / 5.0))
        self.net = nn.Sequential(
            nn.Linear(self.input_norm.num_features_out + dim_in * N_BINS, HIDDEN),
            *[ResidualBlock(HIDDEN, DROPOUT) for _ in range(N_BLOCKS)],
            nn.BatchNorm1d(HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, 2),
        )

    def forward(self, x):
        is_real = (x != self.pad_value).to(x.dtype)
        x_norm = self.input_norm(x)
        values = x_norm[:, : self.dim_in].unsqueeze(-1)
        steps = torch.tanh(self.slopes * (values - self.centres))
        # the padded entries have no steps (they are flagged by the indicators)
        steps = (steps * is_real.unsqueeze(-1)).flatten(1)
        return self.net(torch.cat([x_norm, steps], dim=1))

    # same exports as DNN_softmax_reweight_model_maskedBN1D_logdiff
    export_model = BaseDNN.export_model
    export_logdiff_model = BaseDNN.export_logdiff_model


def get_model(
    input_size,
    device,
    lr,
    lr_schedule,
    n_epochs,
    pad_value=-999.0,
    pad_fill_value=0.0,
    pad_indicators=True,
    optimizer="adam",
    weight_decay=1e-4,
):
    model = DNN(
        input_size,
        pad_value=pad_value,
        pad_fill_value=pad_fill_value,
        pad_indicators=pad_indicators,
    ).to(device)
    print(model)

    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
    # optimizer and weight decay from the config (optimizer, weight_decay)
    optimizer = get_optimizer(optimizer, model.parameters(), lr, weight_decay)
    scheduler = get_lr_scheduler(lr_schedule, optimizer, n_epochs)

    return model, loss_fn, optimizer, scheduler
