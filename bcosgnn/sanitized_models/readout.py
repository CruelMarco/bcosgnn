import torch
from bcos.modules import BcosLinear, BcosSequential
from torch_geometric.nn.aggr import MeanAggregation, SumAggregation, MaxAggregation, AttentionalAggregation


class Readout(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels=None,
        out_channels=1,
        b=2,
        max_out=1,
        agg: str = "sum",
    ):
        super().__init__()
        if hidden_channels is None:
            self.readout = BcosLinear(in_channels, out_channels, b=b, max_out=max_out)
        else:
            hidden_channels = (
                [hidden_channels]
                if isinstance(hidden_channels, int)
                else hidden_channels
            )
            channels = [in_channels] + hidden_channels + [out_channels]
            self.readout = BcosSequential(
                *[
                    BcosLinear(d_in, d_out, b=b, max_out=max_out)
                    for d_in, d_out in zip(channels[:-1], channels[1:])
                ]
            )
        match agg:
            case "sum":
                self.agg = SumAggregation()
            case "mean":
                self.agg = MeanAggregation()
            case "max":
                self.agg = MaxAggregation()
            case "attention":
                self.agg = AttentionalAggregation(
                    gate_nn=torch.nn.Sequential(
                        BcosLinear(hidden_channels[-1] if hidden_channels else in_channels, 1, b=b, max_out=max_out)
                    )
                )
            case _:
                raise ValueError(f"Aggregation '{agg}' not supported.")

    def forward(self, x, batch):
        raise NotImplementedError


class AggThenReadout(Readout):
    def forward(self, x, batch):
        z = self.agg(x, batch)
        out = self.readout(z)
        return out


class ReadoutThenAgg(Readout):
    def forward(self, x, batch):
        z = self.readout(x)
        out = self.agg(z, batch)
        return out
