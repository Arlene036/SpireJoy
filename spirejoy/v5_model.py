"""Set Transformer over public game state, followed by shared candidate readout."""

from torch import nn

from v4_net import BuildPolicy


class TransformerPolicy(BuildPolicy):
    def __init__(self):
        super().__init__()
        # Instantiate each block separately so their initial weights are independent.
        # No positions: the sequence is a set of typed public objects. No dropout
        # during rollout or PPO replay, so behavior probabilities are reproducible.
        self.mix = nn.Sequential(
            self.mix,
            *[
                nn.TransformerEncoderLayer(
                    d_model=48,
                    nhead=4,
                    dim_feedforward=192,
                    activation="gelu",
                    norm_first=True,
                    batch_first=True,
                    dropout=0.0,
                )
                for _ in range(2)
            ],
            nn.LayerNorm(48),
        )
