"""Switch only the card-reward score prior. Keep all public features intact."""

import torch

from v5_model import TransformerPolicy


def reward_menu(item):
    _, _, kind, idx, _ = item
    return bool((kind[idx] == 17).any())


class DraftPolicy(TransformerPolicy):
    """The build head scores cards and skip on its own, including during sampling."""

    def __init__(self):
        super().__init__()
        # Part of the state hash so rollouts cannot collide with residual models.
        self.register_buffer("draft_prior", torch.tensor(False))

    def forward(self, item):
        if not self.draft_prior and reward_menu(item):
            # Do this before score compression to avoid numerical cancellation
            # and to make even non-finite values in the unused input irrelevant.
            item = (*item[:-1], torch.zeros_like(item[-1]))
        return super().forward(item)


def with_prior(model, enabled):
    """Cross the scoring rule and the training regime for evaluation only."""
    out = DraftPolicy()
    out.load_state_dict({**model.state_dict(), "draft_prior": torch.tensor(enabled)})
    return out.eval()
