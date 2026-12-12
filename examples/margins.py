"""Trace four illustrative binary classifications through the MARPO reward and RLOO."""

import numpy as np
import torch

from marpo.reward import margin
from verl.trainer.ppo.core_algos import compute_rloo_outcome_advantage


def main():
    # One question, four trajectories. Label 0 is gold. For this example the
    # generated answer is the greedy label under each trajectory's logits.
    logits = torch.tensor([[2.4, 0.0], [0.4, 0.0], [0.0, 0.3], [0.0, 1.9]])
    scores = logits.log_softmax(-1)
    margins = torch.tensor([margin(row.tolist(), gold=0) for row in scores])
    rewards = 1.1 * margins[:, None]  # All four answers are well formed.
    advantages, _ = compute_rloo_outcome_advantage(
        token_level_rewards=rewards,
        response_mask=torch.ones_like(rewards),
        index=np.zeros(len(rewards), dtype=int),
    )

    print("Rollout   Correct   Margin   Reward   RLOO advantage")
    for i, row in enumerate(scores):
        correct = int(row.argmax() == 0)
        print(
            f"{i + 1:>7}   {correct:>7}   {margins[i]:+6.2f}   {rewards[i, 0]:+6.2f}"
            f"   {advantages[i, 0]:+14.2f}"
        )


if __name__ == "__main__":
    main()
