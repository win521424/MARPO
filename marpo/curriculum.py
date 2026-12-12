"""Class-preserving Margin-Aware Curriculum Learning (Eqs. 12–17)."""

import hashlib
import json
import random
from collections import defaultdict, deque
from copy import deepcopy

import numpy as np
import torch
from torch.utils.data import RandomSampler

from verl.experimental.dataset.sampler import AbstractCurriculumSampler

from .labels import normalize


def boundary_scores(means, stds, *, tau_mu, tau_sigma, lambda_sigma, epsilon):
    """Scale by medians over all observed examples before ranking within each class."""
    magnitude = np.abs(means)
    stds = np.asarray(stds)
    proximity = np.exp(-magnitude / (tau_mu * np.median(magnitude) + epsilon))
    dispersion = stds / (stds + tau_sigma * np.median(stds) + epsilon)
    return proximity, proximity * (1.0 + lambda_sigma * dispersion)


class MACLSampler(AbstractCurriculumSampler):
    """Replace a fraction of a shuffled batch with high-priority rows of the same class."""

    def __init__(self, data_source, data_config):
        cfg = data_config.sampler
        if not 0 <= cfg.frontier_fraction <= 1 or not 0 <= cfg.d_min <= 1:
            raise ValueError("frontier_fraction and d_min must be in [0, 1].")
        if min(cfg.tau_mu, cfg.tau_sigma, cfg.epsilon) <= 0 or cfg.lambda_sigma < 0 or cfg.refresh_steps < 1:
            raise ValueError("Invalid MACL scales or refresh interval.")
        if cfg.statistics_source not in ("raw_margin", "training_reward"):
            raise ValueError("data.sampler.statistics_source must be raw_margin or training_reward.")
        self.cfg = cfg
        self.batch_size = data_config.train_batch_size
        self.rng = random.Random(data_config.seed)
        # Match verl's baseline shuffle independently of the frontier sampling RNG.
        self.generator = torch.Generator()
        if data_config.seed is not None:
            self.generator.manual_seed(data_config.seed)
        # Length filtering changes row positions. extra_info.index stays stable across epochs.
        table = data_source.dataframe
        self.rows = {}
        self.classes = []
        layout = hashlib.sha256()
        for row, (source, info, reward) in enumerate(
            zip(table["data_source"], table["extra_info"], table["reward_model"], strict=True)
        ):
            key = (source, info["index"])
            if key in self.rows:
                raise ValueError(f"Duplicate (data_source, extra_info.index): {key}")
            self.rows[key] = row
            self.classes.append((source, normalize(reward["ground_truth"])))
            layout.update(json.dumps([key, self.classes[-1][1]]).encode())
        self.layout = layout.hexdigest()

        self.stats = {}
        self.ranked = {}
        self.step = 0
        self.order = []
        self.cursor = 0

    def __len__(self):
        return len(self.classes)

    def update(self, batch):
        """Cache the latest observed group per row, even after verl rebalances the batch."""
        groups = defaultdict(list)
        meta = batch.non_tensor_batch
        if self.cfg.statistics_source == "raw_margin":
            # Invalid rollouts have no margin. A real zero margin is a valid boundary observation.
            values, keep = meta["margin"], meta["valid"]
        else:
            values = batch.batch["token_level_scores"].sum(-1).tolist()
            keep = [True] * len(values)
        for source, info, value, include in zip(
            meta["data_source"], meta["extra_info"], values, keep, strict=True
        ):
            if include:
                groups[self.rows[source, info["index"]]].append(value)
        # An all-invalid group leaves any previous estimate for that row intact.
        for row, group in groups.items():
            self.stats[row] = (float(np.mean(group)), float(np.std(group, ddof=0)))
        self.step += 1
        if self.step % self.cfg.refresh_steps == 0:
            self._refresh()

    def _refresh(self):
        if not self.stats:
            return
        cfg = self.cfg
        means, stds = zip(*self.stats.values(), strict=True)
        proximity, scores = boundary_scores(
            means,
            stds,
            tau_mu=cfg.tau_mu,
            tau_sigma=cfg.tau_sigma,
            lambda_sigma=cfg.lambda_sigma,
            epsilon=cfg.epsilon,
        )
        eligible = defaultdict(list)
        for row, d, weight in zip(self.stats, proximity, scores, strict=True):
            if d >= cfg.d_min:
                eligible[self.classes[row]].append((weight, row))
        self.ranked = {
            label: deque(row for _, row in sorted(items, reverse=True)) for label, items in eligible.items()
        }

    def _inject(self, batch):
        # Random slots determine each gold class quota. Keep the other slots untouched.
        quota = round(len(batch) * self.cfg.frontier_fraction)
        if not self.ranked or quota == 0:
            return batch
        slots = defaultdict(list)
        for row in batch[:quota]:
            slots[self.classes[row]].append(row)
        selected = batch[quota:]
        used = set(selected)
        for label, originals in slots.items():
            ranked = self.ranked.get(label)
            remaining = len(originals)
            while ranked and remaining:
                row = ranked.popleft()
                if row not in used:
                    selected.append(row)
                    used.add(row)
                    remaining -= 1
            # The shuffled originals always contain enough unused same-class rows.
            if remaining:
                pool = [row for row in originals if row not in used]
                selected.extend(self.rng.sample(pool, remaining))
        self.rng.shuffle(selected)
        return selected

    def __iter__(self):
        if not self.order:
            self.order = list(RandomSampler(range(len(self)), generator=self.generator))
        while self.cursor + self.batch_size <= len(self):
            start = self.cursor
            self.cursor += self.batch_size
            yield from self._inject(self.order[start : self.cursor])
        self.order = []
        self.cursor = 0

    def state_dict(self):
        # StatefulDataLoader checkpoints only at complete batch boundaries.
        return deepcopy(
            {
                "step": self.step,
                "layout": self.layout,
                "statistics_source": self.cfg.statistics_source,
                "stats": self.stats,
                "ranked": self.ranked,
                "order": self.order,
                "cursor": self.cursor,
                "rng": self.rng.getstate(),
                "generator": self.generator.get_state(),
            }
        )

    def load_state_dict(self, state):
        # Priorities use filtered row positions, which must match the saved data order.
        if state["layout"] != self.layout:
            raise ValueError("MACL checkpoint and dataset disagree on row IDs, order or gold classes.")
        # v0.1.0 always cached scaled rewards including invalid-response penalties.
        source = state.get("statistics_source", "training_reward")
        if source != self.cfg.statistics_source:
            raise ValueError(
                f"MACL checkpoint uses {source}. Resume with data.sampler.statistics_source={source} "
                "or start a new experiment to change the statistics source."
            )
        self.step = state["step"]
        self.stats = state["stats"]
        self.ranked = state["ranked"]
        self.order = state["order"]
        self.cursor = state["cursor"]
        self.rng.setstate(state["rng"])
        self.generator.set_state(state["generator"])
