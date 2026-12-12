from collections import Counter
from copy import deepcopy

import numpy as np
import pytest
import torch
from torchdata.stateful_dataloader import StatefulDataLoader

from marpo.curriculum import MACLSampler, boundary_scores
from verl import DataProto
from verl.trainer.main_ppo import create_rl_sampler


class IndexedSamples:
    """Noncontiguous example IDs simulate rows removed by the prompt-length filter."""

    def __init__(self):
        self.dataframe = {
            "data_source": ["source"] * 16,
            "extra_info": [{"index": 100 + i * 2} for i in range(16)],
            "reward_model": [{"ground_truth": "a" if i % 2 else "b"} for i in range(16)],
        }

    def __getitem__(self, index):
        return index

    def __len__(self):
        return 16


@pytest.fixture
def setup(recipes):
    cfg = deepcopy(recipes[0].data)
    cfg.train_batch_size = 4
    cfg.sampler.refresh_steps = 2
    return IndexedSamples(), cfg


def outcomes(rows, scores):
    return DataProto.from_dict(
        tensors={"token_level_scores": torch.tensor(scores, dtype=torch.float32)[:, None]},
        non_tensors={
            "data_source": np.array(["source"] * len(rows)),
            "extra_info": np.array([{"index": 100 + i * 2} for i in rows]),
        },
    )


def test_median_scaling_and_zero_scales():
    params = dict(tau_mu=1, tau_sigma=1, lambda_sigma=0.5, epsilon=1e-8)
    d, w = boundary_scores([-1, 1, 5, 3], [0, 4, 1, 3], **params)
    np.testing.assert_allclose(d, np.exp(-np.array([1, 1, 5, 3]) / 2))
    np.testing.assert_allclose(w / d, [1, 1 + 2 / 6, 1 + 0.5 / 3, 1 + 1.5 / 5])
    d, w = boundary_scores([0, 0, 1], [0, 0, 0], **params)
    assert np.isfinite(w).all() and tuple(w) == (1, 1, 0)


def test_periodic_refresh_population_std_and_class_quotas(setup):
    dataset, cfg = setup
    sampler = MACLSampler(dataset, cfg)
    batch = outcomes([0, 1, 0, 1], [-2, -1, 2, 1])
    before = batch.batch["token_level_scores"].clone()
    sampler.update(batch)
    assert sampler.stats == {0: (0, 2), 1: (0, 1)}
    assert not sampler.ranked
    torch.testing.assert_close(batch.batch["token_level_scores"], before)
    sampler.update(outcomes([2, 3, 4, 5], [1, -1, 100, -100]))
    assert list(sampler.ranked["source", "b"]) == [0, 2]
    assert list(sampler.ranked["source", "a"]) == [1, 3]
    batch = sampler._inject([6, 7, 8, 11])
    assert set(batch) == {0, 1, 8, 11}
    # One ranked sample collides with the random half. Fill from the same class.
    initial = [4, 6, 2, 7]
    selected = sampler._inject(initial)
    assert len(set(selected)) == 4
    assert Counter(i % 2 for i in initial) == Counter(i % 2 for i in selected)
    assert {2, 7}.issubset(selected)


def test_resume_at_refresh_boundary(setup, tmp_path):
    dataset, cfg = setup

    def loader():
        return StatefulDataLoader(
            dataset, sampler=MACLSampler(dataset, cfg), batch_size=4, drop_last=True, num_workers=0
        )

    original = loader()
    iterator = iter(original)
    for _ in range(2):
        rows = next(iterator).tolist()
        original.sampler.update(outcomes(rows * 2, [-1] * 4 + [1] * 4))
    torch.save(original.state_dict(), tmp_path / "data.pt")
    restored = loader()
    restored.load_state_dict(torch.load(tmp_path / "data.pt", weights_only=False))
    resumed = iter(restored)
    assert restored.sampler.step == original.sampler.step == 2
    assert restored.sampler.stats == original.sampler.stats
    assert restored.sampler.ranked == original.sampler.ranked
    assert [x.tolist() for x in iterator] == [x.tolist() for x in resumed]
    assert [x.tolist() for x in original] == [x.tolist() for x in restored]


def test_duplicate_ids_rejected(setup):
    dataset, cfg = setup
    dataset.dataframe["extra_info"][1]["index"] = 100
    with pytest.raises(ValueError, match="Duplicate"):
        MACLSampler(dataset, cfg)


def test_resume_rejects_changed_row_order(setup):
    dataset, cfg = setup
    state = MACLSampler(dataset, cfg).state_dict()
    dataset.dataframe["extra_info"].reverse()
    with pytest.raises(ValueError, match="row IDs"):
        MACLSampler(dataset, cfg).load_state_dict(state)


def test_same_order_as_ablation_before_refresh(setup):
    dataset, cfg = setup
    full = create_rl_sampler(cfg, dataset)
    cfg.sampler.class_path = None
    ablation = create_rl_sampler(cfg, dataset)
    for _ in range(2):
        assert list(full) == list(ablation)
