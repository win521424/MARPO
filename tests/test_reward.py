from copy import deepcopy

import numpy as np
import pytest
import torch
from torch.nn.utils.rnn import pad_sequence

from marpo.labels import check_labels, parse, verbalizer
from marpo.reward import MarginReward, margin, score_candidates
from verl import DataProto
from verl.trainer.ppo.ray_trainer import compute_advantage


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Classification result: a\nClassification RESULT: <'B'>.", "b"),
        ("分类结果：〈体育〉。", "体育"),
        ("Classification result: “Smart   home”!", "smart home"),
        ("Classification result: a or b", None),
        ("Classification result: a\nClassification result:", None),
        ("a", None),
        ("Misclassification result: b", None),
        ("Classification result: c", None),
    ],
)
def test_parser(text, expected):
    assert parse(text, ["a", "b", "体育", "smart home"])[1] == expected


def test_candidates():
    assert verbalizer("smart home", "en") == " smart home"
    assert verbalizer("财经", "zh") == "财经"
    assert margin([-2, -1, -4], 0) == -1
    assert margin([-2, -1, -4], 1) == 1
    assert margin([-2, -2], 0) == 0
    for labels in (["a"], ["a", "A"], ["b", "c"], ["a", ""]):
        with pytest.raises(ValueError):
            check_labels(labels, "a")


class InspectActor:
    world_size = 4

    def __init__(self):
        self.requests = []

    def compute_log_prob(self, data):
        assert len(data) % self.world_size == 0
        b = data.batch
        assert torch.equal(b["input_ids"][:, -b["responses"].size(1) :], b["responses"])
        lengths = b["attention_mask"].sum(1)
        for i, n in enumerate(lengths):
            mask = b["attention_mask"][i].bool()
            assert torch.equal(b["position_ids"][i, mask], torch.arange(n))
            self.requests.append(bytes(b["input_ids"][i, mask].tolist()))
        log_p = -b["responses"].float() / 10
        log_p[~b["response_mask"]] = float("nan")
        return DataProto.from_dict({"old_log_probs": log_p.requires_grad_()})


def test_token_average_and_padding():
    pairs = [(torch.arange(i + 1), torch.arange(1, i + 3)) for i in range(5)]
    actor = InspectActor()
    scores = score_candidates(actor, pairs, pad_id=0, batch_size=3)
    assert len(actor.requests) == 8
    assert scores == pytest.approx([-0.15, -0.2, -0.25, -0.3, -0.35])


def test_scoring_prefix_failure_and_exact_match(recipes, tokenizer):
    texts = [
        "Classification result: b\nThink. Classification result: a.",
        "Think. Classification result: B",
        "Classification result: x",
        "No marker",
        "Classification result:",
    ]
    tokens = pad_sequence([torch.tensor(tokenizer.encode(t)) for t in texts], batch_first=True)
    prompts = torch.tensor([[0, 81]] * len(texts))
    batch = DataProto.from_dict(
        tensors={
            "prompts": prompts,
            "responses": tokens,
            "attention_mask": torch.cat([prompts, tokens], 1).ne(0).long(),
        },
        non_tensors={
            "reward_model": np.array([{"ground_truth": "a"}] * len(texts)),
            "extra_info": np.array([{"language": "en", "candidates": ["A", "b"]}] * len(texts)),
        },
    )
    actor = InspectActor()
    reward = MarginReward(tokenizer, actor, recipes[0])
    values, extra = reward.train(batch)
    assert actor.requests == [
        b"QClassification result: b\nThink. Classification result: a",
        b"QClassification result: b\nThink. Classification result: b",
        b"QThink. Classification result: a",
        b"QThink. Classification result: b",
    ]
    assert values.sum(-1).tolist() == pytest.approx([0.055, 0.055, -50, -50, -50], abs=1e-6)
    assert values.nonzero()[:, 1].tolist() == [len(t) - 1 for t in texts]
    assert not values.requires_grad
    assert extra["acc"] == [1, 0, 0, 0, 0]
    assert reward.validate(batch).sum(-1).tolist() == [1, 0, 0, 0, 0]
    assert len(actor.requests) == 4


def test_invalid_group_skips_actor_and_uses_last_active_token(recipes, tokenizer):
    actor = InspectActor()
    tokens = torch.tensor([[0, 65, 66], [67, 0, 0]])
    batch = DataProto.from_dict(
        tensors={"responses": tokens, "attention_mask": tokens.ne(0).long()},
        non_tensors={
            "reward_model": np.array([{"ground_truth": "a"}] * 2),
            "extra_info": np.array([{"language": "en", "candidates": ["a", "b"]}] * 2),
        },
    )
    reward = MarginReward(tokenizer, actor, recipes[0])
    scores, extra = reward.train(batch)
    assert not actor.requests
    assert scores.tolist() == [[0, 0, -50], [-50, 0, 0]]
    assert reward.metrics(extra) == {"marpo/valid_rate": 0.0, "marpo/accuracy": 0.0}


def test_rloo_on_interleaved_groups():
    data = DataProto.from_dict(
        tensors={
            "token_level_rewards": torch.tensor([[0, 1], [3, 0], [0, 2], [3, 0], [0, 6]], dtype=torch.float),
            "response_mask": torch.tensor([[1, 1], [1, 0], [1, 1], [1, 0], [1, 1]]),
        },
        non_tensors={"uid": np.array(["p", "q", "p", "q", "p"])},
    )
    adv = compute_advantage(data, "rloo").batch["advantages"]
    assert adv.tolist() == [[-3, -3], [0, 0], [-1.5, -1.5], [0, 0], [4.5, 4.5]]


def test_guard_against_tempered_scores(recipes, tokenizer):
    config = deepcopy(recipes[0])
    config.actor_rollout_ref.rollout.temperature = 0.7
    with pytest.raises(ValueError, match="temperature"):
        MarginReward(tokenizer, InspectActor(), config)
