"""Run the actual verl training loop and a tiny Qwen3 actor offline on CPU."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from marpo.prepare import make_row
from marpo.reward import candidate_batch
from verl import DataProto
from verl.trainer.main_ppo import create_rl_sampler
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.utils import Role
from verl.utils.config import omega_conf_to_dataclass, validate_config
from verl.workers.actor import DataParallelPPOActor


class TinyDataset(list):
    @property
    def dataframe(self):
        return {key: [row[key] for row in self] for key in self[0]}


class LocalWorker:
    """Replace distributed RPC and vLLM sampling with deterministic, paired completions."""

    world_size = 1

    def __init__(self, cfg, tokenizer):
        self.tokenizer = tokenizer
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=256,
                hidden_size=32,
                intermediate_size=64,
                head_dim=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                pad_token_id=0,
                eos_token_id=0,
                bos_token_id=1,
                use_cache=False,
            )
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        with patch("torch.distributed.get_rank", return_value=0):
            self.actor = DataParallelPPOActor(cfg, model, optimizer)
            self.ref = DataParallelPPOActor(cfg, deepcopy(model))
        self.updates = 0
        self.completions = ["First. Classification result: a", "Second. Classification result: b"]
        self.latest_stats = {}

    def load_checkpoint(self, path):
        assert path is None

    def generate_sequences(self, data):
        pairs = [
            (prompt, torch.tensor(self.tokenizer.encode(self.completions[i % 2])))
            for i, prompt in enumerate(data.batch["input_ids"])
        ]
        result = candidate_batch(pairs, 0)
        result.batch["prompts"] = data.batch["input_ids"]
        result.meta_info["timing"] = {}
        return result

    @staticmethod
    def _log_probs(actor, data):
        data.meta_info.update(temperature=1.0, micro_batch_size=2, use_dynamic_bsz=False)
        return actor.compute_log_prob(data, calculate_entropy=True)

    def compute_log_prob(self, data):
        logp, entropy = self._log_probs(self.actor, data)
        return DataProto.from_dict({"old_log_probs": logp, "entropys": entropy})

    def compute_ref_log_prob(self, data):
        logp, _ = self._log_probs(self.ref, data)
        return DataProto.from_dict({"ref_log_prob": logp})

    def update_actor(self, data):
        meta = data.non_tensor_batch
        for uid in np.unique(meta["uid"]):
            indices = np.where(meta["uid"] == uid)[0]
            r = data.batch["token_level_scores"][indices].sum(-1)
            adv = data.batch["advantages"][indices, 0]
            valid = meta["valid"][indices].astype(bool)
            margins = meta["margin"][indices]
            expected = torch.tensor(np.where(valid, 1.1 * margins, -50.0), dtype=r.dtype)
            torch.testing.assert_close(r, expected)
            torch.testing.assert_close(adv, r - r.flip(0))
            row = meta["extra_info"][indices[0]]["index"]
            self.latest_stats[row] = (margins[valid].mean(), margins[valid].std())
        metrics = self.actor.update_policy(data)
        assert np.isfinite(metrics["actor/grad_norm"]).all()
        self.updates += 1
        return DataProto(meta_info={"metrics": metrics})


@pytest.mark.parametrize("variant,invalid_second", [(0, False), (1, False), (0, True)])
def test_cpu_optimization(recipes, tokenizer, variant, invalid_second, tmp_path):
    config = deepcopy(recipes[variant])
    validate_config(config, use_reference_policy=True, use_critic=False)
    torch.manual_seed(7)
    config.trainer.default_local_dir = str(tmp_path)
    config.trainer.total_training_steps = 2
    config.trainer.save_freq = -1
    config.data.train_batch_size = 2
    config.data.sampler.refresh_steps = 1
    config.actor_rollout_ref.rollout.n = 2
    config.actor_rollout_ref.actor.ppo_mini_batch_size = 4
    config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu = 2
    config.actor_rollout_ref.actor.use_remove_padding = False
    config.actor_rollout_ref.actor.use_torch_compile = False

    dataset = TinyDataset()
    for i in range(4):
        row = make_row({"input": "Choose.", "gold": "a", "candidates": ["a", "b"]}, "tiny", i)
        row.pop("prompt")
        row.update(
            input_ids=torch.tensor([1, 65 + i]),
            attention_mask=torch.ones(2, dtype=torch.long),
            position_ids=torch.arange(2),
        )
        dataset.append(row)
    sampler = create_rl_sampler(config.data, dataset)
    worker = LocalWorker(omega_conf_to_dataclass(config.actor_rollout_ref.actor), tokenizer)
    if invalid_second:
        worker.completions[1] = "Second. Classification result: x"
    initial = worker.actor.actor_module.lm_head.weight.detach().clone()
    trainer = RayPPOTrainer(
        config=config,
        tokenizer=tokenizer,
        role_worker_mapping={Role.ActorRollout: None, Role.RefPolicy: None},
        resource_pool_manager=SimpleNamespace(get_n_gpus=lambda: 1),
        train_dataset=dataset,
        val_dataset=dataset,
        train_sampler=sampler,
    )
    trainer.async_rollout_mode = False
    trainer.actor_rollout_wg = trainer.ref_policy_wg = worker
    trainer.fit()
    assert worker.updates == 2
    assert not torch.equal(initial, worker.actor.actor_module.lm_head.weight)
    assert torch.equal(initial, worker.ref.actor_module.lm_head.weight)
    if variant == 0:
        assert sampler.step == 2 and sampler.stats == worker.latest_stats
        if invalid_second:
            assert all(std == 0 for _, std in sampler.stats.values())
    else:
        assert isinstance(sampler, torch.utils.data.RandomSampler)


def test_teacher_forcing_matches_token_by_token_scores(recipes, tokenizer):
    from marpo.reward import score_candidates

    config = deepcopy(recipes[0].actor_rollout_ref.actor)
    config.use_remove_padding = False
    config.use_torch_compile = False
    torch.manual_seed(9)
    worker = LocalWorker(omega_conf_to_dataclass(config), tokenizer)
    pairs = [
        (torch.tensor([1, 2, 3, 4]), torch.tensor([10])),
        (torch.tensor([1, 2]), torch.tensor([10, 11, 12])),
    ]
    actual = score_candidates(worker, pairs, pad_id=0, batch_size=2)
    expected = []
    model = worker.actor.actor_module.eval()
    with torch.no_grad(), torch.autocast("cpu", dtype=worker.actor.param_dtype):
        for prefix, label in pairs:
            token_log_probs = []
            for token in label:
                logits = model(prefix[None, :]).logits[0, -1]
                token_log_probs.append(logits.log_softmax(-1)[token].float())
                prefix = torch.cat((prefix, token[None]))
            expected.append(torch.stack(token_log_probs).mean().item())
    assert actual == pytest.approx(expected, abs=1e-6)
