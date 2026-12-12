"""Score candidate continuations with the pre-update verl actor (Eqs. 8–9)."""

import torch
from torch.nn.utils.rnn import pad_sequence

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

from .labels import check_labels, parse, verbalizer


def candidate_batch(pairs: list[tuple[torch.Tensor, torch.Tensor]], pad_id: int) -> DataProto:
    """Place the first candidate token at a shared column for verl's causal shift."""
    contexts, labels = zip(*pairs, strict=True)
    context = pad_sequence(contexts, batch_first=True, padding_value=pad_id, padding_side="left")
    response = pad_sequence(labels, batch_first=True, padding_value=pad_id)
    # Build masks from lengths. Some tokenizers use the same ID for PAD and EOS.
    left = torch.arange(context.size(1)) >= context.size(1) - torch.tensor(list(map(len, contexts)))[:, None]
    right = torch.arange(response.size(1)) < torch.tensor(list(map(len, labels)))[:, None]
    mask = torch.cat([left, right], dim=1).long()
    return DataProto.from_dict(
        tensors={
            "input_ids": torch.cat([context, response], dim=1),
            "responses": response,
            "attention_mask": mask,
            "position_ids": (mask.cumsum(-1) - 1).clamp_min(0),
            "response_mask": right,
        }
    )


@torch.no_grad()
def score_candidates(actor, pairs, pad_id: int, batch_size: int) -> list[float]:
    """Teacher-force every verbalizer and average log p over its own tokens."""
    scores = []
    for start in range(0, len(pairs), batch_size):
        data = candidate_batch(pairs[start : start + batch_size], pad_id)
        padded, padding = pad_dataproto_to_divisor(data, actor.world_size)
        output = unpad_dataproto(actor.compute_log_prob(padded), padding)
        log_p = output.batch["old_log_probs"].detach().float().cpu()
        mask = data.batch["response_mask"]
        means = log_p.masked_fill(~mask, 0).sum(-1) / mask.sum(-1)
        if not torch.isfinite(means).all():
            raise FloatingPointError("Non-finite candidate likelihood from the actor.")
        scores.extend(means.tolist())
    return scores


def margin(scores: list[float], gold: int) -> float:
    return scores[gold] - max(s for i, s in enumerate(scores) if i != gold)


class MarginReward:
    """Use the live actor for training. Validation only parses generated answers."""

    def __init__(self, tokenizer, actor, config):
        rollout = config.actor_rollout_ref.rollout
        if rollout.n < 2 or config.algorithm.adv_estimator != "rloo":
            raise ValueError("MARPO requires RLOO with at least two completions per prompt.")
        if rollout.temperature != 1.0:
            raise ValueError("verl scales actor log-probs by the rollout temperature. Eq. (8) requires 1.0.")
        if (
            config.reward_model.launch_reward_fn_async
            or config.reward_model.enable
            or config.algorithm.use_kl_in_reward
        ):
            raise ValueError("MARPO requires synchronous actor scoring and no external or KL rewards.")
        self.tokenizer = tokenizer
        self.actor = actor
        self.label_ids = {}
        self.options = config.marpo
        if self.options.scoring_batch_size < 1:
            raise ValueError("scoring_batch_size must be positive.")

    def _encode_label(self, label, language):
        text = verbalizer(label, language)
        if text not in self.label_ids:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                raise ValueError(f"Empty tokenization for {label!r}.")
            self.label_ids[text] = torch.tensor(ids, dtype=torch.long)
        return self.label_ids[text]

    def _context(self, batch, i, generated, prefix):
        """Preserve sampled tokens through the marker, including noncanonical token splits."""
        width = batch["prompts"].size(1)
        prompt = batch["prompts"][i, batch["attention_mask"][i, :width].bool()]
        # Work back from the short answer suffix. A token may straddle ':' and the label.
        for end in range(len(generated), 0, -1):
            text = self._decode(generated[:end])
            if prefix.startswith(text):
                tail = self.tokenizer.encode(prefix[len(text) :], add_special_tokens=False)
                return torch.cat([prompt, generated[:end], prompt.new_tensor(tail)])
        return torch.cat([prompt, prompt.new_tensor(self.tokenizer.encode(prefix, add_special_tokens=False))])

    def _decode(self, tokens):
        return self.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    @torch.no_grad()
    def _score(self, data: DataProto, *, validation: bool):
        batch = data.batch
        responses = batch["responses"]
        mask = batch["attention_mask"][:, -responses.size(1) :].bool()
        if not mask.any(dim=1).all():
            raise ValueError("A rollout has no unmasked token to receive its terminal reward.")
        # Locate the actual terminal token even when a response contains left padding.
        last = mask.size(1) - 1 - mask.flip(1).long().argmax(dim=1)

        pairs, spans = [], {}
        accuracy, valid = [], []
        for i, info in enumerate(data.non_tensor_batch["extra_info"]):
            gold = data.non_tensor_batch["reward_model"][i]["ground_truth"]
            labels, gold = check_labels(info["candidates"], gold)
            tokens = responses[i, mask[i]]
            prefix, prediction = parse(self._decode(tokens), labels)
            accuracy.append(float(prediction == gold))
            valid.append(float(prediction is not None))
            if validation or prediction is None:
                continue
            context = self._context(batch, i, tokens, prefix)
            start = len(pairs)
            pairs.extend((context, self._encode_label(label, info["language"])) for label in labels)
            spans[i] = (start, len(pairs), labels.index(gold))

        extra = {"acc": accuracy, "valid": valid}
        values = torch.tensor(accuracy, dtype=torch.float32)
        if not validation:
            opts = self.options
            scores = score_candidates(self.actor, pairs, self.tokenizer.pad_token_id, opts.scoring_batch_size)
            values.fill_(opts.invalid_reward)
            margins = [0.0] * len(data)
            for i, (start, end, gold_index) in spans.items():
                margins[i] = margin(scores[start:end], gold_index)
                values[i] = opts.valid_scale * margins[i]
            extra["margin"] = margins

        rewards = torch.zeros_like(responses, dtype=torch.float32)
        rewards[torch.arange(len(data)), last] = values
        return rewards, extra

    def train(self, data: DataProto):
        return self._score(data, validation=False)

    def validate(self, data: DataProto, return_dict=False):
        rewards, extra = self._score(data, validation=True)
        if return_dict:
            return {"reward_tensor": rewards, "reward_extra_info": extra}
        return rewards

    @staticmethod
    def metrics(extra):
        count = sum(extra["valid"])
        total = len(extra["acc"])
        result = {"marpo/valid_rate": count / total, "marpo/accuracy": sum(extra["acc"]) / total}
        if count:
            result["marpo/valid_margin"] = sum(extra["margin"]) / count
        return result
