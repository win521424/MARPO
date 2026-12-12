<p align="center">
  <img src="docs/marpo.svg" width="100%" alt="MARPO. Four example rollouts with binary rewards 1, 1, 0, 0 and signed margins +2.4, +0.4, −0.3, −1.9.">
</p>

<h1 align="center">MARPO</h1>
<p align="center">
  <strong>Beyond Uniform Rewards: Shaping Margins at Decision Boundaries for Group Relative Policy Optimization</strong>
</p>

<p align="center">
  <a href="pyproject.toml"><img alt="Python 3.10 to 3.12" src="https://img.shields.io/badge/Python-3.10%E2%80%933.12-356890"></a>
  <a href="https://github.com/verl-project/verl/tree/v0.6.1"><img alt="verl 0.6.1" src="https://img.shields.io/badge/verl-0.6.1-106c66"></a>
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache_2.0-59657d"></a>
</p>

<p align="center">
  <a href="#try-it-on-cpu">CPU demo</a> · <a href="#quick-start">Train</a> · <a href="#custom-data">Custom data</a> · <a href="#method">Method</a> · <a href="#evaluation">Evaluate</a> · <a href="#tests">Tests</a> · <a href="README.zh-CN.md">中文</a>
</p>

**When two rollouts give the right answer, which reasoning trace should the model reinforce?** A binary reward gives both a 1. In the example above, the first trace gives the gold label a 2.4-point lead in mean log probability. The second gives it just 0.4.

**Margin-Aware Relative Policy Optimization (MARPO)** uses that signed gap as a training signal for classification and multiple-choice reasoning. Its optional curriculum revisits examples near the decision boundary while preserving the class mix.

## Results

| Training recipe | Reward | Advantage | Sampling | Paper accuracy |
| --- | --- | --- | --- | ---: |
| GRPO baseline | Binary correctness | Group-relative | Shuffled | 83.73% |
| [MARPO w/o MACL](scripts/MARPO_wo_MACL.sh) | Signed margin | Leave-one-out | Shuffled | 87.34% |
| [MARPO](scripts/MARPO.sh) | Signed margin | Leave-one-out | Class-wise curriculum | **87.98%** |

Table 2 reports **+4.25 percentage points** over GRPO on average across eight benchmarks with Qwen3-4B-Instruct. The numbers are from the paper. The public training recipes cover the full method and its curriculum ablation.

<details>
<summary>Test accuracy by benchmark (%)</summary>

| Benchmark | GRPO | MARPO w/o MACL | MARPO |
| --- | ---: | ---: | ---: |
| MASSIVE-en | 89.40 | 91.50 | **91.76** |
| MASSIVE-ch | 88.60 | 90.70 | **90.98** |
| THUCNews | 91.50 | 94.86 | **95.13** |
| ContractNLI | 82.90 | 85.10 | **85.87** |
| AQuA | 83.07 | 88.58 | **89.34** |
| MathQA | 84.59 | 89.70 | **90.31** |
| CMExam | 75.92 | 78.56 | **79.81** |
| CaseHOLD | 73.86 | 79.71 | **80.60** |

</details>

## Try it on CPU

Run the [four-rollout example](examples/margins.py) with synthetic logits. It calls the same margin function and leave-one-out estimator as training. No model download or GPU is required.

```bash
git clone https://github.com/win521424/MARPO.git
cd MARPO
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python examples/margins.py
```

```text
Rollout   Correct   Margin   Reward   RLOO advantage
      1         1    +2.40    +2.64            +3.30
      2         1    +0.40    +0.44            +0.37
      3         0    -0.30    -0.33            -0.66
      4         0    -1.90    -2.09            -3.01
```

A positive margin means the policy favors the gold label. In a sampled rollout the generated answer can still differ from the highest-scoring candidate.

## Quick start

### 1. Install for GPU training

Use a clean Linux environment with Python 3.12, NVIDIA GPUs and a CUDA toolkit compatible with PyTorch 2.8. Start in the repository root. The training extra pins vLLM 0.11.0. Install FlashAttention after PyTorch so the build uses the same CUDA and PyTorch versions.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[train,test]'
python -m pip install --no-build-isolation flash-attn==2.8.1
```

The repository includes the [verl v0.6.1](https://github.com/verl-project/verl/tree/d62da4950573d7a4b7ef2362337952e7ab59e78d) runtime. Use this checkout as the only installation providing the `verl` package.

### 2. Prepare AQuA

The included dataset adapter reads [AQuA-RAT](https://github.com/google-deepmind/AQuA). The converter keeps the five options in their original order and excludes the supplied solutions from the prompts.

```bash
git clone https://github.com/google-deepmind/AQuA.git data/raw/AQuA
git -C data/raw/AQuA checkout 26b64ed1f22208c6742f47df547dfd65088ec30d
python -m marpo.prepare --aqua-dir data/raw/AQuA --output data/aqua
```

The three Parquet files contain 97,467 training, 254 validation and 254 test examples before prompt-length filtering. Only the training and validation splits are used during training.

### 3. Train

Run one recipe from the repository root. Both load [the same configuration](configs/marpo.yaml) and use separate checkpoint directories.

```bash
# Full MARPO
bash scripts/MARPO.sh

# Ablation with the standard verl random sampler
bash scripts/MARPO_wo_MACL.sh
```

Inspect the resolved configuration without starting Ray or loading model weights.

```bash
bash scripts/MARPO.sh --cfg job --resolve
```

For a short GPU check, refresh the curriculum after one step so the second batch exercises selection.

```bash
bash scripts/MARPO.sh trainer.experiment_name=aqua_smoke \
  data.train_max_samples=128 data.val_max_samples=16 \
  trainer.total_training_steps=2 data.sampler.refresh_steps=1 \
  trainer.save_freq=-1 trainer.resume_mode=disable
```

The default recipe targets one node with eight A100 GPUs. It fine-tunes all parameters with FSDP and gradient checkpointing. vLLM generates eight responses per prompt at temperature 1, top-p 1 and top-k −1.

| Setting | Default |
| --- | --- |
| Model | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) |
| Prompts per batch / PPO mini-batch | 32 / 32 |
| PPO micro-batch per GPU | 4 |
| AdamW learning rate | 1e-6 |
| KL loss / entropy coefficient | 0.02 / 0.01 |
| Prompt / response token limits | 1,024 / 1,024 |
| MACL statistics | Raw margins of valid responses |
| MACL refresh / eligibility | Every 100 updates / $d \ge 0.1$ |
| $\tau_\mu$, $\tau_\sigma$, $\lambda_\sigma$ | 1.0, 1.0, 0.5 |
| Fraction of batch reserved for frontier examples | 0.5 |

The 2507 checkpoint, three training epochs, response limit, data seed 42, frontier fraction and $\tau_\sigma$ are release defaults. Adjust them for the target experiment. For the MathQA curriculum run, set `data.max_prompt_length=4096`. Supply a local model with `actor_rollout_ref.model.path=/path/to/model`.

## Custom data

Use one JSON object per line. See [sample.jsonl](examples/sample.jsonl) for English and Chinese examples. Use your own formatted splits for benchmarks other than AQuA. Each row needs `input`, an ordered list of `candidates` and `gold`. Optional fields are `language` (`en` or `zh`) and `task`. For multiple-choice questions, put the full options in `input` and the option letters in `candidates`.

```json
{"language":"en","task":"intent classification","input":"Turn off the kitchen lights.","candidates":["smart home","music","travel"],"gold":"smart home"}
```

Convert each split separately. Give each training source a unique name if you combine files.

```bash
python -m marpo.prepare --input train.jsonl --source intents --output data/intents/train.parquet
python -m marpo.prepare --input validation.jsonl --source intents --output data/intents/validation.parquet

bash scripts/MARPO.sh trainer.experiment_name=intents \
  data.train_files=data/intents/train.parquet data.val_files=data/intents/validation.parquet
```

The converter writes chat messages to `prompt`, the target to `reward_model.ground_truth`, and candidate strings, language and a stable row index to `extra_info`. The sampler joins rollout statistics to rows using `(data_source, extra_info.index)` after filtering. Keep both the input files and filtering settings fixed when resuming.

## Method

### Margin-aware reward

[The scorer](marpo/reward.py) finds the last answer marker (`Classification result:` or `分类结果：`) and keeps the prompt and generated reasoning through that marker. It discards the sampled label before scoring. English candidates are lowercased and tokenized with a leading space. Chinese candidates have no leading space.

For a candidate verbalizer $v_c$ with $T_c$ tokens, Eqs. (8–9) give

$$
s_c = \frac{1}{T_c} \sum_{t=1}^{T_c} \log \pi_{\mathrm{old}}(v_{c,t} \mid x,z_i,v_{c,<t}),
\qquad m_i = s_y - \max_{c \ne y} s_c .
$$

The pre-update actor teacher-forces each candidate under the same prefix, with gradients disabled. Appendix B.2 specifies $r_i=1.1m_i$ for any valid candidate and $r_i=-50$ for a missing, empty or out-of-set answer. Use `marpo.valid_scale=1.0` for the unscaled Eq. (9) margin. Neither recipe clips rewards or divides advantages by a standard deviation.

We apply the [verl RLOO estimator](verl/trainer/ppo/core_algos.py) in Eq. (11) to the **training rewards** $r_i$, including invalid responses. Each response is compared with the other $G-1$ responses for the same prompt.

$$
A_i = r_i - \frac{1}{G-1} \sum_{j \ne i} r_j .
$$

Both recipes use the same [actor update](verl/workers/actor/dp_actor.py). In maximization form, the implementation of Eq. (16) includes the entropy bonus specified in Appendix B.4.

$$
\mathcal J = \mathcal J_{\mathrm{clip}} - 0.02\,D_{\mathrm{KL}}(\pi_\theta \Vert \pi_{\mathrm{ref}}) + 0.01\,\mathcal H(\pi_\theta).
$$

The [verl policy loss](verl/trainer/ppo/core_algos.py) uses a ratio clip of 0.2 and dual clipping at 3.0 for negative advantages. KL and entropy apply to sampled response tokens. They do not enter the RLOO rewards or the curriculum statistics.

Candidate scoring uses separate batches and scales with the number and token lengths of the candidates. `marpo.scoring_batch_size` bounds the number of candidate pairs sent per call. Reduce `actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu` to lower per-device scoring memory.

### Margin-aware curriculum learning (MACL)

[The sampler](marpo/curriculum.py) uses **raw margins** $m_i$ for Eq. (12). Let $V$ be the rollouts whose parsed label belongs to the candidate set. This includes incorrect in-set predictions and zero margins. For each nonempty $V$, the sampler caches

$$
\mu = \frac{1}{|V|}\sum_{i\in V}m_i, \qquad
\sigma = \sqrt{\frac{1}{|V|}\sum_{i\in V}(m_i-\mu)^2}.
$$

For example, seven valid margins of $+1$ and one invalid response give $\mu=1$ and $\sigma=0$. RLOO still sees seven rewards of $1.1$ and one of $-50$. If the whole group is invalid, the sampler keeps any previous estimate. An example with no estimate remains available through the random shuffle.

At each refresh, the sampler computes the median absolute mean $a_\mu$ and median dispersion $a_\sigma$ across cached examples. Eqs. (13–15) assign priority

$$
d = \exp\left(-\frac{|\mu|}{\tau_\mu a_\mu+\epsilon}\right),
\qquad
w=d\left(1+\lambda_\sigma\frac{\sigma}{\sigma+\tau_\sigma a_\sigma+\epsilon}\right).
$$

**Batch construction and refresh.** The class-wise selection in Eq. (17) supplies the frontier portion of the batch.

1. Draw a shuffled batch. Before the first refresh, the full method and the ablation use the same seeded order.
2. With the default settings, keep 16 of 32 examples. The other 16 slots set the source and gold-class quotas. Draw from each ranked queue without replacement between refreshes. Fill shortfalls from the unused original examples of the same class, avoid duplicates, and shuffle.
3. After each policy update, write the latest statistics for this batch to the cache. Every 100 steps, rebuild the queues once using examples with $d \ge 0.1$, sorted by decreasing $w$ within each source and class. The new priorities apply to subsequent batches.

MACL changes subsequent sampling only. Keep `data.dataloader_num_workers=0` so prefetching cannot bypass a refresh. The [trainer](verl/trainer/ppo/ray_trainer.py) updates the sampler before checkpointing. Its `data.pt` contains the statistics, remaining rankings, shuffle order, cursor and random generator states.

**Resuming v0.1.0 runs.** The original release cached scaled training rewards including format penalties. Pass `data.sampler.statistics_source=training_reward` when resuming or evaluating those MACL checkpoints. To switch to the default `raw_margin`, start a fresh run with a new `trainer.experiment_name`. The sampler rejects mismatched checkpoints to keep the two statistics separate.

## Evaluation

Validation uses one greedy response per example. [The parser](marpo/labels.py) normalizes case, whitespace, quotes, angle brackets and terminal punctuation, then requires an exact candidate match. Read `val-core/<source>/acc/mean@1` for accuracy. Training logs also include `marpo/valid_rate`, `marpo/accuracy` and the mean unscaled `marpo/valid_margin` over valid answers.

To evaluate a saved checkpoint on the held-out split, use the same training script and model configuration. Replace the step below with a saved step. Keep the training file available because verl constructs both data loaders.

```bash
bash scripts/MARPO.sh trainer.val_only=true trainer.val_before_train=true \
  trainer.resume_mode=resume_path \
  trainer.resume_from_path=checkpoints/marpo/marpo/global_step_100 \
  data.val_files=data/aqua/test.parquet
```

## Tests

The [CPU suite](tests/) needs no pretrained weights, GPU or network access after installation. The [GitHub Actions workflow](.github/workflows/tests.yml) lists the full set of checks.

```bash
python -m pip install -e '.[test]'
python -m pytest -q
```

The integration tests run the verl trainer with a tiny, randomly initialized Qwen3 model, fixed completions and local workers. The tests check policy updates for both recipes, the frozen reference, candidate likelihoods, RLOO, class quotas and sampler recovery. Use the GPU check above to exercise distributed FSDP and vLLM.

## Code and license

[Review the complete MARPO changes against the upstream runtime](https://github.com/win521424/MARPO/compare/f324e136b2d21feb2f337d40697575eb01cdcd2e...main). The only modified file in the vendored [verl](https://github.com/verl-project/verl) tree is [ray_trainer.py](verl/trainer/ppo/ray_trainer.py). The reward, sampler and data utilities live in [marpo/](marpo/). The launcher layout follows the full and ablation recipes in [DAPO](https://github.com/verl-project/verl/tree/v0.6.1/recipe/dapo).

The code is distributed under [Apache-2.0](LICENSE). See [Notice.txt](Notice.txt) for upstream attribution. Obtain datasets and model weights from their respective publishers.
