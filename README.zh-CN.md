![MARPO 的四条示例轨迹和对应分差](docs/marpo.svg)

# MARPO

[English](README.md) · [论文结果](README.md#results) · [算法细节](README.md#method) · [训练配置](configs/marpo.yaml)

**同一道题，两条推理都答对了，模型应该更鼓励哪一条？** 图中的两条正确轨迹都能拿到 1 分，但第一条轨迹中正确标签领先最强错误标签 2.4，第二条只领先 0.4。MARPO 用这个带符号的分差区分轨迹，适用于候选集合明确的分类和多选一任务。

论文表 2 中，Qwen3-4B-Instruct 在八个数据集上的平均测试准确率从 GRPO 的 83.73% 提升到 87.98%。以下结果来自论文。仓库提供两种 MARPO 训练方案，默认示例数据为 AQuA。

| 方法 | 训练脚本 | 采样方式 | 平均准确率 |
| --- | --- | --- | ---: |
| MARPO w/o MACL | [MARPO_wo_MACL.sh](scripts/MARPO_wo_MACL.sh) | 随机打乱 | 87.34% |
| MARPO | [MARPO.sh](scripts/MARPO.sh) | 按类别选择决策边界附近的样本 | **87.98%** |

## 在 CPU 上体验

```bash
git clone https://github.com/win521424/MARPO.git
cd MARPO
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python examples/margins.py
python -m pytest -q
```

[示例](examples/margins.py)使用四组构造的 logits，展示从候选分差、实际奖励到留一法优势的计算过程。测试使用随机初始化的小型 Qwen3 和固定输出，检查两种训练方案的参数更新、候选打分、课程采样和断点恢复。

## 在 GPU 上训练

默认配置使用单机 8 张 A100，FSDP 全参数微调，vLLM 负责生成。请在兼容 PyTorch 2.8 的 Linux 和 CUDA 环境中运行。仓库已包含 verl v0.6.1 源码。

```bash
python -m pip install -e '.[train,test]'
python -m pip install --no-build-isolation flash-attn==2.8.1

git clone https://github.com/google-deepmind/AQuA.git data/raw/AQuA
git -C data/raw/AQuA checkout 26b64ed1f22208c6742f47df547dfd65088ec30d
python -m marpo.prepare --aqua-dir data/raw/AQuA --output data/aqua

# 两种方案按需选择
bash scripts/MARPO.sh
bash scripts/MARPO_wo_MACL.sh
```

两种方案共用[配置文件](configs/marpo.yaml)，检查点分别保存。运行 `bash scripts/MARPO.sh --cfg job --resolve` 可以预览配置。首次测试建议使用[两步训练命令](README.md#3-train)，让第二批样本就能用上课程采样。

## 换成自己的数据

参考[中英文样例](examples/sample.jsonl)，每行保存一条 JSON。分类任务提供标签名称，选择题把完整选项按原顺序放入 `input`，将选项字母放入 `candidates`。转换程序会单独保存 `gold`。

```json
{"language":"zh","task":"意图分类","input":"请帮我设置明早七点的闹钟。","candidates":["查询天气","设置闹钟","播放音乐"],"gold":"设置闹钟"}
```

```bash
python -m marpo.prepare --input train.jsonl --source intents --output data/intents/train.parquet
python -m marpo.prepare --input validation.jsonl --source intents --output data/intents/validation.parquet
bash scripts/MARPO.sh trainer.experiment_name=intents \
  data.train_files=data/intents/train.parquet data.val_files=data/intents/validation.parquet
```

## 代码导读

[查看相对原版 verl 的全部改动](https://github.com/win521424/MARPO/compare/f324e136b2d21feb2f337d40697575eb01cdcd2e...main)。上游运行库中只修改了 [ray_trainer.py](verl/trainer/ppo/ray_trainer.py)。

- [候选打分](marpo/reward.py)保留最后一个答案标记及其之前的推理，对每个候选计算平均 token 对数概率，再用正确候选得分减去最高分错误候选得分。按附录 B.2 的实现，有效输出的奖励为分差的 1.1 倍，无效输出为 −50。使用 `marpo.valid_scale=1.0` 可以直接使用式（9）的分差。
- [优势估计](verl/trainer/ppo/core_algos.py)复用 verl 的 RLOO，用每条轨迹的训练奖励减去同组其余轨迹的平均训练奖励。无效输出也参与计算，优势不做标准差归一化。
- [策略更新](verl/workers/actor/dp_actor.py)使用裁剪目标，按附录 B.4 加入系数为 0.02 的 KL 惩罚和系数为 0.01 的熵奖励。两项只参与策略更新。
- [验证与测试](README.md#evaluation)采用单次贪心解码和标准化后的精确匹配。训练阶段只用验证集评估，测试集留给选定的检查点。

### MACL 如何选择样本

[采样器](marpo/curriculum.py)按式（12）计算有效输出的**原始分差**的均值和总体标准差，分母为有效输出数。只要解析出的标签属于候选集合，即使回答错误或分差为零，也会计入统计。若整组输出都无效，就保留上一次有效统计。没有历史统计的样本仍可通过随机采样进入训练。

例如，8 条轨迹中有 7 条有效且分差均为 +1，另 1 条格式无效。MACL 缓存的均值为 1、标准差为 0。RLOO 收到的训练奖励仍是 7 个 1.1 和 1 个 −50。

1. 首次刷新前，两种训练方案沿用相同的随机打乱顺序。
2. 默认每批 32 条，保留其中 16 条随机样本，其余 16 个位置按原有数据来源和类别分配给边界样本。按排名依次取样，候选不足时从原批次同类样本中补齐，保证批内无重复。
3. 每次策略更新后写入当前批次的统计。每 100 步对缓存中 $d \ge 0.1$ 的样本按来源和类别重新排序一次，新排名从下一批开始生效。

**恢复旧检查点**　v0.1.0 的 MACL 缓存使用包含缩放和格式惩罚的训练奖励。恢复或评估该版本的 MACL 检查点时，请传入 `data.sampler.statistics_source=training_reward`。使用默认的 `raw_margin` 时，请设置新的 `trainer.experiment_name` 开始训练，避免混用两种统计。

代码使用 [Apache-2.0](LICENSE) 许可证。上游代码来源见 [Notice.txt](Notice.txt)。
