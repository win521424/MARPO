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
- [优势估计](verl/trainer/ppo/core_algos.py)复用 verl 的 RLOO，减去同组其余轨迹的平均奖励，不做标准差归一化。
- [课程采样](marpo/curriculum.py)每 100 步更新优先级，默认预留 50% 的样本位置用于按类别挑选边界样本，保持每批的类别数量。采样器状态随检查点保存。
- [验证与测试](README.md#evaluation)采用单次贪心解码和标准化后的精确匹配。训练阶段只用验证集评估，测试集留给选定的检查点。

代码使用 [Apache-2.0](LICENSE) 许可证。上游代码来源见 [Notice.txt](Notice.txt)。
