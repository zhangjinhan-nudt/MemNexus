<div align="center">

<img src="docs/assets/memnexus-banner.svg" width="100%" alt="MemNexus — Tiered agent memory" />

### 让模型理解对话，让程序沿着来源找回证据

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-246385?style=flat-square)](https://www.python.org/)
[![MemNexus Q](https://img.shields.io/badge/Research_release-Q-13766e?style=flat-square)](https://github.com/zhangjinhan-nudt/MemNexus/tree/mn-q-frozen-20261216)
[![Tests](https://img.shields.io/badge/Offline_tests-41-e18c54?style=flat-square)](#tests)
[![Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-40596a?style=flat-square)](LICENSE)

**简体中文** · [English](docs/README.en.md)

[快速开始](#start)　·　[工作原理](#design)　·　[实验结果](#results)　·　[复现与测试](#tests)　·　[代码导航](#source)

</div>

**MemNexus** 是一个分层智能体记忆系统。长期记忆保存模型解释过的事件和适用条件，短期记忆保留带说话人和时间的原话。即使一段对话没有被写成长期卡，后续提问时仍然能检索它。

当前研究版本 [**Q**](experiments/deftmem_v2/ATTENTION.md) 在回答前回查原话，最多补入一句完整证据。有证据时，读端只需一次生成调用。写入和本地向量计算另计。

<a id="start"></a>

## 快速开始

下面的示例可以离线运行。它把一条已解释的事件写入内存数据库，按词面检索并打印模型将看到的证据。无需 API 密钥、向量服务或评测数据。

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/zhangjinhan-nudt/MemNexus.git
cd MemNexus
git sparse-checkout set experiments/deftmem_v2 docs/assets
python -m pip install numpy httpx
python -m experiments.deftmem_v2.example
```

**提问**　*Where did Lee go?*

```text
[M1] (2024-03-02 | episode:ACTIVE | event_time=2024-03-02) Lee visited the ceramics studio.
  Quote (2024-03-02, Lee/user): "I visited the ceramics studio on Saturday."
```

第一行把代词 *I* 还原为 Lee，方便后续检索。第二行保留了 Lee 说的 *on Saturday*，方便回答者核对时间。[查看示例源码](experiments/deftmem_v2/example.py)

<a id="design"></a>

## 一条记忆如何参与回答

<img src="docs/assets/memnexus-flow.svg" width="100%" alt="原话独立保存，模型生成带来源的长期卡。检索同时读取两层记忆，模型作答后由程序核验计算。" />

1. **写入时保留出处。** 模型解释事件、人物和适用条件。程序把引文与原文位置对应起来，保存说话人、身份和时间。
2. **提问时分配证据空间。** 检索融合词面和向量信号。系统根据原有排名与问题相似度分配空间，在送给读端前恢复证据的编号和相对顺序。
3. **回答前回查细节。** Q 从最多六轮相关原话中挑选尚未展现的完整句子或列表项。新增内容最多占 160 个本地 token，放不下就保留原包。
4. **回答时核验计算。** 模型组织答案、引用证据并提出可选操作。程序核对操作数与来源后执行求和或日期差。核验未通过时保留模型草稿。

<details>
<summary><strong>在同一份记忆库上比较 Q 和原版 B</strong></summary>

下面假设 `db` 已经写入记忆并接入本地向量服务，`timestamp` 为查询时间。

```python
q = db.retrieve(query, as_of=timestamp)
b = db.retrieve(query, as_of=timestamp, supplement=False)
```

B 保留原有的语义分配、引文与短期记忆检索。Q 额外允许补回原句，同时增加了可用空间。两者差值包含选句和容量的共同影响。[完整检索条件与回退行为](experiments/deftmem_v2/ATTENTION.md)

</details>

<a id="results"></a>

## 与 SimpleMem 的同题比较

在 LoCoMo 的 1,540 道普通题上，Q 的四类宏 F1 在 DeepSeek 和 Qwen 上分别提高 **7.39** 和 **3.78** 分，平均每题 QA token 分别减少 **75.2%** 和 **74.5%**。LongMemEval-S 上两组准确率差异均未达到统计显著。

<img src="docs/assets/memnexus-results.svg" width="100%" alt="横轴为每题问答 token 对数刻度。Q 的 LoCoMo 宏 F1 为 53.36 和 51.80，LongMemEval-S 正确率为 85.17% 和 82.09%。" />

[下载图中数据](docs/assets/memnexus-results.csv) · [查看矢量图](docs/assets/memnexus-results.svg)

| 数据集与指标 | 底座 | 题数 | SimpleMem | MemNexus Q | 配对差值与 95% 区间 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| LoCoMo · 宏 F1 | DeepSeek | 1,540 | 45.97 | **53.36** | +7.39 [5.06, 9.75] |
| LoCoMo · 宏 F1 | Qwen | 1,540 | 48.02 | **51.80** | +3.78 [1.77, 6.08] |
| LME-S · 正确率 | DeepSeek | 381 | 84.51% | 85.17% | +0.66 [−2.69, 4.07] |
| LME-S · 正确率 | Qwen | 483 | 80.12% | 82.09% | +1.97 [−1.24, 5.22] |

> **结果范围**　以上为已用于开发的题目，两系统分别建库。Q 取两轮题内均值，SimpleMem 沿用历史单答。LME-S 的 Qwen 配对中，双方写入窗口全部完整的有 230 题，正确率分别为 SimpleMem 77.39%、Q 79.35%。

<details>
<summary><strong>BLEU-1、双选抗干扰、计分方式与局限</strong></summary>

| 底座 | 系统 | 宏 BLEU-1 ↑ | 双选成功率 ↑ | 全部题 QA token / 题 ↓ |
| :--- | :--- | ---: | ---: | ---: |
| DeepSeek | SimpleMem | 38.83 | 81.39% | 9,340 |
| DeepSeek | MemNexus Q | **47.09** | **86.10%** | **2,729** |
| Qwen | SimpleMem | 41.36 | 76.46% | 13,463 |
| Qwen | MemNexus Q | **45.25** | **88.00%** | **3,141** |

- **LoCoMo** 包含 10 段对话。普通题的 F1 和 BLEU-1 按四类等权计算。446 道双选题固定 A 为“未提及”，按拒答标记单列。上图只计普通题，本表用量含全部 1,986 题。QA token 汇总问答阶段各请求的输入与输出，建库、判分及本地向量计算另计。
- **LongMemEval-S** 按同题逐题计算正确率，统一使用 `deepseek-v4.1-flash` 判分。DeepSeek 配对的 381 座库双方写入均完整。部分历史库含同日较晚轮次。
- **统计** 使用 `deepseek-v4.1-flash` 与 `qwen3.5-flash-2026-02-23`。按对话或题族配对重抽 20,000 次计算区间。对四项主比较的双侧符号翻转检验做 Holm 校正，按上表行序，校正后的 p 值为 0.0156、0.0176、0.7647、0.5169。
- **版本取舍**　与 B 相比，Q 的四个主指标等权平均增加 0.68 分。Qwen 双选从 89.35% 降到 88.00%，降幅超过原定的 1 个百分点容许值。六题在两轮中都从正确变为失分。[回归分析与版本边界](experiments/deftmem_v2/ATTENTION.md)

</details>

<a id="tests"></a>

## 复现与测试

冻结版本 [`mn-q-frozen-20261216`](https://github.com/zhangjinhan-nudt/MemNexus/tree/mn-q-frozen-20261216) · [`e63afb8e`](https://github.com/zhangjinhan-nudt/MemNexus/commit/e63afb8e6ff3c8abe3218ba65a91a68722ea5642)

完成快速开始后，运行以下命令。首次需要下载固定版本的 `tokenizer.json`。缓存就绪后，41 项测试使用本地数据或模拟模型，不发起付费请求。

```bash
python -m pip install pytest huggingface_hub tokenizers
python -c "from huggingface_hub import hf_hub_download as get; from experiments.deftmem_v2.store import EMBED_MODEL, EMBED_REVISION; get(EMBED_MODEL, 'tokenizer.json', revision=EMBED_REVISION)"
python -m pytest -q experiments/deftmem_v2
```

<details>
<summary><strong>完整向量检索、模型接口与评测依赖</strong></summary>

- 向量检索使用 [LocalEmbedder](experiments/deftmem_v2/store.py) 和 [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)。默认服务地址为 `http://127.0.0.1:8099/v1/embeddings`。运行[服务示例](MemNexus/memory-system/scripts/qwen_embedding_server.py)时请核对权重版本、FP32 和 eager 设置。精简克隆可用 `git sparse-checkout add MemNexus/memory-system/scripts` 获取脚本。
- 将 `MEMNEXUS_ACCOUNTS` 指向仓库外的私有 JSON 文件。文件为数组，每项含 `id`、`base_url` 和 `api_key`，默认账户 ID 为 `default`。不要把密钥提交到仓库。
- [模型客户端](experiments/deftmem_v2/llm_client.py)默认发送 `enable_thinking=false`，需要后端支持。问答最多输出 700 token。一次生成指一次逻辑调用，网络重试可能增加实际请求和费用。使用前请核对供应商的参数和单价。
- 重现实验表还需要准备原始数据、写入窗口、向量服务、模型和评分流程。离线示例不执行自动写入、向量补句或模型回答。

</details>

<a id="source"></a>

## 代码导航

| 功能 | 实现 | 验证 |
| :--- | :--- | :--- |
| 记忆对象与原话锚点 | [models.py](experiments/deftmem_v2/models.py) | [本地示例](experiments/deftmem_v2/example.py) |
| 语义写入与来源校验 | [writer.py](experiments/deftmem_v2/writer.py) | [引文回链](experiments/deftmem_v2/test_relink.py) |
| 混合检索与证据分配 | [store.py](experiments/deftmem_v2/store.py) | [语义分配](experiments/deftmem_v2/test_attention.py) |
| 原句边界与补充 | [handoff_spans.py](experiments/deftmem_v2/handoff_spans.py) | [Q 的行为测试](experiments/deftmem_v2/test_supplement.py) |
| 回答与计算 | [reader.py](experiments/deftmem_v2/reader.py) | [日期来源](experiments/deftmem_v2/test_date_sources.py) |

[早期服务与可视化工作台](MemNexus/memory-system/README.md) 使用独立实现。当前研究代码位于 [experiments/deftmem_v2](experiments/deftmem_v2/)。

---

<div align="center"><sub>MemNexus　·　DeftMem research prototype　·　<a href="LICENSE">Apache License 2.0</a></sub></div>
