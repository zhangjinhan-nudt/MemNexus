<div align="center">

<img src="docs/assets/memnexus-banner.svg" width="440" alt="MemNexus" />

### Separating Semantic Interpretation from Deterministic Execution in Tiered Agent Memory

让模型理解对话，让程序定位证据、维护记忆，并执行有依据的计算。

[![Python](https://img.shields.io/badge/Python-3.11%2B-356C91?style=flat-square)](https://www.python.org/)
[![Research](https://img.shields.io/badge/DeftMem--v2-B%20%C2%B7%20S%20enabled-24776C?style=flat-square)](experiments/deftmem_v2/)
[![License](https://img.shields.io/badge/License-Apache--2.0-576480?style=flat-square)](LICENSE)

[工作原理](#design)　·　[本地体验](#start)　·　[实验结果](#results)　·　[源码导航](#source)

</div>

<a id="design"></a>

## 一句话，如何变成一条可复用的记忆？

假设 Lee 在 3 月 2 日说过 *“I visited the ceramics studio on Saturday.”*。几个月后再问他去哪儿了，系统可以从长期卡定位到陶艺工作室，再沿着来源指针找回 Lee 当时的原话。问两次参观相隔几天时，模型还要指出两次参观各自对应的日期和证据。

<img src="docs/assets/memnexus-flow.svg" width="100%" alt="对话理解、长期事实卡与短期原话、检索与证据分配、回答与计算" />

| 阶段 | 模型与程序各做什么 |
| --- | --- |
| 写入 | 模型解释事件与适用条件。程序检查引文与原话的对应关系，保存说话人、身份、时间和来源。 |
| 检索 | 程序融合向量和词面检索，按需补充短期原话。语义分配 S 在裁剪前用原始顺序与余弦相似度的平均百分位分配空间。 |
| 回答 | 模型用选中的证据组织答案。对日期差，程序核验可见、已引用的日期来源，条件不满足时保留草稿。 |

当前研究实现位于 [`experiments/deftmem_v2`](experiments/deftmem_v2/)，保留版 B 默认开启 S。原 [服务与可视化工作台](MemNexus/memory-system/README.md) 使用独立代码路径。

<a id="start"></a>

## 本地体验

在仓库根目录运行。示例将一条已解释的事实写入内存数据库，通过词面检索打印卡片和原话。无需密钥、模型服务或评测数据。

```bash
python -m pip install numpy httpx
python -m experiments.deftmem_v2.example
```

```text
[M1] (2024-03-02 | episode:ACTIVE | event_time=2024-03-02) Lee visited the ceramics studio.
  Quote (2024-03-02, Lee/user): "I visited the ceramics studio on Saturday."
```

<details>
<summary><strong>运行 30 项测试，检查来源、预算和计算行为</strong></summary>

首次运行需要缓存固定版本的分词器。以下下载仅获取 tokenizer.json。测试使用模拟模型或本地输入。

```bash
python -m pip install pytest huggingface_hub tokenizers
python -c "from huggingface_hub import hf_hub_download as get; from experiments.deftmem_v2.store import EMBED_MODEL, EMBED_REVISION; get(EMBED_MODEL, 'tokenizer.json', revision=EMBED_REVISION)"
python -m pytest -q experiments/deftmem_v2
```

</details>

<details>
<summary><strong>接入自己的模型与语义检索</strong></summary>

完整检索使用 [LocalEmbedder](experiments/deftmem_v2/store.py) 连接本地 Qwen3-Embedding-0.6B 服务，默认地址为 `http://127.0.0.1:8099/v1/embeddings`。接入写入、回答服务时，将 `MEMNEXUS_ACCOUNTS` 指向仓库外的私有 JSON 文件。文件内容为数组，每项包含 `id`、`base_url` 和 `api_key`，默认账户 ID 为 `default`。请勿提交凭据。

真实服务调用可能产生费用。客户端的参考单价用于估算，运行前需自行核对服务商价格与支出限制。公开包提供核心模块、示例和测试，完整评测还需单独准备数据、向量服务、模型调用与评分流程。

</details>

<a id="results"></a>

## 与 SimpleMem 的同题比较

**LoCoMo**　每个模型 10 段对话，共 1,986 题。普通题 1,540 道，按四类宏平均报告 F1 和 BLEU-1。双选题 446 道，单独计算成功率。

| 底座 | 系统 | F1 ↑ | BLEU-1 ↑ | 双选 ↑ | QA tokens / 题 ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen | SimpleMem | 48.02 | 41.36 | 76.46% | 13,463 |
| | **MemNexus** | **50.92** | **44.38** | **89.91%** | **3,100** |
| DeepSeek | SimpleMem | 45.97 | 38.83 | 81.39% | 9,340 |
| | **MemNexus** | **52.59** | **46.39** | **85.87%** | **2,694** |

**LongMemEval-S**　统一使用 DeepSeek 判分。Qwen 的完整库子集包含在共同作答子集中。两个底座的覆盖范围不同。

| 底座 | 配对范围 | 题数 | SimpleMem | MemNexus |
| :--- | :--- | ---: | ---: | ---: |
| Qwen | 共同作答 | 483 | 79.92% | **81.57%** |
| Qwen | 两侧建库完整 | 230 | 76.96% | **80.22%** |
| DeepSeek | 共同作答 | 100 | **86.00%** | 85.00% |

> **阅读口径**　2026-12-14 开发记录。每个系统使用对应底座各自建库、作答，型号为 Qwen3.5-Flash-2026-02-23 和 DeepSeek-v4.1-Flash。SimpleMem 复用历史单次回答，MemNexus 报告两轮均值。QA 用量仅包含问答阶段的输入和输出。LongMemEval-S 未覆盖完整 500 题，当前差异不足以说明稳定领先。以上比较反映整套系统的表现，单个模块的贡献需另外做消融。

<a id="source"></a>

## 源码导航

| 想了解的内容 | 从这里开始 |
| --- | --- |
| 记忆对象与引文格式 | [models.py](experiments/deftmem_v2/models.py) · [本地示例](experiments/deftmem_v2/example.py) |
| 语义写入与原话校验 | [writer.py](experiments/deftmem_v2/writer.py) · [来源回归测试](experiments/deftmem_v2/test_relink.py) |
| 混合召回、短期回查与预算 | [store.py](experiments/deftmem_v2/store.py) · [handoff_spans.py](experiments/deftmem_v2/handoff_spans.py) · [S 的开关与原理](experiments/deftmem_v2/ATTENTION.md) |
| 答案生成与确定性计算 | [reader.py](experiments/deftmem_v2/reader.py) · [日期边界测试](experiments/deftmem_v2/test_date_sources.py) |
| 早期服务、工作台与历史实验 | [服务文档](MemNexus/memory-system/README.md) · [历史说明](https://github.com/zhangjinhan-nudt/MemNexus/blob/38fbc4c8c771734793feb1231babc6df063536d0/README.md) |

<div align="center"><sub>MemNexus · DeftMem research prototype · <a href="LICENSE">Apache License 2.0</a></sub></div>
