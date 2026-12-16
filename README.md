<div align="center">

<img src="docs/assets/memnexus-banner.svg" width="440" alt="MemNexus" />

### Separating Semantic Interpretation from Deterministic Execution in Tiered Agent Memory

让模型理解对话，让程序定位证据、维护记忆，并执行有依据的计算。

[![Python](https://img.shields.io/badge/Python-3.11%2B-356C91?style=flat-square)](https://www.python.org/)
[![Research](https://img.shields.io/badge/DeftMem--v2-Q%20%C2%B7%20single%20call-24776C?style=flat-square)](experiments/deftmem_v2/)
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
| 检索 | 程序融合向量和词面检索，按需补充短期原话。语义分配 S 在裁剪前按原始顺序与余弦相似度的平均百分位分配空间。Q 还可在原包后追加一条带出处的原句。 |
| 回答 | 模型用选中的证据组织答案。对日期差，程序核验可见、已引用的日期来源，条件不满足时保留草稿。 |

当前研究实现位于 [`experiments/deftmem_v2`](experiments/deftmem_v2/)，完整向量检索默认使用 [Q](experiments/deftmem_v2/ATTENTION.md)。用 `supplement=False` 复现 B，两者都启用语义分配 S。原 [服务与可视化工作台](MemNexus/memory-system/README.md) 使用独立代码路径。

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
<summary><strong>运行 41 项测试，检查来源、预算和计算行为</strong></summary>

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

实验配置使用支持 `enable_thinking=false` 的接口，问答最多输出 700 token。若接口拒绝该字段，客户端不会移除该字段重发。真实服务调用可能产生费用。客户端的参考单价用于估算，运行前需自行核对服务商价格与支出限制。公开包提供核心模块、示例和测试，完整评测还需单独准备数据、向量服务、模型调用与评分流程。

</details>

<a id="results"></a>

## 与 SimpleMem 的同题比较

**LoCoMo**　10 段对话。1,540 道普通题按四类等权计算 F1 和 BLEU-1。446 道抗干扰题固定 A 为“未提及”，成功率按原拒答标记计算。QA 用量按全部 1,986 题统计。

| 底座 | 系统 | 宏 F1 ↑ | 宏 BLEU-1 ↑ | 抗干扰 ↑ | QA tokens / 题 ↓ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Qwen | SimpleMem | 48.02 | 41.36 | 76.46% | 13,463 |
| | **MemNexus Q** | **51.80** | **45.25** | **88.00%** | **3,141** |
| DeepSeek | SimpleMem | 45.97 | 38.83 | 81.39% | 9,340 |
| | **MemNexus Q** | **53.36** | **47.09** | **86.10%** | **2,729** |

**LongMemEval-S**　同题逐题正确率。两系统统一使用 DeepSeek-v4.1-Flash 裁判。Qwen 的完整库是共同作答题的子集。

| 底座 | 配对范围 | 题数 | SimpleMem | MemNexus Q |
| :--- | :--- | ---: | ---: | ---: |
| Qwen | 共同作答 | 483 | 80.12% | 82.09% |
| Qwen | 双方库完整 | 230 | 77.39% | 79.35% |
| DeepSeek | 共同作答且双方库完整 | 381 | 84.51% | 85.17% |

> 2026-12-16 已曝光开发数据。两系统用对应底座分别建库、作答，型号为 Qwen3.5-Flash-2026-02-23 和 DeepSeek-v4.1-Flash。SimpleMem 沿用历史单答，Q 取两轮均值。LoCoMo 两个宏 F1 增益通过四项比较的 Holm 校正，LME-S 均未显著。历史库覆盖不全，部分库含同日较晚轮次。QA token 含问答各请求输入与输出，不含建库、判分或本地向量计算。

Q 相比 B 的四个主指标等权平均增加 0.68 分。Qwen 抗干扰从 89.35% 降到 88.00%，超过原定 1 个百分点容许值。保留此次筛选未通过的记录，最终选择接受这项取舍。详见[运行条件与对照](experiments/deftmem_v2/ATTENTION.md)。

<a id="source"></a>

## 源码导航

| 想了解的内容 | 从这里开始 |
| --- | --- |
| 记忆对象与引文格式 | [models.py](experiments/deftmem_v2/models.py) · [本地示例](experiments/deftmem_v2/example.py) |
| 语义写入与原话校验 | [writer.py](experiments/deftmem_v2/writer.py) · [来源回归测试](experiments/deftmem_v2/test_relink.py) |
| 混合召回、短期回查与预算 | [store.py](experiments/deftmem_v2/store.py) · [handoff_spans.py](experiments/deftmem_v2/handoff_spans.py) · [Q、B 与语义分配](experiments/deftmem_v2/ATTENTION.md) |
| 答案生成与确定性计算 | [reader.py](experiments/deftmem_v2/reader.py) · [日期边界测试](experiments/deftmem_v2/test_date_sources.py) |
| 早期服务、工作台与历史实验 | [服务文档](MemNexus/memory-system/README.md) · [历史说明](https://github.com/zhangjinhan-nudt/MemNexus/blob/38fbc4c8c771734793feb1231babc6df063536d0/README.md) |

<div align="center"><sub>MemNexus · DeftMem research prototype · <a href="LICENSE">Apache License 2.0</a></sub></div>
