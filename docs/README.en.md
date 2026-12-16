<div align="center">

<img src="assets/memnexus-banner.svg" width="100%" alt="MemNexus — Tiered agent memory" />

### Separating Semantic Interpretation from Deterministic Execution

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-246385?style=flat-square)](https://www.python.org/)
[![MemNexus Q](https://img.shields.io/badge/Research_release-Q-13766e?style=flat-square)](https://github.com/zhangjinhan-nudt/MemNexus/tree/mn-q-frozen-20261216)
[![Tests](https://img.shields.io/badge/Offline_tests-41-e18c54?style=flat-square)](#tests)
[![Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-40596a?style=flat-square)](../LICENSE)

[简体中文](../README.md) · **English**

[Quick start](#start)　·　[How it works](#design)　·　[Results](#results)　·　[Reproduce](#tests)　·　[Code map](#source)

</div>

**MemNexus** links long-term event records to the original conversation. The model interprets what happened and under which conditions. The store keeps each turn searchable with its speaker, role and timestamp, even when the writer creates no long-term record for it.

The current research release, [**Q**](../experiments/deftmem_v2/ATTENTION.md), can recover one extra quote before answering. With evidence available, the reader makes one generation call. Writing and local embeddings are separate operations.

<a id="start"></a>

## Quick start

Run the offline example with a sparse checkout. It inserts a pre-interpreted event into an in-memory database and prints evidence from lexical retrieval. No API key, embedding service or benchmark data is needed.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/zhangjinhan-nudt/MemNexus.git
cd MemNexus
git sparse-checkout set experiments/deftmem_v2 docs/assets
python -m pip install numpy httpx
python -m experiments.deftmem_v2.example
```

**Question**　*Where did Lee go?*

```text
[M1] (2024-03-02 | episode:ACTIVE | event_time=2024-03-02) Lee visited the ceramics studio.
  Quote (2024-03-02, Lee/user): "I visited the ceramics studio on Saturday."
```

The first line names Lee explicitly. The second preserves the original phrase *on Saturday* so the reader can check the timing. [See the example](../experiments/deftmem_v2/example.py).

<a id="design"></a>

## How it works

<img src="assets/memnexus-flow.svg" width="100%" alt="The model interprets events. Long-term records link to original turns. Retrieval draws on both and the program verifies proposed calculations." />

1. **Write with provenance.** The model interprets events, people and conditions. The store matches quotations to the original text and preserves the speaker, role and timestamp.
2. **Allocate space to evidence.** Retrieval combines lexical and vector signals. It allocates space using rank and query similarity, then restores the original identifiers and relative order.
3. **Recover a missing detail.** Q searches up to six relevant turns for an unseen sentence or list item. The addition is limited to 160 local tokens. If no complete unit fits, the original evidence stays intact.
4. **Answer and verify.** The reader drafts an answer with citations and can request a sum or date difference. The program checks the operands against the evidence and retains the draft if verification fails.

<details>
<summary><strong>Compare Q and the B baseline on the same store</strong></summary>

With a populated vector-enabled store `db` and query time `timestamp`, compare the evidence returned by each path.

```python
q = db.retrieve(query, as_of=timestamp)
b = db.retrieve(query, as_of=timestamp, supplement=False)
```

B retains semantic allocation, citations and short-term retrieval. Q also allows another quote and a larger evidence budget. This comparison measures the two changes together. [Retrieval settings and fallback behavior, in Chinese](../experiments/deftmem_v2/ATTENTION.md).

</details>

<a id="results"></a>

## Paired results against SimpleMem

On the 1,540 non-adversarial LoCoMo questions, Q improved macro F1 by **7.39** points on DeepSeek and **3.78** on Qwen. Mean QA token use fell by **75.2%** and **74.5%**, respectively. Neither LongMemEval-S accuracy difference reached statistical significance.

<img src="assets/memnexus-results.svg" width="100%" alt="Mean QA tokens on a log scale against LoCoMo macro F1 and LongMemEval-S accuracy. Q scores 53.36 and 51.80 on LoCoMo, and 85.17% and 82.09% on LongMemEval-S." />

[Chart data](assets/memnexus-results.csv) · [Vector figure](assets/memnexus-results.svg)

| Benchmark | Backbone | Questions | SimpleMem | MemNexus Q | Difference and 95% CI |
| :--- | :--- | ---: | ---: | ---: | ---: |
| LoCoMo · macro F1 | DeepSeek | 1,540 | 45.97 | **53.36** | +7.39 [5.06, 9.75] |
| LoCoMo · macro F1 | Qwen | 1,540 | 48.02 | **51.80** | +3.78 [1.77, 6.08] |
| LME-S · accuracy | DeepSeek | 381 | 84.51% | 85.17% | +0.66 [−2.69, 4.07] |
| LME-S · accuracy | Qwen | 483 | 80.12% | 82.09% | +1.97 [−1.24, 5.22] |

> **Scope**　These questions informed development. Each system built its own memory. Q averages two answers per question and SimpleMem uses one historical answer. Both systems completed all write windows on 230 of the paired Qwen LME-S histories. On that subset SimpleMem scored 77.39% and Q scored 79.35%.

<details>
<summary><strong>BLEU-1, adversarial questions, scoring and limitations</strong></summary>

| Backbone | System | Macro BLEU-1 ↑ | Two-choice accuracy ↑ | QA tokens / question ↓ |
| :--- | :--- | ---: | ---: | ---: |
| DeepSeek | SimpleMem | 38.83 | 81.39% | 9,340 |
| DeepSeek | MemNexus Q | **47.09** | **86.10%** | **2,729** |
| Qwen | SimpleMem | 41.36 | 76.46% | 13,463 |
| Qwen | MemNexus Q | **45.25** | **88.00%** | **3,141** |

- **LoCoMo** spans ten dialogues. F1 and BLEU-1 give equal weight to four categories. The 446 adversarial questions use a fixed abstention option A and are scored separately by the abstention flag. The chart excludes these items. The table here includes all 1,986 questions in QA usage. We count input and output across QA calls, excluding construction, judging and local embeddings.
- **LongMemEval-S** reports per-question accuracy with `deepseek-v4.1-flash` as the common judge. Both systems completed all write windows on the 381 paired DeepSeek histories. Some historical stores include later turns from the same day.
- **Statistics.** Backbones were `deepseek-v4.1-flash` and `qwen3.5-flash-2026-02-23`. Intervals use 20,000 paired bootstrap resamples of dialogues or question families. Holm-adjusted two-sided sign-flip p-values for the four primary comparisons are 0.0156, 0.0176, 0.7647 and 0.5169 in table order.
- **Release trade-off.** Averaged equally over four primary metrics, Q improved by 0.68 points over B. Qwen adversarial accuracy fell from 89.35% to 88.00%, exceeding the original one-point tolerance. Six questions went from correct in both runs to incorrect in both runs. [Details in Chinese](../experiments/deftmem_v2/ATTENTION.md).

</details>

<a id="tests"></a>

## Reproduce the checks

Frozen source [`mn-q-frozen-20261216`](https://github.com/zhangjinhan-nudt/MemNexus/tree/mn-q-frozen-20261216) · [`e63afb8e`](https://github.com/zhangjinhan-nudt/MemNexus/commit/e63afb8e6ff3c8abe3218ba65a91a68722ea5642)

After the quick start, cache the pinned `tokenizer.json` once. The 41 tests then use local inputs and mocked models without paid requests.

```bash
python -m pip install pytest huggingface_hub tokenizers
python -c "from huggingface_hub import hf_hub_download as get; from experiments.deftmem_v2.store import EMBED_MODEL, EMBED_REVISION; get(EMBED_MODEL, 'tokenizer.json', revision=EMBED_REVISION)"
python -m pytest -q experiments/deftmem_v2
```

<details>
<summary><strong>Vector retrieval, model configuration and evaluation</strong></summary>

- [LocalEmbedder](../experiments/deftmem_v2/store.py) uses [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) at `http://127.0.0.1:8099/v1/embeddings` by default. Check the weight revision, FP32 and eager settings before using the [example server](../MemNexus/memory-system/scripts/qwen_embedding_server.py). In a sparse checkout, run `git sparse-checkout add MemNexus/memory-system/scripts` to fetch it.
- Point `MEMNEXUS_ACCOUNTS` to a private JSON file outside the repository. Each item in the array needs `id`, `base_url` and `api_key`. The default account ID is `default`. Keep credentials out of version control.
- The [client](../experiments/deftmem_v2/llm_client.py) sends `enable_thinking=false` by default and requires a compatible endpoint. QA is capped at 700 output tokens. One generation refers to a logical request. Retries can incur additional charges. Verify provider parameters and rates first.
- Reproducing benchmark scores also requires the datasets, write windows, embedding service, model access and scoring pipeline. The offline example skips model-based writing, vector supplementation and answer generation.

</details>

<a id="source"></a>

## Code map

| Component | Implementation | Check |
| :--- | :--- | :--- |
| Records and quote anchors | [models.py](../experiments/deftmem_v2/models.py) | [Offline example](../experiments/deftmem_v2/example.py) |
| Semantic writing and source checks | [writer.py](../experiments/deftmem_v2/writer.py) | [Source relinking](../experiments/deftmem_v2/test_relink.py) |
| Hybrid retrieval and evidence allocation | [store.py](../experiments/deftmem_v2/store.py) | [Allocation tests](../experiments/deftmem_v2/test_attention.py) |
| Sentence boundaries and extra evidence | [handoff_spans.py](../experiments/deftmem_v2/handoff_spans.py) | [Q tests](../experiments/deftmem_v2/test_supplement.py) |
| Answer generation and arithmetic | [reader.py](../experiments/deftmem_v2/reader.py) | [Date sources](../experiments/deftmem_v2/test_date_sources.py) |

The [earlier service and workbench](../MemNexus/memory-system/README.md) use a separate implementation. Current research code lives in [experiments/deftmem_v2](../experiments/deftmem_v2/).

---

<div align="center"><sub>MemNexus　·　DeftMem research prototype　·　<a href="../LICENSE">Apache License 2.0</a></sub></div>
