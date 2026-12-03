<h1 align="center">MemNexus</h1>
<p align="center"><strong>面向长程对话的可溯源智能体记忆系统</strong></p>
<p align="center">让语言模型解释对话，让程序复用已有解释、找回原话并执行计算。</p>
<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#记忆如何工作">工作原理</a> ·
  <a href="#实验进展">实验结果</a> ·
  <a href="experiments/README.md">评测工具</a>
</p>

## 记忆如何工作

MemNexus 把对话中的事实、适用条件和原文出处一起保存。短期记忆保留会话细节，长期记忆保存可跨会话复用的信息。即使一个细节尚未进入长期记忆，后续问题仍可以通过来源索引读回原话。

```mermaid
flowchart LR
    A[会话原文] --> B[模型解释事实与条件]
    B --> C[短期记忆]
    C -->|跨会话复用| D[长期记忆]
    Q[用户问题] --> R[查询规划与检索]
    C --> R
    D --> R
    R --> E[按来源读回原文]
    E --> F[模型绑定回答对象与依据]
    F --> G[程序核对引文并执行显式运算]
    G --> H[带依据的回答]
    classDef memory fill:#e0f2ef,stroke:#31796e,color:#163b35
    classDef model fill:#e9edfb,stroke:#6378ae,color:#202d50
    classDef execution fill:#fff2dc,stroke:#b68942,color:#4b3517
    class C,D memory
    class B,F model
    class E,G execution
```

例如，回答“两次活动一共筹了多少钱”时，模型判断哪些记录属于这两次活动，并指出金额及出处。程序核对引文后执行求和。即使加法完全正确，漏选一次活动仍会导致答案错误，因此评测还要追踪每个必要前提是否进入最终证据包。[系统架构](MemNexus/memory-system/ARCHITECTURE.md)

## 实验进展

**2026-12-03 · 双底座配对读端实验。** 在各自冻结的记忆库上，MemNexus 研究版 A 与 SimpleMem 使用相同底座，分别回答 487 道 LongMemEval-S 和 1,986 道 LoCoMo。表中是本项目实测；GitHub 主分支保存的是 12 月 1 日发布实现。LME-S 使用 GLM-5 评审。

| 底座 | 系统 | LME-S 宏准确率 ↑ | LoCoMo 宏 Token F1 ↑ | LoCoMo 宏 BLEU-1 ↑ | LoCoMo 对抗题判对 ↑ |
|:--|:--|--:|--:|--:|--:|
| Qwen3.5-Flash | MemNexus A | 73.08 | 42.17 | 37.01 | **385 / 446** |
| | SimpleMem | **75.94** | **47.57** | **40.79** | 341 / 446 |
| DeepSeek-V4.1-Flash | MemNexus A | 78.71 | 41.61 | 36.15 | **390 / 446** |
| | SimpleMem | **83.21** | **45.17** | **38.20** | 362 / 446 |

LME-S 对六类题等权平均。LoCoMo 的 F1 和 BLEU-1 对 1,540 道普通题按四类等权平均，另列 446 道对抗题。前三列均为百分制。

**结果解读。** 两种底座上，MemNexus 在 LoCoMo 对抗题都答对了更多题，SimpleMem 在两套基准的总体主指标上领先。LME-S 的共同差距集中在多会话、时间推理和历史助手回复。近期选包实验能找回个别遗漏事实，但尚未在两个数据集上取得稳定净收益。本轮复用上游规划与记忆库，只计回答及修复时，MemNexus 的 token 和估算费用均高于 SimpleMem；端到端成本还需纳入建库和查询规划。[历史公开实验与图表](reports/README.md)

## 快速开始

从仓库根目录运行，使用 Python 3.11 或更高版本。

```bash
cd MemNexus/memory-system
python -m pip install -e ".[dev]"
python -m agent_memory
```

启动后打开本机的 [API 文档](http://127.0.0.1:8088/docs)。模型接入、环境变量和前端启动方法见[后端使用说明](MemNexus/memory-system/README.md)。

### 复现对比实验

在仓库根目录运行 `git submodule update --init SimpleMem` 获取固定版本，然后按[基线适配说明](baselines/simplemem/README.md)配置 [SimpleMem](https://github.com/aiming-lab/SimpleMem)。[实验工具说明](experiments/README.md)列出了运行入口，[历史冻结记录](releases/2026-11-25/README.md)保留了对应版本的配置。原始对话、已建记忆库、密钥与完整调用账本保存在仓库之外。
