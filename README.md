<div align="center">

<img src="docs/assets/memnexus-banner.svg" alt="MemNexus" width="440" />

<br/>

### Separating Semantic Interpretation from Deterministic Execution in Tiered Agent Memory
<sub><strong>面向长程对话的「语义理解—确定性执行」分层可溯源智能体记忆系统</strong></sub>

<br/>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white" height="20" alt="Python 3.11+"></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/Backend-FastAPI-009688?style=flat&logo=fastapi&logoColor=white" height="20" alt="FastAPI"></a>
  <a href="https://react.dev/"><img src="https://img.shields.io/badge/Workbench-React_18_+_TS-61DAFB?style=flat&logo=react&logoColor=black" height="20" alt="React + TypeScript"></a>
  <a href="https://www.sqlite.org/"><img src="https://img.shields.io/badge/Storage-SQLite_WAL_+_FTS5-003B57?style=flat&logo=sqlite&logoColor=white" height="20" alt="SQLite WAL"></a>
  <a href="https://github.com/zhangjinhan-nudt/MemNexus"><img src="https://img.shields.io/badge/API-OpenAI_Compatible-412991?style=flat&logo=openai&logoColor=white" height="20" alt="OpenAI Compatible"></a>
  <a href="#-测试与基准复现"><img src="https://img.shields.io/badge/Tests-1865+_Backend_Passed-2EA44F?style=flat" height="20" alt="Tests Passed"></a>
</p>

<p>
  <a href="#-核心亮点">✨ 核心亮点</a> •
  <a href="#️-系统架构与工作原理">🏗️ 系统架构</a> •
  <a href="#-核心创新点">🔬 核心创新</a> •
  <a href="#-代表性实验表现">📊 实验亮点</a> •
  <a href="#-快速开始">🚀 快速开始</a> •
  <a href="#-核心-api-与交互流程">🔌 API 接口</a> •
  <a href="#-测试与基准复现">🧪 复现指南</a> •
  <a href="#-目录结构与文档导航">📁 文档导航</a>
</p>

</div>

---

## ✨ 核心亮点

**MemNexus** 是一个面向长程多轮对话场景的**可溯源、可核验智能体记忆系统**。不同于将一切交由大模型压缩摘要与自由推理的传统方案，MemNexus 提出**「语义理解与确定性执行分工」**的核心架构：

- **大模型（LLM）**专注做它最擅长的事——理解隐含语境、抽取带适用条件的事实、识别查询意图并组织回答；
- **确定性程序（Deterministic Engine）**接管输入与对象已明确的定位、版本维护、原文引文核验、以及计数/求和/时间差计算；
- **长短期分层记忆（STM + LTM）**与**不可变原始对话库**协同工作，确保每条结论都可精确回溯至原始发言人、时间戳与原句坐标。

<table>
<tr>
<td align="center" width="33%">
  <h3>🎯 语义—执行精准分工</h3>
  <sub>模型负责语义解释，程序接管显式计算与引文核对。<br/><b>同原文证据下净增 +6.27 pp</b>（404 vs 370 题），有效拦截算术与绑定冲突。</sub>
</td>
<td align="center" width="33%">
  <h3>⚡ 少调用 · 半延迟 · 低成本</h3>
  <sub>无需多轮盲目反思检索。<br/>原生问答 <b>LLM 调用减少 63%–66%</b>，中位延迟<b>缩短约 50%</b>，全生命周期 API 费用降低 <b>22.9%</b>。</sub>
</td>
<td align="center" width="33%">
  <h3>🛡️ 100% 逐字可溯源 · 强防幻觉</h3>
  <sub>每条发布结论均绑定不可变原话与精确区间。<br/>LoCoMo 对抗题正确拒答率高达 <b>94.39%</b>（领先 SimpleMem <b>+13.0 pp</b>）。</sub>
</td>
</tr>
</table>

### 为什么需要 MemNexus？

| 对比维度 | 纯摘要记忆（如 Mem0 / SimpleMem 路线） | 长上下文暴力 RAG | **MemNexus (Ours)** |
|:--|:--|:--|:--|
| **细节与条件保真** | 压缩易丢失修饰语、否定与局部细节 | 噪声过大，易引发注意力分散 | **结构化线索定位 + 不可变原文精确回读** |
| **算术与时间推理** | 依赖模型心算，跨会话易漏算/算错 | 依赖模型长文本心算 | **模型绑定操作对象 + 确定性程序执行计算** |
| **答案可审计性** | 摘要二次改写，难以核验原话真伪 | 仅粗粒度文档块引用 | **逐条绑定 `source_id` 与逐字原文引文校验** |
| **对抗 / 不可答防御** | 容易顺着提问语气编造合理幻觉 | 易被相似干扰项误导 | **严格证据约束，证据不足显式拒答** |
| **查询效率与开销** | 多轮反思检索（~6.3 次 LLM 调用/题） | 单次超长上下文 Token 昂贵 | **~2.1–2.3 次调用/题，调用降 63%–66%** |
| **记忆演化一致性** | 覆盖更新易丢失历史轨迹 | 静态切片，难以表达状态更替 | **SQLite WAL 事务 + 版本链 + 可恢复归档** |

---

## 🏗️ 系统架构与工作原理

MemNexus 由**「证据约束写入与长短期演化」**和**「条件融合检索与确定性回答执行」**两条主干闭环组成：

```mermaid
flowchart LR
    subgraph Write["1. 证据约束写入与长短期演化"]
        T["不可变原始对话<br/>(Raw Turns)"] --> EX["模型语义抽取<br/>(事实 · 条件 · 时间 · 坐标)"]
        EX --> STM["短期记忆 (STM)<br/>会话细节与状态快照"]
        STM -->|"安全晋升 / 合并 / 覆盖 / 纠错"| LTM["长期记忆 (LTM)<br/>跨会话复用与版本链"]
        T -.->|"FTS5 · Vector · Hierarchy<br/>可重建索引投影"| IDX["SQLite WAL 权威库"]
        STM -.-> IDX
        LTM -.-> IDX
    end

    subgraph Read["2. 条件融合检索与确定性执行"]
        Q["用户查询"] --> PLAN["模型意图规划<br/>(Query Plan)"]
        PLAN --> RET["三路条件融合检索<br/>词法 · 符号 · 语义"]
        IDX --> RET
        RET --> GND["原文闭环打包<br/>(保留说话人 · 时间 · 否定边界)"]
        GND --> SYN["单次结构化语义绑定<br/>(AnswerTable)"]
        SYN --> EXEC["确定性校验与计算执行<br/>引文核验 · Count / Sum / Temporal"]
        EXEC --> ANS["可审计回答 + 原文出处<br/>+ NDJSON 执行轨迹"]
    end

    classDef store fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e
    classDef llm fill:#ede9fe,stroke:#6d28d9,color:#3b0764
    classDef det fill:#fef3c7,stroke:#b45309,color:#451a03
    class T,STM,LTM,IDX store
    class EX,PLAN,SYN llm
    class RET,GND,EXEC,ANS det
```

### 一个直观例子：MemNexus 如何避免“算错”与“瞎编”？

当用户提问 **“我在几次慈善活动里一共筹了多少钱？”** 时：
1. **检索与原文回读**：系统通过长期/短期记忆定位到分散在不同会话的捐款记录，并从不可变原始对话中还原包含说话人、时间与限定条件的完整原句；
2. **模型做语义绑定**：大模型判断哪些记录真正属于“慈善筹款”（排除无关支出或未发生的计划），提取每笔金额、对象及对应的 `source_id` 与原话引文；
3. **程序做确定性核验与计算**：校验引擎核实每一条引文确实逐字存在于授权原文中、核对单位与算式一致性，最后由确定性求和器算出总金额并发布带出处的回答——若模型自报数值与绑定操作数冲突，程序会立即拦截并触发定向修复。

---

## 🔬 核心创新点

### 1. 语义理解与确定性执行的显式分工
- 将开放的语言理解（对象指代、事件阶段、适用条件、偏好推断）与可形式化的确定性操作（来源权限、逐字引文匹配、集合计数 `count`、金额/数量求和 `sum`、绝对/相对时间区间解析与差值计算 `temporal`）在统一 `AnswerTable` 契约上清晰解耦；
- 保留**单一结构化回答主链**（检索打包 → 单次 synthesis → 确定性校验与计算 → 内容保真渲染），拒绝堆叠冗余推理链或不可审计的黑盒后处理。

### 2. 不可变原文底座与严格来源可追溯性
- 原始对话一经写入即不可篡改，结构化抽取事实与摘要仅作为**可重建的索引投影**，永远不覆盖原始语境；
- 内置证据规则引擎：严格区分用户断言与助手猜测，问句不能自动晋升为既成事实，引文校验强制保留原始说话人、时间戳、否定词与条件边界。

### 3. 事务级长短期记忆生命周期演化
- 支持完整的记忆生命周期操作：`promote`（晋升）、`merge`（同事实证据合并）、`supersede`（现实状态更新）、`correct`（错误更正）、`retract`（撤回）、`defer`（暂缓冲突）、`archive / restore`（可恢复归档，不自动永久删事实）；
- 基于 **SQLite WAL 事务**、幂等 `request_id`、乐观锁（`expected_version` / `expected_revision`）与持久化演化 Outbox，支持崩溃恢复与全版本历史审计。

### 4. 三路条件融合检索与动态预算打包
- 融合 **FTS5/BM25 词法检索**、**主体属性符号精确匹配** 与 **稠密向量语义检索**；
- 根据查询计划自适应调度检索通道（单字段精确查询可跳过冗余向量召回，开放/多跳/比较/时间类问题并发多路召回），并支持两跳显式关系证据扩展与精确字符预算对齐。

### 5. 端到端可视化审计工作台（`memory-ui`）
- 配套基于 **React 18 + TypeScript + Vite** 的交互式工作台，通过 **NDJSON 真实阶段事件流**（`POST /api/v1/sessions/{id}/answer/stream`）实时透明展示查询规划、三路召回候选、预算选择、原文引文与耗时分布；
- 支持浏览器内直接查看长短期记忆层级树、单条记忆版本演化历史与人工介入操作。

---

## 📊 代表性实验表现

以下精选**同模型底座、同对话与问题集、严格可复现**的代表性实验结果，对比主要外部基线 **[SimpleMem (ICML 2026)](https://proceedings.mlr.press/v306/liu26dx.html)**：

### 1. 主基准质量与抗幻觉表现（DeepSeek 原生全量流水线）

> 评测配置：生成模型为 `deepseek-v4.1-flash`（双方均关闭思考、同温度与输出上限）；LoCoMo 覆盖全部 10 段对话 **1,986 题**（1,540 道四类推理题等权宏平均 + 446 道对抗题单列）；LongMemEval-S 覆盖全部 **488 个共同冻结库**（六类等权宏准确率）。

| 基准数据集与任务 | 评测指标 | **MemNexus (Ours)** | SimpleMem | 相对提升 |
|:--|:--|--:|--:|--:|
| **LoCoMo · 推理题** (`n=1,540`) | 四类宏 Token F1 ↑ | **49.98** | 45.97 | **+4.01** *(95% CI `[+2.19, +6.13]`)* |
| **LoCoMo · 推理题** (`n=1,540`) | 四类宏 BLEU-1 ↑ | **43.70** | 38.83 | **+4.88** *(95% CI `[+2.84, +7.17]`)* |
| ↳ *LoCoMo · 时间推理* (`n=321`) | Token F1 ↑ | **66.14** | 59.50 | **+6.64** |
| ↳ *LoCoMo · 多跳推理* (`n=282`) | Token F1 ↑ | **47.04** | 42.57 | **+4.47** |
| ↳ *LoCoMo · 单跳事实* (`n=841`) | Token F1 ↑ | **62.34** | 60.00 | **+2.34** |
| ↳ *LoCoMo · 开放域推断* (`n=96`) | Token F1 ↑ | **24.40** | 21.82 | **+2.58** |
| **LoCoMo · 对抗题** (`n=446`) | 正确拒答率 ↑ | **94.39%** *(421/446)* | 81.39% *(363/446)* | **+13.00 pp** |
| **LongMemEval-S** (`n=488`) | 六类宏准确率 *(原生盲评)* ↑ | **85.62%** *(416/488)* | 84.12% *(415/488)* | **+1.50 pp** |
| **LongMemEval-S** (`n=488`) | 六类宏准确率 *(第三方 GLM-5 盲评)* ↑ | **82.07%** *(404/488)* | 81.00% *(408/488)* | **+1.08 pp** |

### 2. 跨底座查询效率、延迟与成本优势

> 在 **DeepSeek** 与 **Qwen3.5-Flash** 两个不同模型家族的完整原生 QA 流程上，MemNexus 均稳定实现 **63%–66% 的调用节省**与**约 50% 的端到端中位延迟缩减**：

| 模型与数据集（全量原生 QA） | LLM 调用次数 (Ours / SM) | 每题 QA Token (Ours / SM) | QA 阶段费用 (Ours / SM) | 中位延迟 P50 (Ours / SM) |
|:--|--:|--:|--:|--:|
| **DeepSeek · LoCoMo** (`1,986` 题) | **4,069** / 11,030 (**−63.1%**) | **8,047** / 9,340 (**−13.8%**) | **¥18.25** / ¥22.08 (**−17.4%**) | 全周期总费 **−22.9%** *(¥28.66 vs ¥37.16)* |
| **DeepSeek · LME-S** (`488` 题) | **1,065** / 3,115 (**−65.8%**) | **9,711** / 12,795 (**−24.1%**) | **¥5.44** / ¥7.57 (**−28.1%**) | **6.6s** / 13.4s (**−50.7%**) |
| **Qwen3.5-Flash · LoCoMo** (`1,986` 题) | **4,417** / 12,648 (**−65.1%**) | **8,987** / 13,486 (**−33.4%**) | **¥5.66** / ¥8.23 (**−31.2%**) | **7.4s** / 14.9s (**−50.2%**) |
| **Qwen3.5-Flash · LME-S** (`488` 题) | **1,133** / 3,097 (**−63.4%**) | **10,618** / 15,054 (**−29.5%**) | **¥1.79** / ¥2.27 (**−21.3%**) | **13.5s** / 25.7s (**−47.6%**) |

### 3. 关键消融与开源小模型验证

- **核心分工消融（固定相同 488 份 LME-S 原文包，DeepSeek + 第三方 GLM-5 裁判）**：
  仅改变回答方式——让模型直接用自然语言作答正确 **370/488 (`75.82%`)**，而通过 MemNexus 结构化交接并由程序执行计算正确 **404/488 (`82.07%`)**，**净多答对 34 题（+6.27 个百分点，95% CI `[+1.91, +10.79]`）**。
- **逐字可溯源审计**：在 488 题主实验中，440 题提供支持引文，按题去重的 **865 条引文 100% 可在实际发送的不可变原文中精确定位**；另有 9 道首答算式错误但自报数碰巧正确的题目被校验器拦截，修复后 9 题全部答对。
- **开源小模型读端缩放（本地 `Qwen3-8B Q4_K_M`，共享冻结库 69 题 LME-S 配对）**：
  当读端降至本地 8B 量化模型时，确定性执行器有效托住小模型心算退化——**MemNexus 宏准确率 `63.26%` (`44/69`)**，高于同权重 SimpleMem 的 `60.35%` (`42/69`)。
- **诚实边界披露**：在轻量级非思考托管模型（`Qwen3.5-Flash`）上，MemNexus 依然保持 −63%~65% 的调用节省与显著更优的对抗拒答率（LoCoMo 对抗 `86.32% vs 76.46%`、LME 不可答 `23/29 vs 19/29`），但完整原文包与严格结构化交接对极轻量模型带来更高的协议负担，常规题准确率与 SimpleMem 存在小幅差距。完整的跨家族对比与边界审计详见 [`reports/`](reports/README.md)。

### 4. 最新确定性执行与证据装包精简优化（2026-12-08，零首答提示词改动）

在严格保持 `providers.py` 首答提示词**零改动**、仅修补确定性执行器与原文装包边界的前提下，本轮落地了五项可复现机制优化（`1,865` 项后端单测全通过，并在 `488` 题 LME-S + `1,986` 题 LoCoMo 共 `2,474` 题离线回放中通过 `0/727` 原引用丢失门禁）：
- **时间与指代执行器**：`temporal.py` 补齐非整除周数（`W weeks and D days`），`evidence_policy.py` 识别礼貌问句前的陈述型定语从句（`who/which/where/when`），`synthesis.py` 补全精确标量单位恢复、按操作数定位时间报错以及拦截 `operation="count"` 携带非 `1` 分项数量的结构冲突。
- **证据装包减法统一**：`runtime.py` + `grounding.py` 为历史多成员清单保留成员数上限并仅在已授权区间内拼合单行紧邻清单项；当带有明确计划绑定的候选在预算尾端超长时，按称谓不断句原则退回其自身原句/列表项（无绑定背景闲聊绝不硬塞）。

> **同端点 488 题配对验收（`deepseek-v4.1-flash`, `temperature=0`, 统一 `GLM-5` 盲评裁判）**：
> 旧版 `released` `402/488`（宏平均 `81.81%`，技术报错 `3`）→ **新版 `409/488`（宏平均 `83.31%`，`+7` 题 / `+1.50 pp`，95% CI `[-1.21, +4.30]`，技术报错降为 `1`）**，对比同裁判 SimpleMem `408/488`（宏平均 `81.00%`）领先 **`+1` 题 / `+2.31 pp` 宏平均**（95% CI `[-1.98, +6.58]`）。全部 22 道证据包变动题实现 **`2` 胜 `0` 负**，完整实验报告与对比图表见 [`reports/deterministic-refinement-20261207/REPORT.md`](reports/deterministic-refinement-20261207/REPORT.md)。

<p align="center">
  <img src="reports/deterministic-refinement-20261207/mn_vs_sm_category_comparison.png" alt="MemNexus vs SimpleMem Category Comparison (GLM-5 Judge)" width="92%" />
</p>

---

## 🚀 快速开始

### 环境要求
- **Python** `>= 3.11`（后端服务与评测工具）
- **Node.js** `>= 18` + **pnpm**（可选，仅启动可视化前端工作台时需要）
- 任意 **OpenAI 兼容接口** 的大模型服务（DeepSeek、通义千问、OpenAI、vLLM、llama.cpp 等）

### 1. 克隆仓库

```bash
git clone https://github.com/zhangjinhan-nudt/MemNexus.git
cd MemNexus
```

### 2. 配置模型与环境变量

在 `MemNexus/memory-system/` 目录下基于 `.env.example` 创建私有 `.env`（**请勿提交密钥到 Git**）：

```dotenv
# 主对话 / 抽取 / 规划模型（支持任意 OpenAI 兼容服务）
MEMORY_MODEL_BASE_URL=https://api.deepseek.com/v1
MEMORY_MODEL_NAME=deepseek-chat
MEMORY_MODEL_API_KEY=your_api_key_here
MEMORY_MODEL_TIMEOUT=90
MEMORY_MODEL_MAX_TOKENS=4096

# 可选：向量检索 Embedding 服务（未配置时自动降级为 FTS5 词法基线，核心功能仍可用）
MEMORY_EMBEDDING_BASE_URL=http://127.0.0.1:8099/v1
MEMORY_EMBEDDING_NAME=Qwen3-Embedding-0.6B
MEMORY_EMBEDDING_API_KEY=local

# 后台定期维护间隔（秒，设为 0 可关闭）
MEMORY_MAINTENANCE_INTERVAL=300
```

> 💡 **本地 Embedding 服务**：仓库内置了确定性本地嵌入服务脚本 [`MemNexus/memory-system/scripts/qwen_embedding_server.py`](MemNexus/memory-system/scripts/qwen_embedding_server.py)（显式启用 `eager attention + float32 + eval` 保障跨次向量复现一致性）。

### 3. 启动后端服务

```bash
cd MemNexus/memory-system
python -m pip install -e ".[dev]"
python -m agent_memory
```

服务默认监听 `http://127.0.0.1:8088`：
- 交互式 OpenAPI 文档：`http://127.0.0.1:8088/docs`
- 健康与模型状态检查：`GET http://127.0.0.1:8088/health`

### 4. 启动可视化审计工作台（可选）

另开一个终端窗口：

```bash
cd MemNexus/memory-ui
pnpm install --frozen-lockfile
pnpm dev
```

打开浏览器访问 `http://127.0.0.1:5173`（Vite 默认将 `/api` 与 `/health` 代理到 `127.0.0.1:8088`；如后端换端口，可通过 `MEMORY_UI_PROXY_TARGET` 指定）。

---

## 🔌 核心 API 与交互流程

MemNexus 提供清晰、幂等、事务安全的 RESTful API：

| 接口 | 方法 | 说明 |
|:--|:--|:--|
| `/api/v1/sessions` | `POST` | 创建新会话 |
| `/api/v1/sessions/{id}/turns` | `POST` | 写入不可变对话轮次（支持 `request_id` 幂等防重） |
| `/api/v1/answer` | `POST` | 结构化问答（默认先自动整理待处理对话，再检索、打包并确定性执行） |
| `/api/v1/sessions/{id}/answer/stream` | `POST` | 同上流程，以 **NDJSON** 实时流式推送规划、召回、选包与核验阶段事件 |
| `/api/v1/sessions/{id}/extract` | `POST` | 可选：手动触发当前会话积压轮次的结构化抽取 |
| `/api/v1/search` | `POST` | 只读三路混合检索（不触发写入） |
| `/api/v1/memories` | `GET` | 查询长短期记忆列表与来源证据 |
| `/api/v1/memories/{id}/evolve` | `POST` | 执行显式演化（`promote/merge/supersede/correct/retract/archive/restore`） |
| `/api/v1/memories/{id}/history` | `GET` | 查看单条记忆的完整版本演化审计链 |
| `/api/v1/maintenance` | `POST` | 手动触发去重合并、保留策略评估与分层摘要维护 |
| `/api/v1/hierarchy` | `GET` | 获取长短期分层目录与记忆摘要视图 |

<details>
<summary><b>展开查看最小 cURL 调用示例</b></summary>

```bash
# 1. 创建会话
SESSION_ID=$(curl -s -X POST http://127.0.0.1:8088/api/v1/sessions \
  -H "Content-Type: application/json" \
  -d '{"title": "Demo Session"}' | python -c "import sys,json; print(json.load(sys.stdin)['session_id'])")

# 2. 写入对话轮次
curl -s -X POST "http://127.0.0.1:8088/api/v1/sessions/${SESSION_ID}/turns" \
  -H "Content-Type: application/json" \
  -d '{"request_id": "turn-001", "role": "user", "content": "I donated $500 at the charity gala on March 10 and $250 at the bake sale on March 15."}'

# 3. 发起带来源核验与确定性计算的问答
curl -s -X POST http://127.0.0.1:8088/api/v1/answer \
  -H "Content-Type: application/json" \
  -d "{\"session_id\": \"${SESSION_ID}\", \"question\": \"How much did I donate in total across the charity events?\"}"
```

</details>

---

## 🧪 测试与基准复现

### 运行自动化测试套件

```bash
# 后端单元测试与契约回归测试（1,865+ 用例）
cd MemNexus/memory-system
pytest

# 前端 Playwright 端到端测试
cd MemNexus/memory-ui
pnpm test
```

### 拉取基线与复现基准实验

本仓库不包含受版权保护的原始评测数据集、已建记忆库、私有 API 密钥与完整调用账本；全部评测脚本与审计工具位于 [`experiments/`](experiments/README.md)，公开实验汇总位于 [`reports/`](reports/README.md)。

```bash
# 初始化 SimpleMem 基线子模块（请勿向基线上游推送本地适配）
git submodule update --init SimpleMem
```

随后可按 [`baselines/simplemem/README.md`](baselines/simplemem/README.md) 恢复经过审计的公平适配，并参考 [`experiments/README.md`](experiments/README.md) 运行 LongMemEval-S 与 LoCoMo 的配对建库、问答与账本统计。

---

## 📁 目录结构与文档导航

```text
MemNexus/
├── MemNexus/
│   ├── memory-system/          # 核心 Python 后端（FastAPI + SQLite WAL + 检索/打包/执行引擎）
│   │   ├── src/agent_memory/   # 核心源码（runtime, retrieval, grounding, synthesis, long_term 等）
│   │   ├── scripts/            # 本地确定性 Qwen3-Embedding 服务等工具脚本
│   │   ├── tests/              # 1,865+ 后端单元与机制回归测试
│   │   └── ARCHITECTURE.md     # 详细系统架构与接口契约文档
│   └── memory-ui/              # React + TypeScript 可视化记忆审计工作台
├── baselines/simplemem/        # SimpleMem 固定基线版本与公平评测本地适配说明
├── experiments/                # LongMemEval-S / LoCoMo 自动化评测、回放与统计脚本
├── reports/                    # 公开实验报告、配对审计与可视化图表
└── releases/                   # 历史冻结版本说明与校验清单
```

- 📖 **后端详细文档**：[`MemNexus/memory-system/README.md`](MemNexus/memory-system/README.md)
- 🏛️ **系统架构与边界**：[`MemNexus/memory-system/ARCHITECTURE.md`](MemNexus/memory-system/ARCHITECTURE.md)
- 📊 **实验工具与复现说明**：[`experiments/README.md`](experiments/README.md)
- ⚖️ **SimpleMem 基线适配**：[`baselines/simplemem/README.md`](baselines/simplemem/README.md)

---

## 📝 Citation

如果您在研究或工程中使用了 MemNexus 的架构思路或代码，欢迎参考引用（正式论文整理中）：

```bibtex
@misc{memnexus2026,
  title  = {MemNexus: Separating Semantic Interpretation from Deterministic Execution in Tiered Agent Memory},
  author = {Zhang, Jinhan and contributors},
  year   = {2026},
  url    = {https://github.com/zhangjinhan-nudt/MemNexus}
}
```
