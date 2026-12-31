# disagg-grpo-sys：面向双 PCIe 5.0 Switch 8 卡拓扑的活体双引擎训推分离 GRPO 系统

面向单机 **8×MTT S4000（4+4 双 PCIe 5.0 Switch，同 Switch 4 卡高速域 MPB `40.5 GB/s`，跨 Switch `16.2 GB/s`，无 NVLink/MTLink）** 与通用多卡 GPU 集群的 **36 层全量 Qwen3-8B 活体双引擎（`vLLM V1 + FSDP2`）训推分离 GRPO（Group Relative Policy Optimization）强化学习后训练系统**。

本项目历经 **Phase 3 原生框架闭环**、**Phase 4 生产级活体双引擎（`vLLM 0.29.1 V1` + `PyTorch FSDP2`）升级**，演进至 **Phase 5 长思维链（`2048`-tok）三臂离策略因果消融与活体双引擎全链路 Perfetto Trace 取证**，围绕长思维链（CoT）强化学习后训练的四大核心系统瓶颈——**跨引擎 15.26 GiB 全参零磁盘 MCCL 权重热同步**、**1K–8K 跨区间变长 CoT Roofline 混合代价打包**、**Rollout 长尾气泡与训推配比失衡**、**真实数学推理离策略 GRPO 长程收敛与边界审计**——提供端到端可复现实现、严格数学/位级等价性校验以及全量真机消融评测。全部数据均基于真实 **36 层 Qwen3-8B 权重** 与官方 **GSM8K / `hendrycks_math`（Level 3–5）+ 固定 150 题 `MATH-500` 留出集** 在 8×MTT S4000 上实测产生，沉淀 **7 张 220-DPI 中文分析图** 与 **2 份完整 8 卡 Perfetto Trace**（Phase 3 原生闭环 `grpo_4p4t_partial.trace.json.gz` + Phase 5 活体双引擎 `grpo_vllm_fsdp_4p4t.trace.json.gz`）。

---

## 一、核心实测成果一览

| 实验维度 | 关键实测结论（全部严格对齐 `results/s4000_8gpu/` 原始数据） | 原始证据 |
| :--- | :--- | :--- |
| **2048-tok 长思维链三臂消融（`05b`）与高异步 `IS > 2.0` 压力边界（`05c`）** | `4P+4T` 活体双引擎在 `max_tokens=2048`（Rollout 占比升至 `61.88%` 成为关键瓶颈，20 步、`lr=2e-6`, `β_KL=0.01`）下对比 `bulk_sync` / `partial_clipped_s2` / `partial_unclipped_s4`：**`partial_clipped_s2`** 将 Rollout 气泡由 `58.82%` 压至 **`14.09%`（`4.17×`）**（`unclipped_s4` 达 `13.94% / 4.22×`），步均 Rollout 由 `134.56 s` 降至 **`92.13 s`（`1.461×`）**，20 步总墙钟由 `4,666.2 s` 压至 **`3,813.9 s`（`-18.3%`，净省 `852.3 s`）**，留出 `MATH-500` 总体 **`76.00% → 79.33%`（`+3.33 pp`）**、L3–5 **`65.35% → 70.30%`（`+4.95 pp`）**；进一步在 **`05c` 压力测试**（`lr=1e-5, β_KL=0.005, max_tokens=1536, 15 步`）将 `global_max_is_ratio` 推至 **`4.46 / 5.25`**，实证在 `staleness ≤ 2`、`is_capped_frac ≤ 0.086%` 的稀疏尾部下，标准 PPO-clip（`0.2`）+ `grad_clip=1.0` 已吸收 `IS=5.25` 尾部，`lr=1e-5` 引发的 KL 漂移（`0.220`）才是主导退化因素，未出现“仅靠 IS 上限裁剪即赢”的虚假剪刀差 | [05b_grpo_2048_ablation_summary.json](results/s4000_8gpu/05b_grpo_2048_ablation_summary.json) / [05c_is_stress_ablation_steps.csv](results/s4000_8gpu/05c_is_stress_ablation_steps.csv) / [05c_is_stress_ablation_eval.csv](results/s4000_8gpu/05c_is_stress_ablation_eval.csv) / [05c_is_stress_ablation_summary.json](results/s4000_8gpu/05c_is_stress_ablation_summary.json) |
| **活体双引擎 4P+4T Perfetto Trace 取证（Phase 5 `04b`）** | 实采活体 `vLLM V1 (GPU 0–3) + FSDP2 (GPU 4–7) + MCCL Refit` 全链路 Perfetto Trace（`grpo_vllm_fsdp_4p4t.trace.json.gz`, `10.12 MiB` gzip 离线归档）：以亚毫秒级单调时钟锚点 `__disagg_grpo_clock_anchor__` 融合 **`493,029` 条事件**（`492,756` Kineto + `273` 叠加事件）、**`38,610` 条真实 MUSA GPU 核函数**与 **`10` 条跨引擎进程轨**；单步串行等效 **`81.64 s`**（`31.78 s` Rollout + `46.93 s` Train + `2.93 s` Refit @ `5.198 GB/s`），实测并发重叠仅 **`49.95 s`（`1.634×` 重叠加速，隐藏 `31.69 s`）** | [grpo_vllm_fsdp_4p4t_trace_summary.json](results/s4000_8gpu/grpo_vllm_fsdp_4p4t_trace_summary.json) |
| **活体双引擎跨引擎 MCCL 权重热同步（Phase 4）** | 真实 8 卡 `vLLM V1 + FSDP2` 活体协同（实证 MUSA `is_sleep_mode_available() == False`，构成训推分离硬性动机）：经 `StatelessProcessGroup + PyNcclCommunicator + worker_extension_cls` 零磁盘热更 `15.26 GiB`（399 张量），**512 MiB 分桶 MCCL 耗时 `2,910.4 ms`（`4P+4T`, `10.0×` vs 磁盘 `29.05 s`） / `1,881.2 ms`（`6P+2T`, `17.3×` vs 磁盘 `32.46 s`）**；`vLLM load_weights` 由 `447.4 ms` 压至 **`97.0 ms`（`4.6×`）**；峰值暂存由 `15.26 GiB / 1.16 GiB` 封顶至 **`256 MiB`**；严格验证更新前 `PreDiff = 4.88e-4 > 0` → 更新后 `qkv_proj`/`gate_up_proj` 拆回全 399 张量 **`PostDiff = 0.0`（位级一致）**；`block_size=32` 解锁原生 C++ FlashAttn，活体 Rollout 吞吐跃升至 **`584.1–732.8 tok/s`（`2.07×–2.64×` vs Phase-3 PyTorch）** | [04_vllm_fsdp_disagg.csv](results/s4000_8gpu/04_vllm_fsdp_disagg.csv) / [04_vllm_fsdp_disagg.json](results/s4000_8gpu/04_vllm_fsdp_disagg.json) |
| **40 步官方 `hendrycks_math` + `MATH-500` 收敛验证（Phase 4）** | 4P+4T 活体双引擎跑满 40 步官方 `hendrycks_math` L3–5（`16 prompts × G=8 = 128 轨迹/步`, `max_tokens=1024`, `lr=1e-6`, `IS clip=2.0`, `max_staleness=2`）：固定 150 题留出集 `MATH-500` 上 **`partial_rollout` 最终达 `76.67%`（`+2.67 pp` vs Step 0），L3–5 难题达 `66.34%`（`+2.97 pp`）**，持平并反超 `bulk_sync`（`74.00%` / `62.38%`）；同时将 Rollout 长尾气泡由 `38.19%` 压至 **`13.35%`（`-65.0% / 2.86×`）**、40 步净省墙钟 **`406 s`**（`9,295 → 8,889 s`），全程 `KL` 均值仅 **`0.00124`**（`< 0.0044`，Clip `0.11%`），证实零离策略精度退化 | [05_grpo_convergence_eval.csv](results/s4000_8gpu/05_grpo_convergence_eval.csv) / [05_grpo_convergence_steps.csv](results/s4000_8gpu/05_grpo_convergence_steps.csv) / [05_grpo_convergence_summary.json](results/s4000_8gpu/05_grpo_convergence_summary.json) |
| **1K–8K 变长打包跨区间消融 vs `veRL` 默认（Phase 4）** | 跨 `1K / 2K / 4K / 8K` 四区间实测（12L `Qwen3-8B`, 8 卡）：诚实证实纯二次项 `lpt_l2` 在 `4K / 8K` 因 Token 总量失衡（`1.28×–1.36×`）反而较 `veRL` 默认 `greedy_tokens` **劣化 `-10.7% / -10.2%`**；本文 Roofline 标定混合代价 **`hybrid_cost`（$\alpha \sum L + \beta \sum L^2$，$L^* = 41.9\text{K}$）** 在全部 4 个区间全胜，稳居 **`16.7–17.0k tok/s`**，相对 `veRL` 默认提速 **`+7.7% / +15.8% / +8.8% / +16.4%`**、相对 `padded` 提速 **`2.24×–2.59×`**，FP32 梯度等价误差仅 **`8.20e-8`** | [02b_varlen_crossover_8k.csv](results/s4000_8gpu/02b_varlen_crossover_8k.csv) / [02b_varlen_crossover_8k.json](results/s4000_8gpu/02b_varlen_crossover_8k.json) |
| **Phase 3 同框架 15.26 GiB 权重同步 & 128–2048 打包基线** | 单框架同进程组 `01_weight_sync` 分桶 MCCL 达 `973.8 / 969.8 ms`（`35.1×–35.2×` vs 磁盘，峰值暂存 `256 MiB`，`MaxAbsDiff=0.0`）；`02_varlen_pack`（`128–2048`）实证 `greedy_tokens` `2.71×` vs `padded`（`MaxGradDiff=3.73e-9`）并首次发现 $O(L)/O(L^2)$ 边界，直接催生 Phase 4 的 `hybrid_cost` | [01_weight_sync.csv](results/s4000_8gpu/01_weight_sync.csv) / [02_varlen_pack.csv](results/s4000_8gpu/02_varlen_pack.csv) |
| **Phase 3 原生 36L GSM8K GRPO 六组受控对照** | 六组编排全跑通（30 步奖励全有限、KL 稳定于 `[2.35e-4, 3.91e-4]`、`SyncMaxDiff = 0.0`）：**`disagg_6p2t + partial_rollout`** 将单步耗时由 `colocated + bulk_sync` 的 `40.52 s` 压降至 **`27.95 s`（`-31.0%`）**，15.62 s 训练完全异步掩盖于 25.87 s Rollout 中；`Partial Rollout` 将长尾气泡从 `16.29%–27.46%` 彻底清零至 **`0.00%`** | [03_grpo_e2e.csv](results/s4000_8gpu/03_grpo_e2e.csv) / [03_grpo_e2e.json](results/s4000_8gpu/03_grpo_e2e.json) |
| **MUSA/vLLM/FSDP2 五项硬核工程突破** | ① `vLLM` `block_size=16 → 32` 绕过 `mp_22` Python 回退恢复原生 C++ FlashAttn（`18.5×–42×`）；② `_CPUOffloadAdamW` 释放每卡 **`16.38 GiB`** 显存同时保留 FP32 主权重防 `lr=1e-6` BF16 ULP 下溢；③ `512-tok` + `65,536-vocab` `lm_head` 分块重计算（AC）兼顾防 `muBLAS` INT32 溢出与省 10+ GiB Logits 显存；④ 不对称 microbatch FSDP2 虚拟零梯度对齐防通信死锁；⑤ 独立 `fully_shard(model.embed_tokens)` 将 2 卡根单元缓冲砍半 **`4.64 → 2.32 GiB`** | [src/disagg_grpo/dual_engine.py](src/disagg_grpo/dual_engine.py) / [src/disagg_grpo/vllm_refit_worker.py](src/disagg_grpo/vllm_refit_worker.py) / [src/disagg_grpo/grpo_system.py](src/disagg_grpo/grpo_system.py) |

---

## 二、系统架构与双 PCIe 5.0 Switch 拓扑映射

> **硬件与强基线环境披露**：全部实验均运行于真实 8×摩尔线程 **MTT S4000**（`mp_22` 架构，48 GiB GDDR6/卡，4+4 双 PCIe 5.0 Switch：左域 GPU `0–3` / 右域 GPU `4–7` 同域高速 `MPB` `40.5 GB/s`，跨 Switch 经 Root Complex 骤降至 `16.2 GB/s`），统一启用 MCCL 强基线环境变量 **`MCCL_BUFFSIZE=8388608`、`MCCL_MIN_NCHANNELS=28`、`MCCL_MAX_NCHANNELS=28`**（避免未调参默认小缓冲制造虚假加速），模型采用真实 **36 层 `Qwen3-8B`**（`hidden=4096, intermediate=12288, Q=32, KV=8, vocab=151936`）与真实 **GSM8K `train.jsonl`** 数学推理题库。

```mermaid
flowchart LR
    subgraph SW0["左 PCIe 5.0 Switch (GPU 0-3 / 0-5, 同域 MPB 40.5 GB/s)"]
        R0["活体 vLLM 0.29.1 V1 Worker\n(block_size=32 原生 C++ FlashAttn\n+ worker_extension_cls 原位 load_weights)"]
        RS["Rollout 调度器\n(Bulk-Sync vs Partial Rollout\nbudget=256 + max_staleness=2)"]
        RV["可验证规则奖励器\n(GSM8K / hendrycks_math / MATH-500\n+ GRPO 组内优势归一化)"]
        R0 --> RS --> RV
    end

    subgraph XLINK["跨 Switch 低速边界 (16.2 GB/s)"]
        Q["异步轨迹流式队列\n(Token ID + behavior log_probs + 标量奖励)"]
        WS["跨引擎分桶 MCCL 权重热同步\n(StatelessProcessGroup + PyNcclCommunicator\n256-512 MiB 封顶 + qkv/gate_up 拆回验 0.0)"]
    end

    subgraph SW1["右 PCIe 5.0 Switch (GPU 4-7 / 6-7, 同域 MPB 40.5 GB/s)"]
        VP["Roofline 混合代价变长打包器\n(α·ΣL + β·ΣL², 不对称 microbatch 对齐)"]
        TR["FSDP2 Actor 训练器\n(FP32 主权重 + _CPUOffloadAdamW 省 16.38 GiB\n+ 512-tok/65536-vocab lm_head 分块 AC)"]
        VP --> TR
    end

    RV -->|"完整组轨迹"| Q --> VP
    TR -->|"FSDP2 full_tensor → 跨引擎零磁盘热更 (15.26 GiB)"| WS -->|"原位 load_weights"| R0
```

系统支持三种受控 8 卡编排模式，用于定量测量“训推资源配比”与“异步调度”的独立贡献：
1. **`colocated`（8 卡时分复用基线）**：8 卡同步执行 Rollout，全员屏障后切入 8 卡 FSDP2 训练，单步总时串行叠加（`Step ≈ Rollout + Train + WeightSync`）。
2. **`disagg_4p4t`（拓扑对齐 4P+4T 分离）**：左 Switch 4 卡（GPU `0–3`）专职 Rollout，右 Switch 4 卡（GPU `4–7`）专职 FSDP2 训练（`dp_shard=4` 通信完全锁在高速同域 Switch 内），训推通过流式队列完全并行重叠（`Step ≈ max(Rollout, Train) + WeightSync`）。
3. **`disagg_6p2t`（长思维链高推理配比 6P+2T）**：针对 CoT 生成耗时远大于反传的推理重负载特征，将 6 卡（GPU `0–5`）分配给 Rollout、2 卡（GPU `6–7`，同 Switch 内 `dp_shard=2`）分配给 FSDP2 训练，进一步压缩关键路径 Rollout 耗时。

---

## 三、详细真机实测结果与分析

### 1. 实验 1 & 实验 2：15.26 GiB 权重热同步与长尾 CoT（128–2048）变长打包消融

![Qwen3-8B权重热同步与长尾CoT变长打包消融](docs/figures/fig1_weight_sync_and_varlen.png)

#### 1.1 36 层全量 Qwen3-8B（15.26 GiB BF16，399 张量）跨进程权重热同步（[01_weight_sync.csv](results/s4000_8gpu/01_weight_sync.csv)）

| 同步策略 | 桶/通信次数 | 总耗时 (ms) | 相对磁盘提速 | 有效带宽 (GB/s) | Pack / Comm / Unpack (ms) | 峰值暂存显存 | `MaxAbsDiff` | 位级一致 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `disk`（磁盘中转） | 1 | 34,167.7 | `1.00×` | 0.45 | 5,049.4 / 11,136.9 / 15,570.5 | 15.26 GiB (`15,622.6 MiB`) | `0.0` | `True` |
| `per_tensor`（逐张量广播） | 399 | **950.8** | `35.94×` | **16.05** | 1.3 / 360.7 / 0.1 | 1.16 GiB (`1,187.0 MiB`) | `0.0` | `True` |
| **`bucketed_256m`**（256 MiB 分桶） | 82 | **973.8** | **`35.09×`** | **15.67** | 9.4 / 3.3 / 0.01 | **`256.0 MiB` (`-98.4%`)** | **`0.0`** | **`True`** |
| **`bucketed_512m`**（512 MiB 分桶） | 34 | **969.8** | **`35.23×`** | **15.73** | 9.4 / 1.7 / 0.01 | **`512.0 MiB` (`-96.7%`)** | **`0.0`** | **`True`** |

> **关键发现**：在 8 卡跨双 Switch 上，有效广播带宽已完全打满跨 Switch `16.2 GB/s` 物理屋顶线（利用率 `96.7%–99.0%`）；相比 `per_tensor` 需为单个 `embed_tokens`/`lm_head` 张量预留 `1.16 GiB` 暂存且易在显存吃紧时触发碎片 OOM，**`bucketed_256m`** 通过自动切片大张量将峰值暂存显存严格封顶在 **`256 MiB`**，仅付出 `2.4%`（`23 ms`）微弱打包开销，同时严格维持全 399 张量 **`MaxAbsDiff = 0.0`**。

#### 1.2 长尾 CoT（`128..2048`，64 条序列，12 层 8 卡）变长打包消融（[02_varlen_pack.csv](results/s4000_8gpu/02_varlen_pack.csv)）

| 打包与跨卡分配策略 | 单步耗时 (ms) | 相对 Padded 提速 | 有效吞吐 (tok/s) | $\sum L_i^2$ 不均衡度 | Token 不均衡度 | 实测慢卡拖尾比 | 峰值显存 (GiB) | 数学等价性 (`LossDiff / MaxGradDiff`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `padded`（常规右填充） | 7,028.6 | `1.00×` | 5,441.9 | 1.763× | 1.401× | 1.313× | 21.41 | 基线 |
| **`greedy_tokens`**（Token 均分打包） | **2,598.0** | **`2.71×`** | **14,722.7** | 1.620× | **1.183×** | **1.189×** | 13.79 (`-35.6%`) | **`0.0` / `3.73e-9`** |
| **`lpt_l2`**（$\sum L_i^2$ LPT 打包） | 3,269.1 | **`2.15×`** | 11,700.3 | **1.056×** | 1.483× | 1.505× | **13.46 (`-37.1%`)** | **`0.0` / `3.73e-9`** |

> **诚实边界实证（$O(L)$ vs $O(L^2)$ 代价交叉点）**：Padding-Free 打包本身带来 **`2.15×–2.71×`** 端到端提速与 **`-35.6% ~ -37.1%`** 显存节省，且全参反向梯度误差低至 `3.73e-9`；但一个关键的负向/边界发现是——**在 `128..2048` 序列长度区间内，`greedy_tokens` 显著快于 `lpt_l2`（`2,598.0` vs `3,269.1 ms`）**。定量归因如下：对于 `Qwen3-8B`（`H=4096, I=12288`），单层线性投影/MLP 计算量与 token 数成线性关系 $O(L \cdot H^2)$，而自注意力二次项 $O(L^2 \cdot H)$ 仅在序列长度超过 $L \gg 4K\text{–}8K$ 时才反超线性项；`lpt_l2` 虽然把各卡 $\sum L_i^2$ 完美压平至 `1.056×`，代价是把大量短序列堆到同一张卡上，反而将 Token 数不均衡度推高到 `1.483×`（实测慢卡拖尾比 `1.505×` 精准贴合 `1.483×`）。**生产建议**：短中长 CoT（$\le 2K$）使用 `greedy_tokens` 或混合代价 $w_1 \sum L_i + w_2 \sum L_i^2$，超长推理链（$> 4K\text{–}8K$）切换至 `lpt_l2`。

---

### 2. 实验 3：8 卡 36 层全量 Qwen3-8B + 真实 GSM8K 端到端 GRPO 六组对比

![8卡36层Qwen3-8B端到端GRPO步时分解与气泡清零](docs/figures/fig2_grpo_e2e_and_bubble.png)

完整 6 组受控运行（每组 5 步真实 GSM8K 采样 + 规则校验 + FSDP2 GRPO 更新 + 15.26 GiB 全参权重热同步，[03_grpo_e2e.csv](results/s4000_8gpu/03_grpo_e2e.csv) / [03_grpo_e2e.json](results/s4000_8gpu/03_grpo_e2e.json)）：

| 编排模式 | 调度策略 | 单步总时 (s) | 相对基线步时 | Rollout (s) | Train (s) | 权重同步 (s) | Rollout 气泡率 | 端到端吞吐 (tok/s) | 5 步均准确率 | `SyncMaxDiff` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `colocated` | `bulk_sync` | 40.52 | 基线 | 32.77 | 6.67 | 1.06 | 16.29% | 261.01 | 72.1% | `0.0` |
| `colocated` | `partial_rollout` | 35.74 | `-11.8%` | 28.21 | 6.44 | 1.07 | **0.00%** | 233.72 | 76.8% | `0.0` |
| `disagg_4p4t` | `bulk_sync` | 40.26 | `-0.7%` | 38.20 | 13.54 *(掩盖)* | 1.91 | 27.46% | 260.89 | 75.4% | `0.0` |
| `disagg_4p4t` | `partial_rollout` | 30.02 | `-25.9%` | 27.97 | 9.38 *(掩盖)* | 1.91 | **0.00%** | 236.94 | 69.4% | `0.0` |
| `disagg_6p2t` | `bulk_sync` | 35.65 | `-12.0%` | 33.63 | 21.26 *(掩盖)* | 1.84 | 22.21% | **292.85** (`+12.2%`) | 73.3% | `0.0` |
| **`disagg_6p2t`** | **`partial_rollout`** | **27.95** | **`-31.0%`** | **25.87** | **15.62 *(全掩盖)*** | **1.86 (`6.7%`)** | **0.00%** | **283.45** (`+8.6%`) | **75.5%** | **`0.0`** |

> **核心系统洞察**：
> 1. **为何 `4P+4T + bulk_sync`（`40.26 s`）几乎没快过 `colocated`（`40.52 s`）？** 因为 36 层 GSM8K CoT 生成耗时远大于反传（`colocated` 下 Rollout `32.77 s` vs Train `6.67 s`，推理占比近 `5:1`）。切成 `4P+4T` 后推理卡减半导致 Rollout 涨至 `38.20 s`，虽然成功掩盖了 `13.54 s` 训练，但跨 Switch 权重同步由 `1.06 s` 增至 `1.91 s`，总体近乎打平。
> 2. **只有“配比匹配 + 消除气泡”双管齐下才释放最大红利**：先通过 `6P+2T` 把推理/训练卡比例调至 `3:1`（`Train = 15.62 s < Rollout = 25.87 s`，训练被完全隐藏且不再浪费空闲训练卡），再叠加 **`Partial Rollout`** 将 `22.21%` 长尾气泡彻底清零至 **`0.00%`**，最终将单步耗时压至全场最优 **`27.95 s`（`-31.0%`）**，权重热同步仅占步时的 **`6.7%`**。
> 3. **吞吐口径的诚实说明**：`partial_rollout` 的单步固定预算截断会产生略少于 `bulk_sync` 全长尾自然结束的单步 token 总量（跨步续写计入下一轮），因此 `disagg_6p2t + bulk_sync` 取得峰值单步 token 吞吐 **`292.85 tok/s`**，而 `disagg_6p2t + partial_rollout` 在维持 **`283.45 tok/s`** 高吞吐的同时带来最短策略更新周期 **`27.95 s`** 与 `0.00%` 槽位空转气泡。

---

### 3. 真实 GSM8K 奖励稳定性与 6P+2T 2 卡 FSDP2 根单元 OOM 根因修复

![真实GSM8K奖励轨迹与6P2TFSDP2根单元OOM修复](docs/figures/fig3_gsm8k_reward_and_fsdp_fix.png)

#### 工程排障硬核记录（MTT S4000 真实踩坑与修复）
1. **`disagg_6p2t` 2 卡 FSDP2 根单元 OOM 定位与 1 行修复**：
   - **现象**：`disagg_4p4t`（4 卡训练，每卡分片权重 `~3.8 GiB`）稳定跑通，但切换至 `disagg_6p2t`（仅 GPU `6–7` 2 卡训练，单卡 48 GiB）在反传阶段触发显存不足 OOM。
   - **根因**：仅对 36 层 `model.layers[i]` 调用 `fully_shard` 后，根模块 `fully_shard(model)` 会把剩余未切分的 `embed_tokens [151936×4096]` 与 `lm_head [151936×4096]` 合并到同一个根 FSDP2 通信单元中（合计 `1.245B` 参数）。在 `reduce_dtype=torch.float32` 策略下，该根单元单次 ReduceScatter 需分配高达 **`4.64 GiB`** 的连续 FP32 梯度扁平缓冲区，在 2 卡高参数分片水位下直接击穿 48 GiB 显存碎片红线。
   - **修复**：在 [src/disagg_grpo/grpo_system.py](src/disagg_grpo/grpo_system.py) 中增加独立切分 **`fully_shard(model.embed_tokens, mesh=mesh, mp_policy=mp_policy)`**，将根单元单次峰值连续缓冲精确砍半至 **`2.32 GiB`（`-50.0%`）**，`disagg_6p2t` 两组模式零错跑通。
2. **MTT S4000 `muBLAS` BF16 `lm_head` 反向 INT32 溢出防线**：
   - 当 `vocab_size = 151,936` 且 `hidden_size = 4096` 时，`lm_head` 反向 `dW` GEMM 索引偏移触碰 32 位整型上限。`_lm_head_linear_safe` 在 `vocab_size > 65536` 时沿词表维按 `65,536` 自动分块计算，叠加 `compute_token_log_probs` 沿 token 维 `512` 分块，兼顾数值精确、防溢出与低激活显存。
3. **跨异构进程组 `DeviceMesh` 防死锁与 Perfetto Trace 安全导出**：
   - 在 `disagg_4p4t`/`disagg_6p2t` 下，全员 8 卡进程统一按固定顺序创建 `train_pg` 与 `rollout_pg`，再用 `DeviceMesh.from_group(train_pg, ...)` 构造训练子网，彻底避免仅训练卡调用 `init_device_mesh` 引发的 MCCL 建组死锁；Trace 导出采用 Kineto 稳态单步捕获 + `gzip` 压缩 + `os._exit(0)` 规避 `torch_musa` Profiler 析构挂起。

---

### 4. Phase 4 实验 02b：`1K–8K` 变长打包交叉点消融 vs `veRL` 默认（[02b_varlen_crossover_8k.csv](results/s4000_8gpu/02b_varlen_crossover_8k.csv)）

![1K-8K变长打包跨区间实测与失衡根因剖析](docs/figures/fig4_varlen_crossover_8k.png)

> **为何必须从纯 `lpt_l2` 升级为 Roofline 混合代价 `hybrid_cost`？** 在 Phase 3 实验 02 发现 `128–2048` 区间纯 $\sum L_i^2$ 均衡落后后，Phase 4 将评测扩展至 `1K / 2K / 4K / 8K` 四档（12 层 `Qwen3-8B`, 8 卡 FSDP2 + AC），以 `veRL` 默认的 `greedy_tokens`（均衡 $\sum L_i$）为主强基线，系统对比 `padded`、`greedy_tokens`、`lpt_l2` 与硬件 Roofline 标定的混合代价 **`hybrid_cost`（$\alpha \sum L_i + \beta \sum L_i^2$，解析/标定拐点 $L^* = 41.9\text{K}$）**：

| 序列长度区间 | `padded` 吞吐 (tok/s) | `veRL` 默认 `greedy_tokens` (tok/s) | 纯 `lpt_l2` (tok/s, vs 默认) | **`hybrid_cost` (tok/s, vs 默认 / vs padded)** | `lpt_l2` `TokImb / L2Imb` | **`hybrid_cost` `TokImb / L2Imb / HybImb`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1K` (`128–1024`, 64 条) | 7,495.3 | 15,830.5 | 15,950.9 (`+0.8%`) | **17,048.8 (`+7.7%` / `2.27×`)** | `1.100 / 1.007` | **`1.009 / 1.088 / 1.008`** |
| `2K` (`256–2048`, 64 条) | 6,630.3 | 14,626.0 | 16,207.9 (`+10.8%`) | **16,939.3 (`+15.8%` / `2.55×`)** | `1.085 / 1.006` | **`1.010 / 1.058 / 1.011`** |
| `4K` (`512–4096`, 48 条) | 6,574.1 | 15,635.8 | **13,962.8 (`-10.7%` 劣化)** | **17,010.5 (`+8.8%` / `2.59×`)** | **`1.283`** `/ 1.006` | **`1.043 / 1.250 / 1.033`** |
| `8K` (`1024–8192`, 32 条) | 7,480.5 | 14,390.8 | **12,928.0 (`-10.2%` 劣化)** | **16,749.4 (`+16.4%` / `2.24×`)** | **`1.364`** `/ 1.017` | **`1.043 / 1.159 / 1.025`** |

> **诚实边界与机理解释**：在 `1K–8K` 全区间内（均远小于 `Qwen3-8B` 线性/二次算力打平拐点 $L^* \approx 41.9\text{K}$），线性 MLP/投影耗时仍占主导。因此纯 `lpt_l2` 在 `4K / 8K` 虽然把 `L2Imb` 压至 `1.006 / 1.017`，却把 `TokImb` 推高至 **`1.283× / 1.364×`**，导致吞吐反而比 `veRL` 默认**劣化 `-10.7% / -10.2%`**；而 `hybrid_cost` 按真实 Roofline 权重同时将 `TokImb` 压至 `1.009–1.043×`、`L2Imb` 压至 `1.058–1.250×`、`HybImb` 锁死在 **`1.008–1.033×`**，跨全区间稳定输出 **`16.7–17.0k tok/s`**（相对 `veRL` 默认提速 **`+7.7% ~ +16.4%`**，FP32 梯度等价验证 `LossDiff = 4.77e-7, MaxGradDiff = 8.20e-8`）。

---

### 5. Phase 4 实验 04：活体双引擎（`vLLM V1 + FSDP2`）跨引擎 MCCL 权重热同步与 Rollout 跃升（[04_vllm_fsdp_disagg.csv](results/s4000_8gpu/04_vllm_fsdp_disagg.csv)）

![活体双引擎跨引擎MCCL权重热同步与Rollout吞吐跃升](docs/figures/fig5_vllm_fsdp_refit.png)

> **真实生产级双引擎协同**：在 8×MTT S4000 上，左侧 `P` 张卡运行独立 `vLLM 0.29.1 V1` 活体引擎进程（挂载自定义 `DisaggGrpoVllmWorkerExtension`），右侧 `T` 张卡运行独立 `PyTorch FSDP2` 训练进程组；同时程序实测 `current_platform.is_sleep_mode_available() == False`（MUSA 当前不支持 CUDA `cuMem` 级别的 `vLLM` Sleep Mode 原位显存卸载，从硬件机制上证实了训推分离的必要性）。训练更新后，Trainer 全员对称执行 `FSDP2 full_tensor()` 聚合，由 Rank 0 经 `StatelessProcessGroup + PyNcclCommunicator` 直接向全部 `P` 个活体 `vLLM` Worker 流式广播，接收端调用 `model_runner.model.load_weights()` 原位更新融合参数（`qkv_proj` / `gate_up_proj`），再通过无损拆回融合张量对全 399 张量做更新前/后逐元素比对（[04_vllm_fsdp_disagg.json](results/s4000_8gpu/04_vllm_fsdp_disagg.json)）：

| 拓扑 | 同步模式 | 桶数 | 总耗时 (ms) | 相对磁盘提速 | 有效带宽 (GB/s) | Pack / Comm / `load_weights` (ms) | 峰值暂存显存 | 更新前 `PreDiff` → 更新后 `PostDiff` | 位级一致 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4P+4T` | `disk_reload` | 1 | 29,053.4 | `1.00×` | 0.525 | 7,215.2 / 8.4 / 14,176.0 | 15.26 GiB | `4.95e-4` → `0.0` | `True` |
| `4P+4T` | `per_tensor_mccl` | 399 | 2,982.0 | `9.74×` | 5.116 | 2,022.7 / 2,523.7 / 438.2 | 1.16 GiB | `4.88e-4` → `0.0` | `True` |
| `4P+4T` | `bucketed_256m_mccl` | 82 | 2,924.4 | `9.93×` | 5.217 | 2,017.6 / 2,776.1 / 142.6 | **`256.0 MiB`** | `4.88e-4` → `0.0` | `True` |
| **`4P+4T`** | **`bucketed_512m_mccl`** | 34 | **2,910.4** | **`9.98×`** | **5.242** | 2,007.2 / 2,802.5 / **98.3** | `512.0 MiB` | `4.88e-4` → **`0.0`** | **`True`** |
| `6P+2T` | `disk_reload` | 1 | 32,459.9 | `1.00×` | 0.470 | 9,841.0 / 8.5 / 15,876.1 | 15.26 GiB | `5.19e-4` → `0.0` | `True` |
| `6P+2T` | `per_tensor_mccl` | 399 | 1,951.2 | `16.64×` | 7.819 | 984.5 / 1,497.9 / 447.4 | 1.16 GiB | `4.88e-4` → `0.0` | `True` |
| `6P+2T` | `bucketed_256m_mccl` | 82 | 1,895.2 | `17.13×` | 8.050 | 989.9 / 1,747.6 / 138.7 | **`256.0 MiB`** | `4.88e-4` → `0.0` | `True` |
| **`6P+2T`** | **`bucketed_512m_mccl`** | 34 | **1,881.2** | **`17.25×`** | **8.110** | 979.0 / 1,775.9 / **97.0** | `512.0 MiB` | `4.88e-4` → **`0.0`** | **`True`** |

- **Rollout 引擎吞吐跃升（`block_size=32` 关键突破）**：相比 Phase 3 原生 PyTorch Rollout（`4P+4T: 260.9 tok/s`, `6P+2T: 292.9 tok/s`），活体 `vLLM V1` 引擎将聚合生成吞吐推升至 **`4P+4T: 584.1 (GSM8K) / 687.6 (MATH-500) tok/s`（`2.24× / 2.64×`）** 与 **`6P+2T: 606.2 / 732.8 tok/s`（`2.07× / 2.50×`）**；训推异步重叠后 `6P+2T` 单步由 `44.45 s` 压至 **`37.18 s`（`1.195×`）**，端到端有效吞吐达 **`695.7 tok/s`**（`4P+4T` 达 `640.2 tok/s`，训练峰值显存稳控 `40.71 GiB`）。
- **为何 `6P+2T` 热同步比 `4P+4T` 快 `1.03 s`？** `4P+4T` 训练侧为保证 `lr=1e-6` 长程收敛启用 **FP32 主权重**，`FSDP2 full_tensor + FP32→BF16` 转换使 `pack_ms` 为 `2.01 s`；而 `6P+2T` 受 2 卡显存水位约束使用 BF16 主权重，`pack_ms` 仅 `0.98 s`。

---

### 6. Phase 4 实验 05：40 步官方 `hendrycks_math`（L3–5）+ 固定 150 题 `MATH-500` 收敛验证（[05_grpo_convergence_summary.json](results/s4000_8gpu/05_grpo_convergence_summary.json)）

![40步官方hendrycks_math与MATH500留出集GRPO收敛实测](docs/figures/fig6_math_grpo_convergence.png)

在 `4P+4T` 活体双引擎（`Qwen3-8B`, `hybrid_cost` 打包, `16 prompts × G=8 = 128 轨迹/步`, `max_tokens=1024`, `partial_budget=256`, `max_staleness=2`, `clip_eps=0.2`, `is_clip_max=2.0`, `beta_kl=0.01`, `lr=1e-6`）上，使用 `350` 道官方 `hendrycks_math` Level 3–5 难题训练 40 步，并每 10 步在**固定 150 题留出集 `MATH-500`** 上统一评测（[05_grpo_convergence_eval.csv](results/s4000_8gpu/05_grpo_convergence_eval.csv) / [05_grpo_convergence_steps.csv](results/s4000_8gpu/05_grpo_convergence_steps.csv)）：

| 调度模式（40 步 `4P+4T`） | 总墙钟耗时 (s) | 均 Rollout / Train / Refit (s) | Rollout 气泡均值 | `KL` 均值 / 峰值 | Clip 占比 | 步均 / 最大滞后 | 留出集 `MATH-500` Step 0 → 40 总体准确率 | 留出集 `L3–5` 难题 Step 0 → 40 准确率 | 格式准确率 Step 0 → 40 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bulk_sync`（同步基线） | 9,295.14 | 109.31 / 109.81 / 2.92 | 38.19% | `0.00098` / `0.00275` | 0.12% | `0.000` / `0` | `74.00% → 74.00%` (`+0.00 pp`, 峰值 `76.67%`) | `63.37% → 62.38%` (`-0.99 pp`, 峰值 `65.35%`) | `82.00% → 87.33%` |
| **`partial_rollout`（本文）** | **8,888.76 (`-406 s`)** | **99.08 (`-9.4%`)** / 109.78 / 2.92 | **13.35% (`-65.0% / 2.86×`)** | **`0.00124`** / `0.00432` | **0.11%** | **`0.858` / `2`** | **`74.00% → 76.67%` (`+2.67 pp`)** | **`63.37% → 66.34%` (`+2.97 pp`)** | `82.00% → 84.67%` |

> **科学诚实说明**：在 40 步在线训练窗口内，由于不同批次抽取的 `hendrycks_math` Level 3–5 题目原生难度方差较大，单步训练 batch 奖励本身会随题组难易自然波动（`bulk_sync` 前 5 / 后 5 步均值 `0.718 / 0.791`，`partial_rollout` `0.712 / 0.719`）；正因如此，必须以**完全隔离的固定 150 题 `MATH-500` 留出集**作为金标准——留出集评测清晰证实，在 `IS clip ≤ 2.0 + max_staleness = 2 + β_KL = 0.01` 保护下，`partial_rollout` 在将长尾气泡压缩 **`2.86×`**、40 步净省 **`406 s`** 墙钟的同时，最终总体（`+2.67 pp`）与难题（`+2.97 pp`）准确率均持平并反超 `bulk_sync`，`KL` 全程低于 `0.0044`，零离策略发散。

---

### 7. Phase 4 四项 MUSA / vLLM / FSDP2 底层工程突破汇总

1. **`vLLM 0.29.1.musa` `block_size=16 → 32`（`18.5×–42×` 内核提速）**：`MTT S4000`（`mp_22`）原生 C++ `mp22_flash_attn_varlen_func` 仅支持 `page_size ∈ {32, 64}`；Python API 默认 `block_size=16` 会触发 `16 % 32 != 0` 异常并被 `flash_attn/vllm_interface.py` 静默回退至纯 Python 循环注意力。在 [dual_engine.py](src/disagg_grpo/dual_engine.py) 显式指定 `block_size=32` 后直接恢复原生 C++ 核，解锁 `584–733 tok/s` 活体 Rollout 吞吐。
2. **`_CPUOffloadAdamW` 释放每卡 `16.38 GiB` 显存 + FP32 主权重防 `lr=1e-6` 下溢**：`Qwen3-8B` 在 `lr = 1e-6` 下若直接用 BF16 存主权重，量级 `1.0` 附近的 BF16 ULP 约为 $2^{-7} \approx 7.8 \times 10^{-3} \gg 10^{-6}$，梯度步长会被完全舍入吞噬导致无法收敛；但 4 卡 FSDP2 同时在显存驻留 FP32 主权重 + FP32 Adam 一/二阶矩（`m, v`）会击穿 48 GiB。在 [dual_engine.py](src/disagg_grpo/dual_engine.py) 实现严格数学等价的 `_CPUOffloadAdamW`，将 Adam 一/二阶矩卸载至 985 GB 主机内存，每卡净释放 **`16.38 GiB`** 显存，在 48 GiB 卡上兼得 FP32 主权重精度与稳定不 OOM。
3. **`512-tok` `lm_head` 分块重计算（AC）+ `65,536` 词表分块**：在 [grpo_system.py](src/disagg_grpo/grpo_system.py) `compute_token_log_probs()` 中，将每个 `512`-token 切片的 `lm_head + log_softmax + gather` 整体包入 `activation_checkpoint(..., use_reentrant=False)`，并叠加 `vocab_chunk = 65,536` 防 `muBLAS` INT32 溢出，避免 6,144-token 微批物化 `[6144, 151936]` FP32 Logits 导致 10+ GiB 峰值显存尖峰。
4. **不对称 Microbatch 的 FSDP2 集合通信对齐防死锁**：采用变长打包后，不同训练卡在同一步可能切出不同数量的 microbatch；若少 microbatch 的卡提前跳出循环，会与其它卡的 FSDP2 `AllGather / ReduceScatter` 错位死锁。在 [dual_engine.py](src/disagg_grpo/dual_engine.py) 中先对各卡 `len(microbatches)` 做 `all_reduce(MAX)` 对齐循环轮数，空槽位卡按与 `if` 分支完全一致的顺序对 `ref_model` 与 `actor` 执行极小 dummy 零梯度前反传，确保 40 步高强度变长训练零死锁。

---

### 8. Phase 5 / 5.5 实验 05b / 05c & 04b：2048-tok 长思维链三臂消融、高异步 `IS > 2.0` 压力边界与活体双引擎 Perfetto Trace 取证

![Phase5活体双引擎2048长思维链三臂因果消融与Perfetto并发时间轴](docs/figures/fig7_grpo_2048_ablation_and_trace.png)

#### 8.1 实验 05b：`max_tokens=2048` 长思维链三臂因果消融（[05b_grpo_2048_ablation_summary.json](results/s4000_8gpu/05b_grpo_2048_ablation_summary.json)）

Phase 4（`max_tokens=1024`）中 `4P+4T` 训练侧与推理侧耗时接近（`109.8 s vs 109.3 s`），导致 `Partial Rollout` 的 Rollout 加速部分被训练关键路径掩盖；Phase 5 将生成与评测上限均翻倍至 **`max_tokens=2048`**（`8 prompts × G=8 = 64 轨迹/步`, `20 步`, `partial_budget=256`, `lr=2e-6`, `β_KL=0.01`, `hybrid_cost` 打包），使 `bulk_sync` 的 Rollout 占比跃升至 **`61.88%`**（`134.56 s` vs Train `76.60 s`），并设计三臂受控对照以定量剖析 `Partial Rollout` 与 `IS` 裁剪的因果边界（[05b_grpo_2048_ablation_steps.csv](results/s4000_8gpu/05b_grpo_2048_ablation_steps.csv) / [05b_grpo_2048_ablation_eval.csv](results/s4000_8gpu/05b_grpo_2048_ablation_eval.csv)）：

| 消融臂（20 步 `4P+4T`, `2048-tok`） | 总墙钟耗时 (s) | 步均 Rollout / Train / Refit (s) | Rollout 气泡占比 | `p99_IS` / 全局 `max_IS` | 均 / 峰值 `GradNorm` | 均 / 最大实测 `Staleness` | 留出 `MATH-500` Step 0 → 10 → 20 | 留出 `L3–5` Step 0 → 10 → 20 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bulk_sync` (`s=0, IS≤2.0`) | 4,666.17 | 134.56 / 76.60 / 2.92 | 58.82% | `1.075` / `1.758` | `0.2565` / `0.4248` | `0.000` / `0` | `76.67% → 80.00% → 80.00%` (`+3.33 pp`) | `66.34% → 71.29% → 71.29%` (`+4.95 pp`) |
| **`partial_clipped_s2` (`s≤2, IS≤2.0`)** | **3,813.87 (`-18.3%`)** | **92.13 (`1.461×`)** / 75.06 / 2.92 | **14.09% (`4.17×`)** | `1.078` / `1.774` | `0.2775` / `0.6921` | `0.950` / `3`（注①） | **`76.00% → 79.33% → 79.33%` (`+3.33 pp`)** | **`65.35% → 70.30% → 70.30%` (`+4.95 pp`)** |
| `partial_unclipped_s4` (`s≤4, 无 IS 上限`) | 4,148.27 (`-11.1%`) | 100.91 (`1.334×`) / 83.13 / 2.92 | **13.94% (`4.22×`)** | `1.074` / `1.788` | `0.3065` / **`0.7164`** | `0.927` / `3` | `76.00% → 82.00% → 80.00%` (`+4.00 pp`) | `65.35% → 73.27% → 72.28%` (`+6.93 pp`) |

> **诚实离策略边界与机制剖析**：
> 1. **长 CoT 瓶颈切换直接兑现端到端加速**：在 `2048`-tok 下 `bulk_sync` 长尾气泡高达 **`58.82%`**，Rollout 占据 `61.88%` 关键路径；**`partial_clipped_s2`** 将气泡压缩 **`4.17×`**（至 `14.09%`）、步均 Rollout 加速 **`1.461×`**（`134.56 → 92.13 s`），端到端 20 步总墙钟直降 **`-18.3%`**（净省 **`852.3 s`**），留出集 `MATH-500` 增益与 `bulk_sync` 严格持平（总体 `+3.33 pp`、难题 `+4.95 pp`）。
> 2. **保守学习率下的诚实离策略边界（为何 `partial_unclipped_s4` 未发散崩溃）**：在保守 RLVR 超参（`lr=2e-6`, `β_KL=0.01`, `20 步`）下，三臂的 `mean_p99_is_ratio` 均落在 `1.074–1.078`，且 `global_max_is_ratio` 最高仅 `1.788 < 2.0`（`is_capped_frac = 0.0`），因此放开 IS 上限的 `partial_unclipped_s4` 并未发生策略崩溃；但它展现出更高的峰值梯度范数（**`0.7164`** vs `bulk_sync` `0.4248` / `clipped_s2` `0.6921`）以及留出集 Step 10→20 的轻微回撤波动（`82.00% → 80.00%`，其中 L1–2 由 `100.0% → 95.92%`）。这实证了**保守学习率 RLVR 本身对轻度滞后具有一定韧性，而 `IS` 上限裁剪的工程价值在于充当高学习率或长程漂移场景下的尾部风险护栏**。
> 3. **注①（原始数据实测滞后披露）**：`partial_clipped_s2` 配置 `max_staleness=2`，但原始步骤日志（[05b_grpo_2048_ablation_steps.csv](results/s4000_8gpu/05b_grpo_2048_ablation_steps.csv)）在 Step 8 观测到 `max_staleness = 3`（单条跨步在途轨迹在步界恰好完成结算所致，其余步均 `≤ 2`，20 步均值 `0.950`），此处按原始数据如实记录。

#### 8.1.1 实验 05c：高异步 `IS > 2.0` 压力边界实证（[05c_is_stress_ablation_summary.json](results/s4000_8gpu/05c_is_stress_ablation_summary.json)）

由于 `05b` 在保守超参（`lr=2e-6, β_KL=0.01`）下全过程 `global_max_is_ratio ≤ 1.788 < 2.0`，Phase 5.5 进一步构造高离策略压力实验 `05c`——将学习率上调 `5×` 至 **`lr = 1e-5`**、将 KL 惩罚减半至 **`β_KL = 0.005`**（`4P+4T`, `15 步`, `8 prompts × G=8 = 64 轨迹/步`, `max_tokens=1536`, `partial_budget=192`, `configured_max_staleness=4`, `clip_eps=0.2`, `grad_clip=1.0`），正面对比 **`partial_clipped_s4`（`IS ≤ 2.0`）** 与 **`partial_unclipped_s4`（无 IS 上限）**，检验显式 `IS` 裁剪的真实生效边界（[05c_is_stress_ablation_steps.csv](results/s4000_8gpu/05c_is_stress_ablation_steps.csv) / [05c_is_stress_ablation_eval.csv](results/s4000_8gpu/05c_is_stress_ablation_eval.csv)）：

| 消融臂（15 步 `4P+4T`, `lr=1e-5, β_KL=0.005`） | 总墙钟 (s) | 步均 Rollout / Train / Refit (s) | 气泡占比 | `p99_IS` / 全局 `max_IS` | `is_capped_frac` 均值 / 峰值 | `KL` 均值 / 峰值 | 均 / 峰值 `GradNorm` | 均 / 最大实测 `Staleness` | 留出 `MATH-500` Step 0 → 5 → 10 → 15 | 留出 `L3–5` Step 0 → 15 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `partial_clipped_s4` (`s≤4, IS≤2.0`) | 3,137.86 | 92.65 / 81.32 / 2.92 | 10.01% | `1.180` / **`4.459`** | `0.018%` / **`0.086%`** | `0.0709` / **`0.2200`** | `0.3419` / `0.8693` | `0.874` / `2` | `75.33% → 79.33% → 74.00% → 72.00%` (`-3.33 pp`) | `64.36% → 61.39%` (`-2.97 pp`) |
| `partial_unclipped_s4` (`s≤4, 无 IS 上限`) | 2,966.38 | 88.59 / 75.14 / 2.92 | 10.43% | `1.127` / **`5.250`** | `0.000%` / `0.000%` | `0.0246` / `0.0555` | `0.2585` / `0.5232` | `0.875` / `2` | `75.33% → 77.33% → 79.33% → 78.67%` (`+3.34 pp`) | `64.36% → 70.30%` (`+5.94 pp`) |

> **诚实科学边界解读（为何 `staleness ≤ 2` 下未出现“加 IS 裁剪赢、不加崩盘”的剪刀差）**：
> 1. **`IS > 2.0` 尾部已成功击穿，但占比极度稀疏**：双臂全局 `max_IS` 分别触及 **`4.46`** 与 **`5.25`**，但落入 `IS > 2.0` 区间的 token 比例极低（`partial_clipped_s4` 15 步均值仅 `0.018%`，单步峰值 **`≤ 0.086%`**，出现在 Step 14）。
> 2. **标准 PPO-Clip + `grad_clip=1.0` 已足以吸收稀疏 `IS=5.25` 尾部**：受 `partial_budget=192` 与 `max_tokens=1536` 响应分布制约，在途轨迹最多跨越 1–2 次权重同步即完成结算（双臂实测 `max_staleness = 2`、均值 `0.874–0.875`）。在此中等滞后区间内，GRPO 既有的**标准 PPO 代理比率裁剪（`clip_eps=0.2`）与全局梯度范数裁剪（`grad_clip=1.0`）**已经有效兜住稀有的 `IS=5.25` 尾部 token（`partial_unclipped_s4` 全程峰值梯度仅 `0.5232`，未发散且最终留出集稳步提升至 `78.67% / +3.34 pp`）。
> 3. **高学习率下的 KL 漂移而非 `IS` 尾部主导了 `clipped_s4` 后段退化**：在激进学习率 `lr=1e-5` 与低 KL 权重 `β_KL=0.005` 下，策略漂移本身成为首要不稳定源——`partial_clipped_s4` 在 Step 5 达到 `79.33%` 后，于 Step 10 评测滑落至 `74.00%`（此时 `KL` 升至 `0.0672`），并在 Step 11–13 迅速演进至 **`KL = 0.2200`** 峰值（`clip_frac=14.79%`，格式准确率由 `90.00%` 跌至 `79.33%`，最终 `72.00%`）。这一反例诚实确立了**离策略 RLVR 的双重边界**：当实测 `staleness ≤ 2` 且 `IS > 2.0` 仅占 `< 0.1%` 稀疏尾部时，控制学习率与 KL 散度比单独加紧 `IS` 上限更具决定性；显式 `IS` 上限护栏的独立正向增益预计只有在更大规模异步管线（实测 `staleness ≥ 4–8`、显著比例 token 越界）中才会显现。

#### 8.2 实验 04b：活体双引擎（`vLLM V1 + FSDP2`）`4P+4T` Perfetto Trace 全链路取证（[grpo_vllm_fsdp_4p4t_trace_summary.json](results/s4000_8gpu/grpo_vllm_fsdp_4p4t_trace_summary.json)）

| 指标维度 | 实测结果（`04b_capture_dual_engine_trace.py`, `disagg_4p4t`） | 说明 |
| :--- | :---: | :--- |
| **串行等效单步耗时** | **`81.64 s`** (`81,641.71 ms`) | `vLLM V1` Rollout `31.78 s` + `FSDP2` Train `46.93 s` + `MCCL` Refit `2.93 s`（`5.198 GB/s`） |
| **实测并发重叠单步耗时** | **`49.95 s`** (`49,949.09 ms`) | **`1.634×`** 真实跨引擎重叠加速（隐藏 `31.69 s` 推理耗时） |
| **Trace 总事件 / MUSA 核函数** | **`493,029` 条 / `38,610` 条 GPU kernel** | `492,756` Kineto（`CPU + PrivateUse1` 双通道）+ `273` 自定义跨引擎叠加事件 |
| **自定义进程轨道 / 时钟对齐** | **`10` 条进程轨 / `align=clock_anchor`** | 经 `__disagg_grpo_clock_anchor__` 亚毫秒级单调时钟对齐，零进程漂移 |
| **离线归档与防挂起校验** | `10.12 MiB` gzip (`10,608,188 B`) | 100% SHA-256 与本地 `gzip + json.load` 完整校验通过（不提交至 Git） |

---

## 四、离线 Perfetto Trace 核验指引

项目共沉淀 **2 份完整 8 卡 Perfetto Trace**（均因二进制体积不提交至 Git 仓库，独立归档于离线交付包并完成 100% SHA-256 核验），载入 [ui.perfetto.dev](https://ui.perfetto.dev/) 后可分别核验：

1. **Phase 5 活体双引擎 Trace（首选推荐，`grpo_vllm_fsdp_4p4t.trace.json.gz`, `10.12 MiB`, `493,029` 事件 / `38,610` MUSA 核函数）**：
   - 顶层直接展示 **10 条亚毫秒对齐的跨引擎进程轨**：`DualEngine_Orchestrator`（调度派发）、`vLLM_Rollout_GPU0..3`（活体 `vLLM V1 PagedAttn bs=32` 与权重接收）、`FSDP2_Trainer_GPU4..7`（前反传与 AllGather）及 `MCCL_Weight_Refit`（`256 MiB` 分桶打包/广播/热加载），下方紧接 Trainer Rank 0 的真实 MUSA GPU `kernel` 流；
   - 一眼可见 GPU `0–3`（`31.78 s`）与 GPU `4–7`（`46.93 s`）在同时间窗并行执行、步末接续 `2.93 s` 分桶 Refit，整步仅 **`49.95 s`（`1.634×` vs 串行等效 `81.64 s`）**。
2. **Phase 3 原生 8 卡闭环 Trace（`grpo_4p4t_partial.trace.json.gz`, `281.75 MiB`, `12,398,097` 事件）**：
   - 展示全 8 卡同进程组 MUSA Stream 上左 Switch（GPU `0–3`）持续自回归 Decode、右 Switch（GPU `4–7`）并行 FSDP2 前反向 + `mcclKernel_ReduceScatter` 及步末 82 个 `256 MiB` 分桶 `mcclKernel_Broadcast`（`~1.91 s`）。

---

## 五、仓库目录结构与快速复现

```text
disagg-grpo-sys/
├── README.md                                  # 项目文档、Phase 3/4/5 全量真机结果表与架构排障说明
├── pyproject.toml                             # 包配置与 pytest 依赖
├── analysis/
│   ├── plot_grpo_figures.py                   # 从 results/s4000_8gpu/ 一键复现 Phase 3 全部 3 张图 (fig1..fig3)
│   ├── plot_phase4_grpo_figures.py            # 从 results/s4000_8gpu/ 一键复现 Phase 4 全部 3 张图 (fig4..fig6)
│   └── plot_phase5_grpo_figures.py            # 从 results/s4000_8gpu/ 一键复现 Phase 5 综合图 (fig7)
├── docs/
│   ├── figures/                               # 7 张 220-DPI 高清中文分析图 (fig1..fig7)
│   └── interview_prep_cn.md                   # RL Infra 简历写法、17 道高频深挖题与吸收手册
├── results/s4000_8gpu/                        # 8×MTT S4000 原始 CSV/JSON 实测数据 (01..05c 含 02b 与 04b trace_summary)
├── src/disagg_grpo/
│   ├── reward_verifier.py                     # GSM8K/MATH-500 规则解析 + 格式奖励 + GRPO 组内优势归一化
│   ├── varlen_packer.py                       # Padding-Free 打包 + Greedy/L²/Roofline hybrid_cost + 精确 GRPO Loss/KL/IS 统计
│   ├── rollout_scheduler.py                   # Bulk-Sync vs Partial Rollout 前缀接续 + 异步流式队列
│   ├── weight_sync.py                         # 磁盘 / 逐张量 / 256–512 MiB 分桶 MCCL 广播 + 零误差校验
│   ├── vllm_refit_worker.py                   # vLLM V1 Worker 扩展（PyNcclCommunicator + qkv/gate_up 拆回验 0.0）
│   ├── dual_engine.py                         # 活体 vLLM V1 + FSDP2 双引擎编排（block_size=32 + _CPUOffloadAdamW + 对齐 + Kineto 锚点）
│   └── grpo_system.py                         # 8 卡 Qwen3-8B GRPO 端到端编排与 512-tok/65536-vocab lm_head 分块 AC
├── benchmarks/
│   ├── 01_bench_weight_sync.py                # Phase 3：15.26 GiB 全参权重热同步三方法对照
│   ├── 02_bench_varlen_pack.py                # Phase 3：长尾 CoT（128–2048）变长打包与均衡消融
│   ├── 02b_bench_varlen_crossover_8k.py       # Phase 4：1K–8K 跨区间 Roofline hybrid_cost vs veRL 默认与纯 lpt_l2
│   ├── 03_bench_grpo_e2e.py                   # Phase 3：8 卡 36L Qwen3-8B GSM8K GRPO 六组对比与 Trace 导出
│   ├── 04_bench_vllm_fsdp_disagg.py           # Phase 4：活体 vLLM V1 + FSDP2 跨引擎 MCCL 热同步与 Rollout 评测
│   ├── 04b_capture_dual_engine_trace.py       # Phase 5：活体双引擎 4P+4T 全链路 Perfetto Trace 采集与时钟锚点融合
│   └── 05_bench_grpo_convergence.py           # Phase 4/5：40 步 1024-tok 收敛 & 20 步 2048-tok 三臂 Off-Policy 因果消融
└── tests/                                     # 26 项 CPU 单元测试（零 GPU 依赖全量验证 Phase 3 + Phase 4 + Phase 5）
```

### 1. 本地 CPU 单元测试与全部 7 张图表复现（无需 GPU）

```bash
pip install -e ".[dev]"
pytest -v
python analysis/plot_grpo_figures.py
python analysis/plot_phase4_grpo_figures.py
python analysis/plot_phase5_grpo_figures.py
```

### 2. 8×MTT S4000 端到端真机复现指令

```bash
export MCCL_BUFFSIZE=8388608
export MCCL_MIN_NCHANNELS=28
export MCCL_MAX_NCHANNELS=28

# 1. Phase 3：36 层 Qwen3-8B（15.26 GiB BF16）全参权重热同步消融
torchrun --nproc_per_node=8 benchmarks/01_bench_weight_sync.py \
  --num-layers 36 --modes disk per_tensor bucketed --bucket-mb 256 512 \
  --out-json results/s4000_8gpu/01_weight_sync.json

# 2. Phase 3/4：长尾 CoT 变长打包（128–2048 基线 & 1K–8K Roofline hybrid_cost 跨区间消融）
torchrun --nproc_per_node=8 benchmarks/02_bench_varlen_pack.py \
  --num-layers 12 --num-seqs 64 --min-len 128 --max-len 2048 \
  --out-json results/s4000_8gpu/02_varlen_pack.json
torchrun --nproc_per_node=8 benchmarks/02b_bench_varlen_crossover_8k.py \
  --out-dir results/s4000_8gpu

# 3. Phase 3：8 卡 36 层真实 Qwen3-8B + GSM8K 端到端 GRPO 闭环（六组全对比）
torchrun --nproc_per_node=8 benchmarks/03_bench_grpo_e2e.py \
  --modes colocated disagg_4p4t disagg_6p2t \
  --schedulers bulk_sync partial_rollout \
  --num-layers 36 --steps 5 --group-size 8 \
  --out-json results/s4000_8gpu/03_grpo_e2e.json

# 4. Phase 4：活体双引擎（vLLM V1 + FSDP2）4P+4T / 6P+2T 跨引擎 MCCL 权重热同步与 Rollout 压测
python benchmarks/04_bench_vllm_fsdp_disagg.py --out-dir results/s4000_8gpu

# 5. Phase 4：40 步官方 hendrycks_math L3–5 + 固定 150 题 MATH-500 留出集收敛验证
python benchmarks/05_bench_grpo_convergence.py \
  --task math --steps 40 --modes bulk_sync partial_rollout \
  --out-dir results/s4000_8gpu

# 6. Phase 5 / 5.5：活体双引擎 4P+4T Perfetto Trace 采集（04b）、2048-tok 三臂消融（05b）与高异步 IS 压力边界（05c）
python benchmarks/04b_capture_dual_engine_trace.py --out-dir results/s4000_8gpu
python benchmarks/05_bench_grpo_convergence.py \
  --task math --steps 20 --max-tokens 2048 --eval-max-tokens 2048 --lr 2e-6 \
  --ablation-arms bulk_sync partial_clipped_s2 partial_unclipped_s4 \
  --out-prefix 05b_grpo_2048_ablation --out-dir results/s4000_8gpu
python benchmarks/05_bench_grpo_convergence.py \
  --task math --steps 15 --max-tokens 1536 --eval-max-tokens 1536 --partial-budget 192 \
  --lr 1e-5 --beta-kl 0.005 --ablation-arms partial_clipped_s4 partial_unclipped_s4 \
  --out-prefix 05c_is_stress_ablation --out-dir results/s4000_8gpu
```

---

## 六、延伸阅读

- **RL Infra 专属中文简历写法、17 道高频深挖题与吸收手册**：[docs/interview_prep_cn.md](docs/interview_prep_cn.md)
- **姊妹开源项目 — 双 PCIe 5.0 Switch 8 卡 vLLM MoE 拓扑感知并行、并行边界、跨架构与 V1 CPU KV Offload**：[topo-moe-ep](https://github.com/ji096929/topo-moe-ep)
