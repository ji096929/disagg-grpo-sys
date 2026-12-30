# disagg-grpo-sys：面向双 PCIe 5.0 Switch 8 卡拓扑的训推分离 GRPO 系统

面向单机 **8×MTT S4000（4+4 双 PCIe 5.0 Switch，同 Switch 4 卡高速域 MPB `40.5 GB/s`，跨 Switch `16.2 GB/s`，无 NVLink/MTLink）** 与通用多卡 GPU 集群的 **36 层全量 Qwen3-8B 训推分离 GRPO（Group Relative Policy Optimization）强化学习后训练系统**。

本项目围绕长思维链（CoT）强化学习后训练中的三大核心系统瓶颈——**跨进程 15.26 GiB 全参权重热同步**、**长尾变长 CoT 打包与负载均衡**、**Rollout 长尾气泡与训推配比失衡**——提供端到端可复现实现、严格数学/位级等价性校验以及全量真机消融评测。全部数据均基于真实 **36 层 Qwen3-8B 权重** 与真实 **GSM8K `train.jsonl`** 题目在 8×MTT S4000 上实测产生，并沉淀完整 8 卡 Perfetto Trace（`grpo_4p4t_partial.trace.json.gz`）。

---

## 一、核心实测成果一览

| 实验维度 | 关键实测结论（全部严格对齐 `results/s4000_8gpu/` 原始数据） | 原始证据 |
| :--- | :--- | :--- |
| **15.26 GiB 全参权重热同步** | 36 层 `Qwen3-8B`（399 张量，15.26 GiB BF16）：磁盘中转 `34.17 s`（暂存 `15.26 GiB`）→ 逐张量 MCCL `950.8 ms`（`16.05 GB/s`，暂存 `1.16 GiB`）→ **256/512 MiB 分桶融合 MCCL `973.8 / 969.8 ms`（`35.1×–35.2×` 提速**，`15.67–15.73 GB/s`），峰值暂存显存封顶 **`256 MiB`（`-98.4%`）**，全 399 张量 **`MaxAbsDiff = 0.0`（位级一致）** | [01_weight_sync.csv](results/s4000_8gpu/01_weight_sync.csv) / [01_weight_sync.json](results/s4000_8gpu/01_weight_sync.json) |
| **长尾 CoT（128–2048）变长打包** | 12 层 8 卡 64 条长尾序列：`padded` `7,028.6 ms`（`5,441.9 tok/s`，`21.41 GiB`）→ **`greedy_tokens` `2,598.0 ms`（`2.71×` 提速，`14,722.7 tok/s`，`13.79 GiB`）** / **`lpt_l2` `3,269.1 ms`（`2.15×` 提速，`13.46 GiB`，显存降 `-37.1%`）**；数学等价 **`LossDiff = 0.0, MaxGradDiff = 3.73e-9`**；诚实实证 `128–2048` 区间 $O(L)$ MLP 主导导致 `greedy_tokens` 快于 `lpt_l2`，而 `lpt_l2` 将 $\sum L_i^2$ 不均衡度由 `1.76×` 压至 **`1.06×`** | [02_varlen_pack.csv](results/s4000_8gpu/02_varlen_pack.csv) / [02_varlen_pack.json](results/s4000_8gpu/02_varlen_pack.json) |
| **8 卡全量 36L GSM8K GRPO 端到端** | 六组编排全跑通（30 步奖励全有限、KL 稳定于 `[2.35e-4, 3.91e-4]`、`SyncMaxDiff = 0.0`）：**`disagg_6p2t + partial_rollout`** 将单步耗时由 `colocated + bulk_sync` 的 `40.52 s` 压降至 **`27.95 s`（`-31.0%`）**，15.62 s 训练完全异步掩盖于 25.87 s Rollout 中；`Partial Rollout` 将长尾气泡从 **`16.29% / 27.46% / 22.21%` 彻底清零至 `0.00%`**；`6P+2T` 端到端吞吐达 **`292.85 / 283.45 tok/s`** 全面领先时分与 `4P+4T` | [03_grpo_e2e.csv](results/s4000_8gpu/03_grpo_e2e.csv) / [03_grpo_e2e.json](results/s4000_8gpu/03_grpo_e2e.json) |
| **底层硬件与 FSDP2 排障防线** | 定位并修复 `disagg_6p2t` 2 卡 FSDP2 训练 OOM 根因：独立 `fully_shard(model.embed_tokens)` 将词表根单元 FP32 ReduceScatter 峰值连续缓冲从 **`4.64 GiB` 砍半至 `2.32 GiB`（`-50.0%`）**；叠加 `lm_head` 沿 `vocab=151,936` 按 `65,536` 分块防 MTT S4000 `muBLAS` BF16 `dW` INT32 溢出，实现全量 36 层零错误闭环 | [src/disagg_grpo/grpo_system.py](src/disagg_grpo/grpo_system.py) |

---

## 二、系统架构与双 PCIe 5.0 Switch 拓扑映射

> **硬件与强基线环境披露**：全部实验均运行于真实 8×摩尔线程 **MTT S4000**（`mp_22` 架构，48 GiB GDDR6/卡，4+4 双 PCIe 5.0 Switch：左域 GPU `0–3` / 右域 GPU `4–7` 同域高速 `MPB` `40.5 GB/s`，跨 Switch 经 Root Complex 骤降至 `16.2 GB/s`），统一启用 MCCL 强基线环境变量 **`MCCL_BUFFSIZE=8388608`、`MCCL_MIN_NCHANNELS=28`、`MCCL_MAX_NCHANNELS=28`**（避免未调参默认小缓冲制造虚假加速），模型采用真实 **36 层 `Qwen3-8B`**（`hidden=4096, intermediate=12288, Q=32, KV=8, vocab=151936`）与真实 **GSM8K `train.jsonl`** 数学推理题库。

```mermaid
flowchart LR
    subgraph SW0["左 PCIe 5.0 Switch (GPU 0-3, 同域 MPB 40.5 GB/s)"]
        R0["Rollout Worker 引擎\n(连续批处理 KV Cache + 前缀接续)"]
        RS["Rollout 调度器\n(Bulk-Sync vs Partial Rollout\n零气泡回填 + max_staleness 控制)"]
        RV["可验证规则奖励器\n(GSM8K #### 精确提取\n+ GRPO 组内优势归一化)"]
        R0 --> RS --> RV
    end

    subgraph XLINK["跨 Switch 低速边界 (16.2 GB/s)"]
        Q["异步轨迹流式队列\n(仅传紧凑 Token ID + 标量奖励)"]
        WS["分桶流式 MCCL 权重热同步\n(256-512 MiB 固定显存上限\n+ 全参 MaxAbsDiff=0.0 校验)"]
    end

    subgraph SW1["右 PCIe 5.0 Switch (GPU 4-7, 同域 MPB 40.5 GB/s)"]
        VP["Padding-Free 变长打包器\n(块对角因果注意力 + Greedy / L²-LPT)"]
        TR["FSDP2 Actor 训练器\n(独立 fully_shard embed_tokens\n+ 65536 lm_head 词表分块)"]
        VP --> TR
    end

    RV -->|"完整组轨迹"| Q --> VP
    TR -->|"周期全参热更新 (15.26 GiB BF16)"| WS -->|"零误差覆盖"| R0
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

## 四、离线 Perfetto Trace 核验指引

项目已采集 8 卡真实 `disagg_4p4t + partial_rollout` 稳态完整 Perfetto Trace（`grpo_4p4t_partial.trace.json.gz`，压缩体积 `281.75 MiB`，包含 **`12,398,097`** 条 Kineto 事件，因体积过大不提交至 Git 仓库，独立归档于离线交付包）。载入 [ui.perfetto.dev](https://ui.perfetto.dev/) 后可重点验证：
1. **训推物理隔离与并发重叠**：GPU `0–3`（左 Switch）连续执行自回归 Decode 核函数，GPU `4–7`（右 Switch）同一时间轴上并行执行 FSDP2 前反向 + `mcclKernel_ReduceScatter`；
2. **分桶权重热同步边界**：在步末同步窗口清晰观察到 82 个 `256 MiB` 分桶 `mcclKernel_Broadcast` 紧密排布、零碎片长尾，总同步时长 `~1.91 s`。

---

## 五、仓库目录结构与快速复现

```text
disagg-grpo-sys/
├── README.md                                  # 项目文档、全量真机结果表与架构排障说明
├── pyproject.toml                             # 包配置与 pytest 依赖
├── analysis/
│   └── plot_grpo_figures.py                   # 从 results/s4000_8gpu/ 一键复现全部 3 张 220-DPI 中文图
├── docs/
│   ├── figures/                               # fig1..fig3 高清中文分析图
│   └── interview_prep_cn.md                   # RL Infra 简历写法、10 道高频深挖题与 3 天吸收手册
├── results/s4000_8gpu/                        # 8×MTT S4000 原始 CSV/JSON 实测数据 (01..03)
├── src/disagg_grpo/
│   ├── reward_verifier.py                     # GSM8K/MATH 规则解析 + 格式奖励 + GRPO 组内优势归一化
│   ├── varlen_packer.py                       # Padding-Free 打包 + Greedy/L²-LPT 均衡 + 精确 GRPO Loss/KL
│   ├── rollout_scheduler.py                   # Bulk-Sync vs Partial Rollout 前缀接续 + 异步流式队列
│   ├── weight_sync.py                         # 磁盘 / 逐张量 / 256–512 MiB 分桶 MCCL 广播 + 零误差校验
│   └── grpo_system.py                         # 8 卡 Qwen3-8B GRPO 端到端编排（colocated / 4P4T / 6P2T）
├── benchmarks/
│   ├── 01_bench_weight_sync.py                # 消融 1：15.26 GiB 全参权重热同步三方法对照
│   ├── 02_bench_varlen_pack.py                # 消融 2：长尾 CoT（128–2048）变长打包与均衡消融
│   └── 03_bench_grpo_e2e.py                   # 端到端：8 卡 36L Qwen3-8B GSM8K GRPO 六组对比与 Trace 导出
└── tests/                                     # 13 项 CPU 单元测试（零 GPU 依赖全量验证）
```

### 1. 本地 CPU 单元测试与全部图表复现（无需 GPU）

```bash
pip install -e ".[dev]"
pytest -v
python analysis/plot_grpo_figures.py
```

### 2. 8×MTT S4000 端到端真机复现指令

```bash
export MCCL_BUFFSIZE=8388608
export MCCL_MIN_NCHANNELS=28
export MCCL_MAX_NCHANNELS=28

# 1. 36 层 Qwen3-8B（15.26 GiB BF16）全参权重热同步消融
torchrun --nproc_per_node=8 benchmarks/01_bench_weight_sync.py \
  --num-layers 36 --modes disk per_tensor bucketed --bucket-mb 256 512 \
  --out-json results/s4000_8gpu/01_weight_sync.json

# 2. 长尾 CoT（128–2048）变长打包与 O(L)/O(L²) 边界消融
torchrun --nproc_per_node=8 benchmarks/02_bench_varlen_pack.py \
  --num-layers 12 --num-seqs 64 --min-len 128 --max-len 2048 \
  --out-json results/s4000_8gpu/02_varlen_pack.json

# 3. 8 卡 36 层真实 Qwen3-8B + GSM8K 端到端 GRPO 闭环（六组全对比）
torchrun --nproc_per_node=8 benchmarks/03_bench_grpo_e2e.py \
  --modes colocated disagg_4p4t disagg_6p2t \
  --schedulers bulk_sync partial_rollout \
  --num-layers 36 --steps 5 --group-size 8 \
  --out-json results/s4000_8gpu/03_grpo_e2e.json
```

---

## 六、延伸阅读

- **RL Infra 专属中文简历写法、10 道高频深挖题与 3 天吸收手册**：[docs/interview_prep_cn.md](docs/interview_prep_cn.md)
- **姊妹开源项目 — 双 PCIe 5.0 Switch 8 卡 vLLM MoE 拓扑感知并行、3D/USP 与 L2 KV 卸载**：[topo-moe-ep](https://github.com/ji096929/topo-moe-ep)
