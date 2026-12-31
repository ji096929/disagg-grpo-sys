# `disagg-grpo-sys` RL Infra 简历写法、17 道高频深挖题与 3 天速成吸收手册

> 本文档面向一线大厂 **RL Infra / 后训练系统团队**（字节 Seed / veRL、阿里通义 / ROLL、腾讯混元、阶跃星辰、DeepSeek、Moonshot Kimi、MiniMax 等）岗位复盘。**全部数据均严格对应 `results/s4000_8gpu/` 原始 CSV/JSON 文件（含 Phase 3 基线、Phase 4 活体双引擎与 Phase 5 2048-tok 三臂消融及活体 Perfetto Trace 全量实测）与 `src/disagg_grpo/` 源码**，经得起面试官逐行核验与边界反例追问。

---

## 一、可直接复制粘贴的 RL Infra 中文简历写法

### 版本 A：主力项目展开版（投递字节 Seed/veRL、阿里 ROLL、混元/阶跃 RL Infra 强推 — Phase 4–5 活体双引擎完全体）

**Disagg-GRPO-Sys：双 PCIe 5.0 Switch 8 卡活体双引擎（`vLLM V1 + FSDP2`）训推分离 GRPO 后训练系统**（个人项目，已开源 GitHub）
*技术栈：vLLM 0.29.1 V1 / PyTorch 2.11 / FSDP2 / MCCL / GRPO / Partial Rollout / Roofline Varlen Packing（8×MTT S4000）*

- **活体 `vLLM V1 + FSDP2` 跨引擎零磁盘 MCCL 权重热同步、内核排障与全链路 Perfetto Trace 取证**：实证 MUSA `is_sleep_mode_available() == False` 构成训推分离硬性动机，独立构建 `4P+4T` / `6P+2T` 活体双引擎编排，通过 `StatelessProcessGroup + PyNcclCommunicator + worker_extension_cls` 实现 `Qwen3-8B` `15.26 GiB`（399 张量）分桶流式 MCCL 广播并原位 `load_weights`：较磁盘中转（`29.05–32.46 s`）提速 **`10.0×`（`4P+4T`, `2.91 s`） / `17.3×`（`6P+2T`, `1.88 s`）**，`vLLM load_weights` 压缩 **`4.5×–4.6×`（`447 → 97 ms`）**，峰值暂存封顶 **`256 MiB`（`-98.4%`）**，将融合参数 `qkv_proj`/`gate_up_proj` 无损拆回验证更新前 `4.88e-4` → 更新后 **`PostDiff = 0.0`**；定位并修复 `vLLM` 默认 `block_size=16` 触发 `mp_22` `16%32!=0` 静默回退纯 Python 循环缺陷（设 `block_size=32` 恢复原生 C++ FlashAttn，内核提速 **`18.5×–42×`**），活体 Rollout 吞吐跃升 **`2.07×–2.64×`** 达 **`584–733 tok/s`**；并以亚毫秒单调时钟锚点采集活体双引擎 Perfetto Trace（`grpo_vllm_fsdp_4p4t.trace.json.gz`, `493,029` 事件 / `38,610` 真实 MUSA 核函数 / `10` 条跨引擎进程轨），实证实测并发步时 **`49.95 s`** vs 串行等效 `81.64 s`（**`1.634×` 重叠加速**）。
- **`1024/2048`-tok 官方 `hendrycks_math`（L3–5）GRPO 离策略收敛验证与三臂因果消融**：在 `4P+4T` 活体双引擎上完成 40 步 `1024`-tok 与 20 步 `2048`-tok 三臂（`bulk_sync` / `partial_clipped_s2` / `partial_unclipped_s4`）真实强化学习实训，以固定 150 题 `MATH-500` 留出集严格验收：在 Rollout 主导（占比 `61.88%`）的 **`2048`-tok 长思维链**场景下，`partial_clipped_s2` 将长尾气泡由 `58.82%` 压至 **`14.09%`（`4.17×`）**、步均 Rollout 加速 **`1.461×`**（`134.6 → 92.1 s`）、端到端总墙钟直降 **`-18.3%`**（`4,666 → 3,814 s`，净省 `852 s`），同时留出集总体 **`76.00% → 79.33%`（`+3.33 pp`）**、L3–5 **`65.35% → 70.30%`（`+4.95 pp`）** 与 `bulk_sync` 严格持平（40 步 `1024`-tok 亦实现 `2.86×` 气泡压缩、`+2.67/+2.97 pp` 反超与 `KL=0.00124`），并诚实划清保守学习率（`lr=2e-6`）下 `max_IS ≤ 1.79 < 2.0` 的离策略稳定性边界与 IS 护栏价值。
- **1K–8K Roofline 混合代价变长打包 vs `veRL` 默认 & FSDP2 显存/通信排障**：跨 `1K / 2K / 4K / 8K` 实测证伪纯二次项 `lpt_l2`（4K/8K 因 Token 失衡 `1.28×–1.36×` 反较 `veRL` 默认劣化 `-10.7% / -10.2%`），设计 Roofline 标定混合代价 **`hybrid_cost`（$\alpha \sum L + \beta \sum L^2$，$L^*=41.9\text{K}$）** 在全区间稳居 **`16.7–17.0k tok/s`**（相对 `veRL` 默认 **`+7.7%–+16.4%`**、相对 `padded` **`2.24×–2.59×`**，FP32 梯度误差 `8.20e-8`）；另实现 `_CPUOffloadAdamW` 释放每卡 **`16.38 GiB`** 兼保 FP32 主权重防 `lr=1e-6` BF16 ULP 下溢、`512-tok/65536-vocab` `lm_head` 分块 AC 防 `muBLAS` 溢出、不对称 microbatch FSDP2 虚拟零梯度对齐防死锁及 `fully_shard(embed_tokens)` 砍半 2 卡根单元缓冲（`4.64 → 2.32 GiB`）。

### 版本 B：精简 2 点版（与 `topo-moe-ep` 并列写入简历）

**Disagg-GRPO-Sys：面向 8 卡双 Switch 的活体双引擎（`vLLM V1 + FSDP2`）训推分离 GRPO 系统**（GitHub 开源）
- **活体双引擎 MCCL 权重热同步、2048-tok 气泡压缩与 Perfetto 并发取证**：基于 `StatelessProcessGroup + PyNcclCommunicator` 实现 `Qwen3-8B`（`15.26 GiB`）跨引擎零磁盘热更，较磁盘提速 **`10.0×–17.3×`**（`2.91 / 1.88 s`，`load_weights` 降 `4.6×` 至 `97 ms`，暂存封顶 **`256 MiB`**，`qkv/gate_up` 拆回全参 `PostDiff=0.0`）；修复 `block_size=16→32` 静默回退解锁原生 C++ FlashAttn（`18.5×–42×`），活体 Rollout 达 **`584–733 tok/s`**；在 `2048`-tok 长 CoT 官方 `hendrycks_math` 三臂消融中 `Partial Rollout` 压缩长尾气泡 **`4.17×`**（`58.8%→14.1%`）、步均 Rollout **`1.46×`**、总墙钟 **`-18.3%`**（留出 `MATH-500` **`+3.33 / +4.95 pp`** 零退化；40 步 `1024`-tok 达 `+2.67/+2.97 pp`、`KL=0.00124`），并采获活体双引擎 Perfetto Trace（`493,029` 事件 / `38,610` MUSA 核函数，实测并发重叠 **`1.634×`**，`49.95 vs 81.64 s`）。
- **1K–8K Roofline 混合打包与 FSDP2 显存/通信防线**：实证纯 `lpt_l2` 在 4K/8K 较 `veRL` 默认劣化 `-10.7%/-10.2%`，设计 `hybrid_cost` 跨 `1K–8K` 全胜 `veRL` 默认 **`+7.7%–+16.4%`**（`2.24×–2.59×` vs `padded`）；叠加 `_CPUOffloadAdamW` 省每卡 **`16.38 GiB`** 兼防 `lr=1e-6` BF16 ULP 下溢、`512-tok` `lm_head` 分块 AC、不对称 microbatch FSDP2 集合对齐及 2 卡 `embed_tokens` 独立分片缓冲砍半（`4.64→2.32 GiB`），共沉淀 **7 张图与 2 份 GRPO Perfetto Trace**。

---

## 二、17 道一线大厂 RL Infra 高频深挖题与满分作答要点

### 第 1 题：在 8 卡集群做 GRPO 后训练，为什么 `colocated`、`disagg_4p4t`、`disagg_6p2t` 之间差距这么大？最优训推配比怎么定量估算？
- **考察点**：是否掌握 RLHF/GRPO 系统建模核心——Critical Path 由 $\max(T_{\text{rollout}}, T_{\text{train}})$ 决定，而非盲目把卡对半分。
- **精准数据与作答**：
  1. 在 `colocated + bulk_sync`（8 卡时分）中，实测单步 Rollout 耗时 **`32.77 s`**，而 8 卡 FSDP2 训练仅 **`6.67 s`**，推理与训练原生耗时比接近 **`5:1`**。
  2. 直接切 `4P+4T`（推理减半、训练减半）时，Rollout 反而拉长到 `38.20 s`，Train 升至 `13.54 s`——虽然训练完全隐藏在 Rollout 里，但推理卡太少且跨 Switch 权重同步增加 `0.85 s`（`1.06 → 1.91 s`），导致 `4P+4T + bulk_sync` 单步 `40.26 s` 与 `colocated` `40.52 s` 几乎打平。
  3. 理想配比应满足 $T_{\text{rollout}}(P) \approx T_{\text{train}}(T)$（同时满足 $P + T = N$ 且训练侧不 OOM）。在 `6P+2T + partial_rollout` 下，Rollout 压至 **`25.87 s`**，2 卡 FSDP2 训练为 **`15.62 s`**（依然完全被 Rollout 掩盖，零训练暴露），单步总时直降至 **`27.95 s`（`-31.0%`）**。若进一步扩展到 16/64 卡集群，应按当前任务的平均 CoT 长度动态解方程 $T_{\text{rollout}}(P) = T_{\text{train}}(N-P)$ 自动选配 $P:T$（长 CoT 往往落到 `3:1` 甚至 `4:1`）。

---

### 第 2 题：`Partial Rollout` 把长尾气泡清零（`0.00%`），但它引入了策略版本滞后（Staleness / Off-Policy），你们怎么保证 GRPO 数学正确性与收敛稳定性？
- **考察点**：RL Infra 工程师是否懂算法-系统协同（不能为了吞吐破坏策略梯度正确性）。
- **精准数据与作答**：
  1. **前缀守恒与组完整性约束**：在 `rollout_scheduler.py` 中，超过单步解码预算的未完成长序列不会丢弃，而是**保留全部已生成 token 与 KV/状态**暂停至下一轮续写，同时空闲槽位立刻回填新 prompt（消除尾部空转，实测气泡由 `16.29% / 27.46% / 22.21%` 降至 **`0.00%`**）；但送入 GRPO 优势计算时严格要求**凑齐同一个 prompt 的完整 `group_size=8` 条轨迹**，保证组内均值/标准差无偏。
  2. **Staleness 与 Off-Policy 重要性采样校正**：每条暂停续写的轨迹携带产生时的策略版本号 `policy_version`，调度器通过 **`max_staleness`** 上限拦截过度陈旧样本；同时在 `varlen_packer.py` 中保留完整的 **PPO-Clip 重要性比率** $r_t(\theta) = \exp(\log \pi_\theta - \log \pi_{\text{old}})$ 与无偏 **`k3` KL 惩罚**（$\exp(\Delta) - \Delta - 1$），使轻微 off-policy 样本天然处于 PPO 信任域裁剪保护之下。
  3. **实证稳定性**：全 6 组 30 步真实 GSM8K 实测中，`partial_rollout` 的 5 步准确率（`69.4%–76.8%`）与 `bulk_sync`（`72.1%–75.4%`）保持同一稳健区间，`KL` 稳定在 `[2.35e-4, 3.91e-4]`，零 NaN/零发散。

---

### 第 3 题：为什么在 `01_bench_weight_sync` 里，`bucketed_256m`（`973.8 ms`）比 `per_tensor`（`950.8 ms`）反而慢了 `23 ms`，那为什么生产系统还坚持做分桶广播？
- **考察点**：是否真懂工程权衡（显存安全上限、大张量切片、异构推理引擎对接与低带宽/小模型场景）。
- **精准数据与作答**：
  1. **为什么这里 `per_tensor` 看起来略快 `23 ms`**：36 层 `Qwen3-8B` 共有 399 个张量，单个线性层权重本身已有 `16–100 MiB`（足够打满 `16.2 GB/s` 跨 Switch 慢链路），因此 `per_tensor` 无需显式 `pack` 拷贝（`pack_ms = 1.26 ms`），而 `bucketed_256m` 有 `9.39 ms` 的显式字节对齐打包耗时，两者最终都打满了跨 Switch 物理屋顶线（`16.05` vs `15.67 GB/s`，差仅 `2.4%`）。
  2. **为什么生产系统必须采用 `bucketed_256m/512m`**：
     - **峰值暂存显存可控（防 OOM 生命线）**：`Qwen3-8B` 的 `embed_tokens` 与 `lm_head` 单张量即达 **`1.16 GiB`（`1,187 MiB`）**（更大模型如 70B/MoE 更甚）；`per_tensor` 要求推理侧或中转侧为最大单张量预留连续显存，而 `bucketed_256m` 通过大张量自动切片流式广播，将峰值暂存显存严格封顶在 **`256 MiB`**（相比磁盘中转 `15.26 GiB` 降 **`-98.4%`**，相比 `per_tensor` 降 **`-78.4%`**）。
     - **在 MoE / 高带宽 NVLink 集群上反杀明显**：当模型有数千上万个小专家张量（如 48 层 × 128 专家）或在 400–900 GB/s NVLink 上，399→数万次小广播的 Kernel Launch 延迟会急剧放大，分桶融合的收益会直接拉开数量级。

---

### 第 4 题：`02_bench_varlen_pack` 中，你们原本设计了 $\sum L_i^2$ `lpt_l2` 均衡器，但实测在 `128..2048` 上 `greedy_tokens`（`2,598 ms`）比 `lpt_l2`（`3,269 ms`）快了 `25.8%`，怎么解释？如果在面试中被追问会不会觉得这个设计失败了？
- **考察点**：面对“实验推翻先验直觉”时的第一性原理归因能力与工程诚实度（大厂面试官最欣赏这种有实证的边界分析！）。
- **精准数据与作答**：
  1. **首先肯定主干收益**：Padding-Free 变长打包本身相比 `padded`（`7,028.6 ms`, `21.41 GiB`）带来了 **`2.15×–2.71×`** 实测提速与 **`-35.6%~-37.1%`** 显存下降，且全参反向梯度误差仅 **`3.73e-9`**，完全消除跨文档泄露。
  2. **用 FLOPs 模型定量解释 `greedy_tokens` 胜出**：单层 Transformer 前向计算量近似为
     $$F_{\text{layer}}(L) \approx \underbrace{24 L H^2}_{\text{线性投影+SwiGLU } O(L)} + \underbrace{4 L^2 H}_{\text{自注意力 } O(L^2)}$$
     对 `Qwen3-8B`（`H = 4096`），线性项与二次项打平的临界序列长度在 $L^* \approx 6H \approx 24\text{K}$（考虑 FlashAttention 与实际硬件利用率后，真实拐点通常落在 **`4K–8K`** 以上）。因此在 `128..2048` 区间内，$O(L)$ MLP/投影占绝对主导！
  3. **数据完美自洽**：`lpt_l2` 为了把 $\sum L_i^2$ 压到近乎完美的 `1.056×`，把许多短序列合并到了低二次代价卡上，导致 Token 不均衡度升至 **`1.483×`**，而实测跨卡慢节点拖尾比 **`1.505×`** 与 `1.483×` 惊人吻合；反观 `greedy_tokens` Token 不均衡度仅 **`1.183×`**（拖尾比 `1.189×`），因而快了 `25.8%`。
  4. **如何升级成自适应工业方案**：将打包代价函数升级为硬件标定的双项线性组合 $C(L) = \alpha \cdot L + \beta \cdot L^2$（短 CoT 自动退化为 `greedy_tokens`，长 CoT `>4K–8K` 自动平滑过渡至 `lpt_l2`）。

---

### 第 5 题：讲讲 `disagg_6p2t` 2 卡 FSDP2 触发 OOM 的真实排查过程。为什么加了一行 `fully_shard(model.embed_tokens)` 就能把峰值连续缓冲砍半？
- **考察点**：PyTorch FSDP2（`fully_shard` / DTensor）底层内存模型与通信缓冲机制是否真懂。
- **精准数据与作答**：
  1. **问题定位**：36 层 `Qwen3-8B` 在 4 卡 FSDP2（`disagg_4p4t`）下每卡仅分片 1/4 参数（~3.8 GiB）轻松通过；切到 2 卡 FSDP2（`disagg_6p2t`）后，每卡分片权重 + FP32 Adam 优化器状态本身已逼近 48 GiB S4000 水位线，反传到最后阶段立刻 OOM。
  2. **FSDP2 根单元合并陷阱**：FSDP2 的语义是把“所有未被子模块 `fully_shard` 接管的剩余参数”统一打包进顶层 `fully_shard(model)` 根通信单元。原本只对 36 层 `model.layers[i]` 做了 `fully_shard`，于是两个超大词表层 `embed_tokens [151936×4096]`（`622.3M` 参数）与 `lm_head [151936×4096]`（`622.3M` 参数）被合并为同一个 `1.245B` 参数的根单元！在 `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)` 下，根单元一次 `ReduceScatter` 必须申请高达 $1.245\text{B} \times 4\text{B} = \mathbf{4.64\text{ GiB}}$ 的**连续 FP32 扁平梯度缓冲**，瞬间击穿显存碎片上限。
  3. **1 行手术刀修复**：在 `fully_shard(model)` 之前单独对 `model.embed_tokens` 调用 `fully_shard(model.embed_tokens, mesh=mesh, mp_policy=mp_policy)`，把两个词表层拆成两个独立的 FSDP2 单元，单次峰值连续 ReduceScatter 缓冲立刻由 **`4.64 GiB` 砍半至 `2.32 GiB`（`-50.0%`）**，且不影响任何数学语义，`disagg_6p2t` 两组配置随即零错跑通。

---

### 第 6 题：`disagg_6p2t + partial_rollout` 单步耗时降了 `31.0%`（`40.52 → 27.95 s`），但为什么端到端吞吐 `283.45 tok/s` 略低于 `disagg_6p2t + bulk_sync` 的 `292.85 tok/s`？
- **考察点**：是否诚实理解指标口径，不会被表面数字绕晕。
- **精准数据与作答**：
  1. 在 `bulk_sync` 下，每个 step 必须等待所有 `group_size` 长尾序列自然吐完 EOS，因此单步生成 token 总量较大（包含最长尾样本），分母步时 `35.65 s` 对应 `292.85 tok/s`；
  2. 在 `partial_rollout` 下，受每步固定解码步数预算截断，部分超长轨迹被暂停留到下一步续写，且我们为了保证 GRPO 组完整性，只有凑齐完整 `group_size` 的组才在当前步结算有效训练 token，因此 5 步短窗口评测末尾存在少量“已生成但尚未凑齐完整组留在下一轮缓冲池”的在途 token，使 5 步均吞吐略低 `3.2%`（`283.45` vs `292.85 tok/s`）；
  3. 而在**连续长跑（数百步）稳态**下，在途残余占比趋近于 0，同时 `partial_rollout` 独享 **`0.00%` 槽位气泡** 与 **快 `21.6%` 的策略刷新频率**（`27.95` vs `35.65 s`），能够更快把新策略反馈给 Rollout 提升样本效率。

---

### 第 7 题：你们的 `muBLAS` BF16 `lm_head` 词表分块（`65536`）和 `token_chunk_size=512` 计算 `log_probs` 具体解决了哪两个问题？对反向梯度有精度损失吗？
- **考察点**：大模型后训练中大词表（152K）Logits 显存爆炸与底层 BLAS 溢出问题的工程处理。
- **精准数据与作答**：
  1. **问题一（硬件底层 Bug 防线）**：MTT S4000 的 `muBLAS` 在 BF16 `lm_head` 反向 `dW` 计算中，当输出维 `vocab_size = 151,936` 且批量 token 较多时，内部索引偏移可能触发 32 位整型溢出导致段错误（SIGSEGV）或脏值；按 `<= 65536` 切分词表维（3 块：`65536 + 65536 + 20864`）彻底规避该越界。
  2. **问题二（显存爆炸控制）**：在 GRPO 训练中，`[N_tok, 151936]` 的 FP32 logits 张量仅 `4096` tokens 就高达 `2.32 GiB`（叠加 `log_softmax` 中间态轻松超 `4.6 GiB`）；通过沿 token 维按 `512` 分块在 chunk 内即时完成 `F.log_softmax(..., dim=-1).gather(...)` 并只保留标量 `log_prob`，将大词表激活显存压低 **`8×`** 以上。
  3. **数学精确性**：线性投影按行切分拼接与完整 `F.linear` 数学完全等价，按 token 独立计算 `log_softmax` 亦无跨 token 依赖，单测与 `02_varlen_pack` 实测梯度误差仅 `3.73e-9`。

---

### 第 8 题：在 `disagg_4p4t` / `disagg_6p2t` 这种“单 `torchrun` 进程组内划分不对称 Rollout 子组 + Train 子组”的架构中，最容易踩哪些分布式通信死锁坑？你们怎么避免的？
- **考察点**：多进程组（ProcessGroup / DeviceMesh）编排的实战工程能力。
- **精准数据与作答**：
  1. **死锁坑 1：仅子集 rank 调用 `dist.new_group` 或 `init_device_mesh`**：PyTorch `c10d` 规定 `new_group` 是全员集合操作，若只在 `train_ranks` 分支里调用 `init_device_mesh` 会导致其余 rank 卡死。我们的解法是在初始化阶段让**全部 8 个 rank 按严格一致的顺序统一创建 `train_pg` 与 `rollout_pg`**，再在训练卡分支通过 `DeviceMesh.from_group(train_pg, ...)` 零通信包装成 FSDP2 Mesh。
  2. **死锁坑 2：训练与权重同步的跨组顺序错位**：在 `disagg` 模式下，Train 侧完成优化器更新后必须由 FSDP2 `full_tensor()`（或 DTensor all-gather）在 `train_pg` 聚合完整参数，再由 `src_rank` 在全局 `world_pg` 通过分桶 `broadcast` 推送给所有 Rollout 卡。若某一卡提前退出或分支顺序不一致即刻挂起，因此我们在每轮同步前严格对齐桶元数据清单（`BucketPlan` 确定性排序）。
  3. **死锁坑 3：`torch_musa` Profiler 退出挂起**：采集 Perfetto Trace 写完 `.trace.json.gz` 后，在多进程 MCCL 环境下正常退出易卡死在底层析构钩子，采用先 `flush` + `barrier` 再 `os._exit(0)` 确保零挂起、零截断。

---

### 第 9 题：如果要把 `disagg-grpo-sys` 迁移到 NVIDIA CUDA 集群（比如你们自有的 `jh120` 4×RTX 6000D Blackwell 或千卡 H100 + `veRL` 生产框架），哪些模块直接复用，哪些部分应该升级？
- **考察点**：开源/生产视野——能否把个人原型与工业框架（veRL / OpenRLHF / ROLL / vLLM / SGLang）无缝对接。
- **精准数据与作答**：
  1. **直接复用（零硬件耦合）**：`src/disagg_grpo/` 全栈已通过设备抽象支持 `cuda / musa / cpu` 三端，包括分桶流式权重同步协议（`BucketedWeightSync` 已预留 `vLLM` Worker `update_weights` 对接接口）、`Partial Rollout` 调度器与 `max_staleness` 版本管理、`VarlenPacker` 与规则校验器均可直接跑在 CUDA 上。
  2. **面向生产框架的四大升级**：
     - **Rollout 引擎替换**：将当前内置原生连续批处理引擎替换为 `vLLM V1` 或 `SGLang`（利用 RadixAttention 共享 GRPO 组内 `group_size=8` 的同一 prompt 前缀，直接把 Prefill 算力再降 `8×`）；
     - **权重传输升级**：在多机场景下基于 NCCL/CUDA IPC（同机零拷贝）或 Mooncake/RDMA Transfer Engine 实现训推跨节点异步流水权重同步，甚至在推理 Decode 间隙做后台双缓冲权重切换；
     - **注意力内核升级**：在 CUDA 上直接接入 `FlashAttention-2/3` 原生 `flash_attn_varlen_func(cu_seqlens)` 替代通用 SDPA，进一步放大 Padding-Free 收益；
     - **与 `veRL` 对齐**：在 `veRL` 的 Ray Actor 编排中引入本文实证的“动态 $P:T$ 配比 + 256 MiB 分桶权重推送 + 双项 $\alpha L + \beta L^2$ 打包均衡器”。

---

### 第 10 题：如何对着你们采回的 281.75 MiB 8 卡 Perfetto Trace（`grpo_4p4t_partial.trace.json.gz`）向面试官现场讲清楚系统的真实运行行为？
- **考察点**：是否真看过自己的 Trace，能从毫秒级 GPU 时间轴直接读出系统瓶颈。
- **精准数据与作答**：
  1. 打开 [ui.perfetto.dev](https://ui.perfetto.dev/) 载入离线包 `phase3_results/traces/grpo_4p4t_partial.trace.json.gz`（已验证完整包含 **`12,398,097`** 条事件）。
  2. **第一眼看训推并行重叠**：展开 8 张卡的 MUSA GPU Stream，可以清晰看到 GPU `0–3`（左 Switch）整段持续跑自回归采样，而 GPU `4–7`（右 Switch）在同一时间窗口内并行执行 FSDP2 前向/反向与同域高速 `ReduceScatter`，训练耗时（`~9.38 s`）完全被 Rollout（`~27.97 s`）吃掉，验证分离架构零串行暴露。
  3. **第二眼看步末权重同步窗口**：放大步末 `~1.91 s` 同步区，8 张卡齐刷刷进入 82 个 `256 MiB` 分桶 `mcclKernel_Broadcast`，中间仅夹杂微秒级打包/解包，无长尾碎片、无磁盘 I/O 空洞。
  4. **第三眼看硬件优化空间**：同时可以诚实指出右 Switch 训练卡在 FSDP2 反传中仍受 `mp_22` 禁用计算通信重叠限制（与 `topo-moe-ep` 实测一致），而 Phase 4 已将该洞察落地——用活体 `vLLM V1 (block_size=32)` 替代原生 PyTorch Rollout 直接将推理吞吐推升 `2.07×–2.64×` 达 `584–733 tok/s`，把 `4P+4T` 拉回训推均衡（`Rollout 99–109 s ≈ Train 110 s`）。

---

### 第 11 题：在 Phase 4 活体双引擎中，`FSDP2` 训练进程组如何不经磁盘、不破坏各自原有 `torch.distributed` 进程组就把 `15.26 GiB` 权重热同步进活体 `vLLM V1` Worker？如何保证融合参数（`qkv_proj` / `gate_up_proj`）更新后绝对位级一致？
- **考察点**：生产级 RLHF（veRL / OpenRLHF / ROLL）最核心的跨框架通信与权重映射机制。
- **精准数据与作答**（源码见 `src/disagg_grpo/vllm_refit_worker.py` & `dual_engine.py`）：
  1. **无状态跨引擎通信建组**：`FSDP2` Trainer 自己维护 `train_pg`，每个活体 `vLLM V1` Worker 在其内部 `EngineCore` 子进程里运行。我们在 `LLM(...)` 初始化时注入 `worker_extension_cls="disagg_grpo.vllm_refit_worker.DisaggGrpoVllmWorkerExtension"`，随后通过 `llm.collective_rpc("grpo_init_weight_sync_group", ...)` 与 Trainer Rank 0 共同创建独立的 **`vllm.distributed.utils.StatelessProcessGroup` + `PyNcclCommunicator`**（在 MTT S4000 上自动绑定 `libmccl.so`，`world_size = 1 + P`，Trainer Rank 0 占 Refit Rank 0，各 `vLLM` Worker 占 Rank `1..P`），零冲突于原有进程组。
  2. **对称聚合 + 大张量自动切片流式分桶**：训练步末，全部 `T` 张 FSDP2 卡严格对称调用 `materialize_full_tensor(p)`（规避 AllGather 死锁），仅 Rank 0 将参数拷贝进复用的单一 `256/512 MiB` 发送缓冲并广播（超大词表 `1.16 GiB` 自动按连续元素切片跨桶流式发送，峰值暂存封顶 `256 MiB`）；每个 `vLLM` Worker 接收后立即切片拼回并批量调用 `self.model_runner.model.load_weights(weights)`，由 `vLLM` 原生处理 Qwen3 的 `q/k/v → qkv_proj`、`gate/up → gate_up_proj` 融合写入，将 `load_weights` 从逐张量 `447.4 ms` 压降至 **`97.0 ms`（`4.6×`）**，全参热同步仅 **`2,910 ms`（`4P+4T`, `10.0×` vs 磁盘） / `1,881 ms`（`6P+2T`, `17.3×` vs 磁盘）**。
  3. **端到端位级核验防“假更新”**：更新前先计算一次 Actor vs `vLLM` 权重差异确认 **`PreDiff = 4.88e-4 > 0`**（证明参数确已梯度更新、非空跑）；更新后调用 `grpo_compute_weight_digest`，将 `vLLM` 内部融合的 `qkv_proj` 按 `(num_heads, num_kv_heads, head_dim)` 拆回 `q/k/v`、`gate_up_proj` 对半拆回 `gate/up`，逐参数与 Trainer FSDP2 全量张量比对，实证全 399 张量 **`PostDiff = 0.0`**（`all_workers_bitwise_exact = True`）。

---

### 第 12 题：你们在接入活体 `vLLM V1` Rollout 时定位到 `block_size=16 → 32` 带来 `18.5×–42×` 内核提速，根因是什么？为什么很多国产卡用户跑 Python API 评测时完全没察觉？
- **考察点**：面对“没报错但性能异常低”的静默性能陷阱（Silent Performance Regression）时的底层排查能力。
- **精准数据与作答**：
  1. **根因**：`vLLM` 离线 Python API（`LLM(model=...)`）默认 `block_size = 16`。但在摩尔线程 MTT S4000（`mp_22` 架构）上，`vllm-musa` 底层 C++ 变长注意力核 `mp22_flash_attn_varlen_func` 硬件约束仅支持 `page_size in (32, 64)`。
  2. **静默回退陷阱**：当 `block_size=16` 传入 `flash_attn/vllm_interface.py` 触发 `16 % 32 != 0` 校验失败时，代码并未向上抛错中止，而是捕获异常后**静默回退到纯 Python 逐序列循环注意力路径**——程序照常输出正确文本、日志无明显报错，但 Rollout 吞吐暴跌 **`18.5×–42×`**！
  3. **修复效果**：在 `dual_engine.py:372` 显式传入 **`block_size=32`** 后立刻恢复原生 C++ `mp22_flash_attn_varlen_func`，将 4P+4T / 6P+2T 活体 Rollout 聚合吞吐拉升至 **`584.1–732.8 tok/s`**（较 Phase-3 原生 PyTorch Rollout 提速 **`2.07×–2.64×`**）。

---

### 第 13 题：在 `02b`（`1K–8K` 变长打包跨区间消融）中，为什么纯 `lpt_l2` 在 `4K / 8K` 反而比 `veRL` 默认 `greedy_tokens` 劣化 `-10.7% / -10.2%`？Roofline 标定的 `hybrid_cost` 怎么做到全区间反超 `+7.7%–+16.4%`？
- **考察点**：将 Phase 3 发现的问题闭环解决的能力 + 用 Roofline 建模而非拍脑袋调参的方法论。
- **精准数据与作答**（证据见 `results/s4000_8gpu/02b_varlen_crossover_8k.{csv,json}` & `fig4`）：
  1. **定量算力拐点**：对于 `Qwen3-8B`（`H=4096, I=12288, Q=32, KV=8`），我们基于精确单层线性 FLOPs（$\alpha = 1.544 \times 10^9$ / token）与二次注意力 FLOPs（$\beta = 3.686 \times 10^4$ / token²）叠加实机 `512..4096` 探针标定，得到线性项与二次项打平的临界长度为 **`L* = 41.9K` tokens**！
  2. **为什么纯 `lpt_l2` 在 4K/8K 惨败**：即便长到 `4K–8K`，线性投影与 SwiGLU MLP 仍占绝对主导。纯 `lpt_l2` 死盯 $\sum L_i^2$（把它压到 `1.006 / 1.017`），被迫把大量较短序列集中塞到少数几张卡上补齐二次项，导致跨卡 **Token 总量失衡比飙升至 `1.283×`（4K）和 `1.364×`（8K）**，慢卡被线性计算拖死，吞吐反比 `veRL` 默认 `greedy_tokens` 低 **`-10.7% / -10.2%`**！
  3. **`hybrid_cost` 如何四区间全胜**：`hybrid_cost` 采用降序 LPT 装箱优化硬件标定的双项代价 $C_r = \sum_{i \in r} (\alpha L_i + \beta L_i^2)$：既消除了 `greedy_tokens` 在 `2K–8K` 的严重二次项失衡（`L2Imb` 从 `1.69–1.87×` 压至 `1.06–1.25×`），又把 `TokImb` 严控在 `1.009–1.043×`（`HybImb = 1.008–1.033×`），最终在 `1K / 2K / 4K / 8K` 全区间稳居 **`16.7–17.0k tok/s`**，相对 `veRL` 默认稳定胜出 **`+7.7% / +15.8% / +8.8% / +16.4%`**，FP32 梯度最大误差仅 **`8.20e-8`**。

---

### 第 14 题：在 40 步官方 `hendrycks_math`（Level 3–5）GRPO 训练中，你们怎么证明 `Partial Rollout` 引入 `staleness` 后没有破坏收敛？训练奖励曲线波动怎么解读？
- **考察点**：RL 后训练算法-系统联合评测严谨性（能否分辨训练集 batch 难度噪声 vs 真实留出集泛化）。
- **精准数据与作答**（证据见 `results/s4000_8gpu/05_grpo_convergence_*.{csv,json}` & `fig6`）：
  1. **三重离策略稳定性防线**：① 调度器硬约束 **`max_staleness = 2`**（40 步实测步均滞后 `0.858`，最大观察滞后严格 `≤ 2`）；② 轨迹严格携带生成时的行为策略对数概率 `old_log_probs`，在 `compute_grpo_loss_packed` 中叠加 **`is_clip_max = 2.0` Off-Policy 重要性采样裁剪** + PPO 信任域裁剪（`clip_eps = 0.2`）；③ 保留无偏 `k3` KL 惩罚（`β_KL = 0.01`）。
  2. **诚实区分训练批方差与固定留出集金标准**：官方 `hendrycks_math` L3–5 各步抽取的 16 道题难度差异本身很大，单步训练 reward 会随题组难度剧烈抖动，不能拿单步训练 reward 报喜。因此我们每 10 步在**完全隔离的固定 150 题 `MATH-500` 留出集**上统一测评：第 40 步时 `partial_rollout` 总体准确率从 `74.00%` 升至 **`76.67%`（`+2.67 pp`）**、L3–5 难题从 `63.37%` 升至 **`66.34%`（`+2.97 pp`）**，持平并反超 `bulk_sync`（`74.00%` / `62.38%`）。
  3. **系统收益与数值稳定性双赢**：40 步全程 `partial_rollout` 的 `KL` 均值仅 **`0.00124`**（最高 `< 0.0044`，与 `bulk_sync` `0.00098` 处于同一数量级）、Clip 比例仅 `0.11%`，同时将 Rollout 长尾气泡从 `38.19%` 压缩 **`2.86×`** 至 **`13.35%`（`-65.0%`）**，40 步净省墙钟 **`406 s`**。

---

### 第 15 题：为什么 `4P+4T` 跑 40 步 `lr=1e-6` GRPO 时必须手写 `_CPUOffloadAdamW` + FP32 主权重？直接用 BF16 权重更新会出什么数学事故？不对称 microbatch 在 FSDP2 里怎么防死锁？
- **考察点**：大模型数值精度底层直觉（IEEE754 / BF16 ULP 下溢）与 FSDP2 内存/通信实战深度。
- **精准数据与作答**（源码见 `src/disagg_grpo/dual_engine.py:128-218, 1070-1135`）：
  1. **BF16 ULP 下溢事故**：BF16 仅有 `7` 位尾数，在权重典型幅值 `|w| ~ 1.0` 处最小可表示间隔（ULP）为 $2^{-7} \approx 7.8 \times 10^{-3}$（即使在 `|w| ~ 0.05` 处 ULP 仍约 `3.9e-4`）。而 RL 后训练常用极小学习率 **`lr = 1e-6`**，单步更新量 $|\Delta w| \approx 10^{-6} \ll \text{ULP}/2$，若直接对 BF16 主权重执行原地加法，绝大多数参数更新会被舍入直接吞成 **`0.0`**，模型学不动！
  2. **`_CPUOffloadAdamW` 显存算账**：4 卡 FSDP2 若在 48 GiB 显存内同时存 FP32 主权重 + FP32 Adam 一/二阶矩（`m, v`）+ 参考模型 + 长序列激活，极易 OOM。`_CPUOffloadAdamW` 将每个分片参数的 FP32 `exp_avg` 与 `exp_avg_sq` 驻留到 985 GB DDR5 主机内存，每步仅将本卡分片梯度异步拷至 CPU 完成数学严格等价的 FP32 AdamW 更新再写回 FP32 主权重，**每卡净释放 `16.38 GiB` 显存**（使 `4P+4T` 40 步训练峰值显存稳控在 `40.71 GiB`），同时规避了 `lr=1e-6` 下溢！
  3. **不对称 microbatch FSDP2 对齐**：变长打包按每卡 `max_tokens_per_pack = 6144` 切分 microbatch，极易出现 Rank 0 有 2 个 microbatch 而 Rank 3 有 3 个 microbatch。我们用 `dist.all_reduce(n_mb_t, op=MAX)` 对齐所有训练卡循环次数，多余轮次的空卡按与有效分支**完全一致的调用顺序**执行 4-token dummy 零梯度前反传（依次触发 `ref_model` 与 `actor` 的 FSDP2 AllGather/ReduceScatter 且贡献严格为 `0`），彻底杜绝跨卡集合通信错位死锁。

---

### 第 16 题：为什么在 `05b` 把生成长度翻倍到 `2048` token 后，`Partial Rollout` 的端到端墙钟提速从 `1024`-tok 的 `-4.4%` 跃升至 `-18.3%`？而且为什么在 `05b` 与高异步压测 `05c`（`IS_max = 4.46 / 5.25`）中，`partial_unclipped_s4` 都没有崩溃？你们怎么诚实解读这一离策略边界？
- **考察点**：长 CoT 瓶颈转移的系统洞察 + RL 算法稳定性实验的科学诚实度（绝不硬编“不加 IS 裁剪必崩盘”的假故事）。
- **精准数据与作答**（证据见 `results/s4000_8gpu/05b_grpo_2048_ablation_*.{csv,json}`、`05c_is_stress_ablation_*.{csv,json}` & `fig7`）：
  1. **瓶颈从均衡转向 Rollout 绝对主导**：在 Phase 4 `1024`-tok 时，4P Rollout（`109.3 s`）与 4T Train（`109.8 s`）几乎打平，Rollout 缩短的部分被 `max(Rollout, Train)` 的训练侧天花板挡住，40 步仅省 `-4.4%`（`406 s`）；进入 **`2048`-tok 长思维链**后，长尾轨迹剧增，**`bulk_sync` 的 Rollout 气泡暴涨至 `58.82%`**、步均 Rollout 飙至 **`134.56 s`**（占关键路径 `61.88%`，远超 Train `76.60 s`）。此时 **`partial_clipped_s2`** 将气泡压缩 **`4.17×`**（至 `14.09%`）、步均 Rollout 加速 **`1.461×`**（至 `92.13 s`），直接切在关键路径上，20 步端到端总墙钟由 `4,666.2 s` 压至 **`3,813.9 s`（`-18.3%`，净省 `852.3 s`）**，留出 `MATH-500` 增益与 `bulk_sync` 严格持平（总体 `+3.33 pp`、L3–5 `+4.95 pp`）。
  2. **诚实解读 `05b` 中 `partial_unclipped_s4` 未崩溃的机理**：在保守 RLVR 超参（`lr=2e-6`, `β_KL=0.01`, `20 步`）下，策略每步偏移幅度温和——三臂实测 `mean_p99_is_ratio` 仅 **`1.074–1.078`**，全局极端 **`global_max_is_ratio` 最高仅 `1.788 < 2.0`**（`is_capped_frac = 0.0`），因此未设 IS 上限的 `partial_unclipped_s4` 不会直接崩盘发散，仅呈现出更高的峰值梯度范数（`0.7164` vs `bulk_sync` `0.4248` / `clipped_s2` `0.6921`）与 Step 10→20 的轻微回撤（`82.00% → 80.00%`）。
  3. **如实披露 `05b` 中 `max_staleness=3` 细节**：原始步骤 CSV 中 `partial_clipped_s2` 在 Step 8 出现单次 `max_staleness = 3`（高于软配额 `2`，因一条在途序列跨步界恰好完成最后一段续写并凑齐完整组进入结算；20 步均滞后 `0.950`），说明生产调度器需区分“入队前硬拦截”与“在途完成软容忍”两种语义。
  4. **追击实测 `05c`（`lr=1e-5, β_KL=0.005, max_tokens=1536, 15 步`）的反例边界**：为正面击穿 `IS > 2.0`，我们把学习率提高 `5×`、KL 惩罚减半再跑 `partial_clipped_s4` vs `partial_unclipped_s4`。结果双臂 `global_max_is_ratio` 确实冲上 **`4.46 / 5.25`**，但仍未出现“加 IS 裁剪必然赢”的正向准确率剪刀差——`partial_unclipped_s4` 反而稳健拿到 `75.33% → 78.67%`（`+3.34 pp`, L3–5 `+5.94 pp`, 峰值梯度 `0.5232`），而 `partial_clipped_s4` 在 Step 5 冲高至 `79.33%` 后于 Step 10 掉到 `74.00%`、Step 15 落至 `72.00%`（`-3.33 pp`）。根因一目了然：① 受限于任务长度分布，实测滞后仍落在 **`staleness ≤ 2`**（均值 `0.874–0.875`），落入 `IS > 2.0` 的 token 极稀疏（`is_capped_frac ≤ 0.086%`），既有的 **标准 PPO-Clip（`0.2`）+ `grad_clip=1.0`** 已将罕见的 `IS=5.25` 尾部吸收；② 在激进 `lr=1e-5` 与低 `β_KL=0.005` 下，策略 KL 漂移（`clipped_s4` Step 10 起 `KL = 0.067 → 0.220` 峰值，格式准确率从 `90.0% → 79.3%`）才是主导方差。能在面试里主动讲清这个不迎合预期的真实反例，反而最能体现一线 RL Infra 的科学严谨度。

---

### 第 17 题：对着 Phase 5 新采回的活体双引擎 Perfetto Trace（`grpo_vllm_fsdp_4p4t.trace.json.gz`），如何向面试官演示跨进程时钟对齐与 `1.634×` 并发重叠实证？
- **考察点**：跨独立多进程分布式 Profiling 工程深度（不同进程/引擎的 Kineto 时间戳与主机墙钟如何精确统一到同一微秒时间轴）。
- **精准数据与作答**（源码见 `benchmarks/04b_capture_dual_engine_trace.py`，证据见 `results/s4000_8gpu/grpo_vllm_fsdp_4p4t_trace_summary.json` & `fig7`）：
  1. **为什么跨独立进程 Trace 难做**：在活体双引擎架构中，4 个 `vLLM V1 EngineCore` 子进程、4 个 `FSDP2` Trainer 进程与 Orchestrator 各自独立运行；PyTorch Kineto Profiler（`CPU + PrivateUse1`）仅能直接采集单进程内算子与 GPU 核函数，若简单用各进程 wall-clock 拼接会产生毫秒甚至秒级漂移。
  2. **亚毫秒 `__disagg_grpo_clock_anchor__` 对齐方案**：在 Step 1 打开 Trainer Rank 0 Kineto 录制瞬间，立即在 `record_function("__disagg_grpo_clock_anchor__")` 内记录同一时刻的 Linux 全局单调时钟 `anchor_mono_us = time.monotonic_ns() / 1e3`；录制结束后，解析 Kineto JSON 中锚点事件的 `ts` 得到精确偏移 `clock_offset_us = anchor_kineto_ts - anchor_mono_us`（`clock_align_source = "clock_anchor"`），将全部跨进程采集的 `vLLM` Rollout、FSDP2 训练子阶段与 `256 MiB` 分桶 `MCCL` Refit 区间以亚毫秒精度叠加至同一时间坐标系，合成 **`493,029` 条事件**（`492,756` Kineto + `273` 叠加事件，含 **`38,610` 条真实 MUSA GPU 核函数**与 **10 条自定义进程轨**），且通过 gzip 可读校验后再走 MUSA 安全快速退出规避 Kineto 析构挂起。
  3. **在 `ui.perfetto.dev` 上 30 秒讲透的三个看点**：① 顶部 **`DualEngine_Orchestrator` + `vLLM_Rollout_GPU0..3` + `FSDP2_Trainer_GPU4..7`** 直观显示 `31.78 s` 推理与 `46.93 s` 训练完全并行重叠；② 步末 **`MCCL_Weight_Refit`** 轨清晰拆解 `FSDP2_Bucket_Pack` → `PyNccl_Broadcast_256MB` → `vLLM_Workers_RecvLoad`（总计 `2.93 s`，有效带宽 `5.198 GB/s`），整步实测仅 **`49.95 s`** vs 串行等效 **`81.64 s`（`1.634×` 重叠加速，隐藏 `31.69 s`）**；③ 向下展开 Trainer Rank 0 的 MUSA GPU Stream 可逐微秒放大核验 `38,610` 条真实 GPU `kernel` 执行流。

---

## 三、3 天速成内化吸收打卡表（脱离 8 卡机即可独立完成）

| 天数 | 吸收主题 | 核心动作与验收标准 |
| :---: | :--- | :--- |
| **Day 1** | 活体双引擎架构 + 跨引擎 MCCL 权重热同步 + `1K–8K` 变长打包 | 精读 `README.md` 与 `fig1`/`fig4`/`fig5`，通读 `vllm_refit_worker.py`、`dual_engine.py` 和 `varlen_packer.py`；能 2 分钟白板讲清 `StatelessProcessGroup + PyNcclCommunicator` 热更与 `qkv/gate_up` 拆回验 `0.0`、解释 `block_size=16→32` 静默回退，以及为什么 `lpt_l2` 在 4K/8K 劣化 `-10.7%/-10.2%` 而 Roofline `hybrid_cost` 全胜 |
| **Day 2** | `1024/2048`-tok 官方 `MATH` 收敛与三臂消融 + `_CPUOffloadAdamW` & FSDP2 排障 | 精读 `fig2`/`fig3`/`fig6`/`fig7`、`rollout_scheduler.py` 与 `dual_engine.py`；能用实测数字完整复述 `2048`-tok `4.17×` 气泡压缩 / `1.46×` Rollout / `-18.3%` 墙钟及保守学习率下 `max_IS ≤ 1.79` 诚实边界、`40 步 1024-tok (+2.67/+2.97 pp, KL=0.00124)`、BF16 ULP 下溢与 `_CPUOffloadAdamW` 省 `16.38 GiB` 及不对称 microbatch FSDP2 集合对齐 |
| **Day 3** | **2 份 GRPO Perfetto Trace** 实战 + **17 题**全真模拟 | 用 `ui.perfetto.dev` 打开离线包中的 **`grpo_vllm_fsdp_4p4t.trace.json.gz`**（活体双引擎 10 轨 + 38.6k MUSA 核函数，`1.634×` 重叠）与 `grpo_4p4t_partial.trace.json.gz` 截取关键时间轴截图，不看稿逐题演练本文全部 **17 道**深挖题与 **7 张高清图**，并串联 `topo-moe-ep`（共 13 份全套 Trace）形成完整多卡训练+推理+RL 后训练三位一体作品集 |
