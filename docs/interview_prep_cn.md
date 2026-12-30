# `disagg-grpo-sys` RL Infra 简历写法、10 道高频深挖题与 3 天速成吸收手册

> 本文档面向一线大厂 **RL Infra / 后训练系统团队**（字节 Seed / veRL、阿里通义 / ROLL、腾讯混元、阶跃星辰、DeepSeek、Moonshot Kimi、MiniMax 等）岗位复盘。**全部数据均严格对应 `results/s4000_8gpu/` 原始 CSV/JSON 文件与 `src/disagg_grpo/` 源码**，经得起面试官逐行核验与边界反例追问。

---

## 一、可直接复制粘贴的 RL Infra 中文简历写法

### 版本 A：主力项目展开版（投递字节 Seed/veRL、阿里 ROLL、混元/阶跃 RL Infra 强推）

**Disagg-GRPO-Sys：双 PCIe 5.0 Switch 8 卡集群上的训推分离 GRPO 后训练系统**（个人项目，已开源 GitHub）
*技术栈：PyTorch 2.11 / FSDP2 / MCCL / GRPO / Partial Rollout / Varlen Packing（8×MTT S4000，无 NVLink/MTLink）*

- **拓扑感知训推分离架构与零气泡 Partial Rollout 调度**：在 8×MTT S4000（4+4 双 PCIe 5.0 Switch，同域 `40.5 GB/s` / 跨 Switch `16.2 GB/s`）上基于真实 **36 层 Qwen3-8B** 与 **GSM8K** 题库完整实现 `colocated`、`disagg_4p4t`、`disagg_6p2t` 三种 8 卡 GRPO 编排与 `Bulk-Sync` vs `Partial Rollout`（预算截断 + 前缀保留续写 + 空闲槽位实时回填 + 组完整性守恒）；实测 `Partial Rollout` 将 Rollout 长尾气泡从 **`16.29%–27.46%` 彻底清零至 `0.00%`**；**`disagg_6p2t + partial_rollout`** 将 15.62 s FSDP2 训练完全异步掩盖于 25.87 s Rollout 内，端到端单步耗时由 `40.52 s` 压降至 **`27.95 s`（`-31.0%`）**，`6P+2T` 有效吞吐达 **`292.85 / 283.45 tok/s`**（30 步真实 GSM8K 规则准确率 `69.4%–76.8%`、`KL ∈ [2.35e-4, 3.91e-4]`、全有限收敛）。
- **固定显存上限的分桶融合 MCCL 权重热同步**：针对 36 层 `Qwen3-8B` 全参（`15.26 GiB BF16`，399 张量，含 `1.16 GiB` 单张量词表层）设计自动大张量切片的 **256/512 MiB 分桶融合 MCCL Broadcast**；相较磁盘中转（`34.17 s`）提速 **`35.1×–35.2×`**（`973.8 / 969.8 ms`，打满跨 Switch 物理带宽 `15.67–15.73 GB/s`），峰值暂存显存由 `15.26 GiB`（逐张量 `1.16 GiB`）严格封顶至 **`256 MiB`（`-98.4%`）**，全 399 张量同步后位级核验 **`MaxAbsDiff = 0.0`**，端到端权重同步仅占步时 **`6.7%`**。
- **Padding-Free 变长打包 $O(L)/O(L^2)$ 边界实证与 FSDP2 底层排障**：实现零跨文档泄露块对角因果注意力打包与 `greedy_tokens` / $\sum L_i^2$ `lpt_l2` 跨卡均衡，在 `128–2048` 长尾 CoT 上较常规右填充提速 **`2.15×–2.71×`**、显存降 **`-35.6%~-37.1%`**（数学等价 `LossDiff=0.0, MaxGradDiff=3.73e-9`），并诚实定位 `128–2048` 区间因 $O(L)$ MLP 主导导致 `greedy_tokens` 快于 `lpt_l2` 的工程拐点；同时定位修复 `disagg_6p2t` 2 卡 FSDP2 根单元合并 `embed_tokens + lm_head` 致 `4.64 GiB` 连续 FP32 ReduceScatter 缓冲 OOM 缺陷（独立 `fully_shard(model.embed_tokens)` 砍半至 **`2.32 GiB`**），叠加 `lm_head` 65536 词表分块规避 MTT S4000 `muBLAS` INT32 溢出。

### 版本 B：精简 2 点版（与 `topo-moe-ep` 并列写入简历）

**Disagg-GRPO-Sys：面向 8 卡非对称拓扑的训推分离 GRPO 后训练系统**（GitHub 开源）
- **训推分离编排、零气泡 Partial Rollout 与 15.26 GiB 分桶权重热同步**：基于真实 36 层 `Qwen3-8B` + GSM8K 搭建 8 卡 `colocated / 4P4T / 6P2T` GRPO 闭环；**256 MiB 分桶融合 MCCL 广播**将全参热同步由磁盘 `34.17 s` 压至 **`973.8 ms`（`35.1×` 提速**，峰值暂存封顶 **`256 MiB`**，`MaxAbsDiff=0.0`）；**`disagg_6p2t + partial_rollout`** 将 Rollout 气泡由 `16.3%–27.5%` 清零至 **`0.00%`**，15.62 s 训练全掩盖于 25.87 s Rollout 内，单步步时降 **`-31.0%`**（`40.52 → 27.95 s`），端到端吞吐达 **`283.5–292.9 tok/s`**。
- **Padding-Free 变长打包实证与 6P+2T FSDP2 OOM 根因修复**：实现零跨文档泄露变长打包（提速 **`2.15×–2.71×`**，显存 **`-37.1%`**，`MaxGradDiff=3.73e-9`）并定量剖析 `128–2048` 区间 $O(L)$ vs $O(L^2)$ 均衡拐点；独立 `fully_shard(model.embed_tokens)` 将 2 卡 FSDP2 词表根单元 FP32 ReduceScatter 连续缓冲由 `4.64 GiB` 压半至 **`2.32 GiB`**，叠加 `lm_head` 65536 词表分块防 `muBLAS` INT32 溢出，完成全 6 组 36 层实测与 8 卡 Perfetto Trace（1,239.8 万事件）沉淀。

---

## 二、10 道一线大厂 RL Infra 高频深挖题与满分作答要点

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
  4. **第三眼看硬件优化空间**：同时可以诚实指出右 Switch 训练卡在 FSDP2 反传中仍受 `mp_22` 禁用计算通信重叠限制（与 `topo-moe-ep` 实测一致），以及左 Switch 推理侧若替换成 `vLLM`/PagedAttention 可进一步压缩 Rollout 耗时、把最优配比从 `6P+2T` 拉回更均衡的 `4P+4T`。

---

## 三、3 天速成内化吸收打卡表（脱离 8 卡机即可独立完成）

| 天数 | 吸收主题 | 核心动作与验收标准 |
| :---: | :--- | :--- |
| **Day 1** | 架构总览 + 权重同步 + 变长打包边界 | 精读 `README.md` 与 `fig1`，通读 `weight_sync.py` 和 `varlen_packer.py`；能 2 分钟白板讲清 `256 MiB` 分桶大张量切片、`MaxAbsDiff=0.0` 校验，以及为什么 `128–2048` 区间 `greedy_tokens` 胜过 `lpt_l2`（推导 $24LH^2$ vs $4L^2H$） |
| **Day 2** | 训推分离配比 + Partial Rollout + FSDP2 OOM 修复 | 精读 `fig2`/`fig3`、`rollout_scheduler.py` 与 `grpo_system.py`；能用实测数字完整复述 `colocated → 4P4T → 6P2T + Partial`（`40.52 → 27.95 s, -31.0%`）的演进逻辑、Staleness 保护机制，以及 2 卡 FSDP2 `4.64 → 2.32 GiB` 根单元 OOM 排障故事 |
| **Day 3** | Perfetto Trace 实战 + 10 题全真模拟 | 用 `ui.perfetto.dev` 打开 `grpo_4p4t_partial.trace.json.gz` 截取 2 张关键时间轴截图（训推并行重叠 + 分桶广播窗口），不看稿逐题演练本文 10 道题并串联 `topo-moe-ep` 形成完整多卡训练+推理+RL 后训练三位一体作品集 |
