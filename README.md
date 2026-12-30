# disagg-grpo-sys：面向双 Switch 8 卡拓扑的训推分离 GRPO 系统

面向 8×MTT S4000（4+4 双 PCIe 5.0 Switch，同 Switch 4 卡高带宽域 MPB `40.5 GB/s`，跨 Switch `16.2 GB/s`）与通用多卡 GPU 集群的 **Qwen3-8B 训推分离 GRPO（Group Relative Policy Optimization）系统**。

本项目针对长思维链（CoT）强化学习后训练中的三大核心系统瓶颈提供可复现、可消融、且通过严格数学等价性验证的底层机制，不依赖任何“伪造性能”或静默近似。

---

## 一、系统架构与双 Switch 拓扑映射

```mermaid
flowchart LR
    subgraph SW0["左 PCIe 5.0 Switch (GPU 0-3, 同域 MPB 40.5 GB/s)"]
        R0["Rollout Worker 0-3\n(Native MUSA / vLLM 推理引擎)"]
        RS["Rollout 调度器\n(Bulk-Sync / Partial Rollout\n前缀续写与槽位回填)"]
        RV["规则奖励校验器\n(GSM8K #### / MATH boxed\nGRPO 组内优势归一化)"]
        R0 --> RS --> RV
    end

    subgraph XLINK["跨 Switch 边界 (16.2 GB/s)"]
        Q["异步轨迹流式队列\n(仅传输紧凑 Token ID 与标量奖励)"]
        WS["分桶流式 MCCL 权重热同步\n(256-512 MiB Coalesced Bucket\n+ MaxAbsDiff=0.0 校验)"]
    end

    subgraph SW1["右 PCIe 5.0 Switch (GPU 4-7, 同域 MPB 40.5 GB/s)"]
        VP["Varlen 打包与 L^2 LPT 均衡器\n(Padding-Free + sum(L_i^2) 跨卡调度)"]
        TR["FSDP2 Actor 训练器\n(dp_shard=4 锁定同 Switch 域\n+ muBLAS 65536 lm_head 分块)"]
        VP --> TR
    end

    RV -->|"紧凑轨迹批次"| Q --> VP
    TR -->|"周期全参广播 (16 GB BF16)"| WS -->|"热更新 Rollout 权重"| R0
```

系统支持三种可控的 8 卡编排模式以进行端到端对照实验：
1. **`colocated`（8 卡时分复用基线）**：8 卡同步完成全批次 Rollout，屏障等待后切换为 8 卡 FSDP2 训练，再切回推理。
2. **`disagg_4p4t`（拓扑对齐 4P+4T 分离）**：左 Switch 4 卡（GPU 0–3）专职 Rollout 采样，右 Switch 4 卡（GPU 4–7）专职 FSDP2 训练（`dp_shard=4` 通信完全锁在高速同域 Switch 内），跨 Switch 仅走低频分桶权重同步与轻量轨迹队列。
3. **`disagg_6p2t`（长思维链高推理配比 6P+2T）**：6 卡（GPU 0–5）专职 Rollout，2 卡（GPU 6–7）专职 FSDP2 训练，适配长 CoT 生成耗时远大于反传耗时的推理重负载场景。

---

## 二、三大系统痛点与核心机制

| 痛点 | 根因分析 | 对应模块与核心设计 | 正确性/等价性保障 |
| :--- | :--- | :--- | :--- |
| **痛点 1：长尾 CoT Rollout 气泡** | GSM8K/MATH 思维链输出呈强长尾分布（128–2048 tokens）。Bulk-Sync 模式下所有槽位必须等待单条最长样本结束，产生严重推理气泡并阻塞下游训练。 | `src/disagg_grpo/rollout_scheduler.py`<br>实现 Bulk-Sync 基线 vs **Partial Rollout（预算截断 + 生成前缀完整保留 + 下一轮续写 + 空闲槽位实时回填）**与异步生产者-消费者流式队列，支持 `max_staleness` 版本滞后约束。 | 组完整性守恒（凑齐完整 `group_size` 后才送入优势归一化）；暂停续写 token 序列与一次性生成完全守恒；精确记录每步活跃槽位矩阵、Bubble Ratio 与有效 token/s。 |
| **痛点 2：跨进程 16 GB 权重热同步卡顿** | 每次 Actor 参数更新后需将 Qwen3-8B 全参（约 16 GB BF16）同步至 Rollout 引擎。磁盘中转受限于 I/O；逐张量 MCCL 广播会触发近 400 次小消息内核启动开销；且 `embed_tokens`/`lm_head` 单张量约 1.16 GiB，超常规单桶上限。 | `src/disagg_grpo/weight_sync.py`<br>提供三组受控对照：① 磁盘中转；② 逐张量朴素 MCCL 广播；③ **固定 256–512 MiB Coalesced Bucketed MCCL Broadcast**（按字节 16B 对齐打包、支持混合 dtype 与超大张量自动分片流式传输、兼容原生模型与 vLLM Worker `update_weights` 接口）。 | 峰值暂存显存严格受控于单桶大小；同步后执行全参数逐元素校验，严格验证 `MaxAbsDiff == 0.0` 与位级一致。 |
| **痛点 3：训练端 Padding 浪费与 $O(L^2)$ Straggler** | 变长 CoT 样本直接右填充会浪费 >50% 算力；仅按 token 总数 $\sum L_i$ 贪心打包时，单条 2048 token 序列的注意力代价（$2048^2$）是 8 条 256 token 序列（$8 \times 256^2$）的 **8 倍**，导致跨卡 FSDP2 同步点出现严重慢节点拖尾。 | `src/disagg_grpo/varlen_packer.py`<br>实现 **Padding-Free 变长序列打包**（独立 `position_ids` 重置与零跨文档泄露的块对角因果注意力）+ 基于 **$\sum L_i^2$ 二次代价的 LPT 跨卡负载均衡调度器**，精确还原 `token_mean` / `seq_mean` 两种口径的 GRPO PPO-clip 损失与无偏 `k3` KL 散度。 | 单元测试严格验证：Packed 前向输出、GRPO 损失与全参反向梯度相对 Padded 基线满足 `MaxAbsDiff < 1e-5`（FP32），且完全消除跨文档注意力泄露。 |

---

## 三、MTT S4000 硬件工程防线

1. **muBLAS BF16 `lm_head` 词表分块防溢出**：当 `vocab_size = 151936, hidden_size = 4096` 时，反向 `dW` GEMM 字节偏移会触碰 32 位整型上限。模型前向在 `vocab_size > 65536` 时沿词表维按 `<= 65536` 分块计算 logits 与分块 log-softmax，兼顾防溢出与低显存。
2. **MCCL 强基线配置**：内置环境校验与推荐配置（`MCCL_BUFFSIZE=8388608`、`MCCL_MAX_NCHANNELS=28`、`MCCL_PROTO=Simple`），避免默认小缓冲导致的跨 Switch 带宽塌缩。
3. **Perfetto Trace 安全导出**：内置 Kineto Trace 导出工具，在稳态采集后写入压缩 `.trace.json.gz` 并调用 `os._exit(0)`，规避 `torch_musa` Profiler 退出析构挂起问题。

---

## 四、目录结构

```text
disagg-grpo-sys/
├── README.md
├── .gitignore
├── pyproject.toml
├── src/disagg_grpo/
│   ├── __init__.py
│   ├── reward_verifier.py          # GSM8K/MATH 规则解析 + 格式奖励 + GRPO 组内优势归一化
│   ├── varlen_packer.py            # Padding-Free 变长打包 + sum(L_i^2) LPT 跨卡均衡 + 精确 GRPO Loss/KL
│   ├── rollout_scheduler.py        # Bulk-Sync vs Partial Rollout 前缀接续 + 异步生产者-消费者队列
│   ├── weight_sync.py              # 磁盘中转 vs 逐张量 MCCL vs 256-512MiB 分桶流式 MCCL + 零误差校验
│   └── grpo_system.py              # 8 卡 Qwen3-8B GRPO 端到端编排框架（colocated / 4P4T / 6P2T）
├── benchmarks/
│   ├── 01_bench_weight_sync.py     # 消融 1：16GB 全参权重热同步三方法对照
│   ├── 02_bench_varlen_pack.py     # 消融 2：长尾 CoT 分布下 Padded vs Greedy Pack vs L^2-LPT Pack
│   └── 03_bench_grpo_e2e.py        # 端到端：8 卡 Qwen3-8B GSM8K GRPO 闭环 + Trace 导出
└── tests/
    ├── test_varlen_packer.py
    ├── test_rollout_and_reward.py
    └── test_weight_sync_bucketing.py
```

---

## 五、受控实验设计与实测指标（S4000 实测数据待填充）

### 实验 1：Qwen3-8B（16 GB BF16）权重热同步消融（`01_bench_weight_sync.py`）

| 同步策略 | 同步耗时 (ms) | 有效带宽 (GB/s) | 峰值暂存显存 (MiB) | `MaxAbsDiff` |
| :--- | :---: | :---: | :---: | :---: |
| 磁盘中转（`disk`） | TBD | TBD | TBD | TBD (`0.0`) |
| 逐张量 MCCL 广播（`per_tensor`） | TBD | TBD | TBD | TBD (`0.0`) |
| 256 MiB 分桶融合 MCCL（`bucketed_256m`） | TBD | TBD | TBD | TBD (`0.0`) |
| 512 MiB 分桶融合 MCCL（`bucketed_512m`） | TBD | TBD | TBD | TBD (`0.0`) |

### 实验 2：长尾 CoT（128–2048）变长打包与 $\sum L_i^2$ 均衡消融（`02_bench_varlen_pack.py`）

| 打包与分配策略 | 单步耗时 (ms) | 有效吞吐 (tok/s) | $\sum L_i^2$ 不均衡度 | 跨卡等待占比 (%) | 梯度最大误差 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 常规右填充（`padded`） | TBD | TBD | TBD | TBD | 基线 |
| Token 均分打包（`greedy_tokens`） | TBD | TBD | TBD | TBD | TBD |
| $\sum L_i^2$ LPT 打包（`lpt_l2`） | TBD | TBD | TBD | TBD | TBD |

### 实验 3：8 卡 Qwen3-8B GSM8K GRPO 端到端闭环（`03_bench_grpo_e2e.py`）

| 编排模式与调度策略 | 单轮步时 (s) | 端到端吞吐 (tok/s) | Rollout 气泡率 (%) | 权重同步占比 (%) | 实测 GSM8K Reward |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `colocated` + `bulk_sync` | TBD | TBD | TBD | TBD | TBD |
| `disagg_4p4t` + `bulk_sync` | TBD | TBD | TBD | TBD | TBD |
| `disagg_4p4t` + `partial_rollout` | TBD | TBD | TBD | TBD | TBD |
| `disagg_6p2t` + `partial_rollout` | TBD | TBD | TBD | TBD | TBD |

---

## 六、快速验证与远端 8 卡运行指令

### 本地单元测试（无需 GPU）

```bash
pip install -e ".[dev]"
pytest -v
```

### 远端 8×MTT S4000 基准运行示例

```bash
export MCCL_BUFFSIZE=8388608
export MCCL_MAX_NCHANNELS=28
export MCCL_PROTO=Simple

# 1. 权重热同步专项消融（8 卡 Qwen3-8B 36 层）
torchrun --nproc_per_node=8 benchmarks/01_bench_weight_sync.py \
  --num-layers 36 --modes disk per_tensor bucketed --bucket-mb 256 512 \
  --out-json results/s4000_8gpu/01_weight_sync.json

# 2. 长尾 CoT Padding-Free 与 sum(L^2) 均衡专项消融
torchrun --nproc_per_node=8 benchmarks/02_bench_varlen_pack.py \
  --num-layers 36 --num-seqs 64 --min-len 128 --max-len 2048 \
  --out-json results/s4000_8gpu/02_varlen_pack.json

# 3. 端到端 8 卡 Qwen3-8B GSM8K GRPO 闭环对比
torchrun --nproc_per_node=8 benchmarks/03_bench_grpo_e2e.py \
  --modes colocated disagg_4p4t disagg_6p2t \
  --schedulers bulk_sync partial_rollout \
  --num-layers 36 --steps 6 --group-size 8 \
  --out-json results/s4000_8gpu/03_grpo_e2e.json
```
