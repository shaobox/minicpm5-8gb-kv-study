# MiniCPM5-15B-A2.5B on 8 GB VRAM: KV Cache f16 vs q4_0 Speedup & Long-Context Study

中文完整版（本文件） | English: [README.md](README.md)

**在 8GB 显存笔记本上用 `f16` KV Cache 给 MiniCPM5-15B-A2.5B 解码提速 60.8%，并跑到 96K 上下文（28.39 t/s）的可复现实测。**

模型权重完全不动（官方原版 `MiniCPM5-15B-A2.5B-Q4_K_M.gguf`，不二次量化），只改 KV cache 精度、专家层卸载位置和低功耗批次参数。

> **TL;DR（一句话结论）**
> 在一台 **RTX 4060 Laptop（8GB 显存）+ 16GB 内存** 的笔记本上，llama.cpp `b13171` 运行时，把 KV cache 从 `-ctk q4_0 -ctv q4_0` 改为 **`-ctk f16 -ctv f16`**，在权重、专家放置、线程、prompt 完全不变的前提下，**48K 深度稳态解码从 21.88 t/s 提升到 35.19 t/s（+60.8%，3 对交替冷启动中位数）**。
> 在 96K 窗口（`E_gpu=10`）下，`f16` KV 稳态解码达到 **28.39 t/s（3 次独立冷启动中位数，范围 28.38–28.52）**；而 `q4_0` KV 在同一位置解码时温度飙到 **87–88°C** 触发持续高温保护停机——**量化 KV 在 Ada 笔记本上反而更慢、更热。**

---

## 目录

- [核心发现](#1-核心发现)
- [测试环境](#2-测试环境)
- [实验一：48K 严格受控 KV 类型 A/B](#3-实验一48k-严格受控-kv-类型-ab)
- [实验二：96K 同放置对照与上下文天花板](#4-实验二96k-同放置对照与上下文天花板)
- [KV Cache 显存账本与代价](#5-kv-cache-显存账本与代价)
- [实验三：独立提问质量对照（q4_0 vs f16）](#6-实验三独立提问质量对照q4_0-vs-f16)
- [实验四：FlashAttention 消融与机理证据边界](#7-实验四flashattention-消融与机理证据边界)
- [推荐启动配置（直接复制可用）](#8-推荐启动配置直接复制可用)
- [长文档 KV 落盘复用（省去重复预填充）](#9-长文档-kv-落盘复用省去重复预填充)
- [负面结果与踩坑记录](#10-负面结果与踩坑记录)
- [如何复现与安全保护机制](#11-如何复现与安全保护机制)
- [参考文献](#12-参考文献)
- [License 与模型归属](#license-与模型归属)

---

> **后续进展（2026-12-27 更新）：** 本文实测基于 llama.cpp `b13171`（commit `88405c1af`，2026-12-10）。此后上游已于 2026-12-14 合并 PR [#31234](https://github.com/ggml-org/llama.cpp/pull/31234)（让 `q4_0`/`q8_0` 的 K/V 直接进入 CUDA flash-attention tile kernel），PR [#30792](https://github.com/ggml-org/llama.cpp/pull/30792) 也已收窄为非对称 `f16 K / q8_0 V`。因此在 2026-12-14 之后的新版本上，文中 `q4_0` 与 `f16` 的差距可能会缩小甚至消失，请以你自己所用版本的实测为准。

## 1. 核心发现

1. **在 Ada Lovelace（`sm_89`）上，量化 KV 不是解码加速的免费午餐，而是一笔"显存换速度"的权衡。**
   在 llama.cpp `b13171` 上，bs=1 单 token 解码时，`q4_0`/`q8_0` KV 走反量化路径，**不在共享同一 KV 头的多个 GQA Query 头之间复用 K/V 行**。纯 `f16` KV 在深度 >8K 时走基于 Tensor Core 的 **tile 化 FlashAttention MMA kernel**（术语对齐 [llama.cpp issue #30790](https://github.com/ggml-org/llama.cpp/issues/30790)）。本模型 GQA 比例为 **32 Q 头 / 2 KV 头（16:1）**，因此特别受益于这条快路径。
   - 相关 PR [#30792](https://github.com/ggml-org/llama.cpp/pull/30792)（在 tile kernel 中原生支持 `q8_0`）截至测试日**仍未合并**，本测试全部基于未修改的原版 `b13171`。
   - **证据等级说明**：kernel 路径选择是基于 llama.cpp 源码核查、issue #30790、受控 A/B 与 `-fa` 消融的**推断**；本机未安装 Nsight Systems，**未做 kernel 级 profiling**（见[第 7 节](#7-实验四flashattention-消融与机理证据边界)）。
2. **`f16` 是本次测试的三种 KV 格式（`q4_0`、`q8_0`、`f16`）中精度最高的**，没有 KV 量化误差（`q4_0` 对 Key 通道离群值敏感，可参考 [KIVI, ICML 2024](https://arxiv.org/abs/2402.02750)）。llama.cpp 也支持 `f32` KV，本次未测。
3. **预填充（prefill）速度几乎不变。** 受控测试中 `q4_0` 与 `f16` 的 48K 预填充都在 238–251 t/s 左右（中位 241 vs 244 t/s），提速全部来自 **token 生成（decode）** 阶段。
4. **上下文窗口提升有真实显存代价。** `f16` KV 每 token 占 **28,672 B**，是 `q4_0`（8,064 B/token）的 **3.56 倍**。要在 96K 窗口装下 `f16` KV，必须把 GPU 上的 MoE 专家层数降到 `E_gpu=10`，腾出约 1.3–2 GB 显存给 KV。
5. **笔记本上跑长上下文上限必须控制预填充发热。** 小 ubatch（`-ub 128`）把预填充温度压在 ~73–85°C，随后 `f16` 解码阶段反而很凉快（75–77°C）；而 `q4_0` 在 96K 解码时每个 token 的 GPU 反量化工作更重，温度冲到 87–88°C，直接触发热保护。

---

## 2. 测试环境

| 项目 | 实测值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU（8188 MiB VRAM，Ada Lovelace `sm_89`） |
| 驱动 | NVIDIA 576.52 |
| 操作系统 | Windows 11 Home（Build 26100），x64 |
| CPU | Intel Core i7-14650HX（8P + 8E，16 核 24 线程，AVX2，无 AVX-512/AMX） |
| 物理内存 | 15.78 GiB |
| 模型权重 | OpenBMB 官方 `MiniCPM5-15B-A2.5B-Q4_K_M.gguf`（9,115,883,936 字节，未做任何二次量化） |
| 推理运行时 | llama.cpp `b13171`（`v1.1.1-dev`，commit `88405c1af`），Clang 22.1.8 编译，CUDA 12 运行时 DLL |
| 采样参数 | `temperature=0, top_k=1, top_p=1, min_p=0, repeat_penalty=1, seed=12345`，关闭 thinking（`enable_thinking=False`、`-rea off`） |
| 功耗墙说明 | **只读、从未修改。** 笔记本 vBIOS / Dynamic Boost 会动态调整功耗上限：`nvidia-smi` 显示 Default Power Limit = 55 W，Current Power Limit 随负载浮动（观测峰值约 120 W），Max Power Limit = 140 W。测试为非管理员权限，`nvidia-smi -pl` 会被系统拒绝，因此功耗变化属于原厂动态调度，不是人工解锁 TGP。 |

**关于 FlashAttention 与 `-ngl` / `-ot` / `-ncmoe` 的重要区别：**
本研究统一使用 `-ngl 99 -fa on` 配合 `-ot "...ffn_.*_exps=CPU"` 指定专家层下放 CPU，这样只有注意力层完整留在 GPU 上，FlashAttention 保持开启。
如果在 `b13171` 上使用 `-ngl 28 -ncmoe 9`，实测日志会出现：

```text
W resolve_fused_ops: layer 0 is assigned to device CPU but Flash Attention over K/V rows is assigned to device CUDA0 (usually due to missing support)
W resolve_fused_ops: Flash Attention over K/V rows not supported, set to disabled
```

即 `-ncmoe` 在该 build 下把 layer 0 判到了 CPU，导致 **FlashAttention 被自动关闭**。这看起来与 `b13171` 如何将 `-ncmoe` 转换为张量覆盖、以及模型 `first_k_dense_replace=1`（第 0 层是 dense 层）有关；这里仅报告实测日志，不推广为所有 llama.cpp 版本的通用规律。交叉验证：本机 FA 关闭时 `q4` V cache 会直接报错 `quantized V cache requires flash_attn`，因此 `-ot` 组能跑通 `q4` KV 即证明 FA 处于开启状态。

---

## 3. 实验一：48K 严格受控 KV 类型 A/B

![48K KV 类型 A/B 解码速度对比](figures/kv_type_ab_speed.svg)

**控制变量：** 窗口 `-c 65536`，同一份固定 prompt（`prompt_n = 47,933`），固定专家放置 **E_gpu=13**（block 1–13 的专家在 GPU，blocks 14–27 在 CPU），固定 `-t 12 -tb 8 -b 512 -ub 128 -cram 512`。**唯一变量是 `-ctk/-ctv`**。
执行顺序为 `q4 → f16 → q4 → f16 → q4 → f16`（3 对独立冷启动）。稳态解码指标 = 每次冷启动内两个 256-token 连续解码探针（`ignore_eos=True`，前缀 KV 已热）的均值，再取 3 对中位数。

| 冷启动对 | q4_0 解码 (t/s) | f16 解码 (t/s) | 提速幅度 | 预填充 t/s（q4_0 / f16） | q4_0 解码峰值温 | f16 解码峰值温 |
|---|---:|---:|---:|---:|---:|---:|
| Pair 1 | 21.88 | 35.28 | +61.2% | 238 / 239 | 84°C | 73°C |
| Pair 2 | 21.94 | 35.19 | +60.4% | 242 / 244 | 84°C | 72°C |
| Pair 3 | 21.74 | 34.79 | +60.0% | 241 / 251 | 84°C | 73°C |
| **中位数（各 n=3）** | **21.88** | **35.19** | **+60.8%** | **241 / 244** | — | — |

补充校验：
- 探针的 `prompt_n` 约为 48,039–48,041（命中前缀缓存）。自由结束的 `main` 请求（71 tokens）数据在原始 JSON 中另有保留，主指标统一采用 256-token 探针以避免开头内容差异。
- **显存账目闭合：** `q4_0` 探针最低空闲显存约 1,948–1,968 MiB，`f16` 探针约 676–691 MiB，差值约 **1.27 GB**，正好等于 48K 深度下 `f16` KV 比 `q4_0` KV 多占的空间，说明没有发生 WDDM 共享内存换页。

---

## 4. 实验二：96K 同放置对照与上下文天花板

### 4.1 96K 同专家放置 A/B（E_gpu=10）

![96K 同放置 f16 重复冷启动](figures/kv_ab_96k_same_placement.svg)

**为什么不用 E_gpu=13 测 96K？**
实测 64K 满窗（`prompt_n=65,177`）下 `E_gpu=13 + f16 KV` 只剩 **587 MiB** 空闲显存。把上下文拉长到 96K（约 97,000 tokens）需要额外增加约 31,800 × 28,672 B ≈ **870 MiB** 的 `f16` KV，显存缺口约 -280 MiB，必然 OOM 或触发 250 MiB 保护线。因此 96K 的同放置 A/B 必须选在两种 KV 都能安全放下的 **E_gpu=10**。

测试条件：窗口 `98304`，**E_gpu=10**（CPU 专家层为 blocks 11–27），`-t 12 -tb 8 -b 512 -ub 128 -cram 512`，共享 prompt `prompt_n=96,989`，交错冷启动。

| KV 类型 | 有效冷启动次数 | 稳态解码中位数 (t/s) | 范围 | 解码阶段温度 | 预填充中位 (t/s) | 最低空闲显存 |
|---|---:|---:|---:|---:|---:|---:|
| **`f16`** | **3** | **28.39** | 28.38–28.52 | **75–77°C** | 213.96 | 452–583 MiB |
| `q4_0` | 0（热不可行） | —（中止前部分探针 14.7 / 14.33，仅作参考） | — | **87–88°C（触发保护中止）** | ~196–211 | 余量充足但因温停无效 |

- `q4_0` 两次尝试都完成了预填充和第一个 256-token 探针，但在第二个探针期间连续采样超过 86°C（达 87–88°C），触发持续高温保护。按安全规程判定该配置在本机散热条件下**不可行**，不再重试，也不把部分探针速度当作有效成绩列入对比。
- 因此，96K 窗口 **≥25 t/s 的结论由 n=3 次完整冷启动支撑**，不是单次碰运气。`f16` 三次运行的峰值功耗 114–118 W、平均功耗约 44–45 W、峰值 SM 频率 2640 MHz。

### 4.2 上下文窗口与速度阶梯（统一推荐参数）

![上下文深度与解码速度曲线](figures/context_speed_curve.svg)

统一公共参数：`-ngl 99 -fa on -ctk f16 -ctv f16 -cram 512 -t 12 -tb 8 -b 512 -ub 128`。
`E_gpu = N` 表示 **block 1..N 的 MoE 专家权重在 GPU**，block N+1..27 的专家在 CPU（block 0 为 dense 层，无专家）。

| 窗口 `-c` | E_gpu（CPU 专家块） | 实测 prompt tokens | 近窗口稳态解码 | 短输入（~1.9K）解码 | 样本量 n | 近窗口最低空闲显存 | 检索锚点 |
|---|---|---:|---:|---:|---:|---:|---:|
| 32K（`32768`） | 16（`17–27`） | 31,721 | **45.27 t/s** | 53.44 t/s | 2 | 余量充足（见 JSON） | 8/8 |
| 64K（`65536`） | 13（`14–27`） | 65,069 | 31.80 t/s | 44.2 t/s | 1（同参数实测） | 587 MiB | 8/8 |
| **96K（`98304`）** | **10（`11–27`）** | **96,989** | **28.39 t/s** | 40.9 t/s | **3** | 452–583 MiB | 8/8 |
| 128K（`131072`） | 7（`8–27`） | 130,589 | 22.36 t/s | 35.01 t/s | 1 | 505 MiB | 8/8 |

- **边界探索（非验证上限）：** 112K（`-c 114688`）、E_gpu=9、`f16`、prompt 113,537 → **26.8 t/s（n=1）**，解码 76°C，最低空闲显存 392 MiB。
- **早期 `q4_0` 探索点（参数不同，仅作参考，不与上表混算）：** 32K / E_gpu=18 / 默认 `-t 16` 与大批次下为 34.49 t/s；48K / E_gpu=17 为 23.40 t/s；64K / E_gpu=17 / `-ub 256` 低批次下稳态 19.55 t/s（该成功运行最高温 88°C，但连续 >86°C 最多只有 2 个采样点，未达到"连续 3 点"停机线）。
- **旧生产基线（历史参考，不推荐）：** `-ngl 28 -ncmoe 9 -ctk q4_0 -ctv q4_0 -c 32768`（本 build 下 FA 被自动关闭），短输入约 51 t/s，27.5K 长输入约 29.7 t/s。可以看到，仅通过"显式 `-ot` 保持 FA + f16 KV"就能在短输入持平的同时把长输入速度提高约 50%。

---

## 5. KV Cache 显存账本与代价

本模型 28 层、`n_head_kv=2`、`head_dim=128`，K 和 V 各一份：

- 每 token 的 KV 元素总数：`28 × 2(K,V) × 2(kv_heads) × 128(head_dim) = 14,336` 个元素。
- **`f16` KV：** `14,336 × 2 B = 28,672 B/token`（28 KiB/token）。
- **`q4_0` KV：** 每 32 个元素占 18 字节（16 B 量化值 + 2 B scale），即 `14,336 / 32 × 18 = 8,064 B/token`（约 7.88 KiB/token）。
- **体积比：** `28,672 / 8,064 = 3.556`（约 **3.56 倍**）。

所以结论不是"`f16` 白捡了 60% 速度"：同放置下 `f16` 确实解码更快、更冷；但要冲到 96K 长上下文，需要把 GPU 专家层从 16–18 层下调到 10 层，把省下来的显存让给 KV cache，代价是预填充计算更依赖 CPU 内存带宽（低功耗批次下约 200–240 t/s）。

---

## 6. 实验三：独立提问质量对照（q4_0 vs f16）

### 为什么重做质量测试？

早期 10 题测试得到过 `8K/32K/64K/96K = 10/9/10/9` 的"非单调退化"现象，但核查脚本发现**旧测试把前面所有问答都塞进了多轮 `history`**：
- 唯一失分的 32K 与 96K 都是 Q04（问 P-02 的密钥，正确答案 `VX-4103`，模型答成 `VX-4127`）。而 `VX-4127` 恰好是 P-03 的密钥——**紧挨着 Q04 上方的 Q01 刚问过 P-03 的密钥并答出了 `VX-4127`**。
- 因此旧错误极可能是会话内前序答案的近因干扰（in-context priming），不是上下文长度导致的退化。此外 `temperature=0` 贪心解码下"改 seed 重复"是伪重复。故主文撤下旧结论，全部改用下面的干净设计。

### 干净实验设计

- **固定环境：** 64K 窗口，E_gpu=10，`-t 12 -tb 8 -b 512 -ub 128`，只改 KV 类型。
- **3 套同构平行语料**：密钥、数值、人名、地点全部重新随机生成（密钥保证互不重复），题目逻辑结构、干扰项距离、状态覆盖次数、多跳步数完全一致；每套 10 道客观题（近似编号干扰、状态覆盖、2/3 跳链式推理、改写线索）。测试前已离线自测判分器（正确模拟答案 30/30 判对、干扰值模拟答案 30/30 判错）。
- **干净独立提问：** 文档预填充一次后用 `POST /slots/0?action=save` 保存纯文档 KV 检查点；**每道题提问前先 restore 该检查点**，再发送只含文档+当前问题的独立单轮请求，从服务端 KV 和消息列表双层面杜绝跨题污染。实测每题 `prompt_n` 恒定在"文档长度+题目长度"附近，不随题号累加。
- **两种位置方案：**
  - **P（Proportional）**：事实按比例位置（3%–83%）分散插入全文；
  - **F（Fixed-early）**：所有事实固定在开头前 ~5K tokens 的同一绝对位置，后面只追加背景段落拉长到 64K，从而把"事实绝对位置"和"干扰上下文长度"解耦。

### 通过率（k/30，附 Wilson 95% 置信区间）

![独立提问干净质量对照](figures/quality_clean_kv_ab.svg)

| 条件 | q4_0 | f16 |
|---|---|---|
| P / 8K | 30/30 [0.887, 1.000] | 30/30 [0.887, 1.000] |
| **P / 64K** | **25/30（0.833）[0.664, 0.927]** | **28/30（0.933）[0.787, 0.982]** |
| F / 8K | 29/30（0.967）[0.833, 0.994] | 30/30 [0.887, 1.000] |
| F / 64K | 29/30（0.967）[0.833, 0.994] | 30/30 [0.887, 1.000] |

### 配对不一致统计（同语料实例、同位置方案、同题）

| 条件 | 两者都对 | 两者都错 | 仅 q4_0 对 | 仅 f16 对 |
|---|---:|---:|---:|---:|
| P / 8K | 30 | 0 | 0 | 0 |
| P / 64K | 25 | 2 | 0 | 3 |
| F / 8K | 29 | 0 | 0 | 1 |
| F / 64K | 29 | 0 | 0 | 1 |

**有边界的结论：**
- **没有证据表明 `q4_0` KV 会降低检索/推理质量。** 5 个不一致样本全部偏向 `f16`（0 个偏向 `q4_0`），说明 `f16` 至多只有轻微优势。由于不一致对只有 5 对、题库是自建 10 题，这一结果属于**提示性证据**而非严格的等价性或优越性证明（等价性结论需要更大样本量）。
- **事实位置比 KV 类型更影响长文表现。** 64K 下事实按比例分散（P）时，错误集中在多跳链题 Q07/Q08（模型停在了中间一跳没走完）；事实固定靠前（F）时 8K 和 64K 几乎全对。这反映的是**距离拉远后多跳推理链断裂**的弱点，而不是单调的"上下文变长就变笨"。

---

## 7. 实验四：FlashAttention 消融与机理证据边界

![48K FlashAttention 消融](figures/fa_ablation_48k.svg)

条件与 48K A/B 相同（共享 48K prompt、E_gpu=13、`-t 12 -tb 8 -b 512 -ub 128`），用于检验 `f16` 提速是否依赖 FlashAttention（FA）tile 路径。

| 组别 | KV 类型 | `-fa` | 稳态解码 (t/s) |
|---|---|---|---:|
| A | q4_0 | on | 23.04 |
| B | f16 | on | 37.67 |
| C | f16 | **off** | 显存受限，无法测速¹ |

¹ 关闭 FlashAttention 后注意力切换到非 FA 路径，**显存占用反而更高**。在 E_gpu=13 / 48K 配置下，C 组两次尝试均在模型加载阶段触发显存保护（空闲显存 241 / 189 MiB < 250 MiB 阈值）中止，未能进入测速。

**诚实结论：** 我们**未能**通过同放置 `-fa` 开关消融直接验证 `f16` 提速对 FlashAttention 的依赖。目前机理判断仍依赖间接证据链：llama.cpp 源码结构、issue #30790、q4/f16 受控 A/B 差异（本节 A=23.04 vs B=37.67，相差 +63.5%），以及显著的热行为反差（96K 解码 q4_0 约 87–88°C vs f16 约 75–77°C）。本机未采集 Nsight kernel trace，后续有更大显存显卡或更新 build 时值得补测 `f16 + fa off`。

---

## 8. 推荐启动配置（直接复制可用）

### 公共启动前缀

```bash
llama-server -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 9931 \
  --jinja -rea off --metrics --slots -np 1 --no-context-shift --min-p 0 \
  -ngl 99 -fa on -ctk f16 -ctv f16 -cram 512 \
  -t 12 -tb 8 -b 512 -ub 128
```

### 按目标选择完整启动命令（直接复制即可运行）

下面四条命令已包含全部参数，按显存/上下文需求任选其一启动即可（均为统一实测参数）：

```bash
# 1) 32K 窗口，日常快速对话 / Agent（E_gpu=16；31.7K 解码 45.27 t/s，短输入 53.44 t/s）
llama-server -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf --host 127.0.0.1 --port 9931 \
  --jinja -rea off --metrics --slots -np 1 --no-context-shift --min-p 0 \
  -ngl 99 -fa on -ctk f16 -ctv f16 -cram 512 -t 12 -tb 8 -b 512 -ub 128 \
  -c 32768 -ot "blk\.(17|18|19|20|21|22|23|24|25|26|27)\.ffn_.*_exps=CPU"

# 2) 64K 窗口，长文档并留速度余量（E_gpu=13；65K 解码 31.80 t/s，短输入 44.2 t/s）
llama-server -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf --host 127.0.0.1 --port 9931 \
  --jinja -rea off --metrics --slots -np 1 --no-context-shift --min-p 0 \
  -ngl 99 -fa on -ctk f16 -ctv f16 -cram 512 -t 12 -tb 8 -b 512 -ub 128 \
  -c 65536 -ot "blk\.(14|15|16|17|18|19|20|21|22|23|24|25|26|27)\.ffn_.*_exps=CPU"

# 3) 96K 窗口，超长文档稳定 ≥25 t/s（E_gpu=10；97K 解码中位 28.39 t/s [n=3]，短输入 40.9 t/s）
llama-server -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf --host 127.0.0.1 --port 9931 \
  --jinja -rea off --metrics --slots -np 1 --no-context-shift --min-p 0 \
  -ngl 99 -fa on -ctk f16 -ctv f16 -cram 512 -t 12 -tb 8 -b 512 -ub 128 \
  -c 98304 -ot "blk\.(11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27)\.ffn_.*_exps=CPU"

# 4) 128K 窗口，简单锚点检索约 22 t/s（E_gpu=7；130.6K 解码 22.36 t/s，短输入 35.01 t/s）
llama-server -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf --host 127.0.0.1 --port 9931 \
  --jinja -rea off --metrics --slots -np 1 --no-context-shift --min-p 0 \
  -ngl 99 -fa on -ctk f16 -ctv f16 -cram 512 -t 12 -tb 8 -b 512 -ub 128 \
  -c 131072 -ot "blk\.(8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27)\.ffn_.*_exps=CPU"
```

> **正则避坑：** `-ot` 的多条规则之间才用英文逗号 `,` 分隔；**单条正则括号里列举层号必须用竖线 `|`**。如果误写成 `"blk\.(14,15,16)\.ffn_.*_exps=CPU"`，llama.cpp 会按逗号拆成 3 条残缺规则，报 `-ot invalid value` 或因匹配不到专家层而把全部权重塞进 GPU 显存导致启动失败。Windows PowerShell / CMD 下双引号写法相同。

---

## 9. 长文档 KV 落盘复用（省去重复预填充）

16GB 内存机器跑长文档，每次重开会话都重新预填几十秒到几分钟很浪费。利用 llama.cpp 的 slot 持久化可以把文档 KV 存到硬盘，重启后零点几秒加载回来。

**启动时加上 `--slot-save-path`**（目录必须提前手动创建好）：

```bash
curl -s -X POST http://127.0.0.1:9931/slots/0?action=save \
  -H "Content-Type: application/json" -d '{"filename":"doc_a.bin"}'

# 完全重启 llama-server 后（模型文件、-c、-ctk/-ctv、-ot 和 build 必须保持一致）：
curl -s -X POST http://127.0.0.1:9931/slots/0?action=restore \
  -H "Content-Type: application/json" -d '{"filename":"doc_a.bin"}'
```

**实测数据：**

| 指标 | f16 KV（推荐配置 E_gpu=13，64K 窗口，`-ub 128`） | q4_0 KV（历史参考：E_gpu=18，默认 `-t 16 -b 2048 -ub 512` 大批次） |
|---|---|---|
| 冷预填长度与耗时 | 27,353 tokens / 98.37 s（278.15 t/s） | 27,437 tokens / 31.65 s（866.8 t/s） |
| 保存耗时与文件大小 | **0.79 s** / 786,711,748 B（约 750 MiB） | **1.09 s** / 约 212 MiB |
| 杀进程后重启到服务就绪 | **3.07 s** | 6.69 s |
| restore 恢复耗时 | **0.34 s** | **0.73 s** |
| 恢复后锚点提问 TTFT 与正确性 | **0.94 s**，K3/K6 编码全部答对 | **1.88 s**，答案正确 |

两组预填速度差近 3 倍的原因：q4 组用了 18 个 GPU 专家层和 `-b 2048 -ub 512` 大批次，而 f16 组是 14 个 CPU 专家层加 `-ub 128 -tb 8` 低功耗批次。
**适用边界：** slot 文件严格绑定模型文件、`-c`、`-ctk/-ctv` KV 类型、注意力参数和 llama.cpp build，任意一项改变都不能跨配置恢复。它只节省同一文档重复加载的 TTFT，不改变纯解码 t/s。

---

## 10. 负面结果与踩坑记录

1. **MoE 专家缓存（MoE expert cache）在本机没有加速 64K 解码。**
   固定预填批次 `-t 12 -tb 12 -b 1024 -ub 256` 与 `q4_0` KV：MoE cache（`-cmoe --moe-cache-mib 3072 --moe-cache-cpu-share 0.85 --fit off`）预填 **271.2 t/s**，而同批次静态层卸载对照（E_gpu=17，17 个专家层在 GPU）为 **528.4 t/s**（慢约 48.7%）；256-token 稳态解码 **19.40 vs 19.55 t/s（基本无提升）**，且随后在下一段散文探针中触发连续高温保护停机。注意这是"MoE cache 方案 vs 静态卸载方案"的系统级对比（CPU/GPU 分工机制不同），不是同放置微基准。
   另外：**`--fit off` ≠ `--moe-cache-fit`**。前者是 b13171 已有的关闭全局自动显存适配开关；后者是 b13435 才引入的 MoE 缓存自动定容参数，b13171 中不存在，本测试从未使用。
2. **官方 DSpark 草稿模型在 8K 以外接受率明显衰减。**
   官方 [DSpark 模型卡](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark) 标注训练最大序列长度仅 **8,192**。在 64K 散文输入、`--spec-draft-n-max 2` 下实测 **token 级草稿接受率仅 96/318 = 30.2%**，有效解码 **22.61 t/s**——比非投机 `q4_0`（19.55 t/s）略快，但**远不如直接跑非投机 `f16`（约 31.8 t/s）**。注意：官方卡片写的 3.4–4.12 是平均接受长度（mean accepted length，在 `n-max=7` 等设置下），与本测试的 token 接受比例不是同一个指标。短输入（1.9K）时 DSpark 表现正常（接受率 95.4%，61.32 t/s）。
3. **K 和 V 的 KV 类型保持对称。** 混用 `-ctk q8_0 -ctv q4_0` 或未编译优化的组合会迫使每次做 scratch 格式转换。未做缩放（unscaled）的 GGUF 避免使用 `f8_e4m3` KV。
4. **16GB 内存务必限制主机 prompt 缓存 `-cram 512`。** llama.cpp 默认 `-cram` 为 8192 MiB，在 16GB 物理内存还要跑 CPU MoE 专家的情况下容易引发内存分页抖动。同时建议保持 `--no-context-shift`，这样超窗会直接报错，而不是悄悄右移丢弃开头的事实锚点造成"假检索失败"。
5. **测试前注意桌面常驻程序占显存。** 本机 Windows 桌面和后台软件常态占用约 900–1000 MiB 显存。如果加载后空闲显存低于 680 MiB，先关闭浏览器等吃显存的程序再测，不要硬跑触发换页。
6. **不要用全局计数类任务考核长上下文或 Top-k RAG。** 跨全文精确计数（"全文一共出现了多少次 X"）是检索预筛选和 15B 级长上下文模型的共同弱项，精确统计应交给确定性程序计算或 map-reduce 式分段聚合。

---

## 11. 如何复现与安全保护机制

仓库目录：`README.md`（英文主文档）/ `README.zh-CN.md`（本中文完整版）/ `scripts/llama_context_bench.py`（复现脚本）/ `results/summary_metrics.json` 与 `results/raw_runs/`（每轮实测 JSON，不含 prompt 原文与权重）/ `figures/*.svg`（矢量图表）/ `LICENSE`（MIT）。

仓库附带纯 Python 标准库实现的独立复现脚本 `scripts/llama_context_bench.py`（要求 Python 3.10+、支持 MiniCPM5 MoE 的 `llama-server` `b13171+`，以及自行从 [OpenBMB 官方 GGUF 仓库](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) 下载的模型文件，本仓库不分发权重）。

```bash
# 1. 离线自测（不加载模型、不启动 GPU 推理）
python scripts/llama_context_bench.py --self-test

# 2. 受控复现（若检测到已有其他 llama-server 在运行会拒绝启动）
python scripts/llama_context_bench.py \
  --llama-server /path/to/llama-server \
  --model /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --out-dir ./bench_out --mode all --kv-type f16 --cpu-expert-layers 13
```

脚本内置的硬件安全保护（触发即干净停机并写入 `status="hardware_abort"`，本研究全程未放宽任何门限）：

| 保护项 | 阈值 |
|---|---|
| 单实例限制 | 启动前检查并拒绝在已有 `llama-server` 运行时启动测试实例 |
| GPU 温度门 | 连续 3 个采样点 >86°C，或任意单点 ≥93°C（可用 `--max-gpu-temp-c` / `--instant-gpu-temp-c` 调整） |
| 冷启动冷却 | 每次冷启动前等待 GPU 降至 ≤62°C |
| 空闲显存门 | <250 MiB 立即中止（`--min-vram-free-mb` 可调） |
| 内存与提交内存门 | 可用物理内存 <300 MiB 或可用提交内存 <2048 MiB 立即中止 |

其他工程细节：
- 每次运行写入全新独立目录（不复用旧目录），`metrics.jsonl` 以覆盖模式 `"w"` 写入，避免新旧两次运行的温度曲线拼接混淆（本研究早期曾因此产生过"超温未停机"的假象，核查后确认是旧文件追加残留）。
- 采样字段包含 `temperature.gpu`、`power.draw`、`clocks.sm`、显存占用/空闲、物理可用内存与可用提交内存；每个请求分别记录预填充阶段与解码阶段温度。
- 质量测试模式使用 slot save/restore 保证独立单轮提问。非 NVIDIA 显卡自动跳过显卡遥测，需自行监控散热。

---

## 12. 参考文献

- OpenBMB MiniCPM5-15B-A2.5B 官方模型卡：https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B （官方自报 LongBench v2 128K = 51.1，测试设置以官方卡片为准）
- llama.cpp issue #30790（FlashAttention tile kernel 与量化 KV 解码 GQA 复用讨论）：https://github.com/ggml-org/llama.cpp/issues/30790
- llama.cpp PR #30792（tile kernel 原生 q8_0 支持，测试日未合并）：https://github.com/ggml-org/llama.cpp/pull/30792
- llama.cpp `fattn.cu` 源码：https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn.cu
- 官方 DSpark 草稿模型卡（训练最大序列长度 8,192）：https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark
- Self-Route（Google DeepMind，arXiv:2407.16833）：https://arxiv.org/abs/2407.16833 （相关路由工作，本研究未实现）
- HELMET 长上下文评测基准：https://arxiv.org/abs/2410.02694
- KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache（ICML 2024）：https://arxiv.org/abs/2402.02750
- NVIDIA RULER 长上下文评测：https://github.com/NVIDIA/RULER

---

## License 与模型归属

本仓库的测试脚本与文档采用 **MIT License**（见 `LICENSE`）。MiniCPM5 模型权重不包含在本仓库内，其权利归 OpenBMB 所有并遵循其 **Apache-2.0** 许可证。
所有数字均为一台消费级笔记本上的受控实测结果；不同机型的 GPU TGP 设定、散热模组和桌面后台负载不同，实际表现可能有所差异。
