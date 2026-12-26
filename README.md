# MiniCPM5-15B-A2.5B on 8 GB VRAM: KV Cache Type, Expert Offload & Context Limits

English (this file) | 中文完整版: [README.zh-CN.md](README.zh-CN.md)

A reproducible benchmark study of running OpenBMB's **MiniCPM5-15B-A2.5B (official Q4_K_M GGUF, unmodified — no additional re-quantization)** on a **RTX 4060 Laptop 8 GB VRAM + 16 GB system RAM** laptop — hardware well below the official 12–24 GB recommendation.

> **TL;DR — KV cache precision type matters far more than expected on Ada.**  
> Switching KV cache from `-ctk q4_0 -ctv q4_0` to **`-ctk f16 -ctv f16`** with the **same weights, same expert offload, same threads, same prompt** boosted 48K-depth decode by **+60.8%** (re-verified, n=3 interleaved cold-start pairs). At a **96K window with E_gpu=10**, `f16` KV now sustains **28.39 t/s median across 3 repeated cold starts (range 28.38–28.52)** — the ≥25 t/s ceiling is supported by repeated runs, not a single exploratory point. `q4_0` KV at the same 96K placement is **thermally infeasible on this chassis** (decode reaches 87–88 °C and trips the safety gate). A clean independent-query quality suite finds **no evidence that `q4_0` KV degrades retrieval/reasoning quality vs `f16`**.

![KV A/B benchmark](figures/kv_type_ab_speed.svg)

> **Update (2026-12-27):** These measurements were taken on llama.cpp `b13171` (commit `88405c1af`, 2026-12-10). After that date, upstream merged PR [#31234](https://github.com/ggml-org/llama.cpp/pull/31234) (2026-12-14), which lets `q4_0`/`q8_0` K/V be read natively by the CUDA flash-attention tile kernel, and PR [#30792](https://github.com/ggml-org/llama.cpp/pull/30792) has since been narrowed to the asymmetric `f16 K / q8_0 V` case. The `q4_0`-vs-`f16` gap reported here may therefore be smaller or gone on builds newer than 2026-12-14 — re-benchmark on your own build before choosing a KV type.

## 1. Key Findings

1. **Quantized KV is not a free lunch for decode speed on Ada GPUs — it is a KV-precision reallocation trade-off.**  
   In llama.cpp `b13171` on Ada Lovelace (`sm_89`), bs=1 decode with quantized K/V (`q4_0`/`q8_0`) routes to a dequantization path that **does not reuse K/V rows across GQA query heads sharing one KV head**. Pure `f16` K/V at depth > 8K uses the **tile-based FlashAttention MMA kernel (Tensor Core MMA path)** with GQA optimization (terminology aligned with llama.cpp issue [#30790](https://github.com/ggml-org/llama.cpp/issues/30790), "tile kernel"). This model's GQA `32 Q heads / 2 KV heads` (ratio 16) benefits strongly. The related PR [#30792](https://github.com/ggml-org/llama.cpp/pull/30792) (native `q8_0` in the tile kernel) was **still open / unmerged as of the test date**; our benchmark ran on stock `b13171`.  
   *Evidence level:* kernel-path selection is inferred from llama.cpp source inspection, issue #30790, and controlled A/B / `-fa` ablation measurements; **we did not run Nsight kernel-level profiling on this machine** (see §6).
2. **`f16` KV is the highest-precision KV format among those benchmarked here (`q4_0`, `q8_0`, `f16`)** — zero KV quantization error, avoiding known `q4_0` Key-channel-outlier sensitivity (see [KIVI, ICML 2024](https://arxiv.org/abs/2402.02750)). llama.cpp also supports `f32` KV cache, which we did not benchmark.
3. **Prefill speed was virtually unchanged between `q4_0` and `f16`** in the controlled test (prefill already uses batched matrix kernels). The gain is specifically in token generation (decode).
4. **The context-window gain has a VRAM cost.** `f16` KV is **28,672 B/token vs `q4_0`'s 8,064 B/token (3.56×)**. Reaching 96K with `f16` requires moving GPU expert layers down to **E_gpu=10** to free ~1.3–2 GB for KV. The same-placement A/B (§4) isolates the KV-type contribution; the system-level window gain also includes this "VRAM reallocation toward KV" cost. There is no free lunch.
5. **Finding the ceiling needs thermal-aware prefill batching on laptops.** Small ubatch (`-ub 128`) keeps long prefill ~73–85 °C; `f16` decode then runs cool (~75–77 °C). `q4_0` decode at 96K runs **hot** (~87–88 °C, high power) because the dequant path does more GPU work per token, and trips the sustained-temperature gate.

## 2. Test Environment

| Item         | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| GPU          | NVIDIA GeForce RTX 4060 Laptop GPU, 8188 MiB VRAM                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Driver       | NVIDIA 576.52                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| OS           | Windows 11 Home (build **26100**), x64                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| CPU          | Intel Core i7-14650HX (8 P + 8 E, 16 cores / 24 threads, AVX2; no AVX-512/AMX); Lenovo 83DG                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| System RAM   | 15.78 GiB physical                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Model        | `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (official OpenBMB, 9,115,883,936 bytes, unmodified)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Runtime      | llama.cpp `b13171` (`v1.1.1-dev`, commit `88405c1af`), built with Clang 22.1.8 for Windows x86_64; CUDA 12 runtime DLLs (`cublas64_12.dll`, `cudart64_12.dll`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Sampling     | `temperature=0, top_k=1, top_p=1, min_p=0, repeat_penalty=1, seed=12345`, thinking disabled (`enable_thinking=False`, `-rea off`)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| Power limits | **Read-only.** The laptop vBIOS / Dynamic Boost varies the active power limit: `nvidia-smi` Default Power Limit = 55.0 W, Current Power Limit fluctuates with load (observed up to ~120 W), Max Power Limit = 140 W. **We never raised or modified power limits** (non-admin; `nvidia-smi -pl` is rejected by the OS). Per-run mean/peak power and peak SM clock are reported in the results JSON.                                                                                                                                                                                                                                                                                               |
| Note on FA   | `-ngl 99` with `-ot` overrides on `ffn_.*_exps` only keeps attention layers on GPU, so **FlashAttention stays enabled**. Using `-ngl 28 -ncmoe 9` instead produced the log `resolve_fused_ops: layer 0 is assigned to device CPU ... Flash Attention over K/V rows not supported, set to disabled` in this build (FA auto-disabled). This appears specific to how `b13171` translates `-ncmoe` into tensor overrides on a model with `first_k_dense_replace=1`; we report the observed log rather than asserting a general llama.cpp rule. Cross-check: with FA off, `q4_0` V cache errors out (`quantized V cache requires flash_attn`), so the `-ot` runs' working `q4` KV confirms FA was on. |

## 3. Experiment 1 — Controlled KV Type A/B at 48K (Repeated Cold Starts)

**Strictly controlled:** window `65536`, fixed ~48K prompt (identical text, `prompt_n=47,933`), fixed expert offload **E_gpu=13**, fixed `-t 12 -tb 8 -b 512 -ub 128 -cram 512`. Only `-ctk/-ctv` changes. Order `q4 → f16 → q4 → f16 → q4 → f16`. Decode metric = mean of two 256-token sustained probes (`ignore_eos=True`, prefix KV hot) per cold start, then median across pairs.

The exact expert-offload rule used for E_gpu=13 (CPU expert blocks 14–27):

```text
-ot "blk\.(14|15|16|17|18|19|20|21|22|23|24|25|26|27)\.ffn_.*_exps=CPU"
```

| Cold-start pair       | q4_0 decode (t/s) | f16 decode (t/s) |    Speedup | Prefill t/s (q4 / f16) |
| --------------------- | ----------------: | ---------------: | ---------: | ---------------------: |
| Pair 1                |             21.88 |            35.28 |     +61.2% |              238 / 239 |
| Pair 2                |             21.94 |            35.19 |     +60.4% |              242 / 244 |
| Pair 3                |             21.74 |            34.79 |     +60.0% |              241 / 251 |
| **Median (n=3 each)** |         **21.88** |        **35.19** | **+60.8%** |          **241 / 244** |

`main` (free-ending, 71 tokens) is listed alongside in the raw JSON; the 256-token probes are the steady-state metric. Probe `prompt_n` ≈ 48,039–48,041 (prefix cache hit). VRAM accounting closes: `q4` probe min-free ≈ 1,948–1,968 MiB vs `f16` ≈ 676–691 MiB, a ~1.27 GB difference exactly matching the extra `f16` KV at 48K (no WDDM shared-memory paging).

## 4. Experiment 2 — 96K Same-Placement KV A/B & the Context Ceiling

### 4.1 Same-placement A/B at 96K (new, E1)

![96K same-placement f16 repeated cold starts](figures/kv_ab_96k_same_placement.svg)

Window `98304`, **E_gpu=10**, `-t 12 -tb 8 -b 512 -ub 128 -cram 512`, shared prompt `prompt_n=96,989`. Only `-ctk/-ctv` differs; interleaved cold starts. The exact expert-offload rule for E_gpu=10 (CPU expert blocks 11–27):

```text
-ot "blk\.(11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27)\.ffn_.*_exps=CPU"
```

| KV        |        Valid cold starts | Steady decode median (t/s) |       Range |      Decode temp | Prefill median (t/s) |
| --------- | -----------------------: | -------------------------: | ----------: | ---------------: | -------------------: |
| **`f16`** |                    **3** |                  **28.39** | 28.38–28.52 |         75–77 °C |               213.96 |
| `q4_0`    | 0 (thermally infeasible) |                          — |           — | 87–88 °C (abort) |             ~196–211 |

**Why E_gpu=10 (not 13):** at 64K, E_gpu=13 + `f16` already leaves only ~587 MiB free; extending to 96K adds ~870 MiB of `f16` KV, which would not fit. E_gpu=10 is the placement where both KV types fit at 96K. **`q4_0` at 96K:** both attempts completed prefill and the first 256-token probe (~14.7 / 14.33 t/s) but reached 87–88 °C during the second probe and triggered the sustained >86 °C gate; per the safety SOP the config is declared infeasible on this chassis and those partial speeds are exploratory only, not tabulated as verified. The `f16` ≥25 t/s ceiling at 96K is therefore supported by **n=3 repeated cold starts**.

### 4.2 Context ceiling table (steady 256-token decode after pre-filling the stated depth)

![Context speed curve](figures/context_speed_curve.svg)

**Unified recommended parameters** (`-ngl 99 -fa on -ctk f16 -ctv f16 -cram 512 -t 12 -tb 8 -b 512 -ub 128`):

| Window            | E_gpu (CPU blocks) | Prompt tokens |                      Steady decode |              n | Min free VRAM | Retrieval |
| ----------------- | ------------------ | ------------: | ---------------------------------: | -------------: | ------------: | --------- |
| 32K (`32768`)     | 16 (`17–27`)       |        31,721 | **45.27 t/s** (short ~1.9K: 53.44) |              2 |      see JSON | 8/8       |
| 64K (`65536`)     | 13 (`14–27`)       |        65,069 |                          31.80 t/s | 1 (historical) |       587 MiB | 8/8       |
| **96K (`98304`)** | **10 (`11–27`)**   |    **96,989** |                      **28.39 t/s** |          **3** |   452–583 MiB | 8/8       |
| 128K (`131072`)   | 7 (`8–27`)         |       130,589 |                          22.36 t/s | 1 (historical) |       505 MiB | 8/8       |

**Boundary exploration (not a verified ceiling):** 112K (`114688`), E_gpu=9, `f16`, prompt 113,537 → **26.8 t/s (n=1)**, decode 76 °C, min free VRAM 392 MiB.

**Early exploratory points (different threads/expert counts — indicative tiers only, NOT the controlled comparison):** 32K q4 E_gpu=18 default `-t 16` 34.49 t/s; 48K q4 E_gpu=17 23.40 t/s; 64K q4 E_gpu=17 `-t 12 -tb 12 -b 1024 -ub 256` 19.55 t/s (that run's max temp 88 °C but at most 2 consecutive >86 °C samples, below the 3-sample gate; an earlier `-ub 256` attempt aborted in prefill and contributed no decode data). The original table mixed these with the low-power batch runs; they are separated here.

**Production baseline (historical reference):** `-ngl 28 -ncmoe 9 -ctk q4_0 -ctv q4_0 -c 32768` (FA auto-disabled in this build) — short input ~51 t/s, 27.5K long ~29.7 t/s.


## 5. Experiment 3 — Clean Independent-Query Quality: q4_0 vs f16 KV

The earlier 10-question suite accumulated previous Q&A into a running `history`, so Q04's miss (`VX-4127`, which is P-03's key discussed in Q01 immediately above it) was likely **in-context priming**, not context-length degradation. We rebuilt the test to remove that confound:

- **Fixed 64K window, E_gpu=10**, `-t 12 -tb 8 -b 512 -ub 128`; only KV type, fact-position scheme, and document length vary.
- **3 isomorphic parallel corpora** (randomized keys/values/names/locations, identical question logic), 10 objective questions each (distractor code pairs, state overwrite, 2/3-hop chains, paraphrase clues).
- **Clean independent queries:** prefill the document once, save a KV slot checkpoint, then **restore it before every single-turn question** — no previous question/answer is present. Verified: each question's `prompt_n` stays at document+question (constant), not incrementing.
- **Position schemes:** **P** = facts at proportional positions; **F** = all facts fixed in the first ~5K tokens (identical absolute position at 8K and 64K). Depths: 8K control and 64K.

![Clean quality A/B](figures/quality_clean_kv_ab.svg)

**Pass rate (k/30) with Wilson 95% CI:**

| Condition | q4_0 | f16 |
|---|---|---|
| P / 8K | 30/30 [0.887, 1.000] | 30/30 [0.887, 1.000] |
| **P / 64K** | **25/30 (0.833) [0.664, 0.927]** | **28/30 (0.933) [0.787, 0.982]** |
| F / 8K | 29/30 (0.967) [0.833, 0.994] | 30/30 [0.887, 1.000] |
| F / 64K | 29/30 (0.967) [0.833, 0.994] | 30/30 [0.887, 1.000] |

**Paired discordance (same instance/position/question, q4 vs f16):**

| Condition | both correct | both wrong | q4-only correct | f16-only correct |
|---|---:|---:|---:|---:|
| P / 8K | 30 | 0 | 0 | 0 |
| P / 64K | 25 | 2 | 0 | 3 |
| F / 8K | 29 | 0 | 0 | 1 |
| F / 64K | 29 | 0 | 0 | 1 |

**Conclusions (bounded by sample size):**
- **No evidence that `q4_0` KV degrades retrieval/reasoning quality vs `f16`.** All 5 discordant pairs favor `f16` (0 favor `q4`); `f16` is at most marginally better. With only 5 discordant pairs on a bespoke 10-question suite this is suggestive, not a definitive equivalence/superiority claim (equivalence needs larger samples).
- **Position matters:** at 64K, proportionally-spread facts (P) hurt multi-hop retrieval vs fixed-early facts (F). Misses concentrate on the 2/3-hop chain questions (Q07/Q08), where the model stops at an intermediate hop — a multi-hop reasoning weakness exacerbated by distance, **not** a monotonic "context-length degradation."
- The earlier `10/9/10/9` non-monotonic pattern is superseded; those multi-turn runs are retained only as an appendix note (see results JSON) because cross-question history prevents isolating context-length effects.

## 6. Experiment 4 — FlashAttention Ablation at 48K (mechanism check)

Same 48K shared prompt, E_gpu=13, `-t 12 -tb 8 -b 512 -ub 128`. Tests whether the `f16` decode gain depends on the FlashAttention tile path. `nsys` is not installed on this machine, so this is an indirect switch-ablation, not a kernel trace.

![FA ablation at 48K](figures/fa_ablation_48k.svg)

| Group | KV | `-fa` | Steady decode (t/s) |
|---|---|---|---:|
| A | q4_0 | on | 23.04 |
| B | f16 | on | 37.67 |
| C | f16 | **off** | VRAM-limited (aborts at load)¹ |

¹ The `f16` + `-fa off` configuration could not be measured at this placement: disabling FlashAttention switches attention to a non-FA path that requires more VRAM, and at E_gpu=13 / 48K it aborts at load (free VRAM 241 / 189 MiB < 250 MiB gate) on both attempts. We therefore **cannot directly confirm the FA-dependence of the `f16` speedup via a same-placement switch ablation**. The mechanism remains inferred from llama.cpp source inspection, issue #30790, the q4-vs-f16 A/B (here A=23.04 vs B=37.67 t/s, +63.5%), and the thermal contrast (q4 decode ~87 °C vs f16 ~77 °C at 96K). No Nsight kernel trace was collected on this machine.

## 7. Recommended Launch Configurations

Four complete, copy-paste-ready commands — one per tier. All four were measured with the same unified parameters (`-ngl 99 -fa on -ctk f16 -ctv f16 -cram 512 -t 12 -tb 8 -b 512 -ub 128`). Replace `/path/to/` with your own paths.

**1) 32K window — daily fast chat / agent (E_gpu=16; 31.7K decode 45.27 t/s, short input 53.44 t/s, n=2)**

```bash
llama-server -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf --host 127.0.0.1 --port 9931 \
  --jinja -rea off --metrics --slots -np 1 --no-context-shift --min-p 0 \
  -ngl 99 -fa on -ctk f16 -ctv f16 -cram 512 -t 12 -tb 8 -b 512 -ub 128 \
  -c 32768 -ot "blk\.(17|18|19|20|21|22|23|24|25|26|27)\.ffn_.*_exps=CPU"
```

**2) 64K window — long docs with speed headroom (E_gpu=13; 65K decode 31.80 t/s, short input 44.2 t/s, n=1)**

```bash
llama-server -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf --host 127.0.0.1 --port 9931 \
  --jinja -rea off --metrics --slots -np 1 --no-context-shift --min-p 0 \
  -ngl 99 -fa on -ctk f16 -ctv f16 -cram 512 -t 12 -tb 8 -b 512 -ub 128 \
  -c 65536 -ot "blk\.(14|15|16|17|18|19|20|21|22|23|24|25|26|27)\.ffn_.*_exps=CPU"
```

**3) 96K window — very long docs, sustained >=25 t/s (E_gpu=10; 97K decode median 28.39 t/s [n=3], short input 40.9 t/s)**

```bash
llama-server -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf --host 127.0.0.1 --port 9931 \
  --jinja -rea off --metrics --slots -np 1 --no-context-shift --min-p 0 \
  -ngl 99 -fa on -ctk f16 -ctv f16 -cram 512 -t 12 -tb 8 -b 512 -ub 128 \
  -c 98304 -ot "blk\.(11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27)\.ffn_.*_exps=CPU"
```

**4) 128K window — simple anchor lookup (~22 t/s) (E_gpu=7; 130.6K decode 22.36 t/s, short input 35.01 t/s, n=1)**

```bash
llama-server -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf --host 127.0.0.1 --port 9931 \
  --jinja -rea off --metrics --slots -np 1 --no-context-shift --min-p 0 \
  -ngl 99 -fa on -ctk f16 -ctv f16 -cram 512 -t 12 -tb 8 -b 512 -ub 128 \
  -c 131072 -ot "blk\.(8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27)\.ffn_.*_exps=CPU"
```

Summary (all rows measured with the unified parameters above; `n` = cold starts):

| Goal | Window | CPU expert blocks (E_gpu) | Near-window decode | Short-input decode | n |
|---|---|---|---:|---:|---:|
| Daily fast chat / agent | `32768` | 17–27 (16) | 45.27 t/s (31.7K) | 53.44 t/s | 2 |
| Long docs, speed headroom | `65536` | 14–27 (13) | 31.80 t/s (65K) | 44.2 t/s | 1 |
| **Very long docs >=25 t/s** | `98304` | 11–27 (10) | **28.39 t/s (97K)** | 40.9 t/s | **3** |
| 128K simple lookup (~22 t/s) | `131072` | 8–27 (7) | 22.36 t/s (130.6K) | 35.01 t/s | 1 |

**Regex pitfalls when editing `-ot` yourself:** separate multiple `-ot` rules with commas, but separate layer numbers inside one rule with pipes. The two forms look like this:

```text
correct:   -ot "blk\.(14|15|16)\.ffn_.*_exps=CPU"
incorrect: -ot "blk\.(14,15,16)\.ffn_.*_exps=CPU"
```

The incorrect form is split by llama.cpp at the commas into three broken rules and fails with `-ot invalid value`, or matches no expert layers at all and tries to load every weight onto the GPU.

Historical production baseline (`-ngl 28 -ncmoe 9`, q4 KV, FA auto-disabled in this build): short ~51 t/s / 27.5K ~29.7 t/s — kept only as a reference, not recommended (FA off).


### Saving & restoring long-document KV (avoid repeated multi-minute prefills)

Add `--slot-save-path /path/to/existing_dir` at startup (directory **must exist**). After prefilling a document:

```bash
curl -s -X POST http://127.0.0.1:9931/slots/0?action=save \
  -H "Content-Type: application/json" -d '{"filename":"doc_a.bin"}'
# After a full server restart (same model file, -c, -ctk/-ctv, -ot, llama.cpp build):
curl -s -X POST http://127.0.0.1:9931/slots/0?action=restore \
  -H "Content-Type: application/json" -d '{"filename":"doc_a.bin"}'
```

Verified on `b13171` with **q4 KV** (historical): 27,437-token cold prefill 31.65 s (866.8 t/s; that test used E_gpu=18, default `-t 16 -b 2048 -ub 512` large batch — much faster prefill than Experiment 1's 14 CPU expert layers + `-ub 128 -tb 8` low-power batch), save 1.09 s (~212 MB), restart-ready 6.69 s, restore 0.73 s, post-restore follow-up TTFT 1.88 s with correct answers. **f16 KV** persistence (new, E6): with the recommended `f16` config (E_gpu=13, 64K window, unified low-power batch), a 27,353-token cold prefill took 98.37 s (278.15 t/s), save **0.79 s** (~750 MB = 786,711,748 bytes, larger than q4's ~212 MB because f16 KV is 3.56×), restart-ready **3.07 s**, restore **0.34 s**, and a post-restore anchor question returned the correct K3/K6 codes with **0.94 s TTFT** (incremental prefill only). *Limits:* slot files are tied to the exact model file, context size, KV types, attention params and build; they only speed repeated loading of the same document (save TTFT), not pure decode t/s.

## 8. Negative Results & Pitfalls

1. **MoE expert cache did not speed up 64K decode.** With prefill batch fixed at `-t 12 -tb 12 -b 1024 -ub 256` and q4_0 KV, MoE expert cache (`-cmoe --moe-cache-mib 3072 --moe-cache-cpu-share 0.85 --fit off`) achieved **271.2 t/s prefill vs 528.4 t/s** for the static layer-offload reference (`s64_eg17_q4`, 17 GPU expert layers); 256-token steady decode was **19.40 vs 19.55 t/s (no gain)**, followed by a thermal-protection abort on a subsequent prose probe. This is a MoE-cache-vs-static-offload system comparison (different CPU/GPU split), not a same-placement microbenchmark. **Note:** `--fit off` (disabling llama.cpp's existing automatic VRAM fitting) is unrelated to `--moe-cache-fit` (an automatic cache-sizing flag introduced in b13435, absent in b13171 and never used here).
2. **DSpark draft acceptance degrades beyond 8K.** The official [DSpark card](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark) lists training `max sequence length = 8,192`. At 64K prose with `n-max=2` we measured a **token-level draft acceptance ratio of 96/318 = 30.2%** (effective decode 22.61 t/s) — faster than non-speculative q4_0 (~19.55 t/s) but well below non-speculative f16 (~31.8 t/s). The official card's **3.4–4.12 is mean accepted length** (at `n-max=7` etc.), a different metric from our token acceptance ratio at `n-max=2`; the two are not directly comparable.
3. **Keep KV types symmetric.** Mixed `-ctk q8_0 -ctv q4_0` or uncompiled pairs force scratch conversion to f16. Avoid `f8_e4m3` KV on unscaled GGUFs.
4. **Protect system RAM (`-cram 512`).** Default `-cram` is 8192 MiB of host prompt cache — on 16 GB RAM with MoE CPU experts this can cause paging. Cap it explicitly.

## 9. Reproduce

Requirements: Python 3.10+ (standard library only), a `llama-server` supporting MiniCPM5 MoE (`b13171+`), and the official Q4_K_M GGUF (download yourself from [OpenBMB's official GGUF repo](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF); no weights redistributed here).

```bash
# 1. Offline self-test (no model launched)
python scripts/llama_context_bench.py --self-test
# 2. Controlled run (refuses to start if another llama-server is running)
python scripts/llama_context_bench.py \
  --llama-server /path/to/llama-server \
  --model /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  --out-dir ./bench_out --mode all --kv-type f16 --cpu-expert-layers 13
```

Safety gates built in (abort cleanly on violation): never starts a second `llama-server`; GPU temp gate (>86 °C for 3 consecutive samples or ≥93 °C instantly), free-VRAM gate (≥250 MiB), available-RAM gate (≥300 MiB) and commit gate (≥2048 MiB); waits for GPU ≤62 °C before each cold start; each run writes its own fresh directory and `metrics.jsonl` including **power.draw and clocks.sm**. Quality mode uses slot-restore independent queries. On non-NVIDIA GPUs telemetry is skipped — monitor hardware manually. Adjust via `--max-gpu-temp-c`, `--min-vram-free-mb`, `--min-ram-mb`.

## 10. Repository Contents

- `README.md` / `README.zh-CN.md` — English study & full Chinese version (numbers kept in sync)
- `scripts/llama_context_bench.py` — standalone standard-library reproduction harness (`--self-test`, safety gates, power/clock telemetry, slot-restore quality mode)
- `results/summary_metrics.json` — curated metrics; `results/raw_runs/` — per-run small JSONs (no prompt payloads or weights)
- `figures/*.svg` — vector charts
- `LICENSE` — MIT for scripts/docs


## 11. References

- OpenBMB MiniCPM5-15B-A2.5B model card: https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B (LongBench v2 128K = 51.1 is the official self-reported score; see the card for its setup)
- llama.cpp issue #30790 (tile kernel / VEC GQA non-reuse): https://github.com/ggml-org/llama.cpp/issues/30790
- llama.cpp PR #30792 (native q8_0 in tile kernel; open/unmerged at test date): https://github.com/ggml-org/llama.cpp/pull/30792
- llama.cpp `fattn.cu`: https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/fattn.cu
- Official DSpark draft card (max seq len 8,192): https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark
- Self-Route (Google DeepMind, arXiv:2407.16833): https://arxiv.org/abs/2407.16833 — discussed as related work; **not implemented in this study**
- HELMET (arXiv:2410.02694): https://arxiv.org/abs/2410.02694
- KIVI (ICML 2024, arXiv:2402.02750): https://arxiv.org/abs/2402.02750
- RULER (NVIDIA): https://github.com/NVIDIA/RULER

Global aggregation tasks (e.g., counting items across a whole document) are a known weakness of both top-k retrieval pre-filtering and 15B-scale long-context models; deterministic programmatic computation or map-reduce-style aggregation is preferable for exact counts.

## License & Model Attribution

Benchmark scripts and documentation are MIT licensed (see `LICENSE`). MiniCPM5 weights are not included and remain under OpenBMB's Apache-2.0. Numbers are controlled measurements on a single consumer laptop; your mileage may vary with GPU TGP, cooling and background desktop load.
