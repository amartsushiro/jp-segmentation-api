# Structured Japanese Sentence Segmentation with a Quantized Qwen2.5 on Apple Silicon

> **Author:** Andres Martin
> **Last updated:** 12-16-2026

## Table of Contents

- [Overview](#overview)
- [Motivation](#motivation)
- [Goals](#goals)
- [Stack](#stack)
- [Methodology](#methodology)
  - [Workload](#workload)
  - [Quality reference](#quality-reference)
  - [Quantization configurations](#quantization-configurations)
  - [Metrics](#metrics)
  - [Formal definitions](#formal-definitions)
  - [Pipeline](#pipeline)
- [Results](#results)
  - [Summary of the results](#summary-of-the-results)
  - [Q8_0 against F16, and the trade-offs against Q4_K_M and Q5_K_M](#q8_0-against-f16-and-the-trade-offs-against-q4_k_m-and-q5_k_m)
  - [Throughput per GB of MPS memory and load time](#throughput-per-gb-of-mps-memory-and-load-time)
  - [Latency, context size, and power](#latency-context-size-and-power)
  - [Generation memory and schema reliability](#generation-memory-and-schema-reliability)
  - [Memory breakdown](#memory-breakdown)
- [Discussion](#discussion)
- [Conclusion](#conclusion)
- [Appendix](#appendix)
  - [Appendix A: Benchmark environment and parameters](#appendix-a-benchmark-environment-and-parameters)
  - [Appendix B: Metrics glossary](#appendix-b-metrics-glossary)

## Overview

This project explores how far a small, LoRA-tuned causal language model can be pushed for Japanese sentence segmentation when its output must follow a strict JSON schema, and how much the choice of quantization affects that balance. The target machine is an Apple M1 Pro with 16 GB of unified memory, which is a practical ceiling for a local inference service that also has to share resources with the operating system and other applications.

The model is `Qwen/Qwen2.5-1.5B-Instruct`, a causal language model of roughly 1.5 billion parameters, which is the scale this benchmark refers to throughout. It was fine-tuned with LoRA and not with QLoRA. QLoRA trains the adapters on top of a 4-bit quantized base model, and that would only have degraded the results, adding quantization error before the benchmark even starts. At this model size the 16 GB of unified memory leaves enough room to work with the base model in higher precision without problems, so there was no need to trade quality for memory during fine-tuning.

The goal is to document a set of measurements, interpret them honestly, and show a workflow that runs from experiment tracking to analysis.

## Motivation

Japanese does not separate words with spaces, so segmentation into words, morphemes, or clauses has to be inferred from context. A general-purpose causal model can attempt this task, but when it is asked to return structured output without constraints, the results tend to drift. Typical problems include malformed JSON, conversational filler wrapped around the payload, and segment boundaries that move between runs.

For a downstream parser or API, these failures matter more than small differences in linguistic accuracy. A response that cannot be parsed is a failed call, regardless of how good the segmentation would have been. That makes schema validity a first-class metric in this project, alongside speed and memory. The reverse also holds: a payload that parses but whose segments do not reassemble into the input sentence is still a bad answer, so segmentation validity is tracked as a separate metric from schema validity. On top of both, the quality of the boundaries is scored against Sudachi, an established morphological analyzer.

## Goals

This benchmark is a case study of a relatively small model, `Qwen/Qwen2.5-1.5B-Instruct` (roughly 1.5 billion parameters), running locally on consumer hardware. At this scale the model fits in 16 GB of unified memory even in half precision, so the question is not whether it fits but what quantization adds or costs. The benchmark was designed around four questions:

1. **Speed and latency.** At 1.5B parameters, does quantization still improve decode throughput (`tokens_per_s`, `decode_tok_s_p50`) and first-token latency (`ttft_p50_ms`, `ttft_p95_ms`) on Apple Silicon, or is the model already small enough for `F16` to be adequate?
2. **Memory and power.** Since a model of this size already fits comfortably, what does quantization change in practice for peak memory (`peak_rss_mb`), runtime overhead (`runtime_overhead_mb`), and estimated peak power (`peak_power_w`)? Does it buy real headroom for the rest of the system, or does the fixed runtime cost take over at this scale?
3. **Output reliability.** Does grammar-constrained decoding keep JSON validity (`json_valid_pct`) at 100% across precisions, and how much segmentation validity (`segmentation_valid_pct`) and Boundary F1 against Sudachi (`sudachi_score_pct`) does a small model give up as the bit width shrinks?
4. **Overall balance.** Which configuration offers the best trade-off between quality, speed, and footprint for a local inference service built on a model of this size?

## Stack

| Component | Details |
| :--- | :--- |
| **Hardware** | Apple M1 Pro, 16 GB unified memory (macOS, Apple Silicon) |
| **Runtime and analytics** | Python 3.12+, PyTorch (`torch.backends.mps`), MLflow for experiment and metric tracking, and Pandas for aggregation, schema validation, and plotting |
| **Structured decoding** | Native GBNF grammar constraints that enforce the `JapaneseSentenceAnalysis` JSON schema |
| **Quality reference** | SudachiPy (Sudachi morphological analyzer, split mode B), used as the judge of segmentation quality |
| **Model** | `Qwen/Qwen2.5-1.5B-Instruct`, fine-tuned with LoRA |

## Methodology

### Workload

The prompt suite in `benchmarks/prompts.py` covers mixed Japanese scripts (kanji, hiragana, katakana) together with a range of morphological and clause-level boundaries. The suite contains 100 unique prompts, and the same 100 prompts are run in four passes, one per configuration, each pass independently and in its own process, for a total of 400 generations, all with a context window of 2048 tokens (`n_ctx=2048`). Each prompt is a Japanese sentence, for example これはネコです, and that same sentence is the reference that the final segmentation is expected to reproduce. Because every configuration sees exactly the same prompts, the results are directly comparable, and with 100 prompts per configuration each prompt is worth exactly one percentage point on the validity metrics.

### Quality reference

The quality of the segmentation is evaluated against SudachiPy, a rule and dictionary-based morphological analyzer that serves as an objective external reference. This choice is grounded in two primary methodological advantages. First, using the unquantized F16 model as a reference would risk propagating its own intrinsic neural errors across all quantization evaluations. Second, unlike probabilistic language models which can suffer from hallucination or tokenization ambiguities even at larger scales SudachiPy provides a deterministic, corpus-driven ground truth compiled by linguists. Since the core objective of this work is to benchmark Qwen2.5-1.5B on Apple Silicon rather than train a novel segmenter, leveraging an established, non-neural morphological analyzer ensures an impartial and reproducible evaluation of linguistic fidelity.

Concretely, the reference is the canonical tokenization produced by SudachiPy in split mode B. For each sentence, the cumulative end-of-character indices of the segments, which are the word boundaries, are extracted from both the model's output and the reference, and the Boundary F1 score is computed: the harmonic mean of precision and recall over the word cuts. The score is then averaged over the whole prompt suite and multiplied by 100, which gives a percentage of morphological agreement.

### Quantization configurations

Four configurations were evaluated, each tracked as a separate MLflow run:

* **`F16`**: the half-precision baseline.
* **`Q4_K_M`**: 4-bit quantization using the `K_M` variant.
* **`Q5_K_M`**: 5-bit quantization using the `K_M` variant.
* **`Q8_0`**: 8-bit quantization using the `Q8_0` block format.

### Metrics

* **`tokens_per_s`**: generation speed in tokens per second.
* **`decode_tok_s_p50`**: the median tokens per second generated during the decode phase, across the prompt suite.
* **`ttft_p50_ms`**: the median time to first token, in milliseconds. It is an estimate of the prefill time, based on the proportion of input tokens relative to the total context.
* **`ttft_p95_ms`**: the 95th percentile of the same estimated time to first token, in milliseconds.
* **`context_size_min`**, **`context_size_mean`**, and **`context_size_max`**: the size of the context at the end of each prompt (input tokens plus generated tokens), in tokens, reported as the minimum, mean, and maximum across the prompt suite.
* **`peak_power_w`**: the estimated peak power consumption, in watts, based on the load of the MPS engine and the RAM usage on Apple Silicon.
* **`json_valid_pct`**: the share of outputs that are valid JSON under the GBNF grammar that enforces the `JapaneseSentenceAnalysis` schema.
* **`segmentation_valid_pct`**: the share of outputs whose segments, joined together, reproduce the input sentence exactly, reported separately from JSON validity.
* **`sudachi_score_pct`**: the Boundary F1 score, in percent, between the word boundaries of the model's segmentation and those of the SudachiPy (mode B) reference, averaged over the prompt suite.
* **`tokens_per_s_per_gb_mps`**: throughput normalized by MPS memory footprint, in tokens per second per gigabyte.
* **`load_s`**: time to initialize the model and runtime, in seconds.
* **`weights_mb`**, **`peak_rss_mb`**, and **`vram_gen_mb`**: weight size, peak resident set size, and generation-time memory footprint, all in megabytes.
* **`runtime_overhead_mb`**: computed in Pandas as `peak_rss_mb - weights_mb`, floored at `0.0 MB`.

### Formal definitions
 
This subsection states the metrics above in formal notation, so that every reported figure can be traced to an exact computation. 

Let $\mathcal{C}=\{\mathrm{F16},\mathrm{Q4KM},\mathrm{Q5KM},\mathrm{Q80}\}$ be the set of configurations, $\mathcal{P}=\{x_1,\dots,x_N\}$ the prompt suite with $N=100$, and $o_i^{(c)}$ the output of configuration $c$ for prompt $x_i$.
 
**Validity metrics.** JSON validity is membership in the language $L(G)$ defined by the GBNF grammar $G$. Segmentation validity is the reassembly check: the segments $s_{i,1}^{(c)},\dots,s_{i,m_i}^{(c)}$ of the output, concatenated with $\oplus$, must reproduce the input sentence. Both are means of indicators over $N=100$ prompts, which is why each prompt is worth exactly one percentage point.
 
$$
\mathrm{jsonValidPct}_c = \frac{100}{N}\sum_{i=1}^{N}\mathbb{1}\!\left[ o_i^{(c)} \in L(G) \right]
$$
 
$$
\mathrm{segmentationValidPct}_c = \frac{100}{N}\sum_{i=1}^{N}\mathbb{1}\!\left[ s_{i,1}^{(c)} \oplus s_{i,2}^{(c)} \oplus \cdots \oplus s_{i,m_i}^{(c)} = x_i \right]
$$
 
**Boundary F1 against Sudachi.** For a sentence $x_i$, the boundary set of a segmentation is the set of cumulative end-of-character indices of its segments, so the last element is always $|x_i|$. Let $B_i^{(c)}$ be the set for the model and $B_i^{*}$ the set for the SudachiPy (mode B) reference. Precision, recall, and F1 are computed per sentence and then averaged over the suite:
 
$$
B_i^{(c)} = \lbrace b_1 \lt \dots \lt b_k \rbrace, \quad b_j = \sum_{l=1}^{j} \bigl| s_{i,l}^{(c)} \bigr|, \quad b_k = |x_i|
$$

$$
P_i = \frac{|B_i^{(c)} \cap B_i^{\ast}|}{|B_i^{(c)}|}, \quad
R_i = \frac{|B_i^{(c)} \cap B_i^{\ast}|}{|B_i^{\ast}|}
$$

$$
F1_i = \frac{2 P_i R_i}{P_i + R_i} = \frac{2 |B_i^{(c)} \cap B_i^{\ast}|}{|B_i^{(c)}| + |B_i^{\ast}|}
$$
 
$$
\mathrm{sudachiScorePct}_c = \frac{100}{N}\sum_{i=1}^{N} F1_i^{(c)}
$$
 
**Latency and context size.** The context at the end of prompt $i$ is the sum of its input and generated tokens. The percentile metrics are quantiles of the empirical distribution $\hat{F}_{\mathrm{TTFT}}$ of the estimated time to first token over the suite:
 
$$
c_i = n_i^{\mathrm{in}} + n_i^{\mathrm{gen}}, \quad
\mathrm{contextSizeMin} = \min_i c_i
$$

$$
\mathrm{contextSizeMean} = \frac{1}{N}\sum_{i=1}^{N} c_i, \quad
\mathrm{contextSizeMax} = \max_i c_i
$$
 
$$
\mathrm{ttft}_{q} = \inf\{ t : \hat{F}_{\mathrm{TTFT}}(t) \ge q \}, \quad q \in \{0.50, 0.95\}
$$
 
where $q=0.50$ gives `ttft_p50_ms` and $q=0.95$ gives `ttft_p95_ms`. The per-prompt estimate is based on the share of input tokens in the total context:
 
$$
\widehat{t}^{\mathrm{TTFT}}_i = T_i \cdot \frac{n_i^{\mathrm{in}}}{n_i^{\mathrm{in}} + n_i^{\mathrm{gen}}}
$$
 
with $T_i$ the total time of generation $i$.
 
**Memory.** Runtime overhead is the part of the peak resident set that is not weights, floored at zero. Its share of the peak and the relative change of any metric $m$ with respect to `F16` are:
 
$$
\mathrm{runtimeOverheadMb}_c = \max(0, \mathrm{peakRssMb}_c - \mathrm{weightsMb}_c)
$$

$$
\rho_c = \frac{\mathrm{runtimeOverheadMb}_c}{\mathrm{peakRssMb}_c}
$$
 
$$
\Delta_c(m) = 100 \cdot \frac{m_c - m_{\mathrm{F16}}}{m_{\mathrm{F16}}}
$$
 
For example, $\Delta_{\mathrm{Q5KM}}(\mathrm{tokensPerS}) = 100 \cdot (28.8 - 20.5) / 20.5 = 40.5\%$ and $\rho_{\mathrm{Q4KM}} = 703.6 / 1489.6 = 47.2\%$. The peak decomposes as the weights $W_c$ plus an overhead $O_c$, and the KV cache is one component of that overhead, with size
 
$$
\mathrm{peakRssMb}_c = W_c + O_c, \quad
M_{\mathrm{KV}} = 2 \cdot L \cdot n_{\mathrm{ctx}} \cdot n_{\mathrm{kv}} \cdot d_{\mathrm{head}} \cdot b
$$
 
where $L$ is the number of layers, $n_{\mathrm{kv}}$ the number of key-value heads, $d_{\mathrm{head}}$ the dimension per head, and $b$ the bytes per element. For Qwen2.5-1.5B ($L=28$, $n_{\mathrm{kv}}=2$, $d_{\mathrm{head}}=128$) with $n_{\mathrm{ctx}}=2048$ and a half-precision cache ($b=2$), this gives $M_{\mathrm{KV}} = 58{,}720{,}256$ bytes, which is 56 MiB. That is small relative to the observed runtime overhead of 671.0 to 754.6 MB for the quantized configurations.
 
**Throughput per GB.** The normalized throughput divides throughput by the generation-time footprint in gigabytes, with $1\,\mathrm{GB}=1024\,\mathrm{MB}$:
 
$$
\eta_c = \frac{\mathrm{tokensPerS}_c}{\mathrm{vramGenMb}_c / 1024}
$$
 
For `Q5_K_M`, $\eta = 28.8 / (1651.4 / 1024) = 17.86$.
 
**Decision criterion.** To compare configurations across several metrics without choosing weights, the discussion uses Pareto dominance. Orient every metric $m_k$ so that lower is better (metrics to maximize enter with a negative sign). Configuration $c$ dominates $c'$ when it is at least as good on every metric and strictly better on at least one:
 
$$
c \succ c' \iff \forall k: m_k(c) \le m_k(c') \wedge \exists k: m_k(c) < m_k(c')
$$
 
Where a single score is wanted, an illustrative scalarization is
 
$$
U(c) = \sum_k w_k z_k(c), \quad \sum_k w_k = 1
$$
 
with $z_k$ the normalized metric (for example min-max) and $w_k$ weights that encode a deployment priority. The weights are a choice of the reader and not a result of the benchmark.

### Pipeline

The analysis runs in three stages: benchmark runs are logged to MLflow, the runs are loaded into a Pandas DataFrame where the schema is validated, and comparative tables and plots are generated from that frame. Each quantization runs in its own independent process, so that the peak resident set size of one configuration cannot carry over into the next and every `peak_rss_mb` value is attributable to a single configuration. Every output is scored on three checks: validity under the GBNF grammar, reassembly into the input sentence, and Boundary F1 against Sudachi.

```mermaid
flowchart TD
    A["Japanese segmentation prompt suite<br/>(100 prompts)"] --> B["Benchmark script with MLflow tracking"]
    B --> C["Run each quantization config in its own process<br/>(F16, Q4_K_M, Q5_K_M, Q8_0)"]
    C --> D["Score each output<br/>(GBNF validity, reassembly, Sudachi)"]
    D --> E["Load MLflow runs into a Pandas DataFrame<br/>and validate the schema"]
    E --> F["Comparative metrics and plots"]
```

## Results

### Summary of the results

| Config | `load_s` | `tokens_per_s` | `tokens_per_s_per_gb_mps` | `weights_mb` | `peak_rss_mb` | `vram_gen_mb` | `runtime_overhead_mb` | `json_valid_pct` | `segmentation_valid_pct` | `sudachi_score_pct` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `F16` | 21.2 | 20.5 | 9.45 | 2950.4 | 2220.9 | 2220.9 | 0.0 | 100.0 | 79.0 | 81.4 |
| `Q4_K_M` | 27.3 | 26.7 | 18.35 | 786.0 | 1489.6 | 1489.6 | 703.6 | 100.0 | 67.0 | 79.1 |
| `Q5_K_M` | 31.1 | 28.8 | 17.86 | 896.8 | 1651.4 | 1651.4 | 754.6 | 100.0 | 75.0 | 79.9 |
| `Q8_0` | 29.7 | 25.3 | 11.56 | 1570.3 | 2241.3 | 2241.3 | 671.0 | 100.0 | 78.0 | 81.0 |

<p align="center"><em>Table 1. Load time, throughput, memory footprint, and validity metrics for each quantization configuration.</em></p>

| Config | `decode_tok_s_p50` | `ttft_p50_ms` | `ttft_p95_ms` | `peak_power_w` |
| :--- | :---: | :---: | :---: | :---: |
| `F16` | 20.7 | 434.6 | 595.5 | 18.8 |
| `Q4_K_M` | 26.7 | 336.5 | 466.0 | 18.3 |
| `Q5_K_M` | 28.9 | 308.8 | 442.8 | 18.9 |
| `Q8_0` | 25.4 | 355.1 | 488.5 | 19.4 |

<p align="center"><em>Table 2. Median decode speed, time to first token (P50 and P95), and estimated peak power for each configuration.</em></p>

JSON validity is 100% for all four configurations, so they tie on schema validity. The two quality metrics are where they differ. Segmentation validity is 79% for `F16`, 78% for `Q8_0`, 75% for `Q5_K_M`, and 67% for `Q4_K_M`, and the Sudachi score follows the same order: 81.4, 81.0, 79.9, and 79.1. The Sudachi score moves in a narrower band than segmentation validity: 2.3 points between `F16` and `Q4_K_M`, against 12 points. On the speed side, `Q5_K_M` is the fastest at 28.8 tokens per second and has the lowest median time to first token at 308.8 ms (442.8 ms at the 95th percentile), while `Q4_K_M` leads throughput per GB at 18.35. `F16` is the slowest on both counts, with 20.5 tokens per second and 434.6 ms (595.5 ms at the 95th percentile). Peak memory does not follow the weights in this run: `Q8_0` at 2241.3 MB and `F16` at 2220.9 MB are effectively equal. The trade-off is therefore between quality (segmentation validity and Sudachi score) on one side and speed, latency, and memory on the other.

### Q8_0 against F16, and the trade-offs against Q4_K_M and Q5_K_M

Moving from `F16` to `Q8_0` improves throughput from 20.5 to 25.3 tokens per second, a gain of 23.4%, and cuts the median time to first token from 434.6 to 355.1 ms, a reduction of 18.3%, and the 95th percentile from 595.5 to 488.5 ms, a reduction of 18.0%. Weight size drops from 2950.4 MB to 1570.3 MB, a reduction of 46.8%. Peak memory, however, does not fall: it is 2241.3 MB for `Q8_0` against 2220.9 MB for `F16`, a difference of 20.4 MB (0.9%). The weights of `F16` (2950.4 MB) are larger than its peak RSS, which implies that not all of them were resident at once, so its peak does not reflect the full weight size. JSON validity holds at 100%, segmentation validity moves from 79% to 78%, a difference of one prompt out of 100, and the Sudachi score moves from 81.4 to 81.0, a difference of 0.4 points. In this run, `Q8_0` is the configuration that keeps nearly all of the quality while being faster and responding sooner, although it does not offer a lower peak footprint than `F16`.

| config | tokens_per_s | json_valid_pct | segmentation_valid_pct | sudachi_score_pct | vram_gen_mb |
| :--- | :---: | :---: | :---: | :---: | :---: |
| F16 | 20.5 | 100.0 | 79.0 | 81.4 | 2220.9 |
| Q4_K_M | 26.7 | 100.0 | 67.0 | 79.1 | 1489.6 |
| Q5_K_M | 28.8 | 100.0 | 75.0 | 79.9 | 1651.4 |
| Q8_0 | 25.3 | 100.0 | 78.0 | 81.0 | 2241.3 |

<p align="center"><em>Table 3. Throughput, JSON and segmentation validity, Sudachi score, and generation-time VRAM across configurations.</em></p>

`Q5_K_M` is the strongest alternative when speed, latency, and memory weigh more. It reaches 28.8 tokens per second, which is 40.5% above `F16` and 13.8% above `Q8_0`, and its median time to first token of 308.8 ms (442.8 ms at the 95th percentile) is the lowest of the four. Its peak memory of 1651.4 MB is 569.5 MB (25.6%) below `F16` and 589.9 MB below `Q8_0`. The cost is quality: segmentation validity of 75%, which is 3 points below `Q8_0` and 4 points below `F16`, and a Sudachi score of 79.9, which is 1.1 points below `Q8_0` and 1.5 points below `F16`.

`Q4_K_M` is where the trade-off stops paying off. It has the smallest footprint, with 786.0 MB of weights and 1489.6 MB of peak memory, but that is only 161.8 MB less than `Q5_K_M`. It is 7.9% slower than `Q5_K_M` (26.7 against 28.8 tokens per second), and its median time to first token of 336.5 ms is 27.7 ms higher. It is 5.5% faster than `Q8_0` (26.7 against 25.3), but `Q8_0` is 11 points higher on segmentation validity and 1.9 points higher on the Sudachi score for 751.7 MB more memory. Its segmentation validity drops to 67%, which is 8 points below `Q5_K_M` and 12 points below `F16`, and its Sudachi score of 79.1 is the lowest of the four, 2.3 points below `F16`. Since JSON validity is 100% everywhere, this loss does not show up as parse failures: the call succeeds and returns a payload that parses, but in a larger share of cases the segments do not reassemble into the input sentence. A pipeline would need its own reconstruction check and retry logic to catch that failure, and that cost eats into the advantage of the smaller footprint. This is why `Q8_0` is the default pick in these results, with `Q5_K_M` as the alternative when throughput, latency, and memory matter more than a few points of quality.

![Throughput vs. VRAM](../notebooks/plots/01_throughput_vram_validity.png)

<p align="center"><em>Figure 1: Throughput, generation-time VRAM, and validity across quantization schemes.</em></p>

### Throughput per GB of MPS memory and load time

Normalizing throughput by memory changes the ranking. `Q4_K_M` leads at 18.35 tokens per second per GB, followed closely by `Q5_K_M` at 17.86, then `Q8_0` at 11.56 and `F16` at 9.45. `Q4_K_M` and `Q5_K_M` are almost twice the `F16` figure, increases of 94.2% and 89.0%, and `Q8_0` is 22.3% above it. `Q4_K_M` is 58.7% above `Q8_0` on this metric, and `Q5_K_M` is 54.5% above it. The normalized view favors small footprints, while the raw speed view puts `Q5_K_M` first, `Q4_K_M` second, and `Q8_0` third, so which metric matters more depends on whether the bottleneck is memory headroom or response time.

| config | load_s | tokens_per_s | tokens_per_s_per_gb_mps |
| :--- | :---: | :---: | :---: |
| F16 | 21.2 | 20.5 | 9.45 |
| Q4_K_M | 27.3 | 26.7 | 18.35 |
| Q5_K_M | 31.1 | 28.8 | 17.86 |
| Q8_0 | 29.7 | 25.3 | 11.56 |

<p align="center"><em>Table 4. Load time, throughput, and memory-normalized throughput (tokens per second per GB).</em></p>

Startup runs in the opposite direction from throughput. `F16` is the fastest to load at 21.2 seconds, while every quantized run is slower: `Q4_K_M` takes 27.3 seconds (6.1 seconds slower), `Q8_0` takes 29.7 seconds (8.5 seconds slower), and `Q5_K_M` takes 31.1 seconds (9.9 seconds slower, or 46.7% more than `F16`). For a long-lived service the one-time load cost is easy to amortize, but it matters for short-lived processes and cold starts.

![Throughput and load time](../notebooks/plots/02_throughput_and_load.png)

<p align="center"><em>Figure 2: Initial load time and memory-normalized throughput (tokens per second per GB).</em></p>

### Latency, context size, and power

Time to first token follows the same order as raw throughput. `Q5_K_M` has the lowest median at 308.8 ms, followed by `Q4_K_M` at 336.5 ms, `Q8_0` at 355.1 ms, and `F16` at 434.6 ms. Relative to `F16`, `Q5_K_M` is 28.9% lower (125.8 ms), `Q4_K_M` is 22.6% lower (98.1 ms), and `Q8_0` is 18.3% lower (79.5 ms). The 95th percentile keeps the same order: 442.8 ms for `Q5_K_M`, 466.0 ms for `Q4_K_M`, 488.5 ms for `Q8_0`, and 595.5 ms for `F16`, which puts the three quantized configurations 25.6% (152.7 ms), 21.7% (129.5 ms), and 18.0% (107.0 ms) below `F16`. In every configuration the P95 is between 1.37 and 1.43 times the median, so the tail is proportionally similar, although the absolute gap between P95 and P50 is widest for `F16` at 160.9 ms, against 129.5 to 134.0 ms for the others. The P95 of `Q5_K_M` is within 8.2 ms of the median of `F16`.

The median decode speed gives the same ranking: 28.9 tokens per second for `Q5_K_M`, 26.7 for `Q4_K_M`, 25.4 for `Q8_0`, and 20.7 for `F16`. In every configuration the median is within 0.2 tokens per second of the average `tokens_per_s`, so the averages are not driven by a few outlier generations.

All runs use a context window of 2048 tokens (`n_ctx=2048`). The context at the end of each prompt, input plus generated tokens, averages between 166.6 and 168.8 tokens across the configurations, with minimums of 92 to 95 tokens and maximums of 237 to 264 tokens. The largest context observed, 264 tokens for `Q8_0`, uses 12.9% of the window, and the means use about 8% of it, so no prompt came close to the limit. Since all four configurations see the same prompts, the differences in context size come from the length of the generated output. `Q4_K_M` has the lowest mean (166.6, which is 1.5 to 2.2 tokens below the others) and the lowest maximum (237, which is 20 to 27 tokens below the others), while the means of `F16`, `Q8_0`, and `Q5_K_M` are within 0.7 tokens of each other.

Peak power is estimated from the load of the MPS engine and the RAM usage, and it stays in a narrow band of 1.1 W: 18.3 W for `Q4_K_M`, 18.8 W for `F16`, 18.9 W for `Q5_K_M`, and 19.4 W for `Q8_0`. Since power is nearly flat while throughput ranges from 20.5 to 28.8 tokens per second, the faster configurations deliver more tokens for about the same power. Dividing peak power by throughput gives about 0.66 W per token per second for `Q5_K_M`, 0.69 for `Q4_K_M`, 0.77 for `Q8_0`, and 0.92 for `F16`. This ratio is a rough indicator built on an estimated peak and not a measured energy per token.

| config | ttft_p50_ms | ttft_p95_ms | decode_tok_s_p50 | tokens_per_s | peak_power_w |
| :--- | :---: | :---: | :---: | :---: | :---: |
| F16 | 434.6 | 595.5 | 20.7 | 20.5 | 18.8 |
| Q4_K_M | 336.5 | 466.0 | 26.7 | 26.7 | 18.3 |
| Q5_K_M | 308.8 | 442.8 | 28.9 | 28.8 | 18.9 |
| Q8_0 | 355.1 | 488.5 | 25.4 | 25.3 | 19.4 |

<p align="center"><em>Table 5. Time to first token (P50 and P95), decode speed, throughput, and estimated peak power.</em></p>

| config | context_size_min | context_size_mean | context_size_max |
| :--- | :---: | :---: | :---: |
| F16 | 95.0 | 168.1 | 261.0 |
| Q4_K_M | 95.0 | 166.6 | 237.0 |
| Q5_K_M | 92.0 | 168.8 | 257.0 |
| Q8_0 | 95.0 | 168.2 | 264.0 |

<p align="center"><em>Table 6. Context size at the end of each prompt (minimum, mean, and maximum, in tokens).</em></p>

### Generation memory and schema reliability

Generation-time memory does not step down monotonically with the weights in this run: 2241.3 MB for `Q8_0`, 2220.9 MB for `F16`, 1651.4 MB for `Q5_K_M`, and 1489.6 MB for `Q4_K_M`. In every run it coincides with peak RSS, which indicates that the peak is reached during generation. Relative to `F16`, `Q5_K_M` saves 569.5 MB (25.6%) and `Q4_K_M` saves 731.3 MB (32.9%), while `Q8_0` uses 20.4 MB more. Even the largest footprint, `Q8_0` at 2241.3 MB, is about 14% of the 16 GB available, so all four configurations stay well clear of the memory pressure thresholds. Memory is therefore a question of headroom and not of feasibility.

On reliability, every output was valid JSON under the GBNF grammar in all four configurations, which is what grammar-constrained decoding is meant to guarantee regardless of precision. All four configurations therefore tie on `json_valid_pct`, and the differences between them come from the two quality metrics. The grammar constrains the form of the output and not its content, so the fidelity of the text and the quality of the boundaries are where quantization shows. Both decline as the bit width shrinks. Segmentation validity, the share of outputs whose segments reproduce the input sentence, is 79% for `F16`, 78% for `Q8_0`, 75% for `Q5_K_M`, and 67% for `Q4_K_M`. The Sudachi score is 81.4, 81.0, 79.9, and 79.1 for the same four configurations.

### Memory breakdown

The weight sizes step down from 2950.4 MB for `F16` to 1570.3 MB for `Q8_0`, 896.8 MB for `Q5_K_M`, and 786.0 MB for `Q4_K_M`. Peak RSS is 2241.3 MB for `Q8_0`, 2220.9 MB for `F16`, 1651.4 MB for `Q5_K_M`, and 1489.6 MB for `Q4_K_M`. Runtime overhead, computed as `peak_rss_mb - weights_mb` and floored at zero, is 671.0 MB for `Q8_0`, 703.6 MB for `Q4_K_M`, and 754.6 MB for `Q5_K_M`. For `F16` the floor applies, giving 0.0 MB, because its weights (2950.4 MB) are larger than its peak RSS (2220.9 MB), which implies that not all of them were resident at once. The overhead of `F16` is therefore not comparable with the others.

The overhead numbers are the most interesting part of this breakdown. The three quantized configurations sit in a narrow band of 671.0 to 754.6 MB, a spread of 83.6 MB, while their weights vary by 784.3 MB. As a share of peak RSS, the part that is not weights is 29.9% for `Q8_0`, 45.7% for `Q5_K_M`, and 47.2% for `Q4_K_M`. This is why the memory savings are smaller than the weight savings: `Q4_K_M` cuts weights by 73.4% relative to `F16`, but peak memory by only 32.9%. The pattern is consistent with Metal buffers and other runtime allocations forming a roughly constant cost on top of the weights, so that their share of the footprint grows as the weights shrink.

The KV cache is only a small part of that cost: at n_ctx=2048 it is about 56 MiB, as computed in the formal definitions. Subtracting both the weights and the analytically computed KV cache from peak RSS leaves a residual of about 615 to 699 MB across the quantized configurations (615.0 MB for Q8_0, 647.6 MB for Q4_K_M, and 698.6 MB for Q5_K_M). Since peak RSS is measured for the whole process, this residual covers everything else that is resident: the Metal backend buffers and compute graphs, together with the Python runtime and its libraries.

![Memory decomposition](../notebooks/plots/03_memory_decomposition.png)

<p align="center"><em>Figure 3: Memory footprint decomposition, showing model weights and runtime overhead.</em></p>

| config | weights_mb | peak_rss_mb | runtime_overhead_mb | json_valid_pct | segmentation_valid_pct | sudachi_score_pct | tokens_per_s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| F16 | 2950.4 | 2220.9 | 0.0 | 100.0 | 79.0 | 81.4 | 20.5 |
| Q4_K_M | 786.0 | 1489.6 | 703.6 | 100.0 | 67.0 | 79.1 | 26.7 |
| Q5_K_M | 896.8 | 1651.4 | 754.6 | 100.0 | 75.0 | 79.9 | 28.8 |
| Q8_0 | 1570.3 | 2241.3 | 671.0 | 100.0 | 78.0 | 81.0 | 25.3 |

<p align="center"><em>Table 7. Weights, peak RSS, and runtime overhead alongside validity metrics and throughput.</em></p>

## Discussion

For this model on this machine, the results point to `Q8_0` as the most balanced option. It preserves full schema validity, it keeps both quality metrics within a hair of `F16` (78% against 79% on segmentation validity, and 81.0 against 81.4 on the Sudachi score), it is 23.4% faster, and its median time to first token is 18.3% lower. What it does not offer, in this run, is a lower peak footprint than `F16`: it buys speed, latency, and a 46.8% smaller set of weights, not memory headroom. `Q5_K_M` is the alternative for a speed-, latency-, or memory-first deployment: it is the fastest configuration, it has the lowest time to first token, and it saves a further 589.9 MB over `Q8_0`, at the price of 3 points of segmentation validity and 1.1 points of Sudachi score. `Q4_K_M` is hard to justify. It is slower than `Q5_K_M`, saves only 161.8 MB of peak memory relative to it, and has the lowest value on both quality metrics.

Using the dominance relation defined in the formal definitions, `Q5_K_M` dominates `Q4_K_M` on `tokens_per_s`, `ttft_p50_ms`, `ttft_p95_ms`, `segmentation_valid_pct`, and `sudachi_score_pct`, but not on peak memory, load time, estimated peak power, or throughput per GB. No configuration is dominated across all metrics, so the choice among them depends on which metrics a deployment prioritizes, which is why `Q8_0` and `Q5_K_M` are presented as two defensible picks and not as a single winner.

The Sudachi score also puts the cost of quantization in perspective. The Boundary F1 against Sudachi drops by at most 2.3 points even at 4 bits, while segmentation validity drops by 12 points over the same range. The boundaries the model chooses degrade gently, and most of the loss at low bit widths comes from outputs that no longer reproduce the input sentence.

Latency and power point the same way as throughput. Every quantized configuration has a lower time to first token than `F16`, with `Q5_K_M` at 308.8 ms against 434.6 ms at the median and 442.8 ms against 595.5 ms at the 95th percentile, and estimated peak power stays within 1.1 W across all four, so the faster configurations spend less power per generated token.

Two trade-offs deserve to be stated plainly. First, the quantized models load more slowly than `F16`, with `Q5_K_M` the slowest at 31.1 seconds. Second, memory was not a binding constraint for any configuration on a 16 GB machine, so the case for quantization here rests on the combination of throughput, latency, quality, and, for the lower bit widths, a smaller footprint that leaves more headroom for the rest of the system. A deployment with a tighter memory budget would weigh `Q5_K_M` more heavily.

The main caveat is scope. These measurements come from one model size, one prompt suite, and one hardware configuration. A larger prompt set and repeated runs to estimate variance would strengthen the conclusions.

## Conclusion

On an Apple M1 Pro with 16 GB of unified memory, `Q8_0` offers the best combination of quality, speed, and latency for a LoRA-tuned Qwen2.5-1.5B performing Japanese sentence segmentation with grammar-constrained JSON output, with `Q5_K_M` as the better choice when throughput, latency, and footprint matter more than a few points of quality. The project also shows a workflow that is useful beyond this specific model: logging every configuration as an MLflow run, isolating each one in its own process so the memory figures are real, tracking schema validity, segmentation validity, and Boundary F1 against Sudachi as separate metrics, normalizing the results in Pandas, and deciding on trade-offs from a table rather than from a single headline number.

---

## Appendix

### Appendix A: Benchmark environment and parameters

* **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (roughly 1.5 billion parameters), fine-tuned with LoRA
* **Device and acceleration:** Apple M1 Pro, 16 GB unified memory, via PyTorch MPS (`torch.backends.mps`) and the `llama.cpp` Metal backend (`n_gpu_layers = -1`)
* **Context size:** `n_ctx=2048` for all configurations
* **Process isolation:** each quantization configuration runs in its own independent process
* **Quality reference:** SudachiPy, split mode B (Boundary F1 on word boundaries)
* **Tracking and analysis:** MLflow (`results/mlflow.db`) and Pandas DataFrames
* **Prompt suite:** 100 Japanese morphological segmentation and clause-boundary cases (`benchmarks/prompts.py`), evaluated for every configuration (400 generations in total)

### Appendix B: Metrics glossary

* **`tokens_per_s`**: average token generation rate during structured decoding.
* **`decode_tok_s_p50`**: median tokens per second generated during the decode phase, across the prompt suite.
* **`ttft_p50_ms`**: median time to first token, in milliseconds. The prefill time is estimated from the proportion of input tokens relative to the total context.
* **`ttft_p95_ms`**: 95th percentile of the estimated time to first token, in milliseconds.
* **`context_size_min`**, **`context_size_mean`**, **`context_size_max`**: size of the context at the end of each prompt (input tokens plus generated tokens), in tokens, reported as the minimum, mean, and maximum across the prompt suite.
* **`peak_power_w`**: estimated peak power consumption, in watts, based on the load of the MPS engine and the RAM usage on Apple Silicon.
* **`json_valid_pct`**: percentage of generated outputs that are valid JSON under the GBNF grammar enforcing the `JapaneseSentenceAnalysis` schema.
* **`segmentation_valid_pct`**: percentage of generated outputs whose segments, joined in order, reproduce the input sentence exactly (for example, the segments of これはネコです must concatenate back to これはネコです).
* **`sudachi_score_pct`**: Boundary F1 score, in percent, between the word boundaries of the model's segmentation and those of the canonical SudachiPy (mode B) tokenization of the same sentence. Boundaries are the cumulative end-of-character indices of the segments; the F1 (harmonic mean of precision and recall over the word cuts) is computed per sentence, averaged over the prompt suite, and multiplied by 100.
* **`tokens_per_s_per_gb_mps`**: throughput divided by the MPS memory footprint in gigabytes.
* **`load_s`**: time required to initialize model weights and the runtime context.
* **`weights_mb`**: size of the model weights in megabytes.
* **`peak_rss_mb`**: peak resident set size consumed by the process.
* **`runtime_overhead_mb`**: additional footprint attributable to runtime execution, the KV cache, and Metal buffers, computed as `peak_rss_mb - weights_mb` and floored at `0.0 MB`.
