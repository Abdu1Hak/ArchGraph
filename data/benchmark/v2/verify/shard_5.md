# Verification shard 5 of 6 (56 questions)

---
## QUESTION cross-027  [A / hidden_target]
**Q:** Which attention kernel reaches close to 1.2 PFLOPs/s with FP8 on Hopper GPUs, and which component of DeepSeek-V3.2's sparse attention, the one that computes index scores for token selection, is implemented in that same format? Name both.

**Reference answer:** FlashAttention-3 reaches close to 1.2 PFLOPs/s with FP8; DeepSeek-V3.2's lightning indexer can run in FP8.

**Required facts (accepted phrases):**
- fact 0: Kernel is FlashAttention-3  | accept: ['flashattention-3', 'flashattention3', 'flash attention 3', 'fa3'] | chunks: ['shah_2024_flashattention3::s01::c00', 'shah_2024_flashattention3::s02::c02']
- fact 1: Component is the lightning indexer  | accept: ['lightning indexer', 'indexer'] | chunks: ['deepseek_2025_v32_dsa::s03::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [shah_2024_flashattention3::s01::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. FlashAttention elaborated an approach to speed up attention on GPUs through minimizing memory reads/writes. However, it has yet to take advantage of new capabilities present in recent hardware, with FlashAttention-2 achieving only 35% utilization on the H100 GPU. We develop three main techniques to speed up attention on Hopper GPUs: exploiting asynchrony of the Tensor Cores and TMA to (1) overlap overall computation and data movement via warp-specialization and (2) interleave block-wise matmul and softmax operations, and (3) block quantization and incoherent processing that leverages hardware support for FP8 low-precision. We demonstrate that our method, FlashAttention-3, achieves speedup on H100 GPUs by 1.5-2.0× with FP16 reaching up to 740 TFLOPs/s (75% utilization), and with FP8 reaching close to 1.2 PFLOPs/s. We validate that FP8 FlashAttention-3 achieves 2.6× lower numerical error than a baseline FP8 attention.

### GOLD CHUNK [shah_2024_flashattention3::s02::c02]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **1 Introduction**

More fundamentally, FlashAttention-2’s algorithm adheres to a simplified synchronous model and makes no explicit use of asynchrony and low-precision in its design. Asynchrony is a result of hardware specialization to accelerate the most important operations in a ML workload: specific hardware units performing matrix multiplication (Tensor Cores) or memory loading (Tensor Memory Accelerator – TMA), separate from the rest of the CUDA cores performing logic, integer, and floating point computation. Low precision such as FP8 in Hopper and FP4 in Blackwell, continuing the trend of FP16 (Pascal in 2017) and BF16 (Ampere in 2020), is a proven technique to get double or quadruple throughput for the same power and chip area. We review the capabilities afforded by Hopper in these directions in §2.2. The technical challenge is to redesign FlashAttention-2 to make use of these hardware features: asynchrony requires overlapping computation between matmul and softmax even though one depends on the output of the other, and low-precision requires care to minimize quantization error, especially in the case of outlier features in LLMs [20, 54].

To this end, we propose FlashAttention-3, which contributes and synthesizes three new ideas to further improve performance on newer GPU architectures:<sup>1</sup>

1. **Producer-Consumer asynchrony:** We define a warp-specialized software pipelining scheme that exploits the asynchronous execution of data movement and Tensor Cores by splitting producers and consumers of data into separate warps, thereby extending the algorithm’s ability to hide memory and instruction issue latencies.

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

DeepSeek-V3.2 uses exactly the same architecture as DeepSeek-V3.2-Exp. Compared with DeepSeek-V3.1-Terminus, the last version of DeepSeek-V3.1, the only architectural modification of DeepSeek-V3.2 is the introduction of DeepSeek Sparse Attention (DSA) through continued training.

**Prototype of DSA.** The prototype of DSA primarily consists of two components: a lightning indexer and a fine-grained token selection mechanism.

The **lightning indexer** computes the index score _𝐼𝑡_ , _𝑠_ between the query token **h** _𝑡_ ∈ **R**<sup>_𝑑_</sup> and a preceding token **h** _𝑠_ ∈ **R**<sup>_𝑑_</sup> , determining which tokens to be selected by the query token:

<!-- Start of picture text -->
𝐻 𝐼<br>𝐼𝑡 , 𝑠 = ∑︁ 𝑤𝑡 𝐼 , 𝑗 · ReLU � q 𝑡 𝐼 , 𝑗 ·  k 𝑠 𝐼 � , (1)<br>𝑗 =1<br><!-- End of picture text -->

where _𝐻_<sup>_𝐼_</sup> denotes the number of indexer heads; **q** _𝑡_<sup>_𝐼_</sup> , _𝑗_<sup>∈</sup><sup>**R**</sup><sup>_𝑑𝐼_and</sup><sup>_𝑤_</sup> _𝑡_<sup>_𝐼_</sup> , _𝑗_<sup>∈</sup><sup>**R**are derived from the</sup> query token **h** _𝑡_ ; and **k** _𝑠_<sup>_𝐼_∈</sup><sup>**R**</sup><sup>_𝑑𝐼_is derived from the preceding token</sup><sup>**h**</sup><sup>_𝑠_.We choose ReLU as the</sup> activation function for throughput consideration. Given that the lightning indexer has a small number of heads and can be implemented in FP8, its computational efficiency is remarkable.

Given the index scores { _𝐼𝑡_ , _𝑠_ } for each query token **h** _𝑡_ , our **fine-grained token selection mechanism** retrieves only the key-value entries { **c** _𝑠_ } corresponding to the top-k index scores. Then, the attention output **u** _𝑡_ is computed by applying the attention mechanism between the query token **h** _𝑡_ and the sparsely selected key-value entries { **c** _𝑠_ }:

---
## QUESTION neg-010  [C / false_premise]
**Q:** In DeepSeek-V3.2's sparse attention, the lightning indexer scores query-key pairs with a softmax activation to keep it cheap. How does that scoring work?

**Reference answer:** The lightning indexer uses ReLU as its activation function, chosen for throughput, rather than softmax.

**Required facts (accepted phrases):**
- fact 0: Indexer uses ReLU activation  | accept: ['relu', 'rectified linear unit'] | chunks: ['deepseek_2025_v32_dsa::s03::c00']

**Drafter notes:** wrong activation

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

DeepSeek-V3.2 uses exactly the same architecture as DeepSeek-V3.2-Exp. Compared with DeepSeek-V3.1-Terminus, the last version of DeepSeek-V3.1, the only architectural modification of DeepSeek-V3.2 is the introduction of DeepSeek Sparse Attention (DSA) through continued training.

**Prototype of DSA.** The prototype of DSA primarily consists of two components: a lightning indexer and a fine-grained token selection mechanism.

The **lightning indexer** computes the index score _𝐼𝑡_ , _𝑠_ between the query token **h** _𝑡_ ∈ **R**<sup>_𝑑_</sup> and a preceding token **h** _𝑠_ ∈ **R**<sup>_𝑑_</sup> , determining which tokens to be selected by the query token:

<!-- Start of picture text -->
𝐻 𝐼<br>𝐼𝑡 , 𝑠 = ∑︁ 𝑤𝑡 𝐼 , 𝑗 · ReLU � q 𝑡 𝐼 , 𝑗 ·  k 𝑠 𝐼 � , (1)<br>𝑗 =1<br><!-- End of picture text -->

where _𝐻_<sup>_𝐼_</sup> denotes the number of indexer heads; **q** _𝑡_<sup>_𝐼_</sup> , _𝑗_<sup>∈</sup><sup>**R**</sup><sup>_𝑑𝐼_and</sup><sup>_𝑤_</sup> _𝑡_<sup>_𝐼_</sup> , _𝑗_<sup>∈</sup><sup>**R**are derived from the</sup> query token **h** _𝑡_ ; and **k** _𝑠_<sup>_𝐼_∈</sup><sup>**R**</sup><sup>_𝑑𝐼_is derived from the preceding token</sup><sup>**h**</sup><sup>_𝑠_.We choose ReLU as the</sup> activation function for throughput consideration. Given that the lightning indexer has a small number of heads and can be implemented in FP8, its computational efficiency is remarkable.

Given the index scores { _𝐼𝑡_ , _𝑠_ } for each query token **h** _𝑡_ , our **fine-grained token selection mechanism** retrieves only the key-value entries { **c** _𝑠_ } corresponding to the top-k index scores. Then, the attention output **u** _𝑡_ is computed by applying the attention mechanism between the query token **h** _𝑡_ and the sparsely selected key-value entries { **c** _𝑠_ }:

---
## QUESTION arch-037  [A / distant_connection]
**Q:** How might moving local patterns into lookups help long-context tasks, and what share of 64k-token decoding latency did the NSA authors attribute to softmax attention?

**Reference answer:** Delegating local dependencies to lookups frees up attention capacity to focus on global context. NSA's estimate is that softmax attention accounts for 70-80% of decoding latency at 64k.

**Required facts (accepted phrases):**
- fact 0: lookups free attention capacity for global context  | accept: ['attention capacity', 'frees up attention', 'global context'] | chunks: ['deepseek_2026_engram::s01::c00', 'deepseek_2026_engram::s02::c03']
- fact 1: attention is 70-80% of latency at 64k  | accept: ['70-80%', '70 to 80%', '70% to 80%', '70–80%'] | chunks: ['deepseek_2025_nsa::s02::c01']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2026_engram::s01::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract**

While Mixture-of-Experts (MoE) scales capacity via conditional computation, Transformers lack a native primitive for knowledge lookup, forcing them to inefficiently simulate retrieval through computation. To address this, we introduce conditional memory as a complementary sparsity axis, instantiated via **Engram** , a module that modernizes classic _𝑁_ -gram embedding for O(1) lookup. By formulating the _Sparsity Allocation_ problem, we uncover a U-shaped scaling law that optimizes the trade-off between neural computation (MoE) and static memory (Engram). Guided by this law, we scale Engram to 27B parameters, achieving superior performance over a strictly iso-parameter and iso-FLOPs MoE baseline. Most notably, while the memory module is expected to aid knowledge retrieval (e.g., MMLU +3.4; CMMLU +4.0), we observe even larger gains in general reasoning (e.g., BBH +5.0; ARC-Challenge +3.7) and code/math domains (HumanEval +3.0; MATH +2.4). Mechanistic analyses reveal that Engram relieves the backbone’s early layers from static reconstruction, effectively deepening the network for complex reasoning. Furthermore, by delegating local dependencies to lookups, it frees up attention capacity for global context, substantially boosting long-context retrieval (e.g., MultiQuery NIAH: 84.2 → 97.0). Finally, Engram establishes infrastructure-aware efficiency: its deterministic addressing enables runtime prefetching from host memory, incurring negligible overhead. We envision conditional memory as an indispensable modeling primitive for nextgeneration sparse models. Code available at: `https://github.com/deepseek-ai/Engram` .

### GOLD CHUNK [deepseek_2026_engram::s02::c03]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **1. Introduction**

To quantify the synergy between these two primitives, we formulate the _Sparsity Allocation_ problem: given a fixed total parameter budget, how should capacity be distributed between MoE experts and Engram memory? Our experiments uncover a distinct U-shaped scaling law, revealing that even simple lookup mechanisms, when treated as a first-class modeling primitive, act as essential complements to neural computation. Guided by this allocation law, we scale Engram to a 27B-parameter model. Compared to a strictly iso-parameter and isoFLOPs MoE-27B baseline, Engram-27B achieves superior efficiency across diverse domains. Crucially, the gains are not limited to knowledge-intensive tasks (e.g., MMLU: +3.4; CMMLU: +4.0; MMLU-Pro: +1.8), where memory capacity is intuitively beneficial; we observe even more significant improvements in general reasoning (e.g., BBH: +5.0; ARC-Challenge: +3.7; DROP: +3.3) and code/math domains (e.g., HumanEval: +3.0; MATH: +2.4; GSM8K: +2.2).

Mechanistic analysis via LogitLens (nostalgebraist, 2020) and CKA (Hendrycks et al., 2021a) reveals the source of these gains: Engram relieves the backbone from reconstructing static knowledge in early layers, thereby increasing effective depth available for complex reasoning. Furthermore, by delegating local dependencies to lookups, Engram frees up attention capacity to focus on global context, enabling exceptional performance in long-context scenarios—substantially outperforming baselines on LongPPL (Fang et al.) and RULER (Hsieh et al.) (e.g., Multi-Query NIAH: 97.0 vs. 84.2; Variable Tracking: 89.0 vs. 77.0).

Finally, we establish infrastructure-aware efficiency as a first-class principle. Unlike MoE’s dynamic routing, Engram employs deterministic IDs to enable runtime prefetching, overlapping

2

### GOLD CHUNK [deepseek_2025_nsa::s02::c01]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

latency bottleneck as sequence length increases. Theoretical estimates indicate that attention computation with softmax architectures accounts for 70–80% of total latency when decoding 64k-length contexts, underscoring the urgent need for more efficient attention mechanisms.

A natural approach to efficient long-context modeling is to take advantage of the inherent sparsity of softmax attention (Ge et al., 2023; Jiang et al., 2023), where selectively computing critical query-key pairs can significantly reduce computational overhead while preserving performance. Recent advances demonstrate this potential through diverse strategies: KV-cache eviction methods (Li et al., 2024; Zhang et al., 2023b; Zhou et al., 2024), blockwise KV-cache selection methods (Gao et al., 2024; Tang et al., 2024; Xiao et al., 2024a), and sampling, clustering or hashing-based selection methods (Chen et al., 2024b; Desai et al., 2024; Liu et al., 2024). Despite these promising strategies, existing sparse attention methods often fall short in practical deployments. Many approaches fail to achieve speedups comparable to their theoretical gains; moreover, most methods lack effective training-time support to fully exploit the sparsity patterns of attention.

---
## QUESTION infra-036  [A / named_chain]
**Q:** FlashAttention-3 derives 3.9 TFLOPS of special-function throughput on the H100 SXM5 from 16 ops per SM per clock times how many SMs, and what exponential throughput per SM per clock do B300 GPUs reach per the FlashAttention-4 paper?

**Reference answer:** The H100 SXM5 has 132 SMs. B300/GB300 GPUs double the exponential throughput to 32 ops per clock per SM.

**Required facts (accepted phrases):**
- fact 0: 132 SMs  | accept: ['132', '132 sms'] | chunks: ['shah_2024_flashattention3::s07::c03']
- fact 1: B300 does 32 ops per clock per SM  | accept: ['32 ops', '32 operations'] | chunks: ['shah_2026_flashattention4::s04::c03']

**Drafter notes:** fa3 footnote in s07c03 vs fa4 s04c03.

### GOLD CHUNK [shah_2024_flashattention3::s07::c03]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

Since the exponential is performed by a separate hardware unit (the multi-function unit), ideally we’d want the exponential calculation to be scheduled when the Tensor Cores are performing the matmul. To do so, we use synchronization barriers ( `bar.sync` instructions) to force the GEMMs (GEMM1 – **PV** of one iteration, and GEMM0 – **QK**<sup>⊤</sup> of the next iteration) of warpgroup 1 to be scheduled before the GEMMs of warpgroup 2. As a result, the softmax of warpgroup 1 will be scheduled while warpgroup 2 is performing its GEMMs. Then the roles swap, with warpgroup 2 doing softmax while warpgroup 1 doing GEMMs (hence, “pingpong” scheduling). This is illustrated

> 5The CUDA programming guide specifies that 16 operations of special functions can be performed per streaming multiprocessor (SM) per clock cycle. We multiply 16 by 132 SMs and 1830 MHz clock speed to get 3.9 TFLOPS of special functions.

5

in Fig. 1. Though in practice the pingpong scheduling is not as clean as depicted in the figure, we generally find this to improve performance (e.g., from 570 TFLOPS to 620-640 TFLOPS for FP16 forward with head dimension 128 and sequence length 8192).

Figure 1: Pingpong scheduling for 2 warpgroups to overlap softmax and GEMMs: the softmax of one warpgroup should be scheduled when the GEMMs of another warpgroup are running. The same color denotes the same iteration.

**Attention variants** For multi-query attention [51] and grouped query attention [3], we follow the approach in FlashAttention-2 and adjust the tensor indexing to avoid duplicating **K** and **V** in HBM.

### GOLD CHUNK [shah_2026_flashattention4::s04::c03]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **2 Background** > **2.2 GPU Hardware Characteristics and Execution Model**

1. Tensor cores: The BF16 MMA has a throughput of 8192 ops / clock / SM, doubled from 4096 ops / clock / SM of Hopper. This can be derived from the theoretical maximum FLOPS: 2.25 PFLOPS / 1850 Mhz clock speed / 148 SMs = 8192 ops / clock / SM.

2. Exponential unit. The multifunction unit (MUFU) on B200 and GB200 can perform 16 ops / clock / SM, the same as Hopper [18]. We note that B300 and GB300 GPUs have doubled the exponential throughput to 32 ops / clock / SM, though these GPUs are not yet widely available at the time of writing.

3. SMEM: the read throughput is 128 bytes / clock / SM, the same as Hopper, as measured by microbenchmarking [15].

4

We see that the MMA throughput on Blackwell has doubled compared to Hopper, but other hardware units do not necessarily get faster at the same rate. This reflects a broader trend in accelerator design: increasing the throughput of the most important components (typically matrix multiply units) to get higher performance under similar power / silicon area constraint.

---
## QUESTION neg-014  [C / false_premise]
**Q:** The mHC paper says Hyper-Connections break the normalization of attention scores, and mHC repairs this by projecting onto a constrained manifold. What exactly does the projection restore?

**Reference answer:** The issue with Hyper-Connections is loss of the identity mapping property of the residual connection, causing training instability. mHC projects the residual space onto a manifold to restore identity mapping.

**Required facts (accepted phrases):**
- fact 0: mHC restores the identity mapping property  | accept: ['identity mapping', 'identity-mapping'] | chunks: ['deepseek_2025_mhc::s01::c00']

**Drafter notes:** wrong mechanism

### GOLD CHUNK [deepseek_2025_mhc::s01::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract**

Recently, studies exemplified by Hyper-Connections (HC) have extended the ubiquitous residual connection paradigm established over the past decade by expanding the residual stream width and diversifying connectivity patterns. While yielding substantial performance gains, this diversification fundamentally compromises the identity mapping property intrinsic to the residual connection, which causes severe training instability and restricted scalability, and additionally incurs notable memory access overhead. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Empirical experiments demonstrate that _m_ HC is effective for training at scale, offering tangible performance improvements and superior scalability. We anticipate that _m_ HC, as a flexible and practical extension of HC, will contribute to a deeper understanding of topological architecture design and suggest promising directions for the evolution of foundational models.

<!-- Start of picture text -->
x!"# x!"# x!"#<br>h'(&)! h'(&)!<br>Post Mapping Post Mapping<br>ℋ!'(&) 𝒫ℳ$%#&(ℋ!'(&))<br>h(,)! h(,)!<br>Layer ℱ Layer ℱ Layer ℱ<br>h$%&! h*+! h$%&! h*+!<br>Res Mapping Pre Mapping Res Mapping Pre Mapping<br>ℋ!$%& ℋ!'$% 𝒫ℳ!"#(ℋ!$%&) 𝒫ℳ $!" (ℋ!'$%)<br>x!<br>x! x!<br>(a) Residual Connection (b) Hyper-Connections (HC) (c) Manifold-Constrained HC ( m HC)<br><!-- End of picture text -->

---
## QUESTION arch-076  [B / single_fact]
**Q:** How are NSA's per-strategy gate scores derived from the input features?

**Reference answer:** The gate score for each strategy is derived from input features via an MLP with a sigmoid activation.

**Required facts (accepted phrases):**
- fact 0: MLP with sigmoid  | accept: ['sigmoid', 'mlp with sigmoid'] | chunks: ['deepseek_2025_nsa::s09::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [deepseek_2025_nsa::s09::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **3. Methodology** > **3.2. Overall Framework**

To leverage the potential of attention with natural sparse pattern, we propose replacing the original key-value pairs **k** : _𝑡_ , **v** : _𝑡_ in Equation (1) with a more compact and information-dense set of representation key-value pairs _𝐾_<sup>˜</sup> _𝑡_ , _𝑉_<sup>˜</sup> _𝑡_ given each query **q** _𝑡_ . Specifically, we formally define the optimized attention output as follows:

<!-- Start of picture text -->
𝐾 ˜ 𝑡 = 𝑓𝐾 ( q 𝑡 ,  k : 𝑡 ,  v : 𝑡 ), 𝑉 ˜ 𝑡 = 𝑓𝑉 ( q 𝑡 ,  k : 𝑡 ,  v : 𝑡 ) (3)<br><!-- End of picture text -->

<!-- Start of picture text -->
o ∗ 𝑡 = Attn � q 𝑡 , 𝐾 ˜ 𝑡 , 𝑉 ˜ 𝑡 � (4)<br><!-- End of picture text -->

where _𝐾_<sup>˜</sup> _𝑡_ , _𝑉_<sup>˜</sup> _𝑡_ are dynamically constructed based on the current query **q** _𝑡_ and the contextual memory **k** : _𝑡_ , **v** : _𝑡_ . We can design various mapping strategies to get different categories of _𝐾_<sup>˜</sup> _𝑡_<sup>_𝑐_,</sup><sup>_𝑉_˜</sup> _𝑡_<sup>_𝑐_,</sup> and combine them as follows:

<!-- Start of picture text -->
o ∗ 𝑡 = ∑︁ 𝑔𝑡 𝑐 · Attn( q 𝑡 , 𝐾 ˜ 𝑡 𝑐 , 𝑉 ˜ 𝑡 𝑐 ). (5)<br>𝑐 ∈C<br><!-- End of picture text -->

As illustrated in Figure 2, NSA have three mapping strategies C = {cmp, slc, win}, representing compression, selection, and sliding window for keys and values. _𝑔𝑡_<sup>_𝑐_∈[0, 1]is the gate score for</sup> corresponding strategy _𝑐_ , derived from input features via an MLP and sigmoid activation. Let _𝑁𝑡_ denote the total number of remapped keys/values:

<!-- Start of picture text -->
𝑁𝑡 = ∑︁ size[ 𝐾 ˜ 𝑡 𝑐 ]. (6)<br>𝑐 ∈C<br><!-- End of picture text -->

We maintain a high sparsity ratio by ensuring _𝑁𝑡_ ≪ _𝑡_ .

---
## QUESTION neg-043  [C / out_of_corpus]
**Q:** How does LongRoPE search for non-uniform RoPE rescaling factors to reach a 2-million-token context?

**Reference answer:** LongRoPE is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: LongRoPE, longrope; zero hits.

---
## QUESTION arch-023  [A / hidden_target]
**Q:** DeepSeek-V3.2's attention is built on a scheme from DeepSeek-V2. Name the scheme, and what fraction of V3.2's KV cache did V4-Pro need in a one-million-token context?

**Reference answer:** The scheme is Multi-head Latent Attention (MLA). DeepSeek-V4-Pro needs only about 10% of V3.2's KV cache at 1M tokens.

**Required facts (accepted phrases):**
- fact 0: scheme is MLA  | accept: ['mla', 'multi-head latent attention'] | chunks: ['deepseek_2025_v32_dsa::s03::c01']
- fact 1: V4-Pro uses 10% of KV cache  | accept: ['10%', '10 percent', 'ten percent'] | chunks: ['deepseek_2026_v4::s01::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

<!-- Start of picture text -->
u 𝑡 = Attn � h 𝑡 , � c 𝑠 �� 𝐼𝑡 , 𝑠 ∈ Top-k� 𝐼𝑡 ,:���. (2)<br><!-- End of picture text -->

**Instantiate DSA Under MLA.** For the consideration of continued training from DeepSeekV3.1-Terminus, we instantiate DSA based on MLA (DeepSeek-AI, 2024) for DeepSeek-V3.2. At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency (Yuan et al., 2025). Therefore, we implement DSA based on the MQA (Shazeer, 2019) mode of MLA<sup>1</sup> , where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token. The DSA architecture based on MLA is illustrated in Figure 2. We also provide an open-source implementation of DeepSeek-V3.2<sup>2</sup> to specify the details unambiguously.

### GOLD CHUNK [deepseek_2026_v4::s01::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract**

We present a preview version of DeepSeek-V4 series, including two strong Mixture-ofExperts (MoE) language models — DeepSeek-V4-Pro with 1.6T parameters (49B activated) and DeepSeek-V4-Flash with 284B parameters (13B activated) — both supporting a context length of one million tokens. DeepSeek-V4 series incorporate several key upgrades in architecture and optimization: (1) a hybrid attention architecture that combines Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA) to improve long-context efficiency; (2) ManifoldConstrained Hyper-Connections ( _m_ HC) that enhance conventional residual connections; (3) and the Muon optimizer for faster convergence and greater training stability. We pre-train both models on more than 32T diverse and high-quality tokens, followed by a comprehensive post-training pipeline that unlocks and further enhances their capabilities. DeepSeek-V4-ProMax, the maximum reasoning effort mode of DeepSeek-V4-Pro, redefines the state-of-the-art for open models, outperforming its predecessors in core tasks. Meanwhile, DeepSeek-V4 series are highly efficient in long-context scenarios. In the one-million-token context setting, DeepSeekV4-Pro requires only 27% of single-token inference FLOPs and 10% of KV cache compared with DeepSeek-V3.2. This enables us to routinely support one-million-token contexts, thereby making long-horizon tasks and further test-time scaling more feasible. The model checkpoints are available at `https://huggingface.co/collections/deepseek-ai/deepseek-v4` .

---
## QUESTION arch-057  [A / named_chain]
**Q:** How many parameters does DeepSeek-V2 activate per token, and how many does DeepSeek-V4-Flash activate?

**Reference answer:** DeepSeek-V2 activates 21B parameters per token and V4-Flash activates 13B.

**Required facts (accepted phrases):**
- fact 0: V2 activates 21B  | accept: ['21b', '21 billion'] | chunks: ['deepseek_2024_v2::s01::c00']
- fact 1: V4-Flash activates 13B  | accept: ['13b', '13 billion'] | chunks: ['deepseek_2026_v4::s01::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

### GOLD CHUNK [deepseek_2026_v4::s01::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract**

We present a preview version of DeepSeek-V4 series, including two strong Mixture-ofExperts (MoE) language models — DeepSeek-V4-Pro with 1.6T parameters (49B activated) and DeepSeek-V4-Flash with 284B parameters (13B activated) — both supporting a context length of one million tokens. DeepSeek-V4 series incorporate several key upgrades in architecture and optimization: (1) a hybrid attention architecture that combines Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA) to improve long-context efficiency; (2) ManifoldConstrained Hyper-Connections ( _m_ HC) that enhance conventional residual connections; (3) and the Muon optimizer for faster convergence and greater training stability. We pre-train both models on more than 32T diverse and high-quality tokens, followed by a comprehensive post-training pipeline that unlocks and further enhances their capabilities. DeepSeek-V4-ProMax, the maximum reasoning effort mode of DeepSeek-V4-Pro, redefines the state-of-the-art for open models, outperforming its predecessors in core tasks. Meanwhile, DeepSeek-V4 series are highly efficient in long-context scenarios. In the one-million-token context setting, DeepSeekV4-Pro requires only 27% of single-token inference FLOPs and 10% of KV cache compared with DeepSeek-V3.2. This enables us to routinely support one-million-token contexts, thereby making long-horizon tasks and further test-time scaling more feasible. The model checkpoints are available at `https://huggingface.co/collections/deepseek-ai/deepseek-v4` .

---
## QUESTION cross-047  [A / distant_connection]
**Q:** DeepSeek-V2 says KV-cache-reducing schemes that share keys and values across heads lose to one baseline in quality. Which baseline is that, and besides head-sharing, which two architectural factors does Bian et al.'s conditional scaling law study?

**Reference answer:** DeepSeek-V2 says MQA and GQA do not match MHA (multi-head attention) performance. Bian et al. study hidden size and the MLP-to-attention ratio (alongside GQA).

**Required facts (accepted phrases):**
- fact 0: Baseline is MHA  | accept: ['mha', 'multi-head attention', 'multi head attention'] | chunks: ['deepseek_2024_v2::s05::c00']
- fact 1: Hidden size  | accept: ['hidden size', 'd_model'] | chunks: ['bian_2025_arch_scaling::s02::c00']
- fact 2: MLP-to-attention ratio  | accept: ['mlp-to-attention', 'mlp to attention', 'mlp-to-attention ratio'] | chunks: ['bian_2025_arch_scaling::s02::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2024_v2::s05::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **2.1. Multi-Head Latent Attention: Boosting Inference Efficiency**

Conventional Transformer models usually adopts Multi-Head Attention (MHA) (Vaswani et al., 2017), but during generation, its heavy Key-Value (KV) cache will become the bottleneck that limit the inference efficiency. In order to reduce the KV cache, Multi-Query Attention (MQA) (Shazeer, 2019) and Grouped-Query Attention (GQA) (Ainslie et al., 2023) are proposed. They require a smaller magnitude of KV cache, but their performance does not match MHA (we provide the ablation of MHA, GQA and MQA in Appendix D.1).

For DeepSeek-V2, we design an innovative attention mechanism called Multi-head Latent Attention (MLA). Equipped with low-rank key-value joint compression, MLA achieves better performance than MHA, but requires a significantly smaller amount of KV cache. We introduce its architecture in the following, and also provide a comparison between MLA and MHA in Appendix D.2.

### GOLD CHUNK [bian_2025_arch_scaling::s02::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > ABSTRACT

Scaling the number of parameters and the size of training data has proven to be an effective strategy for improving large language model (LLM) performance. Yet, as these models grow increasingly powerful and widely deployed, the cost of inference has become a pressing concern. Despite its importance, the tradeoff between model accuracy and inference efficiency remains underexplored. In this work, we examine how key architectural factors, hidden size, the allocation of parameters between MLP and attention (mlp-to-attention ratio), and groupedquery attention (GQA), influence both inference cost and accuracy. We introduce a conditional scaling law that augments the Chinchilla framework with architectural information, along with a search framework for identifying architectures that are simultaneously inference-efficient and accurate. To validate our approach, we train more than 200 models spanning 80M to 3B parameters and 8B to 100B training tokens, and fit the proposed conditional scaling law. Our results show that the conditional scaling law reliably predicts optimal architectural choices and that the resulting models outperform existing open-source baselines. Under the same training budget, optimized architectures achieve up to 2.1% higher accuracy and 42% greater inference throughput compared to LLaMA-3.2.

---
## QUESTION arch-058  [A / named_chain]
**Q:** How many tokens did NSA's 27B backbone pretrain on, and what token budget did Gemma 3 27B use?

**Reference answer:** NSA pretrained on 260B tokens. Gemma 3 27B was trained on 14T tokens.

**Required facts (accepted phrases):**
- fact 0: NSA 260B tokens  | accept: ['260b', '260 billion'] | chunks: ['deepseek_2025_nsa::s02::c04']
- fact 1: Gemma 3 27B 14T tokens  | accept: ['14t', '14 trillion'] | chunks: ['gemma_2025_gemma3::s05::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_nsa::s02::c04]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

We evaluate NSA through comprehensive experiments on real-world language corpora. Pretraining on a 27B-parameter transformer backbone with 260B tokens, we assess NSA’s performance across general language evaluations, long-context evaluations, and chain-of-thought reasoning evaluation. We further compare the kernel speed on A100 GPUs with optimized Triton (Tillet et al., 2019) implementations. Experimental results demonstrate that NSA achieves comparable or superior performance to full attention baseline, while outperforming existing sparse attention approaches. Additionally, NSA delivers substantial speedups across decoding, forward, and backward stages compared to Full Attention, with the speedup ratio increasing for longer sequences. These results validate that our hierarchical sparse attention design effectively balances model capability and computational efficiency.

### GOLD CHUNK [gemma_2025_gemma3::s05::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **2. Model Architecture** > **2.2. Pre-training**

We follow a similar recipe as in Gemma 2 for pre-training with knowledge distillation.

**Training data.** We pre-train our models on a slightly larger token budget than Gemma 2, i.e., we train on 14T tokens for Gemma 3 27B, 12T for the 12B version, 4T for the 4B, and 2T tokens for the 1B. The increase in tokens accounts for the mix of images and text used during pretraining. We also increase the amount of multilingual data to improve language coverage. We add both monolingual and parallel data, and we handle the imbalance in language representation using a strategy inspired by Chung et al. (2023).

**Tokenizer.** We use the same tokenizer as Gemini 2.0: a SentencePiece tokenizer with split digits, preserved whitespace, and byte-level encodings (Kudo and Richardson, 2018). The resulting vocabulary has 262k entries. This tokenizer is more balanced for non-English languages.

**Filtering.** We use filtering techniques that reduce the risk of unwanted or unsafe utterances and remove certain personal information and other sensitive data. We decontaminate evaluation sets from our pre-training data mixture, and reduce the risk of recitation by minimizing the proliferation of sensitive outputs. We also apply a quality reweighing step inspired by Sachdeva et al. (2024) to reduce occurrences of low quality data.

**Distillation.** We sample 256 logits per token, weighted by teacher probabilities. The student learns the teacher’s distribution within these samples via cross-entropy loss. The teacher’s target distribution is set to zero probability for nonsampled logits, and renormalized.

Table 3 | Memory footprints (in GB) comparison between raw (bfloat16) and quantized checkpoints for weights and KV caching (+KV) at 32,768 context size, quantized in 8 bits.

---
## QUESTION infra-051  [A / named_chain]
**Q:** Kaplan et al. say the overfitting penalty depends on N raised to what exponent over D, and by what factor did Chinchilla say Kaplan's recipe increases training tokens for a 10x compute budget?

**Reference answer:** The penalty depends on N^0.74/D. Per Chinchilla, Kaplan's recipe grows tokens only 1.8x for 10x compute.

**Required facts (accepted phrases):**
- fact 0: Exponent 0.74  | accept: ['0.74', '0.74 exponent', 'n^0.74'] | chunks: ['kaplan_2020_scaling::s04::c01']
- fact 1: Tokens grow 1.8x  | accept: ['1.8x', '1.8 times', '1.8'] | chunks: ['hoffmann_2022_chinchilla::s01::c01']

**Drafter notes:** kaplan s04c01 vs hoffmann s01c01.

### GOLD CHUNK [kaplan_2020_scaling::s04::c01]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.1 Summary**

**Universality of overfitting:** Performance improves predictably as long as we scale up _N_ and _D_ in tandem, but enters a regime of diminishing returns if either _N_ or _D_ is held fixed while the other increases. The performance penalty depends predictably on the ratio _N_<sup>0</sup><sup>_._74</sup> _/D_ , meaning that every time we increase the model size 8x, we only need to increase the data by roughly 5x to avoid a penalty. (Section 4)

**Universality of training:** Training curves follow predictable power-laws whose parameters are roughly independent of the model size. By extrapolating the early part of a training curve, we can roughly predict the loss that would be achieved if we trained for much longer. (Section 5)

**Transfer improves with test performance:** When we evaluate models on text with a different distribution than they were trained on, the results are strongly correlated to those on the training validation set with a roughly constant offset in the loss – in other words, transfer to a different distribution incurs a constant penalty but otherwise improves roughly in line with performance on the training set. (Section 3.2.2)

**Sample efficiency:** Large models are more sample-efficient than small models, reaching the same level of performance with fewer optimization steps (Figure 2) and using fewer data points (Figure 4).

### GOLD CHUNK [hoffmann_2022_chinchilla::s01::c01]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Kaplan et al. (2020) showed that there is a power law relationship between the number of parameters in an autoregressive language model (LM) and its performance. As a result, the field has been training larger and larger models, expecting performance improvements. One notable conclusion in Kaplan et al. (2020) is that large models should not be trained to their lowest possible loss to be compute optimal. Whilst we reach the same conclusion, we estimate that large models should be trained for many more training tokens than recommended by the authors. Specifically, given a 10× increase computational budget, they suggests that the size of the model should increase 5 _._ 5× while the number of training tokens should only increase 1.8×. Instead, we find that model size and the number of training tokens should be scaled in equal proportions.

Following Kaplan et al. (2020) and the training setup of GPT-3 (Brown et al., 2020), many of the recently trained large models have been trained for approximately 300 billion tokens (Table 1), in line with the approach of predominantly increasing model size when increasing compute.

_Corresponding authors: {jordanhoffmann|sborgeaud|amensch|sifre}@deepmind.com_ © 2023 DeepMind. All rights reserved

<!-- Start of picture text -->
1T<br>Approach 1<br>100B<br>Approach 2<br>Approach 3<br>Kaplan et al (2020)<br>10B<br>Chinchilla (70B)<br>1.0B Gopher (280B)<br>GPT-3 (175B)<br>Megatron-Turing NLG (530B)<br>100M<br>10M<br>10 17 10 19 10 21 10 23 10 25<br>FLOPs<br>Parameters<br><!-- End of picture text -->

---
## QUESTION neg-006  [C / false_premise]
**Q:** AWQ keeps roughly 1% of weight channels in FP16, chosen as the channels with the largest weight magnitudes. Why does that choice protect quantized accuracy?

**Reference answer:** AWQ selects the salient channels by looking at the activation distribution, not the weight magnitudes. Channels with large activations matter more, and keeping them in FP16 sharply lowers perplexity.

**Required facts (accepted phrases):**
- fact 0: Salient channels are chosen by activation distribution  | accept: ['activation distribution', 'activation magnitude', 'activation magnitudes', 'activation statistics'] | chunks: ['lin_2023_awq::s03::c02']

**Drafter notes:** wrong mechanism

### GOLD CHUNK [lin_2023_awq::s03::c02]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **2 RELATED WORK**

<!-- Start of picture text -->
bad hardware efficiency<br>W FP16 Q( W )INT3 Q( W )MixPrec Q( W )INT3<br>+1.2 −0.2 −2.4 −3.4 +1 +0 −2 −3 +1 +0 −2 −3<br>−2.5 −3.5 +1.9 +1.4 −3 −4 +2 +1 determine the salient  −2.5 −3.5 +1.9 +1.4 FP16  scale before quantize<br>channel<br>−0.9 +1.6 −2.5 −1.9 −1 +2 −3 −2 weights by   −1 +2 −3 −2 α<br>−3.5 +1.5 +0.5 −0.1 Q −4 +2 +1 +0 activation −4 +2 +1 +0<br>+1.8 −1.6 −3.2 −3.4 +2 −2 −3 −3 +2 −2 −3 −3 average mag.<br>+2.4 −3.5 −2.8 −3.9 +2 −4 −3 −4 +2 −4 −3 −4<br>+0.1 −3.8 +2.4 +3.4 +0 −4 +2 +3 X * +0 −4 +2 +3 X *<br>+0.9 +3.3 −1.9 −2.3 +1 +3 −2 −2 +1 +3 −2 −2<br>(a) RTN quantization ( PPL 43.2 ) (b) Keep 1% salient weights in FP16 ( PPL 13.0 ) (c) Scale the weights before quantization ( PPL 13.0 )<br><!-- End of picture text -->

**Figure 2.** We observe that we can find 1% of the salient weights in LLMs based on the _activation distribution_ (middle). Keeping the salient weights in FP16 can significantly improve the quantized performance (PPL from 43.2 (left) to 13.0 (middle)), but the mixed-precision format is not hardware-efficient. We follow the activation-awareness principle and propose AWQ (right). AWQ performs per-channel scaling to protect the salient weights and reduce quantization error. We measure the perplexity of OPT-6.7B under INT3-g128 quantization.

---
## QUESTION infra-024  [A / distant_connection]
**Q:** The architecture-aware scaling paper footnotes a simple formula for training compute inherited from earlier work. What is the formula, and what compute budget in FLOPs did Chinchilla's own projection use for Gopher?

**Reference answer:** Compute is approximated as FLOPs = 6ND (N parameters, D tokens). The Gopher budget was 5.76 x 10^23 FLOPs.

**Required facts (accepted phrases):**
- fact 0: Formula 6ND  | accept: ['6nd', '6 n d', '6*n*d'] | chunks: ['bian_2025_arch_scaling::s05::c01']
- fact 1: Gopher budget 5.76 x 10^23  | accept: ['5.76', '5.76e23', '5.76 x 10'] | chunks: ['hoffmann_2022_chinchilla::s03::c01']

**Drafter notes:** Formula in bian s05c01 footnote; Gopher FLOPs in hoffmann s03c01.

### GOLD CHUNK [bian_2025_arch_scaling::s05::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.1 MODEL ARCHITECTURE VARIATIONS

> 1The compute cost is approximated as FLOPs( _N, D_ ) _≈_ 6 _ND_ in Hoffmann et al. (2022); Muennighoff et al. (2023), where _N_ denotes the number of parameters and _D_ the number of training tokens. In this work, we adopt the same settings as prior studies.

3

Published as a conference paper at ICLR 2026

<!-- Start of picture text -->
3000 1200<br>d=2048 r=0.90 r=2.40<br>2500 1000<br>d=4096 r=1.30 r=4.20<br>2000 d=8192 800<br>1500 600<br>1000 400<br>500 200<br>0 0<br>2 4 2 5 2 6 2 7 2 4 2 5 2 6 2 7<br>Batch Size Batch Size<br>Throughput (tokens/s) Throughput (tokens/s)<br><!-- End of picture text -->

Figure 3: **Inference throughput.** (left) hidden size _d_ = _d_ model and (right) mlp-to-attention ratio _r_ = _r_ mlp _/_ attn on the 8B model. Under a fixed parameter budget _N_ non-embed, larger hidden sizes and higher mlp-to-attention ratios improve inference throughput for varying batch sizes.

for models with _N_ non-embed _≥_ 3B. Consequently, to maintain a constant _r_ mlp _/_ attn, we adjust the number of attention heads _n_ head rather than altering the projection dimension directly. This design choice also provides flexibility to incorporate architectural variants such as grouped-query attention.

### GOLD CHUNK [hoffmann_2022_chinchilla::s03::c01]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **3. Estimating the optimal parameter/training tokens allocation**

Figure 2 | **Training curve envelope.** On the **left** we show all of our different runs. We launched a range of model sizes going from 70M to 10B, each for four different cosine cycle lengths. From these curves, we extracted the envelope of minimal loss per FLOP, and we used these points to estimate the optimal model size ( **center** ) for a given compute budget and the optimal number of training tokens ( **right** ). In green, we show projections of optimal model size and training token count based on the number of FLOPs used to train _Gopher_ (5 _._ 76 × 10<sup>23</sup> ).

---
## QUESTION infra-042  [A / named_chain]
**Q:** About how many models did the architecture-scaling paper train to fit its law, and how many models did Chinchilla's authors train for theirs?

**Reference answer:** The architecture-scaling paper trained over 200 models; Chinchilla's authors trained over 400.

**Required facts (accepted phrases):**
- fact 0: Over 200 models  | accept: ['200', 'more than 200', 'over 200'] | chunks: ['bian_2025_arch_scaling::s02::c00']
- fact 1: Over 400 models  | accept: ['400', 'more than 400', 'over 400'] | chunks: ['hoffmann_2022_chinchilla::s00::c00']

**Drafter notes:** bian s02c00 vs hoffmann s00c00.

### GOLD CHUNK [bian_2025_arch_scaling::s02::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > ABSTRACT

Scaling the number of parameters and the size of training data has proven to be an effective strategy for improving large language model (LLM) performance. Yet, as these models grow increasingly powerful and widely deployed, the cost of inference has become a pressing concern. Despite its importance, the tradeoff between model accuracy and inference efficiency remains underexplored. In this work, we examine how key architectural factors, hidden size, the allocation of parameters between MLP and attention (mlp-to-attention ratio), and groupedquery attention (GQA), influence both inference cost and accuracy. We introduce a conditional scaling law that augments the Chinchilla framework with architectural information, along with a search framework for identifying architectures that are simultaneously inference-efficient and accurate. To validate our approach, we train more than 200 models spanning 80M to 3B parameters and 8B to 100B training tokens, and fit the proposed conditional scaling law. Our results show that the conditional scaling law reliably predicts optimal architectural choices and that the resulting models outperform existing open-source baselines. Under the same training budget, optimized architectures achieve up to 2.1% higher accuracy and 42% greater inference throughput compared to LLaMA-3.2.

### GOLD CHUNK [hoffmann_2022_chinchilla::s00::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models**

**Jordan Hoffmann**<sup>_★_</sup> **, Sebastian Borgeaud**<sup>_★_</sup> **, Arthur Mensch**<sup>_★_</sup> **, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals and Laurent Sifre**<sup>_★_</sup>

> _★_ Equal contributions

**We investigate the optimal model size and number of tokens for training a transformer language model under a given compute budget. We find that current large language models are significantly undertrained, a consequence of the recent focus on scaling language models whilst keeping the amount of training data constant. By training over 400 language models ranging from 70 million to over 16 billion parameters on 5 to 500 billion tokens, we find that for compute-optimal training, the model size and the number of training tokens should be scaled equally: for every doubling of model size the number of training tokens should also be doubled. We test this hypothesis by training a predicted computeoptimal model,** **_Chinchilla_ , that uses the same compute budget as** **_Gopher_ but with 70B parameters and 4** × **more more data.** **_Chinchilla_ uniformly and significantly outperforms** **_Gopher_ (280B), GPT-3 (175B), Jurassic-1 (178B), and Megatron-Turing NLG (530B) on a large range of downstream evaluation tasks. This also means that** **_Chinchilla_ uses substantially less compute for fine-tuning and inference, greatly facilitating downstream usage. As a highlight,** **_Chinchilla_ reaches a state-of-the-art average accuracy of 67.5% on the MMLU benchmark, greater than a 7% improvement over** **_Gopher_ .**

---
## QUESTION arch-012  [A / hidden_target]
**Q:** Kimi's Attention Residuals applies a normalization to keys so layers with large outputs do not dominate the attention weights. Name it, and which invariance property did its inventors argue (rather than re-centering) explains why LayerNorm works?

**Reference answer:** The normalization is RMSNorm. Its inventors argue that re-scaling invariance, not re-centering invariance, explains LayerNorm's success.

**Required facts (accepted phrases):**
- fact 0: normalization is RMSNorm  | accept: ['rmsnorm', 'rms norm'] | chunks: ['kimi_2026_attnres::s08::c00']
- fact 1: re-scaling invariance  | accept: ['re-scaling invariance', 'rescaling invariance', 're-scaling', 'rescaling'] | chunks: ['zhang_2019_rmsnorm::s05::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [kimi_2026_attnres::s08::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **3 Attention Residuals: A Unified View of Time and Depth** > **3.1 Full Attention Residuals**

The attention weights can be written as _αi→l_ = _ϕ_ ( **_q_** _l,_ **_k_** _i_ ) for a kernel function _ϕ_ : R<sup>_d_</sup> _×_ R<sup>_d_</sup> _→_ R _≥_ 0, where **_q_** _l_ and **_k_** _i_ are query and key vectors [23, 70]. Different choices of _ϕ_ recover different residual variants (§6.2); we adopt _ϕ_ ( **_q_** _,_ **_k_** ) = exp � **_q_**<sup>_⊤_</sup> RMSNorm( **_k_** )� [66] with normalization, yielding softmax attention over depth:

<!-- Start of picture text -->
ϕ ( q l,  k i )<br>αi→l = (2)<br>� lj− =01 ϕ  ( q l,  k j )<br><!-- End of picture text -->

For each layer _l_ , we define:

<!-- Start of picture text -->
i  = 0<br>q l =  w l, k i =  v i = (3)<br>� f h i 1( h i ) 1  ≤ i ≤ l − 1<br><!-- End of picture text -->

where the query **_q_** _l_ = **_w_** _l_ is a layer-specific learnable vector in R<sup>_d_</sup> . The RMSNorm inside _ϕ_ prevents layers with large-magnitude outputs from dominating the attention weights. The input to layer _l_ is then:

<!-- Start of picture text -->
l− 1<br>h l = � αi→l ·  v i (4)<br>i =0<br><!-- End of picture text -->

We call this form _full attention residuals_ . For each token, Full AttnRes requires _O_ ( _L_<sup>2</sup> _d_ ) arithmetic and _O_ ( _Ld_ ) memory to store layer outputs. Since depth is far smaller than sequence length, the arithmetic cost is modest.

### GOLD CHUNK [zhang_2019_rmsnorm::s05::c00]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **4 RMSNorm**

A well-known explanation of the success of LayerNorm is its re-centering and re-scaling invariance property. The former enables the model to be insensitive to shift noises on both inputs and weights, and the latter keeps the output representations intact when both inputs and weights are randomly scaled. In this paper, we hypothesize that the re-scaling invariance is the reason for success of LayerNorm, rather than re-centering invariance.

We propose RMSNorm which only focuses on re-scaling invariance and regularizes the summed inputs simply according to the root mean square (RMS) statistic:

<!-- Start of picture text -->
a ¯ i = RMS ai ( a ) gi, where RMS( a ) = � �� n 1 � i =1 n a 2 i . (4)<br>�<br><!-- End of picture text -->

Intuitively, RMSNorm simplifies LayerNorm by totally removing the mean statistic in Eq. (3) at the cost of sacrificing the invariance that mean normalization affords. When the mean of summed inputs is zero, RMSNorm is exactly equal to LayerNorm. Although RMSNorm does not re-center

3

||Weight matrix<br>re-scaling|Weight matrix<br>re-centering|Weight vector<br>re-scaling|Dataset<br>re-scaling|Dataset<br>re-centering|Single training case<br>re-scaling|
|---|---|---|---|---|---|---|
|BatchNorm|||||||
|WeightNorm|||||||
|LayerNorm|||||||
|RMSNorm|||||||
|_p_RMSNorm|||||||

Table 1: Invariance properties of different normalization methods. “ ” indicates invariant, while “ ” denotes the opposite.

the summed inputs as in LayerNorm, we demonstrate through experiments that this property is not fundamental to the success of LayerNorm, and that RMSNorm is similarly or more effective.

---
## QUESTION neg-030  [C / missing_fact]
**Q:** What initial learning rate was used to fine-tune DeepSeek-R1-Distill-Qwen-7B?

**Reference answer:** The indexed text covers R1 distillation but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for Distill-Qwen-7B, Qwen2.5-Math: no hits. Distillation hyperparameter table not indexed.

---
## QUESTION arch-003  [A / hidden_target]
**Q:** Engram's default backbone widens the residual stream into four parallel branches using a DeepSeek method. What is the method called, and in the ablation of its unconstrained predecessor, which of the three learnable linear maps gave the largest gain?

**Reference answer:** The backbone uses Manifold-Constrained Hyper-Connections (mHC). In the unconstrained Hyper-Connections ablation, the residual mapping H_res gave the largest gain.

**Required facts (accepted phrases):**
- fact 0: method is mHC  | accept: ['mhc', 'manifold-constrained hyper-connections', 'manifold constrained hyper-connections'] | chunks: ['deepseek_2026_engram::s06::c01']
- fact 1: residual mapping gives largest gain  | accept: ['residual mapping', 'h_res', 'res mapping', 'residual transformation'] | chunks: ['deepseek_2025_mhc::s07::c01']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2026_engram::s06::c01]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.4. Integration with Multi-branch Architecture**

The retrieved memory is then modulated by these independent gates applied to the shared value vector: **u** _𝑡_<sup>(</sup><sup>_𝑚_)</sup> = _𝛼𝑡_<sup>(</sup><sup>_𝑚_)</sup> · ( **W** _𝑉_ **e** _𝑡_ ). This design allows the linear projections (one **W** _𝑉_ and _𝑀_ distinct **W** _𝐾_<sup>(</sup><sup>_𝑚_)</sup> ) to be fused into a single dense FP8 matrix multiplication, maximizing the compute utilization of modern GPUs. Unless otherwise stated, all experiments utilize this integration with Manifold-Constrained Hyper-Connections ( _𝑀_ = 4) (Xie et al., 2025).

### GOLD CHUNK [deepseek_2025_mhc::s07::c01]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **3. Preliminary**

mappings are derived via linear projections parameterized by _𝜃𝑙_<sup>pre</sup> , _𝜃𝑙_<sup>post</sup> ∈ **R**<sup>1×</sup><sup>_𝐶_</sup> and _𝜃𝑙_<sup>res</sup> ∈ **R**<sup>_𝑛_×</sup><sup>_𝐶_</sup> , while the static mappings are represented by learnable biases **b**<sup>pre</sup> _𝑙_ , **b**<sup>post</sup> _𝑙_ ∈ **R**<sup>1×</sup><sup>_𝑛_</sup> and **b**<sup>res</sup> _𝑙_ ∈ **R**<sup>_𝑛_×</sup><sup>_𝑛_</sup> .

It is worth noting that the introduction of these mappings—H _𝑙_<sup>pre</sup> , H _𝑙_<sup>post</sup> , and H _𝑙_<sup>res</sup> —incurs negligible computational overhead, as the typical expansion rate _𝑛_ , e.g. 4, is much smaller than the input dimension _𝐶_ . With this design, HC effectively decouples the information capacity of the residual stream from the layer’s input dimension, which is strongly correlated with the model’s computational complexity (FLOPs). Consequently, HC offers a new avenue for scaling by adjusting the residual stream width, complementing the traditional scaling dimensions of model FLOPs and training data size discussed in pre-training scaling laws (Hoffmann et al., 2022).

Although HC necessitates three mappings to manage the dimensional mismatch between the residual stream and the layer input, preliminary experiments presented in Tab. 1 indicate that the residual mapping H _𝑙_<sup>res</sup> yields the most significant performance gain. This finding underscores the critical importance of effective information exchange within the residual stream.

---
## QUESTION infra-066  [B / single_fact]
**Q:** Which optimizer did Kaplan et al. use for their largest models above 1B parameters because of memory constraints?

**Reference answer:** Adafactor.

**Required facts (accepted phrases):**
- fact 0: Adafactor  | accept: ['adafactor', 'adafactor optimizer'] | chunks: ['kaplan_2020_scaling::s09::c00']

**Drafter notes:** single chunk

### GOLD CHUNK [kaplan_2020_scaling::s09::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **2 Background and Methods** > **2.2 Training Procedures**

Unless otherwise noted, we train models with the Adam optimizer [KB14] for a fixed 2 _._ 5 _×_ 10<sup>5</sup> steps with a batch size of 512 sequences of 1024 tokens. Due to memory constraints, our largest models (more than 1B parameters) were trained with Adafactor [SS18]. We experimented with a variety of learning rates and schedules, as discussed in Appendix D.6. We found that results at convergence were largely independent of learning rate schedule. Unless otherwise noted, all training runs included in our data used a learning rate schedule with a 3000 step linear warmup followed by a cosine decay to zero.

---
## QUESTION arch-011  [A / hidden_target]
**Q:** Gemma 3 raises the base frequency of a rotation-based position scheme on its global layers. Name the scheme, and what base constant appears in the original paper's definition of its angles theta_i?

**Reference answer:** The scheme is RoPE (rotary position embedding). The original paper defines theta_i = 10000^(-2(i-1)/d), so the base is 10000.

**Required facts (accepted phrases):**
- fact 0: scheme is RoPE  | accept: ['rope', 'rotary position embedding', 'rotary position embeddings', 'rotary'] | chunks: ['gemma_2025_gemma3::s03::c00']
- fact 1: base constant 10000  | accept: ['10000', '10,000', '10k'] | chunks: ['su_2021_rope::s09::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [gemma_2025_gemma3::s03::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **2. Model Architecture**

Gemma 3 models follow the same general decoder-only transformer architecture as previous iterations (Vaswani et al., 2017), with most architecture elements similar to the first two Gemma versions. We use a Grouped-Query Attention (GQA) (Ainslie et al., 2023) with post-norm and pre-norm with RMSNorm (Zhang and Sennrich, 2019). Inspired by Dehghani et al. (2023), Wortsman et al. (2023) and Chameleon Team (2024), we replace the soft-capping of Gemma 2 with QK-norm. In this section, we focus on some key differences from previous versions below.

**5:1 interleaving of local/global layers.** We alternate between a local sliding window selfattention (Beltagy et al., 2020) and global self-

|Model|Vision|Embedding|Non-embedding|
|---|---|---|---|
||Encoder|Parameters|Parameters|
|**1B**|0|302M|698M|
|**4B**|417M|675M|3,209M|
|**12B**|417M|1,012M|10,759M|
|**27B**|417M|1,416M|25,600M|

Table 1 | Parameter counts for the Gemma 3 models. Our vocabulary has 256k entries.

attention (Luong et al., 2015), with a pattern of 5 local layers for every global layer, starting with a local layer as the first layer of the model.

**Long context.** Gemma 3 models support context length of 128K tokens, with the exception of the 1B model that has 32K. We increase RoPE base frequency from 10k to 1M on global self-attention layers, and keep the frequency of the local layers at 10k. We follow a process similar to the positional interpolation of Chen et al. (2023) to extend the span of the global self-attention layers.

### GOLD CHUNK [su_2021_rope::s09::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **3 Proposed approach** > **3.2.2 General form**

In order to generalize our results in 2D to any **_x_** _i ∈_ R<sup>_d_</sup> where _d_ is even, we divide the d-dimension space into _d/_ 2 sub-spaces and combine them in the merit of the linearity of the inner product, turning _f{q,k}_ into:

<!-- Start of picture text -->
f{q,k} ( x m, m ) =  R d Θ ,m W {q,k} x m (14)<br><!-- End of picture text -->

where

<!-- Start of picture text -->
cossin  mθ mθ 11 − cossin  mθ mθ 11 00 00 · · ·· · · 00 00 <br> <br> 0 0 cos  mθ 2 − sin  mθ 2 · · · 0 0 <br> <br>R d Θ ,m =  0 0 sin  mθ 2 cos  mθ 2 · · · 0 0  (15)<br> ... ... ... ... ... ... ... <br> <br>0 0 0 0 · · · cos  mθd/ 2 − sin  mθd/ 2<br>0 0 0 0 · · ·<br> sin  mθd/ 2 cos  mθd/ 2 <br><!-- End of picture text -->

is the rotary matrix with pre-defined parameters Θ = _{θi_ = 10000<sup>_−_2(</sup><sup>_i−_1)</sup><sup>_/d_</sup> _, i ∈_ [1 _,_ 2 _, ..., d/_ 2] _}_ . A graphic illustration of RoPE is shown in Figure **(1)** . Applying our RoPE to self-attention in Equation (2), we obtain:

<!-- Start of picture text -->
q ⊺ m k n = ( R d Θ ,m W  q x m )⊺( R d Θ ,n W  k x n ) =  x ⊺ W  qR Θ d ,n−m W  k x n (16)<br><!-- End of picture text -->

where **_R_**<sup>_d_</sup> Θ _,n−m_<sup>= (</sup><sup>**_R_**</sup> Θ<sup>_d_</sup> _,m_<sup>)⊺</sup><sup>**_R_**</sup> Θ<sup>_d_</sup> _,n_<sup>.Note that</sup><sup>**_R_**</sup> Θ<sup>_d_is an orthogonal matrix, which ensures stability during the process of</sup> encoding position information. In addition, due to the sparsity of _R_ Θ<sup>_d_, applying matrix multiplication directly as in</sup> Equation (16) is not computationally efficient; we provide another realization in theoretical explanation.

---
## QUESTION cross-020  [A / distant_connection]
**Q:** A DeepSeek module that delegates local dependencies to lookups reports that multi-query needle-in-a-haystack retrieval rises from 84.2 to what score? And which broader long-context evaluation suite did ProLong adopt because needle-in-a-haystack tests saturate for strong models?

**Reference answer:** Engram's conditional memory raises Multi-Query NIAH from 84.2 to 97.0. ProLong used HELMET because NIAH and even HELMET's recall task saturate for strong models.

**Required facts (accepted phrases):**
- fact 0: Score rises to 97.0  | accept: ['97.0', '97'] | chunks: ['deepseek_2026_engram::s01::c00']
- fact 1: Evaluation suite is HELMET  | accept: ['helmet', 'helmet benchmark'] | chunks: ['gao_2024_prolong::s06::c00', 'gao_2024_prolong::s06::c01']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2026_engram::s01::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract**

While Mixture-of-Experts (MoE) scales capacity via conditional computation, Transformers lack a native primitive for knowledge lookup, forcing them to inefficiently simulate retrieval through computation. To address this, we introduce conditional memory as a complementary sparsity axis, instantiated via **Engram** , a module that modernizes classic _𝑁_ -gram embedding for O(1) lookup. By formulating the _Sparsity Allocation_ problem, we uncover a U-shaped scaling law that optimizes the trade-off between neural computation (MoE) and static memory (Engram). Guided by this law, we scale Engram to 27B parameters, achieving superior performance over a strictly iso-parameter and iso-FLOPs MoE baseline. Most notably, while the memory module is expected to aid knowledge retrieval (e.g., MMLU +3.4; CMMLU +4.0), we observe even larger gains in general reasoning (e.g., BBH +5.0; ARC-Challenge +3.7) and code/math domains (HumanEval +3.0; MATH +2.4). Mechanistic analyses reveal that Engram relieves the backbone’s early layers from static reconstruction, effectively deepening the network for complex reasoning. Furthermore, by delegating local dependencies to lookups, it frees up attention capacity for global context, substantially boosting long-context retrieval (e.g., MultiQuery NIAH: 84.2 → 97.0). Finally, Engram establishes infrastructure-aware efficiency: its deterministic addressing enables runtime prefetching from host memory, incurring negligible overhead. We envision conditional memory as an indispensable modeling primitive for nextgeneration sparse models. Code available at: `https://github.com/deepseek-ai/Engram` .

### GOLD CHUNK [gao_2024_prolong::s06::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations** > **2.1 Evaluating on diverse and realistic tasks**

We first make the decision to use HELMET (Yen et al., 2025) as our evaluation suite, as it is one of the most comprehensive long-context benchmarks. For fast iteration, we only use a subset of HELMET tasks for model development:

> 2Throughout the paper, we use binary prefixes K= 210, M=220, and B=230.

2

How to Train Long-Context Language Models (Effectively)

- **Recall** : Given a JSON file with random key-values pairs, retrieve the value for a key.

- • **RAG** : Answer a question given retrieved Wikipedia documents ( _NQ_ , _HotPotQA_ , _PopQA_ ). • **Re-ranking** : Produce top-10 rankings from a shuffled list of documents ( _MSMARCO_ ).

- **ICL** : Learn classification tasks from many in-context examples, where the #classes ranges from 6 to 151; average of 5 datasets ( _TREC coarse/fine_ , _NLU_ , _Banking77_ , _Clinc-150_ ).

- **QA** : Answer a question given a full-length book ( _NarrativeQA)._

- **Summarization** : Summarize long legal documents ( _Multi-LexSum_ ).

Overall, these diverse tasks reflect a range of long-context abilities including recall, reasoning, learning from context, and robustness to noisy inputs. Yen et al. (2025) also show that HELMET produces model performance trends that are more consistent with human perceptions unlike other long-context benchmarks. We evaluate the final model’s generalization using the remaining HELMET tasks, which were not involved in its development, and also report the final performance on other long-context benchmarks such as RULER (Hsieh et al., 2024) and ∞Bench (Zhang et al., 2024a) in §B.8.

### GOLD CHUNK [gao_2024_prolong::s06::c01]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations** > **2.1 Evaluating on diverse and realistic tasks**

We showcase the importance of a robust evaluation suite in Table 1. As a predecessor of our work, Fu et al. (2024) only consider needle-in-ahaystack (NIAH) and perplexity during model development; evaluations on 3 tasks from HELMET reveal major short-comings of their models despite perfect NIAH scores. We also see how NIAH and even the HELMET recall task become saturated for strong models (Llama-3.1-8B vs. 70B) while other task categories continue to detect differences in their long-context abilities.

Table 1: HELMET offers a more holistic long-context evaluation. We reproduce Fu et al. (2024) on Llama-3-8B with SFT. We report the instruct Llama versions.

|||H|ELM|ET|
|---|---|---|---|---|
|Models|NIAH|Recall|RAG|Re-rank|
|Fu et al.(2024)|100|95.8|52.1|23.1|
|Llama-3.1-8B|100|99.4|56.3|37.0|
|Llama-3.1-70B|100|100|62.1|49.2|

We offer more details about the HELMET evaluation, including its careful choice of metrics, in §A.1. If not otherwise specified, we average the performance for each category over all datasets and over evaluation lengths of 32K and 64K; for the final long-context score, we macro-average all categories.

---
## QUESTION arch-065  [A / named_chain]
**Q:** In which precision does DSA's lightning indexer run, and in which precision are V4's routed expert parameters stored?

**Reference answer:** The lightning indexer can be implemented in FP8. V4's routed expert parameters use FP4 precision.

**Required facts (accepted phrases):**
- fact 0: indexer FP8  | accept: ['fp8', '8-bit floating point'] | chunks: ['deepseek_2025_v32_dsa::s03::c00']
- fact 1: V4 routed experts FP4  | accept: ['fp4', '4-bit floating point'] | chunks: ['deepseek_2026_v4::s03::c04']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

DeepSeek-V3.2 uses exactly the same architecture as DeepSeek-V3.2-Exp. Compared with DeepSeek-V3.1-Terminus, the last version of DeepSeek-V3.1, the only architectural modification of DeepSeek-V3.2 is the introduction of DeepSeek Sparse Attention (DSA) through continued training.

**Prototype of DSA.** The prototype of DSA primarily consists of two components: a lightning indexer and a fine-grained token selection mechanism.

The **lightning indexer** computes the index score _𝐼𝑡_ , _𝑠_ between the query token **h** _𝑡_ ∈ **R**<sup>_𝑑_</sup> and a preceding token **h** _𝑠_ ∈ **R**<sup>_𝑑_</sup> , determining which tokens to be selected by the query token:

<!-- Start of picture text -->
𝐻 𝐼<br>𝐼𝑡 , 𝑠 = ∑︁ 𝑤𝑡 𝐼 , 𝑗 · ReLU � q 𝑡 𝐼 , 𝑗 ·  k 𝑠 𝐼 � , (1)<br>𝑗 =1<br><!-- End of picture text -->

where _𝐻_<sup>_𝐼_</sup> denotes the number of indexer heads; **q** _𝑡_<sup>_𝐼_</sup> , _𝑗_<sup>∈</sup><sup>**R**</sup><sup>_𝑑𝐼_and</sup><sup>_𝑤_</sup> _𝑡_<sup>_𝐼_</sup> , _𝑗_<sup>∈</sup><sup>**R**are derived from the</sup> query token **h** _𝑡_ ; and **k** _𝑠_<sup>_𝐼_∈</sup><sup>**R**</sup><sup>_𝑑𝐼_is derived from the preceding token</sup><sup>**h**</sup><sup>_𝑠_.We choose ReLU as the</sup> activation function for throughput consideration. Given that the lightning indexer has a small number of heads and can be implemented in FP8, its computational efficiency is remarkable.

Given the index scores { _𝐼𝑡_ , _𝑠_ } for each query token **h** _𝑡_ , our **fine-grained token selection mechanism** retrieves only the key-value entries { **c** _𝑠_ } corresponding to the top-k index scores. Then, the attention output **u** _𝑡_ is computed by applying the attention mechanism between the query token **h** _𝑡_ and the sparsely selected key-value entries { **c** _𝑠_ }:

### GOLD CHUNK [deepseek_2026_v4::s03::c04]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

By employing hybrid CSA and HCA, along with precision optimizations on computation and storage, DeepSeek-V4 series achieve significantly lower inference FLOPs and a substantially reduced KV cache size compared with DeepSeek-V3.2, especially in long-context settings. The right part of Figure 1 demonstrates the estimated single-token inference FLOPs and accumulated KV cache size of DeepSeek-V3.2 and DeepSeek-V4 series. In the scenario of 1M-token context, even DeepSeek-V4-Pro, which has a larger number of activated parameters, attains only 27% of the single-token FLOPs (measured in equivalent FP8 FLOPs) and 10% of the KV cache size relative to DeepSeek-V3.2. Furthermore, DeepSeek-V4-Flash, with its smaller number of activated parameters, pushes efficiency even further: in the 1M-token context setting, it achieves only 10% of the single-token FLOPs and 7% of the KV cache size compared with DeepSeek-V3.2. Additionally, for DeepSeek-V4 series, the routed expert parameters utilize FP4 precision. While the peak FLOPs for FP4 × FP8 operations are currently the same as FP8 × FP8 on existing hardware, they can theoretically be implemented to be 1/3 more efficient on future hardware, which will further enhance the efficiency of DeepSeek-V4 series.

---
## QUESTION cross-005  [A / distant_connection]
**Q:** A scaling-law study that extends the Chinchilla framework lists three architectural factors: hidden size, the MLP-to-attention parameter split, and a head-sharing scheme. When that head-sharing scheme is set to a single key/value group, which earlier attention variant does it reduce to, and what fraction of original pretraining compute did the authors of the scheme use when uptraining multi-head checkpoints into the single-head variant?

**Reference answer:** With one key/value group, grouped-query attention is equivalent to multi-query attention (MQA). The GQA authors uptrained existing multi-head checkpoints into MQA with about 5% of the original pretraining compute.

**Required facts (accepted phrases):**
- fact 0: Single group GQA equals MQA  | accept: ['mqa', 'multi-query attention', 'multi query attention', 'multi-query'] | chunks: ['ainslie_2023_gqa::s04::c00']
- fact 1: Uptraining used 5% of original pretraining compute  | accept: ['5%', '5 percent', 'five percent'] | chunks: ['ainslie_2023_gqa::s01::c00']
- fact 2: The study includes GQA as an architectural factor in a conditional scaling law  | accept: ['gqa', 'grouped-query attention', 'grouped query attention'] | chunks: ['bian_2025_arch_scaling::s02::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [ainslie_2023_gqa::s04::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.2 Grouped-query attention**

Grouped-query attention divides query heads into _G groups_ , each of which shares a single key head and value head. GQA-G refers to grouped-query with _G_ groups. GQA-1, with a single group and therefore single key and value head, is equivalent to MQA, while GQA-H, with groups equal to number of heads, is equivalent to MHA. Figure 2 shows a comparison of grouped-query attention and multihead/multi-query attention. When converting a multi-head checkpoint to a GQA checkpoint, we construct each group key and value head by meanpooling all the original heads within that group.

An intermediate number of groups leads to an interpolated model that is higher quality than MQA but faster than MHA, and, as we will show, represents a favorable trade-off. Going from MHA to MQA reduces _H_ key and value heads to a single key and value head, reducing the size of the key-value cache and therefore amount of data that needs to be loaded by a factor of _H_ . However, larger models generally scale the number of heads, such that multi-query attention represents a more aggressive cut in both memory bandwidth and capacity. GQA lets us keep the same proportional decrease in bandwidth and capacity as model size increases.

Moreover, larger models suffer relatively less from memory bandwidth overhead from attention, as the KV-cache scales with model dimension while model FLOPs and parameters scale with the square of model dimension. Finally, standard sharding for large models replicates the single key and value head by the number of model partitions (Pope

et al., 2022); GQA removes the waste from such partitioning. Therefore, we expect GQA to present a particularly good trade-off for larger models.

### GOLD CHUNK [ainslie_2023_gqa::s01::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **Abstract**

Multi-query attention (MQA), which only uses a single key-value head, drastically speeds up decoder inference. However, MQA can lead to quality degradation, and moreover it may not be desirable to train a separate model just for faster inference. We (1) propose a recipe for uptraining existing multi-head language model checkpoints into models with MQA using 5% of original pre-training compute, and (2) introduce grouped-query attention (GQA), a generalization of multi-query attention which uses an intermediate (more than one, less than number of query heads) number of key-value heads. We show that uptrained GQA achieves quality close to multi-head attention with comparable speed to MQA.

### GOLD CHUNK [bian_2025_arch_scaling::s02::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > ABSTRACT

Scaling the number of parameters and the size of training data has proven to be an effective strategy for improving large language model (LLM) performance. Yet, as these models grow increasingly powerful and widely deployed, the cost of inference has become a pressing concern. Despite its importance, the tradeoff between model accuracy and inference efficiency remains underexplored. In this work, we examine how key architectural factors, hidden size, the allocation of parameters between MLP and attention (mlp-to-attention ratio), and groupedquery attention (GQA), influence both inference cost and accuracy. We introduce a conditional scaling law that augments the Chinchilla framework with architectural information, along with a search framework for identifying architectures that are simultaneously inference-efficient and accurate. To validate our approach, we train more than 200 models spanning 80M to 3B parameters and 8B to 100B training tokens, and fit the proposed conditional scaling law. Our results show that the conditional scaling law reliably predicts optimal architectural choices and that the resulting models outperform existing open-source baselines. Under the same training budget, optimized architectures achieve up to 2.1% higher accuracy and 42% greater inference throughput compared to LLaMA-3.2.

---
## QUESTION post-021  [A / distant_connection]
**Q:** Qwen reports that token-level importance ratios break down for MoE models under GRPO, while OAPL avoids importance ratios altogether. What MoE phenomenon makes the token ratios unreliable, and what kind of loss does OAPL reduce to in place of ratio-based updates?

**Reference answer:** Expert-activation volatility: after a gradient update, a noticeable share of experts activated for the same response change, so token ratios fluctuate. OAPL instead reduces to a simple least-squares (squared regression) loss.

**Required facts (accepted phrases):**
- fact 0: Expert-activation volatility in MoE  | accept: ['expert-activation volatility', 'expert activation', 'activated experts', 'different experts', 'experts activated'] | chunks: ['qwen_2025_gspo::s11::c00']
- fact 1: OAPL uses squared/least-squares regression  | accept: ['squared regression', 'least-squares', 'least squares', 'regression'] | chunks: ['oapl_2026_offpolicy_rlvr::s06::c00']

**Drafter notes:** Connects GSPO's MoE failure analysis to OAPL's ratio-free objective; each fact in a different paper.

### GOLD CHUNK [qwen_2025_gspo::s11::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.3 Benefit of GSPO for MoE Training**

**Background** Compared to the RL training of dense models, the sparse activation nature of MoE models introduces unique stability challenges. In particular, we found that when adopting the GRPO algorithm, the _expert-activation volatility_ of MoE models can prevent RL training from converging properly. To be specific, after one or more gradient updates, the experts activated for the same response can change significantly. For example, with the 48-layer Qwen3-30B-A3B-Base model, after each RL gradient update and for the same rollout sample, there are roughly 10% of the experts activated under the new policy _πθ_ that are different from those under the old policy _πθ_ old. This phenomenon, which becomes more _πθ_ <u>(</u> _<u>yi</u>_ <u>,</u> _<u>t|x</u>_ , _<u>yi</u>_ <u>,</u> _<u><t</u>_ <u>)</u> prominent in deeper MoE models, makes the token-level importance ratios _wi_ , _t_ ( _θ_ ) = _πθ_ old ( _yi_ , _t|x_ , _yi_ , _<t_ ) fluctuate drastically and further invalidates them, as discussed in § 3 and 4.2, consequently hindering the normal convergence of RL training.

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s06::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.2 OAPL: The Off-policy RL Algorithm**

We convert Eq. 3 into a practical post-training pipeline with a lagged inference engine. This yields _<u>Optimal Advantage-</u> Based Policy Optimization with Lagged Inference Policy_ (Algorithm 1), abbreviated OAPL. OAPL begins by synchronizing _π_ and _π_ vllm to share the same weights. The inference engine, using _π_ vllm, then begins asynchronously generating data, and adding it to the buffer _D_ . Concurrently, the trainer begins updating the policy _π_ by minimizing Eq. 3, using data sampled from _D_ . Every _L_ iterations of the trainer, with _L_ being a hyperparameter, the algorithm synchronizes _π_ and _π_ vllm’s weights. Between synchronizations, the algorithm operates off-policy: _π_ vllm both generates the data and serves as the KL reference in Eq. 3. Due to its fully off-policy nature, OAPL can run completely asynchronously between the two synchronization steps of _π_ and _π_ vllm.

4

LLMs Can Learn to Reason Via Off-Policy RL

We clear the buffer _D_ whenever we synchronize _π_ vllm with _π_ to make sure that _D_ only contains data from a single _π_ vllm. This is to ensure that the estimator _V_<sup>ˆ</sup><sup>_⋆_</sup> and hence the advantage is always computed with data from only one sampling distribution _π_ vllm. Because OAPL does not rely on importance ratios or clipping operations, the resulting update reduces to a simple least-squares regression loss that remains stable even under substantial policy lag.

---
## QUESTION neg-033  [C / missing_fact]
**Q:** Which parallelism strategy does vLLM use to serve models too large for one GPU?

**Reference answer:** The indexed text covers PagedAttention but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for tensor parallel, Megatron, SPMD in vLLM paper: no hits. Appendix/implementation detail.

---
## QUESTION post-028  [A / distant_connection]
**Q:** What practice makes GRPO-style training inherently off-policy according to Qwen's GSPO paper, and how large a policy lag in gradient updates did OAPL tolerate in its code experiments?

**Reference answer:** Partitioning a large rollout batch into multiple mini-batches for gradient updates makes the data off-policy. OAPL tolerated policy lag of up to 400 gradient updates.

**Required facts (accepted phrases):**
- fact 0: Splitting rollouts into mini-batches  | accept: ['mini-batches', 'minibatches', 'mini batches', 'multiple mini-batches'] | chunks: ['qwen_2025_gspo::s05::c00']
- fact 1: OAPL lag up to 400 updates  | accept: ['400', '400 gradient steps', '400 updates'] | chunks: ['oapl_2026_offpolicy_rlvr::s02::c01']

**Drafter notes:** Cause of off-policy-ness in one paper, magnitude tolerated in another.

### GOLD CHUNK [qwen_2025_gspo::s05::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **3 Motivation**

The growth in model size, sparsity (e.g., in Mixture-of-Experts models), and response length necessitates a large rollout batch size to maximize hardware utilization during RL. To improve sample efficiency, it is standard practice to partition a large batch of rollout data into multiple mini-batches for gradient updates. This procedure inevitably introduces an off-policy learning setting, where responses _y_ are sampled from an old policy _πθ_ old rather than the current policy _πθ_ being optimized. This also explains the necessity of the clipping mechanism in PPO and GRPO, which prevents overly “off-policy” samples from being involved in gradient estimation.

While mechanisms like clipping aim to manage this off-policy discrepancy, we identify a more fundamental issue in GRPO: _its objective is ill-posed_ . This problem becomes particularly acute when training large models on long-response tasks, leading to catastrophic model collapse. The ill-posed nature of the GRPO objective stems from a misapplication of importance sampling weights. The principle of importance sampling is to estimate the expectation of a function _f_ under a target distribution _π_ tar by re-weighting samples drawn from a behavior distribution _π_ beh:

<!-- Start of picture text -->
E z∼π tar [  f  ( z )] =  E z∼π beh � ππ behtar(( zz )) f  ( z ) � . (4)<br><!-- End of picture text -->

Crucially, this relies on averaging over multiple samples ( _N ≫_ 1) from the behavior distribution _π_ beh for the importance weight<sup>_π_</sup><sup><u>tar(</u></sup><sup>_z_</sup><sup><u>)</u></sup> _π_ beh( _z_ )<sup>to effectively correct for the distributional mismatch.</sup>

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s02::c01]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction** > **Are on-policy algorithms necessary for RL post-training? Can we develop simple and scalable off-policy RL algorithms?**

Empirically, we find that OAPL can outperform a GRPO-based baseline on three math competition benchmarks (AIME 25, HMMT 25 Feb and Nov, BRUMO 25) across multiple Pass@k metrics<sup>1</sup> (see Figure 1). On LiveCodeBench v5, across various Pass@k metrics, our approach can match or outperform DeepCoder (Luo et al., 2025a), which is trained via GRPO with additional heuristics including clip-high, overlong filtering, etc, while using approximately **one third the number of generations for training** . Notably, in our code generation experiments, the policy lag (off-policyness) can be as large as 400 gradient updates without the need for any importance sampling. We also observe that OAPL does not just perform base model distribution sharpening. OAPL does not cause entropy collapse and stably improves the Pass@k test-time scaling metrics for k ranging from 1 to 256. Overall, we demonstrate that being on-policy is not necessary and embracing off-policy learning can result in stable, effective, and efficient training for reasoning LLMs.

---
## QUESTION arch-014  [A / hidden_target]
**Q:** The original Transformer computes each sublayer output as LayerNorm(x + Sublayer(x)). What name does Xiong et al.'s paper give this placement, and what BLEU did Adam-trained models reach on IWSLT14 De-En when the learning-rate warm-up was omitted?

**Reference answer:** Xiong et al. call it Post-LN. Without warm-up, Adam-trained models reached only a BLEU of 8.45 on IWSLT14 De-En.

**Required facts (accepted phrases):**
- fact 0: placement is Post-LN  | accept: ['post-ln', 'post-layer normalization', 'post layer normalization', 'post-layer norm'] | chunks: ['vaswani_2017_transformer::s06::c00', 'xiong_2020_preln::s03::c02']
- fact 1: BLEU 8.45 without warm-up  | accept: ['8.45', '8.45 bleu'] | chunks: ['xiong_2020_preln::s04::c03']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [vaswani_2017_transformer::s06::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.1 Encoder and Decoder Stacks**

**Encoder:** The encoder is composed of a stack of _N_ = 6 identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, positionwise fully connected feed-forward network. We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is LayerNorm( _x_ + Sublayer( _x_ )), where Sublayer( _x_ ) is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension _d_ model = 512.

**Decoder:** The decoder is also composed of a stack of _N_ = 6 identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Similar to the encoder, we employ residual connections around each of the sub-layers, followed by layer normalization. We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position _i_ can depend only on the known outputs at positions less than _i_ .

### GOLD CHUNK [xiong_2020_preln::s03::c02]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.1. Transformer with Post-Layer Normalization**

and layer normalization are also key components to the Transformer. For any vector _v_ , the layer normalization is computed as LayerNorm( _v_ ) = _γ_<sup>_v−_</sup> _σ_<sup>_<u>µ</u>_</sup> + _β_ , in which _µ, σ_ are the mean and standard deviation of the elements in _v_ , i.e., _µ_ = _d_<sup><u>1</u></sup> � _dk_ =1<sup>_vk_and</sup><sup>_σ_2=</sup> _d_<sup><u>1</u></sup> � _dk_ =1<sup>(</sup><sup>_vk −µ_)2.Scale</sup><sup>_γ_</sup> and bias vector _β_ are parameters.

Different orders of the sub-layers, residual connection and layer normalization in a Transformer layer lead to variants of Transformer architectures. One of the original and most popularly used architecture for the Transformer and BERT (Vaswani et al., 2017; Devlin et al., 2018) follows “selfattention (FFN) sub-layer _→_ residual connection _→_ layer normalization”, which we call the Transformer with PostLayer normalization (Post-LN Transformer), as illustrated in Figure 1.

**Post-LN Transformer** Denote _xl,i_ as the input of the _l_ -th Transformer layer at position _i_ , where _xl,i_ is a real-valued vector of dimension _d_ , _i_ = 1 _,_ 2 _, ..., n_ , _l_ = 1 _,_ 2 _, ..., L_ . _n_ is the length of the sequence and _L_ is the number of layers. For completeness, we define _x_ 0 _,i_ as the input embedding at position _i_ which is usually a combination of word embedding and positional embedding. The computations inside the _l_ -th layer are composed of several steps, and we use super-scripts on _x_ to present the input(output) of different steps as in Table 1 (left), where _W_<sup>1</sup><sup>_,l_</sup> , _W_<sup>2</sup><sup>_,l_</sup> , _b_<sup>1</sup><sup>_,l_</sup> and _b_<sup>2</sup><sup>_,l_</sup> are parameters of the FFN sub-layer in the _l_ -th layer.

### GOLD CHUNK [xiong_2020_preln::s04::c03]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.2. The learning rate warm-up stage**

First, we can see that for both optimizers, the learning rate warm-up stage is essential. Without the warm-up stage, the BLEU score of the model trained with Adam optimizer can only achieve 8.45. As a comparison, the model trained using the warm-up stage can achieve around 34 in terms of BLEU score. The same trend can also be observed on the validation loss curves. Although the performance of the model trained with SGD is significantly worse than Adam, we can still see similar phenomena as Adam. The BLEU score is just above zero in 15 epochs without using the warm-up stage.

Second, we can see that the optimization process is sensitive to the value of _T_ warmup, which means _T_ warmup is an important hyper-parameter in training the Post-LN Transformer. For example, when setting _T_ warmup = 500, the learned models with Adam achieve only 31.16 and 2.77 in term of BLEU score for _lrmax_ = 5 _e_<sup>_−_4</sup> and 1 _e_<sup>_−_3</sup> respectively.

Such a warm-up stage has several disadvantages. First, its configuration significantly affects the final performance. The practitioners need a careful hyper-parameter tuning, which is computationally expensive for large-scale NLP tasks. Second, the warm-up stage could slow down the optimization. Standard optimization algorithms usually start

**On Layer Normalization in the Transformer Architecture**

---
## QUESTION neg-007  [C / false_premise]
**Q:** FlashAttention-3 reports about 740 TFLOPs/s for FP16 on A100 GPUs. Which hardware features does it exploit to get there?

**Reference answer:** The 740 TFLOPs/s figure is on H100 (Hopper) GPUs, not A100. FlashAttention-3 exploits asynchrony of Tensor Cores and TMA and FP8 low-precision support.

**Required facts (accepted phrases):**
- fact 0: The GPU is H100 / Hopper  | accept: ['h100', 'hopper'] | chunks: ['shah_2024_flashattention3::s01::c00']

**Drafter notes:** wrong hardware

### GOLD CHUNK [shah_2024_flashattention3::s01::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. FlashAttention elaborated an approach to speed up attention on GPUs through minimizing memory reads/writes. However, it has yet to take advantage of new capabilities present in recent hardware, with FlashAttention-2 achieving only 35% utilization on the H100 GPU. We develop three main techniques to speed up attention on Hopper GPUs: exploiting asynchrony of the Tensor Cores and TMA to (1) overlap overall computation and data movement via warp-specialization and (2) interleave block-wise matmul and softmax operations, and (3) block quantization and incoherent processing that leverages hardware support for FP8 low-precision. We demonstrate that our method, FlashAttention-3, achieves speedup on H100 GPUs by 1.5-2.0× with FP16 reaching up to 740 TFLOPs/s (75% utilization), and with FP8 reaching close to 1.2 PFLOPs/s. We validate that FP8 FlashAttention-3 achieves 2.6× lower numerical error than a baseline FP8 attention.

---
## QUESTION post-055  [A / named_chain]
**Q:** What AIME score did DAPO's paper attribute to DeepSeek's RL on Qwen-32B, and what accuracy did R1-Zero reach on AIME 2024 with self-consistency decoding?

**Reference answer:** DAPO cites 47 points for DeepSeek's RL on Qwen-32B. R1-Zero reached 86.7% with self-consistency decoding.

**Required facts (accepted phrases):**
- fact 0: 47 points  | accept: ['47', '47 points'] | chunks: ['yu_2025_dapo::s02::c00']
- fact 1: 86.7% with self-consistency  | accept: ['86.7', '86.7%'] | chunks: ['deepseek_2025_r1::s07::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [yu_2025_dapo::s02::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **1 Introduction**

Test-time scaling such as OpenAI’s o1 [1] and DeepSeek’s R1 [2] brings a profound paradigm shift to Large Language Models (LLMs) [3–7]. Test-time scaling enables longer Chain-of-Thought thinking and induces sophisticated reasoning behaviors, which makes the models superior in competitive math and coding tasks like AIME and Codeforces.

The central technique driving the revolution is large-scale Reinforcement Learning (RL), which elicits complex reasoning behaviors such as self-verification and iterative refinement. However, the actual algorithm and key recipe for scalable RL training remains a myth, hidden from technical reports of existing reasoning models [1, 2, 8–11]. In this paper, we reveal significant obstacles in large-scale RL training and open-source a scalable RL system with fully open-sourced algorithm, training code and dataset that provides democratized solutions with industry-level RL results.

We experiment over Qwen2.5-32B [12] as the pretrained model for RL. In our initial GRPO run, we achieved only 30 points on AIME — a performance significantly below DeepSeek’s RL (47 points). A thorough analysis reveals that the naive GRPO baseline suffers from several key issues such as entropy collapse, reward noise, and training instability. The broader community has encountered similar challenges in reproducing DeepSeek’s results [13–19] suggesting that critical training details may have been omitted in the R1 paper that are required to develop an industry-level, large-scale, and reproducible RL system.

### GOLD CHUNK [deepseek_2025_r1::s07::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.3. Incentivize Reasoning Capability in LLMs**

Response: `<think>` To solve the equation ~~√~~ _𝑎_ −<sup>~~√~~</sup> _𝑎_ + _𝑥_ = _𝑥_ , let’s start by squaring both · · · _𝑎_ −<sup>~~√~~</sup> _𝑎_ + _𝑥_ = _𝑥_<sup>2</sup> =⇒ _𝑎_ −<sup>~~√~~</sup> _𝑎_ + _𝑥_ = _𝑥_<sup>2</sup> . � ~~√~~ <u>�</u> 2 Rearrange to isolate the inner square root term: ( _𝑎_ − _𝑥_<sup>2</sup> )<sup>2</sup> = _𝑎_ + _𝑥_ =⇒ _𝑎_<sup>2</sup> − 2 _𝑎𝑥_<sup>2</sup> + ( _𝑥_<sup>2</sup> )<sup>2</sup> = _𝑎_ + _𝑥_ =⇒ _𝑥_<sup>4</sup> − 2 _𝑎𝑥_<sup>2</sup> − _𝑥_ + ( _𝑎_<sup>2</sup> − _𝑎_ ) = 0 . . . Wait, wait. Wait. That’s an aha moment I can flag here. Let’s reevaluate this step-by-step to identify if the correct sum can be · · · We started with the equation: ~~√~~ _𝑎_ −<sup>~~√~~</sup> _𝑎_ + _𝑥_ = _𝑥_ First, let’s square both sides: _𝑎_ −<sup>~~√~~</sup> _𝑎_ + _𝑥_ = _𝑥_<sup>2</sup> =⇒<sup>~~√~~</sup> _𝑎_ + _𝑥_ = _𝑎_ − _𝑥_<sup>2</sup> Next, I could square both sides again, treating the equation: · · ·

further improved, achieving an accuracy of 86.7%. This performance significantly surpasses the average performance across all human competitors. Besides the math competitions, as shown in Figure 10, DeepSeek-R1-Zero also achieves remarkable performance in coding competitions and graduate-level biology, physics, and chemistry problems. These results underscore the effectiveness of RL in enhancing the reasoning capabilities of large language models.

The self-evolution of DeepSeek-R1-Zero exemplifies how RL can autonomously enhance a model’s reasoning capabilities.

---
## QUESTION post-047  [A / named_chain]
**Q:** In the PRM paper's best-of-N comparison at N=1860, what percent of problems did the process-supervised reward model solve, and what fraction of R1-Zero-Qwen-32B's training steps did DAPO use to beat it?

**Reference answer:** The PRM solved 78.2% of problems. DAPO used 50% (half) of the training steps.

**Required facts (accepted phrases):**
- fact 0: PRM solved 78.2%  | accept: ['78.2', '78.2%'] | chunks: ['lightman_2023_prm::s09::c01']
- fact 1: DAPO used half the steps  | accept: ['50%', 'half', '50 percent'] | chunks: ['yu_2025_dapo::s02::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [lightman_2023_prm::s09::c01]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.6 Process-supervised Reward Models (PRMs)**

When we provide process supervision, we deliberately choose to supervise only up to the first incorrect step. This makes the comparison between outcome and process supervision more straightforward. For correct solutions, both methods provide the same information, namely that every step is correct. For incorrect solutions, both methods reveal the existence of at least one mistake, and process supervision additionally reveals the precise location of that mistake. If we were to provide additional process supervision beyond the first mistake, then process supervision would have an even greater information advantage. This decision also keeps the labelling cost similar for humans: without relying on an easy-to-check final answer, determining the correctness of a solution is equivalent to identifying its first mistake. While most MATH problems do have easy-to-check final answers, we expect this to not remain true in more complex domains.

6

<!-- Start of picture text -->
ORM PRM Majority Voting<br>% Solved (Best-of-1860) 72 . 4 78 . 2 69 . 6<br>78<br>76<br>74<br>72<br>70<br>68<br>66<br>64 Process-Supervised RM<br>Outcome-Supervised RM<br>62 Majority Voting<br>10 1 10 2 10 3<br>N = number of solutions per problem<br>% Problems Solved (Best-of-N)<br><!-- End of picture text -->

Figure 3: A comparison of outcome-supervised and process-supervised reward models, evaluated by their ability to search over many test solutions. Majority voting is shown as a strong baseline. For _N ≤_ 1000, we visualize the variance across many subsamples of the 1860 solutions we generated in total per problem.

### GOLD CHUNK [yu_2025_dapo::s02::c01]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **1 Introduction**

To close this gap, we release an open-source state-of-the-art system for large-scale LLM RL, which achieves 50 points on AIME 2024 based on Qwen2.5-32B model, outperforming previous state-of-the-art results achieved by DeepSeek-R1-Zero-Qwen-32B [2] (47 points) using 50% training steps (Figure 1). We propose the **D** ecoupled Clip and **D** ynamic s **A** mpling **P** olicy **O** ptimization ( **DAPO** ) algorithm, and introduce 4 key techniques to make RL shine in the long-CoT RL scenario. Details are presented in Section 3.

1. **Clip-Higher** , which promotes the diversity of the system and avoids entropy collapse;

2. **Dynamic Sampling** , which improves training efficiency and stability;

3. **Token-Level Policy Gradient Loss** , which is critical in long-CoT RL scenarios;

4. **Overlong Reward Shaping** , which reduces reward noise and stabilizes training.

Our implementation is based on verl [20]. By fully releasing our state-of-the-art RL system including training code and data, we aim to reveal valuable insights to large-scale LLM RL that benefit the larger community.

---
## QUESTION arch-039  [A / distant_connection]
**Q:** How does the projection used for DeepSeek's constrained residual matrices guarantee feature-mean conservation, and how does Kimi's depth attention constrain its aggregation weights?

**Reference answer:** Projecting onto doubly stochastic matrices makes each residual mix a convex combination, conserving the feature mean. Kimi's depth attention uses softmax weights that sum to one.

**Required facts (accepted phrases):**
- fact 0: doubly stochastic gives convex combination  | accept: ['convex combination', 'doubly stochastic', 'row and column sums'] | chunks: ['deepseek_2025_mhc::s03::c03']
- fact 1: softmax weights sum to one  | accept: ['softmax', 'sum to 1', 'sum to one', 'sum to unity'] | chunks: ['kimi_2026_attnres::s07::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_mhc::s03::c03]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

where _𝐿_ and _𝑙_ represent a deeper layer and a shallower layer, respectively. In contrast to Eq. (2), the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>in HC fails to preserve the global mean of the features.This</sup> discrepancy leads to unbounded signal amplification or attenuation, resulting in instability during large-scale training. A further consideration is that, while HC preserves computational efficiency in terms of FLOPs, the hardware efficiency concerning memory access costs for the widened residual stream remains unaddressed in the original design. These factors collectively restrict the practical scalability of HC and hinder its application in large-scale training. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), as shown in Fig. 1(c), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Specifically, _m_ HC utilizes the Sinkhorn-Knopp algorithm (Sinkhorn and Knopp, 1967) to entropically project H _𝑙_<sup>res</sup> onto the Birkhoff polytope. This operation effectively constrains the residual connection matrices within the manifold that is constituted by doubly stochastic matrices. Since the row and column sums of these matrices equal to 1, the operation H _𝑙_<sup>res</sup> **x** _𝑙_ functions as a convex combination of the input features. This characteristic facilitates a well-conditioned signal propagation where the feature mean is conserved, and the signal norm is strictly regularized, effectively mitigating the risk of vanishing or exploding signals. Furthermore, due to the closure of matrix multiplication for doubly stochastic matrices, the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>retains this conservation property.</sup> Consequently, _m_ HC effectively maintains the stability of identity mappings between arbitrary depths. To ensure efficiency, we employ kernel fusion and develop mixed precision kernels utilizing TileLang (Wang et al., 2025). Furthermore, we mitigate the memory footprint through selective recomputing and carefully overlap communication within the DualPipe schedule (Liu et al., 2024b).

### GOLD CHUNK [kimi_2026_attnres::s07::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **3 Attention Residuals: A Unified View of Time and Depth**

The limitations discussed above are reminiscent of similar bottlenecks in sequence modeling, suggesting that we seek similar solutions for the depth dimension.

**The Duality of Time and Depth.** Like RNNs over time, residual connections compress all prior information into a single state **_h_** _l_ over depth. For sequence modeling, the Transformer improved upon RNNs by replacing recurrence with attention [3, 52], allowing each position to selectively access all previous positions with data-dependent weights. We propose the same methodology for depth:

<!-- Start of picture text -->
l− 1<br>h l =  α 0 →l ·  h 1 + � αi→l · fi ( h i ) (1)<br>i =1<br><!-- End of picture text -->

where _αi→l_ are layer-specific attention weights satisfying<sup>�</sup><sup>_l_</sup> _i_<sup>_−_</sup> =0<sup>1</sup><sup>_αi→l_= 1.Unlike sequence length (which can reach</sup> millions of tokens), network depth is typically modest ( _L <_ 1000), making _O_ ( _L_<sup>2</sup> ) attention over depth computationally feasible. We call this approach _Attention Residuals_ , abbreviated as _AttnRes_ .

3

Attention Residuals

TECHNICAL REPORT

---
## QUESTION infra-040  [A / named_chain]
**Q:** In the PagedAttention paper, a 13B OPT model's KV cache for one maximum-length request can reach how many GB, and how much memory does the Jetson Orin need to run Llama-2-70B with AWQ?

**Reference answer:** A single request can need up to 1.6 GB of KV cache. AWQ with TinyChat lets Llama-2-70B run on a Jetson Orin with 64GB.

**Required facts (accepted phrases):**
- fact 0: Up to 1.6 GB of KV cache  | accept: ['1.6 gb', '1.6gb'] | chunks: ['kwon_2023_pagedattention::s07::c00']
- fact 1: Jetson Orin with 64GB  | accept: ['64gb', '64 gb'] | chunks: ['lin_2023_awq::s02::c03']

**Drafter notes:** kwon s07c00 vs awq s02c03.

### GOLD CHUNK [kwon_2023_pagedattention::s07::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving**

Although fine-grained batching reduces the waste of computing and enables requests to be batched in a more flexible way, the number of requests that can be batched together is still constrained by GPU memory capacity, particularly the space allocated to store the KV cache. In other words, the serving system’s throughput is _memory-bound_ . Overcoming this memory-bound requires addressing the following challenges in the memory management:

**Large KV cache.** The KV Cache size grows quickly with the number of requests. As an example, for the 13B parameter OPT model [62], the KV cache of a single token demands 800 KB of space, calculated as 2 (key and value vectors) × 5120 (hidden state size) × 40 (number of layers) × 2 (bytes per FP16). Since OPT can generate sequences up to 2048 tokens, the memory required to store the KV cache of one request can be as much as 1.6 GB. Concurrent GPUs have memory capacities in the tens of GBs. Even if all available memory was allocated to KV cache, only a few tens of requests could be accommodated. Moreover, inefficient memory management can further decrease the batch size, as shown in Fig. 2. Additionally, given the current trends, the GPU’s computation speed grows faster than the memory capacity [17]. For example, from NVIDIA A100 to H100, The FLOPS increases by more than 2x, but the GPU memory stays at 80GB maximum. Therefore, we believe the memory will become an increasingly significant bottleneck.

### GOLD CHUNK [lin_2023_awq::s02::c03]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **1 INTRODUCTION**

To implement AWQ, we designed TinyChat, an efficient inference framework to convert theoretical memory savings from 4-bit LLM to measured speedup. Our framework significantly speeds up linear layers through on-the-fly dequantization. We also take advantage of efficient 4-bit weight packing and kernel fusion to minimize the inference overhead ( _e.g_ ., intermediate DRAM access and kernel launch overhead), such that we can better realize the speed up from quantizing the weights to 4-bit, despite the computer is byte-aligned.

Experiments show that AWQ outperforms existing work on various tasks for different model families ( _e.g_ ., LLaMA (Touvron et al., 2023a), OPT (Zhang et al., 2022)) and model sizes. Thanks to better generalization, it also achieves good quantization performance for _instructiontuned_ LMs ( _e.g_ ., Vicuna) and, for the first time, _multi-modal_ LMs (OpenFlamingo (Awadalla et al., 2023)). TinyChat further translates the _∼_ 4 _×_ lower memory footprint to mea-

sured speedup. On desktop, laptop and mobile GPUs, we consistently observe a **3.2-3.3** _×_ average speedup compared to the FP16 implementation by Huggingface across a diverse spectrum of LLMs. Furthermore, it facilitates effortless deployment of the Llama-2-70B model on a single NVIDIA Jetson Orin with 64GB of memory. It also democratizes 13 billion parameter LLM at an interactive pace of 30 tokens/second on a laptop RTX 4070 GPU with only 8GB of memory. AWQ has been widely adopted by industry and open-source community: HuggingFace Transformers, NVIDIA TensorRT-LLM, Microsfot DirectML, Google Vertex AI, Intel Neural Compressor, Amazon Sagemaker, AMD, FastChat, vLLM, LMDeploy, and enables Falcon180B deployable on a single H200 GPU.

---
## QUESTION cross-052  [A / hidden_target]
**Q:** Which 671B-parameter MoE model adopts an attention design and an expert architecture that were thoroughly validated in which earlier 236B-parameter MoE model? Name both models.

**Reference answer:** DeepSeek-V3 adopts MLA and DeepSeekMoE validated in DeepSeek-V2.

**Required facts (accepted phrases):**
- fact 0: Larger model is DeepSeek-V3  | accept: ['deepseek-v3', 'deepseek v3'] | chunks: ['deepseek_2024_v3::s01::c00']
- fact 1: Earlier model is DeepSeek-V2  | accept: ['deepseek-v2', 'deepseek v2'] | chunks: ['deepseek_2024_v2::s01::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2024_v3::s01::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2. Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance. We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities. Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models. Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training. In addition, its training process is remarkably stable. Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V3` .

<!-- Start of picture text -->
DeepSeek-V3 DeepSeek-V2.5 Qwen2.5-72B-Inst Llama-3.1-405B-Inst GPT-4o-0513 Claude-3.5-Sonnet-1022<br>100<br>90.2<br>80 75.9 78.0 80.0 78.3<br>71.673.372.6 74.7 73.874.6<br>66.2 65.0<br>60 59.1<br>49.051.149.9 51.6 50.8<br>42.0<br>40 41.3 39.2 38.8<br>35.6<br>23.323.3 24.825.323.6 22.623.824.5<br>20 20.3<br>16.7 16.0<br>9.3<br>0<br>MMLU-Pro GPQA-Diamond MATH 500 AIME 2024 Codeforces SWE-bench Verified<br>(EM) (Pass@1) (EM) (Pass@1) (Percentile) (Resolved)<br>Accuracy / Percentile (%)<br><!-- End of picture text -->

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION cross-012  [A / hidden_target]
**Q:** Which sequence-level RL algorithm is reported to stabilise reinforcement learning for MoE models, and what is the name of the architecture whose FFNs use fine-grained expert segmentation plus shared expert isolation that DeepSeek-V2 adopted?

**Reference answer:** GSPO (Group Sequence Policy Optimization) defines importance ratios at sequence level and stabilises MoE RL training. DeepSeek-V2 follows the DeepSeekMoE architecture.

**Required facts (accepted phrases):**
- fact 0: Algorithm is GSPO  | accept: ['gspo', 'group sequence policy optimization'] | chunks: ['qwen_2025_gspo::s02::c00']
- fact 1: Architecture is DeepSeekMoE  | accept: ['deepseekmoe', 'deepseek-moe', 'deepseek moe'] | chunks: ['deepseek_2024_v2::s03::c01']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [qwen_2025_gspo::s02::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **Abstract**

This paper introduces Group Sequence Policy Optimization (GSPO), our stable, efficient, and performant reinforcement learning algorithm for training large language models. Unlike previous algorithms that adopt token-level importance ratios, GSPO defines the importance ratio based on sequence likelihood and performs sequence-level clipping, rewarding, and optimization. We demonstrate that GSPO achieves superior training efficiency and performance compared to the GRPO algorithm, notably stabilizes Mixtureof-Experts (MoE) RL training, and has the potential for simplifying the design of RL infrastructure. These merits of GSPO have contributed to the remarkable improvements in the latest Qwen3 models.

### GOLD CHUNK [deepseek_2024_v2::s03::c01]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

We optimize the attention modules and Feed-Forward Networks (FFNs) within the Transformer framework (Vaswani et al., 2017) with our proposed **Multi-head Latent Attention (MLA)** and **DeepSeekMoE** . (1) In the context of attention mechanisms, the Key-Value (KV) cache of the Multi-Head Attention (MHA) (Vaswani et al., 2017) poses a significant obstacle to the inference efficiency of LLMs. Various approaches have been explored to address this issue, including Grouped-Query Attention (GQA) (Ainslie et al., 2023) and Multi-Query Attention (MQA) (Shazeer, 2019). However, these methods often compromise performance in their attempt to reduce the KV cache. In order to achieve the best of both worlds, we introduce MLA, an attention mechanism equipped with low-rank key-value joint compression. Empirically, MLA achieves superior performance compared with MHA, and meanwhile significantly reduces the KV cache during inference, thus boosting the inference efficiency. (2) For Feed-Forward Networks (FFNs), we follow the DeepSeekMoE architecture (Dai et al., 2024), which adopts fine-grained expert segmentation and shared expert isolation for higher potential in expert specialization. The DeepSeekMoE architecture demonstrates great advantages compared with conventional MoE architectures like GShard (Lepikhin et al., 2021), enabling us to train strong models at an economical cost. As we employ expert parallelism during training, we also devise supplementary mechanisms to control communication overheads and ensure load balance. By combining these two techniques, DeepSeek-V2 features strong performance (Figure 1(a)), economical training costs, and efficient inference throughput (Figure 1(b)), simultaneously.

---
## QUESTION infra-056  [B / single_fact]
**Q:** In its first stage of context-length extension, what maximum context length does DeepSeek-V3 reach?

**Reference answer:** 32K tokens.

**Required facts (accepted phrases):**
- fact 0: 32K  | accept: ['32k', '32,000', '32768'] | chunks: ['deepseek_2024_v3::s03::c03']

**Drafter notes:** single chunk

### GOLD CHUNK [deepseek_2024_v3::s03::c03]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

During pre-training, we train DeepSeek-V3 on 14.8T high-quality and diverse tokens. The pre-training process is remarkably stable. Throughout the entire training process, we did not encounter any irrecoverable loss spikes or have to roll back. Next, we conduct a two-stage context length extension for DeepSeek-V3. In the first stage, the maximum context length is extended to 32K, and in the second stage, it is further extended to 128K. Following this, we conduct post-training, including Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) on the base model of DeepSeek-V3, to align it with human preferences and further unlock its potential. During the post-training stage, we distill the reasoning capability from the DeepSeekR1 series of models, and meanwhile carefully maintain the balance between model accuracy

4

|**Training Costs**|**Pre-Training**|**Context Extension**|**Post-Training**|**Total**|
|---|---|---|---|---|
|in H800 GPU Hours|2664K|119K|5K|2788K|
|in USD|$5.328M|$0.238M|$0.01M|$5.576M|

Table 1 | Training costs of DeepSeek-V3, assuming the rental price of H800 is $2 per GPU hour.

and generation length.

We evaluate DeepSeek-V3 on a comprehensive array of benchmarks. Despite its economical training costs, comprehensive evaluations reveal that DeepSeek-V3-Base has emerged as the strongest open-source base model currently available, especially in code and math. Its chat version also outperforms other open-source models and achieves performance comparable to leading closed-source models, including GPT-4o and Claude-3.5-Sonnet, on a series of standard and open-ended benchmarks.

---
## QUESTION arch-044  [A / distant_connection]
**Q:** Why can the scaling constant of scaled dot-product attention be omitted from the code samples in Shazeer's multi-query paper, and why was that scale introduced in the first place in the original Transformer?

**Reference answer:** The constant can be folded into the query or key projections. It was introduced because large dot products push softmax into regions with extremely small gradients.

**Required facts (accepted phrases):**
- fact 0: constant can be folded into projections  | accept: ['folded into', 'fold into', 'folded'] | chunks: ['shazeer_2019_mqa::s05::c00']
- fact 1: large dot products give tiny softmax gradients  | accept: ['small gradients', 'extremely small gradients', 'vanishing gradient'] | chunks: ['vaswani_2017_transformer::s09::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [shazeer_2019_mqa::s05::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **2 Background: Neural Attention** > **2.2 Multi-head Attention**

The "Transformer" seuqence-to-sequence model [Vaswani et al., 2017] uses _h_ different attention layers (heads) in parallel, which the authors refer to as "Multi-head attention". The query vectors for the _h_ different layers are derived from _h_ different learned linear projections _Pq_ of an input vector _x_ . Similarly, the keys and values are derived from _h_ different learned linear projections _Pk, Pv_ of a collection _M_ of _m_ different input vectors. The outputs of the _h_ layers are themselves passed through different learned linear projections _Po_ , then summed. For simplicity, we give the input and output vectors identical dimensionality _d_ . The The computation can be expressed as follows:

def MultiheadAttention ( x , M, P_q, P_k, P_v, P_o ) : " " " Multi−head Attention on one query . Args : x : a vector with shape [ d ] M: a matrix with shape [m, d ] P_q: a tensor with shape [ h , d , k ] P_k: a tensor with shape [ h , d , k ] P_v: a tensor with shape [ h , d , v ] P_o: a tensor with shape [ h , d , v ] Returns : y : a vector with shape [ d ] " " " q = t f . einsum ( "d , hdk−>hk " , x , P_q) K = t f . einsum ( "md, hdk−>hmk" , M, P_k) V = t f . einsum ( "md, hdv−>hmv" , M, P_v) l o g i t s = t f . einsum ( "hk ,hmk−>hm" , q , K) weights = t f . softmax ( l o g i t s ) o = t f . einsum ( "hm,hmv−>hv " , weights , V) y = t f . einsum ( "hv , hdv−>d" , o , P_o) return y

Note: [Vaswani et al., 2017] include a constant scaling factor on the logits. We omit this in our code, as it can be folded into the linear projections _Pq_ or _Pk_ .

2

### GOLD CHUNK [vaswani_2017_transformer::s09::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.2.1 Scaled Dot-Product Attention**

We call our particular attention "Scaled Dot-Product Attention" (Figure 2). The input consists of queries and keys of dimension _dk_ , and values of dimension _dv_ . We compute the dot products of the query with all keys, divide each by<sup>_~~√~~_</sup> _dk_ , and apply a softmax function to obtain the weights on the values.

In practice, we compute the attention function on a set of queries simultaneously, packed together into a matrix _Q_ . The keys and values are also packed together into matrices _K_ and _V_ . We compute the matrix of outputs as:

<!-- Start of picture text -->
Attention( Q, K, V  ) = softmax( QK T ) V (1)<br>√ dk<br><!-- End of picture text -->

The two most commonly used attention functions are additive attention [2], and dot-product (multiplicative) attention. Dot-product attention is identical to our algorithm, except for the scaling factor of _~~√~~_ <u>1</u> _dk_<sup>.Additive attention computes the compatibility function using a feed-forward network with</sup> a single hidden layer. While the two are similar in theoretical complexity, dot-product attention is much faster and more space-efficient in practice, since it can be implemented using highly optimized matrix multiplication code.

While for small values of _dk_ the two mechanisms perform similarly, additive attention outperforms dot product attention without scaling for larger values of _dk_ [3]. We suspect that for large values of _dk_ , the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients<sup>4</sup> . To counteract this effect, we scale the dot products by <u>1</u> _~~√~~ dk_<sup>.</sup>

---
## QUESTION cross-010  [A / distant_connection]
**Q:** DeepSeek-V4's inference framework couples a heterogeneous KV-cache structure with a particular kind of storage to reuse shared prefixes. What kind of storage is it, and which SGLang technique does the equivalent KV reuse across LLM calls?

**Reference answer:** DeepSeek-V4 uses on-disk KV cache storage for shared-prefix reuse. SGLang does KV cache reuse with RadixAttention.

**Required facts (accepted phrases):**
- fact 0: V4 stores KV cache on disk  | accept: ['on-disk', 'on disk', 'disk'] | chunks: ['deepseek_2026_v4::s03::c03']
- fact 1: SGLang uses RadixAttention  | accept: ['radixattention', 'radix attention'] | chunks: ['zheng_2023_sglang::s01::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2026_v4::s03::c03]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

To enable efficient training and inference for DeepSeek-V4 series as well as productive development, we introduce several infrastructure optimizations. First, we design and implement a single fused kernel for MoE modules that fully overlaps computation, communication, and memory access. Second, we employ TileLang (Wang et al., 2026), a Domain-Specific Language (DSL) to balance development productivity and runtime efficiency. Third, we provide efficient batch-invariant and deterministic kernel libraries to ensure bitwise reproducibility across training and inference. Fourth, for the training framework, we extend the autograd framework with tensor-level checkpointing for fine-grained recomputation control; and we enhance training efficiency with a hybrid ZeRO strategy for the Muon optimizer, cost-effective _m_ HC implementations via recomputation and fused kernels, and two-stage contextual parallelism to manage compressed attention. Fifth, for the inference framework, we design a heterogeneous KV cache structure with on-disk storage strategies to enable efficient shared-prefix reuse. In addition, during the post-training stage, we incorporate FP4 quantization-aware training for MoE expert weights and the indexer QK path to reduce memory and computation.

4

### GOLD CHUNK [zheng_2023_sglang::s01::c00]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **Abstract**

Large language models (LLMs) are increasingly used for complex tasks that require multiple generation calls, advanced prompting techniques, control flow, and structured inputs/outputs. However, efficient systems are lacking for programming and executing these applications. We introduce SGLang, a system for efficient execution of complex language model programs. SGLang consists of a frontend language and a runtime. The frontend simplifies programming with primitives for generation and parallelism control. The runtime accelerates execution with novel optimizations like RadixAttention for KV cache reuse and compressed finite state machines for faster structured output decoding. Experiments show that SGLang achieves up to 6 _._ 4 _×_ higher throughput compared to state-of-the-art inference systems on various large language and multi-modal models on tasks including agent control, logical reasoning, few-shot learning benchmarks, JSON decoding, retrieval-augmented generation pipelines, and multi-turn chat. The code is publicly available at `https://github.com/sgl-project/sglang` .

---
## QUESTION neg-060  [C / out_of_corpus]
**Q:** How does Hymba combine attention heads and state-space heads inside a single layer?

**Reference answer:** Hymba is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: Hymba; zero hits.

---
## QUESTION arch-017  [A / hidden_target]
**Q:** In DeepSeek-V3.2, a small module computes ReLU-based scores between a query token and earlier tokens to pick which ones to attend to. What is it called, and to which precision does V4's post-training quantization-aware training reduce its QK path?

**Reference answer:** It is the lightning indexer. V4 applies FP4 quantization-aware training to the indexer QK path.

**Required facts (accepted phrases):**
- fact 0: module is the lightning indexer  | accept: ['lightning indexer', 'indexer'] | chunks: ['deepseek_2025_v32_dsa::s03::c00']
- fact 1: FP4 for the indexer QK path  | accept: ['fp4', '4-bit floating point'] | chunks: ['deepseek_2026_v4::s03::c03']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

DeepSeek-V3.2 uses exactly the same architecture as DeepSeek-V3.2-Exp. Compared with DeepSeek-V3.1-Terminus, the last version of DeepSeek-V3.1, the only architectural modification of DeepSeek-V3.2 is the introduction of DeepSeek Sparse Attention (DSA) through continued training.

**Prototype of DSA.** The prototype of DSA primarily consists of two components: a lightning indexer and a fine-grained token selection mechanism.

The **lightning indexer** computes the index score _𝐼𝑡_ , _𝑠_ between the query token **h** _𝑡_ ∈ **R**<sup>_𝑑_</sup> and a preceding token **h** _𝑠_ ∈ **R**<sup>_𝑑_</sup> , determining which tokens to be selected by the query token:

<!-- Start of picture text -->
𝐻 𝐼<br>𝐼𝑡 , 𝑠 = ∑︁ 𝑤𝑡 𝐼 , 𝑗 · ReLU � q 𝑡 𝐼 , 𝑗 ·  k 𝑠 𝐼 � , (1)<br>𝑗 =1<br><!-- End of picture text -->

where _𝐻_<sup>_𝐼_</sup> denotes the number of indexer heads; **q** _𝑡_<sup>_𝐼_</sup> , _𝑗_<sup>∈</sup><sup>**R**</sup><sup>_𝑑𝐼_and</sup><sup>_𝑤_</sup> _𝑡_<sup>_𝐼_</sup> , _𝑗_<sup>∈</sup><sup>**R**are derived from the</sup> query token **h** _𝑡_ ; and **k** _𝑠_<sup>_𝐼_∈</sup><sup>**R**</sup><sup>_𝑑𝐼_is derived from the preceding token</sup><sup>**h**</sup><sup>_𝑠_.We choose ReLU as the</sup> activation function for throughput consideration. Given that the lightning indexer has a small number of heads and can be implemented in FP8, its computational efficiency is remarkable.

Given the index scores { _𝐼𝑡_ , _𝑠_ } for each query token **h** _𝑡_ , our **fine-grained token selection mechanism** retrieves only the key-value entries { **c** _𝑠_ } corresponding to the top-k index scores. Then, the attention output **u** _𝑡_ is computed by applying the attention mechanism between the query token **h** _𝑡_ and the sparsely selected key-value entries { **c** _𝑠_ }:

### GOLD CHUNK [deepseek_2026_v4::s03::c03]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

To enable efficient training and inference for DeepSeek-V4 series as well as productive development, we introduce several infrastructure optimizations. First, we design and implement a single fused kernel for MoE modules that fully overlaps computation, communication, and memory access. Second, we employ TileLang (Wang et al., 2026), a Domain-Specific Language (DSL) to balance development productivity and runtime efficiency. Third, we provide efficient batch-invariant and deterministic kernel libraries to ensure bitwise reproducibility across training and inference. Fourth, for the training framework, we extend the autograd framework with tensor-level checkpointing for fine-grained recomputation control; and we enhance training efficiency with a hybrid ZeRO strategy for the Muon optimizer, cost-effective _m_ HC implementations via recomputation and fused kernels, and two-stage contextual parallelism to manage compressed attention. Fifth, for the inference framework, we design a heterogeneous KV cache structure with on-disk storage strategies to enable efficient shared-prefix reuse. In addition, during the post-training stage, we incorporate FP4 quantization-aware training for MoE expert weights and the indexer QK path to reduce memory and computation.

4

---
## QUESTION neg-051  [C / out_of_corpus]
**Q:** What changes did OLMo 2 make to layer normalization placement and initialization for training stability?

**Reference answer:** OLMo 2 is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: OLMo, Olmo; zero hits.

---
## QUESTION infra-012  [A / hidden_target]
**Q:** Chinchilla's related-work section cites a 1.7-trillion-parameter routed model as an example of large effective size at low FLOPs. Which model is it, and how many parameters does DeepSeek-V3 activate per token?

**Reference answer:** The Switch Transformer. DeepSeek-V3 activates 37B of its 671B parameters per token.

**Required facts (accepted phrases):**
- fact 0: Model is Switch Transformer  | accept: ['switch transformer', 'switch'] | chunks: ['hoffmann_2022_chinchilla::s02::c03']
- fact 1: 37B activated per token  | accept: ['37b', '37 billion'] | chunks: ['deepseek_2024_v3::s01::c00']

**Drafter notes:** Switch named in hoffmann s02c03; 37B only in v3 chunks.

### GOLD CHUNK [hoffmann_2022_chinchilla::s02::c03]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **2. Related Work**

**Improved model architectures.** Recently, various promising alternatives to traditional dense transformers have been proposed. For example, through the use of conditional computation large MoE models like the 1.7 trillion parameter Switch transformer (Fedus et al., 2021), the 1.2 Trillion parameter GLaM model (Du et al., 2021), and others (Artetxe et al., 2021; Zoph et al., 2022) are able to provide a large effective model size despite using relatively fewer training and inference FLOPs. However, for very large models the computational benefits of routed models seems to diminish (Clark et al., 2022). An orthogonal approach to improving language models is to augment transformers with explicit retrieval mechanisms, as done by Borgeaud et al. (2021); Guu et al. (2020); Lewis et al. (2020). This approach effectively increases the number of data tokens seen during training (by a factor of ∼ 10 in Borgeaud et al. (2021)). This suggests that the performance of language models may be more dependant on the size of the training data than previously thought.

### GOLD CHUNK [deepseek_2024_v3::s01::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2. Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance. We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities. Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models. Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training. In addition, its training process is remarkably stable. Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V3` .

<!-- Start of picture text -->
DeepSeek-V3 DeepSeek-V2.5 Qwen2.5-72B-Inst Llama-3.1-405B-Inst GPT-4o-0513 Claude-3.5-Sonnet-1022<br>100<br>90.2<br>80 75.9 78.0 80.0 78.3<br>71.673.372.6 74.7 73.874.6<br>66.2 65.0<br>60 59.1<br>49.051.149.9 51.6 50.8<br>42.0<br>40 41.3 39.2 38.8<br>35.6<br>23.323.3 24.825.323.6 22.623.824.5<br>20 20.3<br>16.7 16.0<br>9.3<br>0<br>MMLU-Pro GPQA-Diamond MATH 500 AIME 2024 Codeforces SWE-bench Verified<br>(EM) (Pass@1) (EM) (Pass@1) (Percentile) (Resolved)<br>Accuracy / Percentile (%)<br><!-- End of picture text -->

---
## QUESTION neg-018  [C / false_premise]
**Q:** Partial RMSNorm (pRMSNorm) estimates the root mean square from the last p% of the summed inputs. Why is that estimate still adequate?

**Reference answer:** pRMSNorm uses only the first p% of the summed inputs, relying on the assumption that the summed inputs are i.i.d.

**Required facts (accepted phrases):**
- fact 0: Uses the first p% of the inputs  | accept: ['first p', 'first p%'] | chunks: ['zhang_2019_rmsnorm::s02::c01']

**Drafter notes:** first vs last

### GOLD CHUNK [zhang_2019_rmsnorm::s02::c01]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **1 Introduction**

In this paper, we propose root mean square layer normalization (RMSNorm), which regularizes the summed inputs to a neuron in one layer with the root mean square (RMS) statistic alone.

33rd Conference on Neural Information Processing Systems (NeurIPS 2019), Vancouver, Canada.

<!-- Start of picture text -->
10 10<br>Baseline Baseline<br>9 LayerNorm 9 LayerNorm<br>8 8<br>7.0 7.0<br>7 7<br>6 6 5.9<br>5.4<br>5 5<br>4 4<br>0 20 40 60 80 100 0 20 40 60 80 100 120 140 160<br>Training Step (x 100) Training Time (in minutes)<br>(a) Training loss vs. training steps. (b) Training loss vs. training time.<br>Loss Loss<br><!-- End of picture text -->

Figure 1: Training procedure of a GRU-based RNNSearch [4] for the first 10k training steps. _Baseline_ means the original model without any normalization. When the Baseline training loss arrives at 7.0, the loss of LayerNorm reaches 5.4 after the same number of training steps 1(a), but only 5.9 after the same training time 1(b).

RMSNorm reduces the amount of computation and increases efficiency over LayerNorm. Despite the simpler formulation, the RMS normalizer helps stabilize the magnitude of layer activations, ensuring invariance to the re-scaling of both weights and datasets. We also show the possibility of estimating RMS on a subset of the summed inputs, maintaining this invariance property. Assuming that the summed inputs have an independent identically distributed structure, we propose partial RMSNorm, where only the first _p_ % summed inputs are utilized for RMS estimation.

---
## QUESTION arch-021  [A / hidden_target]
**Q:** GQA's uptraining recipe was inspired by work that converts dense T5 checkpoints into what kind of sparsely activated model, and how many parameters does DeepSeek-V2 activate per token?

**Reference answer:** The inspiration was uptraining T5 into sparsely activated Mixture-of-Experts models. DeepSeek-V2 activates 21B of its 236B parameters per token.

**Required facts (accepted phrases):**
- fact 0: sparsely activated Mixture-of-Experts  | accept: ['mixture-of-experts', 'mixture of experts', 'moe'] | chunks: ['ainslie_2023_gqa::s08::c01']
- fact 1: 21B activated per token  | accept: ['21b', '21 billion'] | chunks: ['deepseek_2024_v2::s01::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [ainslie_2023_gqa::s08::c01]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **4 Related Work**

Finally, the uptraining procedure we propose is inspired by Komatsuzaki et al. (2022), which uptrains standard T5 checkpoints into sparsely activated Mixture-of-Experts models.

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION post-041  [A / named_chain]
**Q:** What left and right clipping ranges did GSPO use in its experiments, and in DAPO's illustration with default epsilon 0.2, what is the upper bound on the new probability of a token whose old probability is 0.01?

**Reference answer:** GSPO used 3e-4 on the left and 4e-4 on the right. In DAPO's example the upper bound is 0.012.

**Required facts (accepted phrases):**
- fact 0: GSPO left range 3e-4  | accept: ['3e-4', '0.0003'] | chunks: ['qwen_2025_gspo::s09::c00']
- fact 1: DAPO example bound 0.012  | accept: ['0.012', '1.2e-2'] | chunks: ['yu_2025_dapo::s08::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [qwen_2025_gspo::s09::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.1 Empirical Results**

We experiment with a cold-start model fine-tuned from Qwen3-30B-A3B-Base, and report the training reward curves as well as the model performance curves on the AIME’24 (average Pass@1 over 32 samplings), LiveCodeBench (202410-202502, average Pass@1 over 8 samplings), and CodeForces (Elo Rating) benchmarks. During the RL training, each batch of rollout data is partitioned into four minibatches for gradient updates. In GSPO, we set the left and right clipping ranges in Equation (5) to 3e-4 and 4e-4, respectively. We compare against GRPO as the baseline and set the left and right clipping ranges in Equation (2) to 0.2 and 0.27, respectively, which we have carefully tuned to ensure a fair comparison.

4

Note that GRPO necessitates the Routing Replay training strategy for the normal convergence of MoE RL, which we will additionally discuss in § 5.3, while _GSPO has obviated the need for this strategy_ .

Figure 1 shows that the training with GSPO proceeds stably throughout. We observe that **GSPO can deliver continuous performance improvement through increasing the training compute, regularly updating the query set, and extending the generation length** . Moreover, GSPO also demonstrates superior training efficiency over GRPO, achieving better training accuracy and benchmark performance under the same training compute and consumed queries. Finally, we have successfully applied GSPO to the RL training of the latest Qwen3 models, strongly proving the efficacy of GSPO in unleashing the power of RL scaling for large language models.

### GOLD CHUNK [yu_2025_dapo::s08::c01]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.1 Raise the Ceiling: Clip-Higher**

Concretely, when _ε_ = 0 _._ 2 (the default value of most algorithms) and _A_<sup>ˆ</sup> _i,t >_ 0 (the system tries to increase the probability), consider two actions with probabilities _πθ_ old( _oi | q_ ) = 0 _._ 01 and 0 _._ 9. The upper bounds of the increased probabilities _πθ_ ( _oi | q_ ) are 0 _._ 012 and 1 _._ 08, respectively ( _πθ_ old _·_ (1 + _ϵ_ )). This implies that ‘exploitation’ tokens with a higher probability ( _e.g._ , 0.9) are not constrained to get even extremely larger probabilities like 0.999. Conversely, for low-probability ‘exploration’ tokens, achieving a non-trivial increase in probability is considerably more challenging. Empirically, we also observe that the mean probability of up-clipped tokens is low: _πθ_ ( _oi | q_ ) _<_ 0 _._ 2 (Figure 3a). This finding supports our intuition that the upper clipping threshold indeed restricts the probability increase of low-probability ‘exploration’ tokens, thereby potentially constraining the exploration of the system.

4

<!-- Start of picture text -->
0.35<br>0.6<br>0.30<br>0.5<br>0.25 0.4<br>0.20 0.3<br>0.2<br>0.15<br>0.1<br>0.10<br>0.0<br>0 500 1000 1500 2000 2500 3000 0 2000 4000 6000 8000<br>Step Step<br>Mean Up-Clipped Probility<br>Samples with avg@32 = 100%<br><!-- End of picture text -->

<!-- Start of picture text -->
(a) Mean up-clipped probability.<br><!-- End of picture text -->

**(b)** The proportion of samples with an accuracy of 1.

**Figure 3** The mean up-clipped probability as well as the ratio of prompts with accuracy=1.

Adhering to the **Clip-Higher** strategy, we decouple the lower and higher clipping range as _ε_ low and _ε_ high, as highlighted in Equation 10:

---
## QUESTION infra-035  [A / named_chain]
**Q:** EAGLE-3 motivates data scaling with LLaMA 3's training set. How many tokens did LLaMA 3 use, and roughly how many tokens had most large models used before Chinchilla, per Chinchilla's introduction?

**Reference answer:** LLaMA 3 used 15T tokens. Most earlier large models used roughly 300 billion tokens.

**Required facts (accepted phrases):**
- fact 0: LLaMA 3 used 15T tokens  | accept: ['15t', '15 trillion'] | chunks: ['li_2025_eagle3::s02::c03']
- fact 1: Earlier models about 300 billion tokens  | accept: ['300 billion', '300b'] | chunks: ['hoffmann_2022_chinchilla::s01::c01']

**Drafter notes:** eagle s02c03 vs hoffmann s01c01.

### GOLD CHUNK [li_2025_eagle3::s02::c03]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Recent LLMs have increasingly relied on larger training datasets to achieve better performance. For example, LLaMA series models with sizes of 7B (8B) have used 1T, 2T, and 15T tokens of training data for LLaMA 1 (Touvron et al., 2023a), LLaMA 2 (Touvron et al., 2023b), and LLaMA 3 (Dubey et al., 2024), respectively, resulting in significant improvements across various metrics while keeping the model architecture and inference cost largely unchanged. Similarly, we aim to improve the acceptance rate and acceleration ratio of EAGLE by increasing its training data. Unfortunately, we observe that the gains from additional training data for EAGLE are limited. We analyze the reasons behind this phenomenon. As shown in the upper part of Figure 3, EAGLE performs autoregressive prediction at the feature level, predicting the next feature and then feeding the feature into the LM head of the target model to obtain the token distribution. EAGLE’s loss function consists of two components: the feature prediction loss _l_ fea and the token prediction loss _l_ token. Thanks to the feature prediction loss, the draft model trained only at Step

### GOLD CHUNK [hoffmann_2022_chinchilla::s01::c01]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Kaplan et al. (2020) showed that there is a power law relationship between the number of parameters in an autoregressive language model (LM) and its performance. As a result, the field has been training larger and larger models, expecting performance improvements. One notable conclusion in Kaplan et al. (2020) is that large models should not be trained to their lowest possible loss to be compute optimal. Whilst we reach the same conclusion, we estimate that large models should be trained for many more training tokens than recommended by the authors. Specifically, given a 10× increase computational budget, they suggests that the size of the model should increase 5 _._ 5× while the number of training tokens should only increase 1.8×. Instead, we find that model size and the number of training tokens should be scaled in equal proportions.

Following Kaplan et al. (2020) and the training setup of GPT-3 (Brown et al., 2020), many of the recently trained large models have been trained for approximately 300 billion tokens (Table 1), in line with the approach of predominantly increasing model size when increasing compute.

_Corresponding authors: {jordanhoffmann|sborgeaud|amensch|sifre}@deepmind.com_ © 2023 DeepMind. All rights reserved

<!-- Start of picture text -->
1T<br>Approach 1<br>100B<br>Approach 2<br>Approach 3<br>Kaplan et al (2020)<br>10B<br>Chinchilla (70B)<br>1.0B Gopher (280B)<br>GPT-3 (175B)<br>Megatron-Turing NLG (530B)<br>100M<br>10M<br>10 17 10 19 10 21 10 23 10 25<br>FLOPs<br>Parameters<br><!-- End of picture text -->

---
## QUESTION post-042  [A / named_chain]
**Q:** How many solutions does PRM800K's training set span, and how many contractors did OpenAI hire to label InstructGPT data?

**Reference answer:** PRM800K covers 75K solutions to 12K problems. OpenAI hired 40 contractors for InstructGPT labeling.

**Required facts (accepted phrases):**
- fact 0: 75K solutions  | accept: ['75k', '75,000'] | chunks: ['lightman_2023_prm::s07::c00']
- fact 1: 40 contractors  | accept: ['40 contractors', '40 labelers', 'forty', '40'] | chunks: ['ouyang_2022_instructgpt::s02::c02']

**Drafter notes:** Different papers.

### GOLD CHUNK [lightman_2023_prm::s07::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.4 Data Collection**

To collect process supervision data, we present human data-labelers with stepby-step solutions to MATH problems sampled by the large-scale generator. Their task is to assign each step in the solution a label of _positive_ , _negative_ , or _neutral_ , as shown in Figure 1. A positive label indicates that the step is correct and reasonable. A negative label indicates that the step is either incorrect or unreasonable. A neutral label indicates ambiguity. In practice, a step may be labelled neutral if it is subtly misleading, or if it is a poor suggestion that is technically still valid. We permit neutral labels since this allows us to defer the decision about how to handle ambiguity: at test time, we can treat neutral labels as either positive or negative. A more detailed description of the labelling instructions is provided in Appendix D.

We label solutions exclusively from the large-scale generator in order to maximize the value of our limited human-data resource. We refer to the entire dataset of step-level labels collected as PRM800K. The PRM800K training set contains 800K step-level labels across 75K solutions to 12K problems. To

4

minimize overfitting, we include data from 4.5K MATH test problems in the PRM800K training set, and we therefore evaluate our models only on the remaining 500 MATH test problems. More details about this test set can be found in Appendix C.

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c02]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

We focus on _fine-tuning_ approaches to aligning language models. Specifically, we use reinforcement learning from human feedback (RLHF; Christiano et al., 2017; Stiennon et al., 2020) to fine-tune GPT-3 to follow a broad class of written instructions (see Figure 2). This technique uses human preferences as a reward signal to fine-tune our models. We first hire a team of 40 contractors to label our data, based on their performance on a screening test (see Section 3.4 and Appendix B.1 for more details). We then collect a dataset of human-written demonstrations of the desired output behavior on (mostly English) prompts submitted to the OpenAI API<sup>3</sup> and some labeler-written prompts, and use this to train our supervised learning baselines. Next, we collect a dataset of human-labeled comparisons between outputs from our models on a larger set of API prompts. We then train a reward model (RM) on this dataset to predict which model output our labelers would prefer. Finally, we use this RM as a reward function and fine-tune our supervised learning baseline to maximize this reward using the PPO algorithm (Schulman et al., 2017). We illustrate this process in Figure 2. This procedure aligns the behavior of GPT-3 to the stated preferences of a specific group of people (mostly our labelers and researchers), rather than any broader notion of “human values”; we discuss this further in Section 5.2. We call the resulting models _InstructGPT_ .

We mainly evaluate our models by having our labelers rate the quality of model outputs on our test set, consisting of prompts from held-out customers (who are not represented in the training data). We also conduct automatic evaluations on a range of public NLP datasets. We train three model

---
## QUESTION infra-020  [A / distant_connection]
**Q:** The Chinchilla paper argues a methodological choice in the earlier scaling-law study distorted its conclusions. How many training steps did that earlier study use for every run, and what bias did Chinchilla say this caused in intermediate loss estimates?

**Reference answer:** Kaplan et al. trained every model for a fixed 2.5x10^5 steps. Chinchilla argues that with a fixed cosine schedule the intermediate losses are overestimates for a model whose schedule matches fewer tokens, which underestimates training on less data.

**Required facts (accepted phrases):**
- fact 0: Fixed 2.5x10^5 steps for all runs  | accept: ['2.5x10^5', '2.5 x 10^5', '250,000', '250000', '2.5e5', '2.5x105'] | chunks: ['kaplan_2020_scaling::s09::c00']
- fact 1: Intermediate losses are overestimates  | accept: ['overestimate', 'overestimates', 'overestimated'] | chunks: ['hoffmann_2022_chinchilla::s02::c01']

**Drafter notes:** Step count only in kaplan s09c00; the bias only in hoffmann s02c01.

### GOLD CHUNK [kaplan_2020_scaling::s09::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **2 Background and Methods** > **2.2 Training Procedures**

Unless otherwise noted, we train models with the Adam optimizer [KB14] for a fixed 2 _._ 5 _×_ 10<sup>5</sup> steps with a batch size of 512 sequences of 1024 tokens. Due to memory constraints, our largest models (more than 1B parameters) were trained with Adafactor [SS18]. We experimented with a variety of learning rates and schedules, as discussed in Appendix D.6. We found that results at convergence were largely independent of learning rate schedule. Unless otherwise noted, all training runs included in our data used a learning rate schedule with a 3000 step linear warmup followed by a cosine decay to zero.

### GOLD CHUNK [hoffmann_2022_chinchilla::s02::c01]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **2. Related Work**

**Modelling the scaling behavior.** Understanding the scaling behaviour of language models and their transfer properties has been important in the development of recent large models (Hernandez et al., 2021; Kaplan et al., 2020). Kaplan et al. (2020) first showed a predictable relationship between model size and loss over many orders of magnitude. The authors investigate the question of choosing the optimal model size to train for a given compute budget. Similar to us, they address this question by training various models. Our work differs from Kaplan et al. (2020) in several important ways. First, the authors use a fixed number of training tokens and learning rate schedule for all models; this prevents them from modelling the impact of these hyperparameters on the loss. In contrast, we find that setting the learning rate schedule to approximately match the number of training tokens results in the best final loss regardless of model size—see Figure A1. For a fixed learning rate cosine schedule to 130B tokens, the intermediate loss estimates (for _𝐷_<sup>′</sup> _<<_ 130B) are therefore overestimates of the loss of a model trained with a schedule length matching _𝐷_<sup>′</sup> . Using these intermediate losses results in underestimating the effectiveness of training models on less data than 130B tokens, and eventually contributes to the conclusion that model size should increase faster than training data size as compute budget increases. In contrast, our analysis predicts that both quantities should scale at roughly the same rate. Secondly, we include models with up to 16B parameters, as we observe that there is slight curvature in the FLOP-loss frontier (see Appendix E)—in fact, the majority of the models used in our analysis have more than 500 million parameters, in contrast the majority of runs in Kaplan et al. (2020) are significantly smaller—many being less than 100M parameters.

---
## QUESTION arch-033  [A / distant_connection]
**Q:** According to a later mean-field analysis, why did training the original Transformer recipe need a learning-rate warm-up, and where was layer normalization placed in each sublayer of that design?

**Reference answer:** At initialization the expected gradients near the output layer are large, so a big learning rate destabilizes training. The original design applies LayerNorm after the residual addition (Post-LN).

**Required facts (accepted phrases):**
- fact 0: large expected gradients near output layer at init  | accept: ['gradients near the output', 'large gradients', 'output layer', 'expected gradients'] | chunks: ['xiong_2020_preln::s01::c00']
- fact 1: layer norm applied after residual addition  | accept: ['after the residual', 'after residual', 'post-ln', 'between the residual blocks'] | chunks: ['vaswani_2017_transformer::s06::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [xiong_2020_preln::s01::c00]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **1. Introduction**

The Transformer is widely used in natural language processing tasks. To train a Transformer however, one usually needs a carefully designed learning rate warm-up stage, which is shown to be crucial to the final performance but will slow down the optimization and bring more hyperparameter tunings. In this paper, we first study theoretically why the learning rate warm-up stage is essential and show that the location of layer normalization matters. Specifically, we prove with mean field theory that at initialization, for the original-designed Post-LN Transformer, which places the layer normalization between the residual blocks, the expected gradients of the parameters near the output layer are large. Therefore, using a large learning rate on those gradients makes the training unstable. The warm-up stage is practically helpful for avoiding this problem. On the other hand, our theory also shows that if the layer normalization is put inside the residual blocks (recently proposed as Pre-LN Transformer), the gradients are well-behaved at initialization. This motivates us to remove the warm-up stage for the training of Pre-LN Transformers. We show in our experiments that Pre-LN Transformers without the warm-up stage can reach comparable results with baselines while requiring significantly less training time and hyper-parameter tuning on a wide range of applications.

### GOLD CHUNK [vaswani_2017_transformer::s06::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.1 Encoder and Decoder Stacks**

**Encoder:** The encoder is composed of a stack of _N_ = 6 identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, positionwise fully connected feed-forward network. We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is LayerNorm( _x_ + Sublayer( _x_ )), where Sublayer( _x_ ) is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension _d_ model = 512.

**Decoder:** The decoder is also composed of a stack of _N_ = 6 identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Similar to the encoder, we employ residual connections around each of the sub-layers, followed by layer normalization. We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position _i_ can depend only on the known outputs at positions less than _i_ .

---
## QUESTION cross-004  [A / distant_connection]
**Q:** DeepSeek's lightning indexer stays cheap because it has few heads and can run in a particular low-precision 8-bit float format. Which technique did FlashAttention-3 combine with block quantization to keep that same format accurate in attention, cutting numerical error by 2.6x?

**Reference answer:** The lightning indexer runs in FP8. FlashAttention-3 combines block quantization with incoherent processing to make FP8 attention 2.6x more accurate than a baseline FP8 attention.

**Required facts (accepted phrases):**
- fact 0: Indexer uses FP8  | accept: ['fp8', 'fp8 precision'] | chunks: ['deepseek_2025_v32_dsa::s03::c00']
- fact 1: FlashAttention-3 uses incoherent processing  | accept: ['incoherent processing', 'incoherent'] | chunks: ['shah_2024_flashattention3::s01::c00']

**Drafter notes:** DSA chunk gives FP8 indexer; FA3 abstract gives incoherent processing.

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

DeepSeek-V3.2 uses exactly the same architecture as DeepSeek-V3.2-Exp. Compared with DeepSeek-V3.1-Terminus, the last version of DeepSeek-V3.1, the only architectural modification of DeepSeek-V3.2 is the introduction of DeepSeek Sparse Attention (DSA) through continued training.

**Prototype of DSA.** The prototype of DSA primarily consists of two components: a lightning indexer and a fine-grained token selection mechanism.

The **lightning indexer** computes the index score _𝐼𝑡_ , _𝑠_ between the query token **h** _𝑡_ ∈ **R**<sup>_𝑑_</sup> and a preceding token **h** _𝑠_ ∈ **R**<sup>_𝑑_</sup> , determining which tokens to be selected by the query token:

<!-- Start of picture text -->
𝐻 𝐼<br>𝐼𝑡 , 𝑠 = ∑︁ 𝑤𝑡 𝐼 , 𝑗 · ReLU � q 𝑡 𝐼 , 𝑗 ·  k 𝑠 𝐼 � , (1)<br>𝑗 =1<br><!-- End of picture text -->

where _𝐻_<sup>_𝐼_</sup> denotes the number of indexer heads; **q** _𝑡_<sup>_𝐼_</sup> , _𝑗_<sup>∈</sup><sup>**R**</sup><sup>_𝑑𝐼_and</sup><sup>_𝑤_</sup> _𝑡_<sup>_𝐼_</sup> , _𝑗_<sup>∈</sup><sup>**R**are derived from the</sup> query token **h** _𝑡_ ; and **k** _𝑠_<sup>_𝐼_∈</sup><sup>**R**</sup><sup>_𝑑𝐼_is derived from the preceding token</sup><sup>**h**</sup><sup>_𝑠_.We choose ReLU as the</sup> activation function for throughput consideration. Given that the lightning indexer has a small number of heads and can be implemented in FP8, its computational efficiency is remarkable.

Given the index scores { _𝐼𝑡_ , _𝑠_ } for each query token **h** _𝑡_ , our **fine-grained token selection mechanism** retrieves only the key-value entries { **c** _𝑠_ } corresponding to the top-k index scores. Then, the attention output **u** _𝑡_ is computed by applying the attention mechanism between the query token **h** _𝑡_ and the sparsely selected key-value entries { **c** _𝑠_ }:

### GOLD CHUNK [shah_2024_flashattention3::s01::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. FlashAttention elaborated an approach to speed up attention on GPUs through minimizing memory reads/writes. However, it has yet to take advantage of new capabilities present in recent hardware, with FlashAttention-2 achieving only 35% utilization on the H100 GPU. We develop three main techniques to speed up attention on Hopper GPUs: exploiting asynchrony of the Tensor Cores and TMA to (1) overlap overall computation and data movement via warp-specialization and (2) interleave block-wise matmul and softmax operations, and (3) block quantization and incoherent processing that leverages hardware support for FP8 low-precision. We demonstrate that our method, FlashAttention-3, achieves speedup on H100 GPUs by 1.5-2.0× with FP16 reaching up to 740 TFLOPs/s (75% utilization), and with FP8 reaching close to 1.2 PFLOPs/s. We validate that FP8 FlashAttention-3 achieves 2.6× lower numerical error than a baseline FP8 attention.

---
## QUESTION arch-074  [B / single_fact]
**Q:** What length-controlled win rate on AlpacaEval 2.0 does DeepSeek-V2 Chat (RL) achieve?

**Reference answer:** DeepSeek-V2 Chat (RL) achieves a 38.9 length-controlled win rate on AlpacaEval 2.0.

**Required facts (accepted phrases):**
- fact 0: 38.9 win rate  | accept: ['38.9', '38.9%'] | chunks: ['deepseek_2024_v2::s03::c03']

**Drafter notes:** Single chunk.

### GOLD CHUNK [deepseek_2024_v2::s03::c03]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

<!-- Start of picture text -->
DeepSeekMoE<br>… … Routed Expert<br>′ Shared Expert<br>Output Hidden 𝐡𝐡𝑡𝑡<br>Transformer Block  × 𝐿𝐿<br>1 … 1 2 3 4 …<br>Feed-Forward Network 0<br>𝑁𝑁𝑠𝑠 𝑁𝑁𝑟𝑟 -1 𝑁𝑁𝑟𝑟<br>Router<br>RMS Norm<br>…1… Top- 𝐾𝐾𝑟𝑟<br>Multi-Head Latent Attention (MLA) Input Hidden 𝐮𝐮𝑡𝑡<br>Cached During Inference<br>Attention<br>0 … …<br>Output Hidden  𝐮𝐮𝑡𝑡 Multi-Head Attention<br>RMS Norm<br>concatenate 𝑅𝑅 ]} concatenate 𝑅𝑅]}<br>{[𝐪𝐪𝑡𝑡,𝑖𝑖𝐶𝐶 ; 𝐪𝐪𝑡𝑡,𝑖𝑖 {[𝐤𝐤𝐶𝐶𝑡𝑡,𝑖𝑖; 𝐤𝐤𝑡𝑡<br>𝐶𝐶 } 𝑅𝑅 } apply apply 𝑅𝑅 𝐶𝐶 } 𝐶𝐶 }<br>{𝐪𝐪𝑡𝑡,𝑖𝑖 {𝐪𝐪𝑡𝑡,𝑖𝑖 RoPE 𝐤𝐤 RoPE 𝑡𝑡 {𝐤𝐤𝑡𝑡,𝑖𝑖 {𝐯𝐯𝑡𝑡,𝑖𝑖<br>… 𝐾 …<br>Latent  𝐜𝐜𝑡𝑡𝑄𝑄 … … Latent  𝐜𝐜𝑡𝑡<br>Input Hidden  𝐡𝐡𝑡𝑡<br><!-- End of picture text -->

Figure 2 | Illustration of the architecture of DeepSeek-V2. MLA ensures efficient inference by significantly reducing the KV cache for generation, and DeepSeekMoE enables training strong models at an economical cost through the sparse architecture.

DeepSeek-V2 Chat (RL) on open-ended benchmarks. Notably, DeepSeek-V2 Chat (RL) achieves 38.9 length-controlled win rate on AlpacaEval 2.0 (Dubois et al., 2024), 8.97 overall score on MT-Bench (Zheng et al., 2023), and 7.91 overall score on AlignBench (Liu et al., 2023). The English open-ended conversation evaluations demonstrate that DeepSeek-V2 Chat (RL) has toptier performance among open-source chat models. In addition, the evaluation on AlignBench indicates that in Chinese, DeepSeek-V2 Chat (RL) outperforms all of open-source models, and even beats most of closed-source models.

---
## QUESTION cross-025  [A / hidden_target]
**Q:** Which OS-paging-inspired attention algorithm underpins vLLM, and which 236B-total-parameter MoE model (21B activated) reported 5.76x maximum generation throughput? Name both.

**Reference answer:** PagedAttention is the OS-paging-inspired algorithm in vLLM; the 236B MoE is DeepSeek-V2.

**Required facts (accepted phrases):**
- fact 0: Algorithm is PagedAttention  | accept: ['pagedattention', 'paged attention'] | chunks: ['kwon_2023_pagedattention::s02::c04']
- fact 1: Model is DeepSeek-V2  | accept: ['deepseek-v2', 'deepseek v2'] | chunks: ['deepseek_2024_v2::s01::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [kwon_2023_pagedattention::s02::c04]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

To address the above limitations, we propose _PagedAttention_ , an attention algorithm inspired by the operating system’s (OS) solution to memory fragmentation and sharing: _virtual memory with paging_ . PagedAttention divides the request’s KV cache into blocks, each of which can contain the attention keys and values of a fixed number of tokens. In PagedAttention, the blocks for the KV cache are not necessarily stored in contiguous space. Therefore, we can manage the KV cache in a more flexible way as in OS’s virtual memory: one can think of blocks as pages, tokens as bytes, and requests as processes. This design alleviates internal fragmentation by using relatively small blocks and allocating them on demand. Moreover, it eliminates external fragmentation as all blocks have the same size. Finally, it enables memory sharing at the granularity of a block, across the different sequences associated with the same request or even across the different requests.

In this work, we build _vLLM_ , a high-throughput distributed LLM serving engine on top of PagedAttention that achieves near-zero waste in KV cache memory. vLLM uses block-level memory management and preemptive request scheduling that are co-designed with PagedAttention. vLLM supports popular LLMs such as GPT [5], OPT [62], and LLaMA [52] with varying sizes, including the ones exceeding the memory capacity of a single GPU. Our evaluations on various models and workloads show that vLLM improves the LLM serving throughput by 2-4× compared to the state-of-the-art systems [31, 60], without affecting the model accuracy at all. The improvements are more pronounced with longer sequences, larger models, and more complex decoding algorithms (§4.3). In summary, we make the following contributions:

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION post-061  [B / single_fact]
**Q:** What learning rate was used to train DeepSeek-R1's helpfulness reward model?

**Reference answer:** 6e-6.

**Required facts (accepted phrases):**
- fact 0: Learning rate 6e-6  | accept: ['6e-6', '0.000006'] | chunks: ['deepseek_2025_r1::s09::c01']

**Drafter notes:** Single chunk.

### GOLD CHUNK [deepseek_2025_r1::s09::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1** > **3.1. Model-based Rewards**

**Helpful Reward Model** Regarding helpful reward model training, we first generate preference pairs by prompting DeepSeek-V3 using the arena-hard prompt format, listed in Supplementary B.2, where each pair consists of a user query along with two candidate responses. For each preference pair, we query DeepSeek-V3 four times, randomly assigning the responses as either Response A or Response B to mitigate positional bias. The final preference score is determined by averaging the four independent judgments, retaining only those pairs where the score difference (Δ) exceeds 1 to ensure meaningful distinctions. Additionally, to minimize length-related biases, we ensure that the chosen and rejected responses of the whole dataset have comparable lengths. In total, we curated 66,000 data pairs for training the reward model. The prompts used in this dataset are all non-reasoning questions and are sourced either from publicly available open-source datasets or from users who have explicitly consented to share their data for the purpose of model improvement. The architecture of our reward model is consistent with that of DeepSeek-R1, with the addition of a reward head designed to predict scalar preference scores.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑ℎ𝑒𝑙𝑝𝑓𝑢𝑙 =  𝑅𝑀ℎ𝑒𝑙𝑝𝑓𝑢𝑙 ( 𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐴 ,  𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐵 ) (5)<br><!-- End of picture text -->

The helpful reward models were trained with a batch size of 256, a learning rate of 6e-6, and for a single epoch over the training dataset. The maximum sequence length during training is set to 8192 tokens, whereas no explicit limit is imposed during reward model inference.

---
## QUESTION post-016  [A / hidden_target]
**Q:** Which kind of model scores a solution as the product of per-step correctness probabilities, and how does DeepSeek's rule-based reward for R1-Zero combine its two components?

**Reference answer:** A process-supervised reward model (PRM) does this. R1-Zero's rule-based reward adds the accuracy and format rewards with equal weight.

**Required facts (accepted phrases):**
- fact 0: Model type is PRM  | accept: ['prm', 'process-supervised reward model', 'process reward model', 'process supervised'] | chunks: ['lightman_2023_prm::s09::c00']
- fact 1: Accuracy and format rewards summed with equal weight  | accept: ['sum', 'summed', 'same weight', 'equal weight', 'added'] | chunks: ['deepseek_2025_r1::s06::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [lightman_2023_prm::s09::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.6 Process-supervised Reward Models (PRMs)**

We train PRMs to predict the correctness of each step after the last token in each step. This prediction takes the form of a single token, and we maximize the

5

Figure 2: Two solutions to the same problem, graded by the PRM. The solution on the left is correct while the solution on the right is incorrect. A green background indicates a high PRM score, and a red background indicates a low score. The PRM correctly identifies the mistake in the incorrect solution.

log-likelihood of these target tokens during training. The PRM can therefore be trained in a standard language model pipeline without any special accommodations. To determine the step-level predictions at test time, it suffices to perform a single PRM forward pass over the whole solution. We visualize largescale PRM scores for two different solutions in Figure 2. To compare multiple solutions, it is necessary to compute a single score for each solution. This is an important but straightforward detail: we define the PRM score for a solution to be the probability that every step is correct under the PRM. We implement this as the product of the correctness probabilities for each step. We describe other possible scoring strategies and additional PRM training details in Appendix F.

### GOLD CHUNK [deepseek_2025_r1::s06::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.2. Reward Design**

responses against a suite of predefined test cases, thereby generating objective feedback on correctness.

**Format rewards** complement the accuracy reward model by enforcing specific formatting requirements. In particular, the model is incentivized to encapsulate its reasoning process within designated tags, specifically ‘ `<think>` ’ and ‘ `</think>` ’. This ensures that the model’s thought process is explicitly delineated, enhancing interpretability and facilitating subsequent analysis.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑 rule =  𝑅𝑒𝑤𝑎𝑟𝑑 acc +  𝑅𝑒𝑤𝑎𝑟𝑑 format (4)<br><!-- End of picture text -->

The accuracy, reward and format reward are combined with the same weight. Notably, we abstain from applying neural reward models—whether outcome-based or process-based—to reasoning tasks. This decision is predicated on our observation that neural reward models are susceptible to reward hacking during large-scale reinforcement learning. Moreover, retraining such models necessitates substantial computational resources and introduces additional complexity into the training pipeline, thereby complicating the overall optimization process.

---
## QUESTION arch-045  [A / distant_connection]
**Q:** What activation did the original Transformer's FFN use, and which two gated variants gave the best held-out perplexity in the later feed-forward study?

**Reference answer:** The original FFN used ReLU. In the GLU variants study, GEGLU and SwiGLU gave the best perplexities.

**Required facts (accepted phrases):**
- fact 0: original FFN uses ReLU  | accept: ['relu', 'rectified linear unit'] | chunks: ['vaswani_2017_transformer::s12::c00']
- fact 1: GEGLU among the best  | accept: ['geglu', 'gelu-based glu'] | chunks: ['shazeer_2020_glu::s06::c00']
- fact 2: SwiGLU among the best  | accept: ['swiglu', 'swish-based glu'] | chunks: ['shazeer_2020_glu::s06::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [vaswani_2017_transformer::s12::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.3 Position-wise Feed-Forward Networks**

In addition to attention sub-layers, each of the layers in our encoder and decoder contains a fully connected feed-forward network, which is applied to each position separately and identically. This consists of two linear transformations with a ReLU activation in between.

<!-- Start of picture text -->
FFN( x ) = max(0 , xW 1 +  b 1) W 2 +  b 2 (2)<br><!-- End of picture text -->

While the linear transformations are the same across different positions, they use different parameters from layer to layer. Another way of describing this is as two convolutions with kernel size 1. The dimensionality of input and output is _d_ model = 512, and the inner-layer has dimensionality _dff_ = 2048.

### GOLD CHUNK [shazeer_2020_glu::s06::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **3 Experiments on Text-to-Text Transfer Transformer (T5)** > **3.2 Pre-Training and Perplexity Results**

Identically to [Raffel et al., 2019], we pre-train for 524,288 steps on the span-filling objective on the C4 dataset. Each training batch consists of 128 examples, each of which has an input of 512 tokens and an output of 114 tokens, the output containing multiple spans of tokens which were deleted from the input<sup>2</sup> . Similarly to [Raffel et al., 2019], we use the Adafactor optimizer [Shazeer and Stern, 2018] and an inversesquare-root learning-rate schedule. We also decay the learning rate linearly for the final 10 percent of the training steps. Our main departure from [Raffel et al., 2019] is that we use no dropout during pre-training. We find this to produce superior results. We compute the log-perplexity on the training objective on a heldout shard of C4, which we believe to be a good indicator of model quality. For each model architecture, we also trained four models for a shorter period (65,536 steps) to measure inter-run variability. The results are listed in table 1. The GEGLU and SwiGLU variants produce the best perplexities.

---
## QUESTION infra-047  [A / named_chain]
**Q:** What is the smallest compute budget, in FLOPs, in Chinchilla's IsoFLOP experiments, and how many orders of magnitude does the abstract of Kaplan et al. say some of the trends span?

**Reference answer:** The IsoFLOP experiments start at 6 x 10^18 FLOPs. Kaplan's abstract says trends span more than seven orders of magnitude.

**Required facts (accepted phrases):**
- fact 0: Smallest IsoFLOP budget 6 x 10^18  | accept: ['6 x 10^18', '6x10^18', '6e18', '6 × 10^18'] | chunks: ['hoffmann_2022_chinchilla::s05::c00']
- fact 1: More than seven orders of magnitude  | accept: ['seven orders', 'seven orders of magnitude', '7 orders'] | chunks: ['kaplan_2020_scaling::s01::c00']

**Drafter notes:** hoffmann s05c00 vs kaplan s01c00.

### GOLD CHUNK [hoffmann_2022_chinchilla::s05::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **3. Estimating the optimal parameter/training tokens allocation** > **3.2. Approach 2: IsoFLOP profiles**

In our second approach we vary the model size<sup>5</sup> for a fixed set of 9 different training FLOP counts<sup>6</sup> (ranging from 6 × 10<sup>18</sup> to 3 × 10<sup>21</sup> FLOPs), and consider the final training loss for each point<sup>7</sup> . in contrast with Approach 1 that considered points ( _𝑁, 𝐷, 𝐿_ ) along the entire training runs. This allows us to directly answer the question: For a given FLOP budget, what is the optimal parameter count?

> 4Note that all selected points are within the last 15% of training. This suggests that when training a model over _𝐷_ tokens, we should pick a cosine cycle length that decays 10× over approximately _𝐷_ tokens—see further details in Appendix B.

> 5In approach 2, model size varies up to 16B as opposed to approach 1 where we only used models up to 10B.

> 6The number of training tokens is determined by the model size and training FLOPs.

> 7We set the cosine schedule length to match the number of tokens, which is optimal according to the analysis presented in Appendix B.

5

<!-- Start of picture text -->
10T<br>3.2 1T<br>1.4T<br>3.0 1T<br>100B 63B<br>2.8 6e18<br>100B<br>1e19 10B<br>2.6 3e19<br>6e19 10B<br>2.4 1e20 1B<br>3e20<br>6e20 1B<br>2.2 1e21 100M<br>3e21<br>2.0 100M<br>100M 300M 1B 3B 6B 30B 10 17 10 19 10 21 10 23 10 25 10 17 10 19 10 21 10 23 10 25<br>Parameters FLOPs FLOPs<br>Tokens<br>Training Loss Parameters<br><!-- End of picture text -->

### GOLD CHUNK [kaplan_2020_scaling::s01::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **Abstract**

We study empirical scaling laws for language model performance on the cross-entropy loss. The loss scales as a power-law with model size, dataset size, and the amount of compute used for training, with some trends spanning more than seven orders of magnitude. Other architectural details such as network width or depth have minimal effects within a wide range. Simple equations govern the dependence of overfitting on model/dataset size and the dependence of training speed on model size. These relationships allow us to determine the optimal allocation of a fixed compute budget. Larger models are significantly more sampleefficient, such that optimally compute-efficient training involves training very large models on a relatively modest amount of data and stopping significantly before convergence.

> _∗_ Equal contribution.

Contributions: Jared Kaplan and Sam McCandlish led the research. Tom Henighan contributed the LSTM experiments. Tom Brown, Rewon Child, and Scott Gray, and Alec Radford developed the optimized Transformer implementation. Jeff Wu, Benjamin Chess, and Alec Radford developed the text datasets. Dario Amodei provided guidance throughout the project.

---
## QUESTION infra-062  [B / single_fact]
**Q:** In what granularity is Blackwell's tensor memory allocated?

**Reference answer:** 32-column (16 KB) granules.

**Required facts (accepted phrases):**
- fact 0: 32 columns / 16 KB  | accept: ['32 columns', '32-column', '16 kb', '32 column'] | chunks: ['shah_2026_flashattention4::s04::c00']

**Drafter notes:** single chunk

### GOLD CHUNK [shah_2026_flashattention4::s04::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **2 Background** > **2.2 GPU Hardware Characteristics and Execution Model**

We describe the aspects of the GPU’s execution model relevant for FlashAttention-4, with a focus on the NVIDIA Blackwell architecture (B200 & GB200). We highlight key differences from the prior Hopper architecture that motivate the optimizations in FlashAttention-4.

**Memory hierarchy:** The GPU’s memories are organized as a hierarchy of data locales, with capacity inversely related to bandwidth. Global memory (GMEM), also known as HBM, is the off-chip DRAM that is accessible to all streaming multiprocessors (SMs). Data from GMEM are transparently cached in an on-chip L2 cache. Next, each SM contains a small, programmer-managed, highly banked cache called shared memory (SMEM) on the chip. Lastly, there is the register file within each SM.

Blackwell introduces a new memory level called _tensor memory_ (TMEM), a 256 KB on-chip memory per SM specifically designed for storing intermediate results of tensor core operations. Unlike shared memory, TMEM is warp-synchronous and tightly coupled with the tensor cores, enabling the matrix multiply-accumulate (MMA) units to write outputs directly to TMEM without consuming registers. This alleviates the extreme register pressure that plagued Hopper kernels and

3

enables larger tile sizes. TMEM is allocated in 32-column (16 KB) granules and requires explicit programmer management for allocation, deallocation, and data movement.
