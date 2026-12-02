# Verification shard 1 of 6 (57 questions)

---
## QUESTION infra-058  [B / single_fact]
**Q:** In the paging paper's experiments, what maximum KV-cache memory saving does beam search get from sharing?

**Reference answer:** Up to 55%.

**Required facts (accepted phrases):**
- fact 0: 55%  | accept: ['55%', '55 percent'] | chunks: ['kwon_2023_pagedattention::s07::c01']

**Drafter notes:** single chunk

### GOLD CHUNK [kwon_2023_pagedattention::s07::c01]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving**

**Complex decoding algorithms.** LLM services offer a range of decoding algorithms for users to select from, each with varying implications for memory management complexity. For example, when users request multiple random samples from a single input prompt, a typical use case in program suggestion [18], the KV cache of the prompt part, which accounts for 12% of the total KV cache memory in our experiment (§6.3), can be shared to minimize memory usage. On the other hand, the KV cache during the autoregressive generation phase should remain unshared due to the different sample results and their dependence on context and position. The extent of KV cache sharing depends on the specific decoding algorithm employed. In more sophisticated algorithms like beam search [49], different request beams can share larger portions (up to 55% memory saving, see

§6.3) of their KV cache, and the sharing pattern evolves as the decoding process advances.

**Scheduling for unknown input & output lengths.** The requests to an LLM service exhibit variability in their input and output lengths. This requires the memory management system to accommodate a wide range of prompt lengths. In addition, as the output length of a request grows at decoding, the memory required for its KV cache also expands and may exhaust available memory for incoming requests or ongoing generation for existing prompts. The system needs to make scheduling decisions, such as deleting or swapping out the KV cache of some requests from GPU memory.

---
## QUESTION arch-071  [A / named_chain]
**Q:** What is the total parameter count of Engram's smaller sparsity-allocation compute regime, and what total does DeepSeek-V2-Lite have?

**Reference answer:** The 2e20-FLOPs regime has about 5.7B total parameters. DeepSeek-V2-Lite has 15.7B parameters.

**Required facts (accepted phrases):**
- fact 0: Engram regime 5.7B total  | accept: ['5.7b', '5.7 billion'] | chunks: ['deepseek_2026_engram::s09::c00']
- fact 1: V2-Lite 15.7B  | accept: ['15.7b', '15.7 billion'] | chunks: ['deepseek_2024_v2::s03::c04']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2026_engram::s09::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **3. Scaling Laws and Sparsity Allocation** > **3.1. Optimal Allocation Ratio Between MoE and Engram**

**Compute-matched formulation.** We analyze the trade-off using three parameter metrics:

- _𝑃_ tot: total trainable parameters, excluding vocabulary embedding and LM head.

- _𝑃_ act: activated parameters per token. This quantity determines the training cost (FLOPs).

- _𝑃_ sparse ≜ _𝑃_ tot − _𝑃_ act: the _inactive_ parameters, which represents the “free” parameter budget available for scaling model size without incurring computational cost (e.g., unselected experts or unretrieved embeddings).

We keep _𝑃_ tot and _𝑃_ act fixed within each FLOPs budget, so that models have the same number of parameters and the same per-token FLOPs. For MoE, _𝑃_ act is determined by the top- _𝑘_ selected experts, while the parameters of non-selected experts contribute to _𝑃_ sparse. For Engram, only a constant number of slots are retrieved per token, so scaling the number of embedding slots increases _𝑃_ tot without increasing per-token FLOPs.

**Allocation ratio.** We define the allocation ratio _𝜌_ ∈[0, 1] as the fraction of the inactiveparameter budget assigned to MoE expert capacity:

<!-- Start of picture text -->
𝑃 MoE (sparse) =  𝜌𝑃 sparse, 𝑃 Engram = (1 − 𝜌 )  𝑃 sparse. (7)<br><!-- End of picture text -->

Intuitively:

- _𝜌_ = 1 corresponds to a pure MoE model (all inactive parameters are routed experts).

- _𝜌<_ 1 reduces the number of routed experts and reallocates the freed parameters to Engram embedding slots.

**Experimental protocol.** We evaluate this trade-off at two compute regimes and maintain a constant sparsity ratio _𝑃_ tot/ _𝑃_ act ≈ 10 across both settings:

- _𝐶_ = 2 × 10<sup>20</sup> FLOPs: _𝑃_ tot ≈ 5.7B and _𝑃_ act = 568M. The baseline ( _𝜌_ = 1) has a total of 106 experts.

### GOLD CHUNK [deepseek_2024_v2::s03::c04]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

In order to facilitate further research and development on MLA and DeepSeekMoE, we also release DeepSeek-V2-Lite, a smaller model equipped with MLA and DeepSeekMoE, for the open-source community. It has a total of 15.7B parameters, where 2.4B are activated for each token. Detailed descriptions about DeepSeek-V2-Lite can be found in Appendix B.

In the rest of this paper, we first provide a detailed description of the model architecture of DeepSeek-V2 (Section 2). Subsequently, we introduce our pre-training endeavors, including the training data construction, hyper-parameter settings, infrastructures, long context extension, and the evaluation of model performance and efficiency (Section 3). Following this, we demonstrate our efforts in alignment, encompassing Supervised Fine-Tuning (SFT), Reinforcement

5

Learning (RL), the evaluation results, and other discussion (Section 4). Finally, we summarize the conclusion, deliberate on the current limitations of DeepSeek-V2, and outline our future work (Section 5).

---
## QUESTION arch-041  [A / distant_connection]
**Q:** Why is autoregressive decoding memory-bound according to NSA, and in the multi-query paper's analysis, when does the memory-access-to-arithmetic ratio of incremental multi-head attention approach 1?

**Reference answer:** Decoding generates one token per pass while loading the entire key-value cache, giving low arithmetic intensity. In the multi-query analysis the ratio approaches 1 when n is close to d or the batch size is 1.

**Required facts (accepted phrases):**
- fact 0: decoding loads the whole KV cache per token  | accept: ['key-value cache', 'kv cache', 'keys and values'] | chunks: ['deepseek_2025_nsa::s08::c01']
- fact 1: ratio near 1 for batch size 1 or n close to d  | accept: ['batch size of 1', 'batch size one', 'batch of one', 'b 1'] | chunks: ['shazeer_2019_mqa::s09::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_nsa::s08::c01]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **3. Methodology** > **3.1. Background**

Specifically for causal self-attention mechanism, during training and prefilling phases, batched matrix multiplications and attention computations exhibit high arithmetic intensity, making these stages compute-bound on modern accelerators. In contrast, auto-regressive decoding becomes memory-bandwidth constrained because it generates one token per forward pass while requiring loading the entire key-value cache, resulting in low arithmetic intensity.

5

This leads to different optimization goals — reducing computation cost during training and prefilling, while reducing memory access during decoding.

### GOLD CHUNK [shazeer_2019_mqa::s09::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **2 Background: Neural Attention** > **2.4 Multihead Attention (Incremental)** > **2.4.1 Performance Analysis**

We make the same simplifying assumptions as in section 2.3.1.

Across _n_ calls, the total number of arithmetic operations is again Θ( _bnd_<sup>2</sup> ).

Across _n_ calls, the total amount of memory access is Θ( _bn_<sup>2</sup> _d_ + _nd_<sup>2</sup> ), the first term due to _K_ and _V_ and the second term due to _Pq_ , _Pk_ , _Pv_ and _Po_ .

Dividing the memory by the computations, we find that the ratio of memory access to arithmetic operations is Θ(<sup>_n_</sup> _d_<sup>+1</sup> _b_<sup>).When</sup><sup>_n_≈</sup><sup>_d_or</sup><sup>_b_≈1,theratioiscloseto1,causingmemorybandwidthtobeamajor</sup> performance bottleneck on modern computing hardware. In order to make incremental generation efficient, we must reduce both of these terms to be ≪ 1. The<sup>1</sup> _b_<sup>term istheeasier one-wecan justusealarger batch</sup> size, memory size permitting.

Reducing the<sup>_n_</sup> _d_<sup>term is harder.This term is related to the expense of reloading at each step the</sup><sup>_K_and</sup><sup>_V_</sup> tensors representing the memory which have size _bhmk_ = _bn_<sup>2</sup> . One solution is to limit the sequence length _n_ . Another is to reduce the number of positions being attended-to, either by attending to a local neighborhood, or by otherwise compressing the number of memory positions, as in [Liu et al., 2018], [Zhang et al., 2018], [Povey et al., 2018]. In this paper we present an orthogonal approach to reducing the size of the _K_ and _V_ tensors - namely removing their "heads" dimension, while maintaining the "heads" dimension in the queries.

4

---
## QUESTION neg-005  [C / false_premise]
**Q:** InstructGPT showed that labelers preferred outputs from the 6B InstructGPT model over those of the 175B GPT-3. What does this say about the value of RLHF relative to scale?

**Reference answer:** The preferred model was the 1.3B InstructGPT, with 100x fewer parameters than the 175B GPT-3, not a 6B model. This shows that alignment with human feedback can matter more than raw size.

**Required facts (accepted phrases):**
- fact 0: The preferred InstructGPT model was 1.3B  | accept: ['1.3b', '1.3 billion'] | chunks: ['ouyang_2022_instructgpt::s01::c00']

**Drafter notes:** wrong model size

### GOLD CHUNK [ouyang_2022_instructgpt::s01::c00]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **Abstract**

Making language models bigger does not inherently make them better at following a user’s intent. For example, large language models can generate outputs that are untruthful, toxic, or simply not helpful to the user. In other words, these models are not _aligned_ with their users. In this paper, we show an avenue for aligning language models with user intent on a wide range of tasks by fine-tuning with human feedback. Starting with a set of labeler-written prompts and prompts submitted through the OpenAI API, we collect a dataset of labeler demonstrations of the desired model behavior, which we use to fine-tune GPT-3 using supervised learning. We then collect a dataset of rankings of model outputs, which we use to further fine-tune this supervised model using reinforcement learning from human feedback. We call the resulting models _InstructGPT_ . In human evaluations on our prompt distribution, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having 100x fewer parameters. Moreover, InstructGPT models show improvements in truthfulness and reductions in toxic output generation while having minimal performance regressions on public NLP datasets. Even though InstructGPT still makes simple mistakes, our results show that fine-tuning with human feedback is a promising direction for aligning language models with human intent.

---
## QUESTION infra-011  [A / hidden_target]
**Q:** The paging paper observes that between the A100 and its successor GPU, compute grew by more than 2x while memory stayed capped at 80GB. Per the Blackwell kernel paper, how many BF16 tensor-core ops per clock per SM does that successor perform, and which GPU is it?

**Reference answer:** The generation is the H100 (Hopper). Its BF16 MMA does 4096 ops per clock per SM, half of Blackwell's 8192.

**Required facts (accepted phrases):**
- fact 0: GPU is the H100  | accept: ['h100', 'nvidia h100', 'h100 gpu'] | chunks: ['kwon_2023_pagedattention::s07::c00']
- fact 1: 4096 ops per clock per SM  | accept: ['4096', '4096 ops', '4,096'] | chunks: ['shah_2026_flashattention4::s04::c03']

**Drafter notes:** H100 identified in kwon s07c00; 4096 only in fa4 s04c03.

### GOLD CHUNK [kwon_2023_pagedattention::s07::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving**

Although fine-grained batching reduces the waste of computing and enables requests to be batched in a more flexible way, the number of requests that can be batched together is still constrained by GPU memory capacity, particularly the space allocated to store the KV cache. In other words, the serving system’s throughput is _memory-bound_ . Overcoming this memory-bound requires addressing the following challenges in the memory management:

**Large KV cache.** The KV Cache size grows quickly with the number of requests. As an example, for the 13B parameter OPT model [62], the KV cache of a single token demands 800 KB of space, calculated as 2 (key and value vectors) × 5120 (hidden state size) × 40 (number of layers) × 2 (bytes per FP16). Since OPT can generate sequences up to 2048 tokens, the memory required to store the KV cache of one request can be as much as 1.6 GB. Concurrent GPUs have memory capacities in the tens of GBs. Even if all available memory was allocated to KV cache, only a few tens of requests could be accommodated. Moreover, inefficient memory management can further decrease the batch size, as shown in Fig. 2. Additionally, given the current trends, the GPU’s computation speed grows faster than the memory capacity [17]. For example, from NVIDIA A100 to H100, The FLOPS increases by more than 2x, but the GPU memory stays at 80GB maximum. Therefore, we believe the memory will become an increasingly significant bottleneck.

### GOLD CHUNK [shah_2026_flashattention4::s04::c03]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **2 Background** > **2.2 GPU Hardware Characteristics and Execution Model**

1. Tensor cores: The BF16 MMA has a throughput of 8192 ops / clock / SM, doubled from 4096 ops / clock / SM of Hopper. This can be derived from the theoretical maximum FLOPS: 2.25 PFLOPS / 1850 Mhz clock speed / 148 SMs = 8192 ops / clock / SM.

2. Exponential unit. The multifunction unit (MUFU) on B200 and GB200 can perform 16 ops / clock / SM, the same as Hopper [18]. We note that B300 and GB300 GPUs have doubled the exponential throughput to 32 ops / clock / SM, though these GPUs are not yet widely available at the time of writing.

3. SMEM: the read throughput is 128 bytes / clock / SM, the same as Hopper, as measured by microbenchmarking [15].

4

We see that the MMA throughput on Blackwell has doubled compared to Hopper, but other hardware units do not necessarily get faster at the same rate. This reflects a broader trend in accelerator design: increasing the throughput of the most important components (typically matrix multiply units) to get higher performance under similar power / silicon area constraint.

---
## QUESTION neg-038  [C / missing_fact]
**Q:** On which non-NVIDIA hardware platform did DeepSeek-V4 validate its fine-grained expert-parallel scheme?

**Reference answer:** The indexed text covers DeepSeek-V4 but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for Ascend, Huawei, NPU: no hits.

---
## QUESTION arch-055  [A / named_chain]
**Q:** How many conversational sessions did DeepSeek-V2 collect for SFT, and how many distinct synthetic environments did the V3.2 agentic pipeline generate?

**Reference answer:** DeepSeek-V2 used 1.5M conversational sessions. V3.2 generated over 1,800 distinct environments.

**Required facts (accepted phrases):**
- fact 0: 1.5M SFT sessions  | accept: ['1.5m', '1.5 million'] | chunks: ['deepseek_2024_v2::s03::c02']
- fact 1: 1,800 environments  | accept: ['1800', '1,800'] | chunks: ['deepseek_2025_v32_dsa::s02::c01']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2024_v2::s03::c02]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

We construct a high-quality and multi-source pre-training corpus consisting of 8.1T tokens. Compared with the corpus used in DeepSeek 67B (our previous release) (DeepSeek-AI, 2024), this corpus features an extended amount of data, especially Chinese data, and higher data quality. We first pretrain DeepSeek-V2 on the full pre-training corpus. Then, we collect 1.5M conversational sessions, which encompass various domains such as math, code, writing, reasoning, safety, and more, to perform Supervised Fine-Tuning (SFT) for DeepSeek-V2 Chat (SFT). Finally, we follow DeepSeekMath (Shao et al., 2024) to employ Group Relative Policy Optimization (GRPO) to further align the model with human preference and produce DeepSeek-V2 Chat (RL).

We evaluate DeepSeek-V2 on a wide range of benchmarks in English and Chinese, and compare it with representative open-source models. Evaluation results show that even with only 21B activated parameters, DeepSeek-V2 still achieves top-tier performance among open-source models and becomes the strongest open-source MoE language model. Figure 1(a) highlights that, on MMLU, DeepSeek-V2 achieves top-ranking performance with only a small number of activated parameters. In addition, as shown in Figure 1(b), compared with DeepSeek 67B, DeepSeek-V2 saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We also evaluate DeepSeek-V2 Chat (SFT) and

4

### GOLD CHUNK [deepseek_2025_v32_dsa::s02::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **1. Introduction**

To address these critical limitations, we first introduce DSA, a highly efficient attention mechanism designed to substantially reduce computational complexity. This architecture effectively addresses the efficiency bottleneck, preserving model performance even in longcontext scenarios. Second, we develop a stable and scalable RL protocol that allows for significant computational expansion during the post-training phase. Notably, this framework allocates a post-training computational budget exceeding 10% of the pre-training cost, unlocking advanced capabilities. Thirdly, we propose a novel pipeline to foster generalizable reasoning in tool-use scenarios. First, we implement a cold-start phase utilizing the DeepSeek-V3 (DeepSeek-AI, 2024) methodology to unify reasoning and tool-use within single trajectories. Subsequently, we advance to large-scale agentic task synthesis, where we generate over 1,800 distinct environments and 85,000 complex prompts. This extensive synthesized data drives the RL process, significantly enhancing the model’s generalization and instruction-following capability in the agent context.

---
## QUESTION arch-008  [A / hidden_target]
**Q:** NSA's authors say per-head KV selection (as in Quest) keeps memory traffic high on one popular KV-sharing architecture, since the traffic equals the union of selections across a subgroup of query heads. Name that architecture, and what fraction of original pre-training compute did its authors use to uptrain MQA checkpoints?

**Reference answer:** The architecture is grouped-query attention (GQA). Its authors uptrained with 5% of the original pre-training compute.

**Required facts (accepted phrases):**
- fact 0: architecture is GQA  | accept: ['gqa', 'grouped-query attention', 'grouped query attention'] | chunks: ['deepseek_2025_nsa::s04::c01']
- fact 1: 5% of pre-training compute  | accept: ['5%', '5 percent', 'five percent'] | chunks: ['ainslie_2023_gqa::s01::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_nsa::s04::c01]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **2. Rethinking Sparse Attention Methods** > **2.1. The Illusion of Efficient Inference**

**Incompatibility with Advanced Attention Architecture.** Some sparse attention methods fail to adapt to modern decoding efficient architectures like Mulitiple-Query Attention (MQA) (Shazeer, 2019) and Grouped-Query Attention (GQA) (Ainslie et al., 2023), which significantly reduced the memory access bottleneck during decoding by sharing KV across multiple query heads. For instance, in approaches like Quest (Tang et al., 2024), each attention head independently selects its KV-cache subset. Although it demonstrates consistent computation sparsity and memory access sparsity in Multi-Head Attention (MHA) models, it presents a different scenario in models based on architectures like GQA, where the memory access volume of KV-cache corresponds to the union of selections from all query heads within the same GQA group. This architectural characteristic means that while these methods can reduce computation operations, the required KV-cache memory access remains relatively high. This limitation forces a critical choice: while some sparse attention methods reduce computation, their scattered memory access pattern conflicts with efficient memory access design from advanced architectures.

These limitations arise because many existing sparse attention methods focus on KV-cache reduction or theoretical computation reduction, but struggle to achieve significant latency reduction in advanced frameworks or backends. This motivates us to develop algorithms that combine both advanced architectural and hardware-efficient implementation to fully leverage sparsity for improving model efficiency.

### GOLD CHUNK [ainslie_2023_gqa::s01::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **Abstract**

Multi-query attention (MQA), which only uses a single key-value head, drastically speeds up decoder inference. However, MQA can lead to quality degradation, and moreover it may not be desirable to train a separate model just for faster inference. We (1) propose a recipe for uptraining existing multi-head language model checkpoints into models with MQA using 5% of original pre-training compute, and (2) introduce grouped-query attention (GQA), a generalization of multi-query attention which uses an intermediate (more than one, less than number of query heads) number of key-value heads. We show that uptrained GQA achieves quality close to multi-head attention with comparable speed to MQA.

---
## QUESTION post-025  [A / distant_connection]
**Q:** YaRN fits its attention scaling constant by minimizing a particular metric on LLaMA models. ProLong warns that optimizing that same metric can mislead model development. Which metric, and which data composition looked best by it yet hurt downstream long-context tasks?

**Reference answer:** The metric is perplexity. ProLong found that using 100% long-context data kept improving perplexity but significantly hurt downstream long-context performance.

**Required facts (accepted phrases):**
- fact 0: Metric is perplexity  | accept: ['perplexity', 'ppl'] | chunks: ['peng_2023_yarn::s08::c01']
- fact 1: All-long data looked best by perplexity but hurt tasks  | accept: ['100% long', 'only long data', 'all long data', 'entirely long', '100 percent long'] | chunks: ['gao_2024_prolong::s06::c02']

**Drafter notes:** YaRN uses the metric to fit t; ProLong shows why it is a poor guide.

### GOLD CHUNK [peng_2023_yarn::s08::c01]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.3 YARN

The equation above is found by fitting ~~�~~ 1 _/t_ at the lowest perplexity against the scale extension by various factors _s_ using the "NTK-by-parts" method (Section 3.2) on LLaMA 7b, 13b, 33b and 65b models without fine-tuning. We note that the same values of _t_ also apply fairly well to Llama 2 models (7b, 13b and 70b). It suggests that the property of increased entropy and the temperature constant _t_ may have certain degree of "universality" and may be generalizable across some models and training data. The YaRN method combines all our findings and surpasses all previous methods in both fine-tuned and non-fine-tuned scenarios. Thanks to its low footprint, YaRN allows for direct compatibility with libraries that modify the attention mechanism such as Flash Attention 2 (Dao, 2023).

### GOLD CHUNK [gao_2024_prolong::s06::c02]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations** > **2.1 Evaluating on diverse and realistic tasks**

**Why not perplexity?** Besides synthetic recall tasks, many previous works rely on perplexity (PPL) for evaluating long-context extensions of LMs (Chen et al., 2023; Fu et al., 2024; Lu et al., 2024), which is commonly measured on the PG19 books dataset (Rae et al., 2020). We use the ablation experiment from §3.2 to showcase why perplexity is not an indicative metric for developing long-context models. The experiment studies how the ratio of long documents affects the performance. We report both our evaluation and the perplexity measured on the last 32K tokens of 64K-length documents from PG19. As shown in Figure 1, while using more long data continues to improve PPL, it is clear that using 100% long data significantly hurts downstream long-context performance.

<!-- Start of picture text -->
PPL on PG19↓ Long Task Avg.↑<br>8.2 56<br>7.5 48<br>20 40 60 80100 20 40 60 80100<br>Long-Context Data (%)<br><!-- End of picture text -->

Figure 1: Making design decisions based on perplexity (PPL) is not optimal for longcontext downstream tasks.

---
## QUESTION cross-040  [A / distant_connection]
**Q:** DeepSeek-V3 reports no irrecoverable loss spikes during pre-training on its token budget. How many trillion tokens was that, and which layer-normalisation placement did Xiong et al. show gives well-behaved gradients at initialisation so that warm-up can be removed?

**Reference answer:** DeepSeek-V3 pre-trained on 14.8 trillion tokens. Xiong et al. showed the Pre-LN Transformer (layer norm inside the residual blocks) has well-behaved gradients at initialisation, motivating removal of learning-rate warm-up.

**Required facts (accepted phrases):**
- fact 0: 14.8 trillion tokens  | accept: ['14.8t', '14.8 trillion', '14.8'] | chunks: ['deepseek_2024_v3::s01::c00']
- fact 1: Pre-LN placement  | accept: ['pre-ln', 'pre ln', 'pre-layer normalization', 'pre-layernorm', 'preln'] | chunks: ['xiong_2020_preln::s01::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2024_v3::s01::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2. Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance. We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities. Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models. Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training. In addition, its training process is remarkably stable. Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V3` .

<!-- Start of picture text -->
DeepSeek-V3 DeepSeek-V2.5 Qwen2.5-72B-Inst Llama-3.1-405B-Inst GPT-4o-0513 Claude-3.5-Sonnet-1022<br>100<br>90.2<br>80 75.9 78.0 80.0 78.3<br>71.673.372.6 74.7 73.874.6<br>66.2 65.0<br>60 59.1<br>49.051.149.9 51.6 50.8<br>42.0<br>40 41.3 39.2 38.8<br>35.6<br>23.323.3 24.825.323.6 22.623.824.5<br>20 20.3<br>16.7 16.0<br>9.3<br>0<br>MMLU-Pro GPQA-Diamond MATH 500 AIME 2024 Codeforces SWE-bench Verified<br>(EM) (Pass@1) (EM) (Pass@1) (Percentile) (Resolved)<br>Accuracy / Percentile (%)<br><!-- End of picture text -->

### GOLD CHUNK [xiong_2020_preln::s01::c00]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **1. Introduction**

The Transformer is widely used in natural language processing tasks. To train a Transformer however, one usually needs a carefully designed learning rate warm-up stage, which is shown to be crucial to the final performance but will slow down the optimization and bring more hyperparameter tunings. In this paper, we first study theoretically why the learning rate warm-up stage is essential and show that the location of layer normalization matters. Specifically, we prove with mean field theory that at initialization, for the original-designed Post-LN Transformer, which places the layer normalization between the residual blocks, the expected gradients of the parameters near the output layer are large. Therefore, using a large learning rate on those gradients makes the training unstable. The warm-up stage is practically helpful for avoiding this problem. On the other hand, our theory also shows that if the layer normalization is put inside the residual blocks (recently proposed as Pre-LN Transformer), the gradients are well-behaved at initialization. This motivates us to remove the warm-up stage for the training of Pre-LN Transformers. We show in our experiments that Pre-LN Transformers without the warm-up stage can reach comparable results with baselines while requiring significantly less training time and hyper-parameter tuning on a wide range of applications.

---
## QUESTION post-049  [A / named_chain]
**Q:** What normalization does GSPO apply to its sequence-level importance ratio, and what type of loss does OAPL reduce to once importance ratios and clipping are removed?

**Reference answer:** GSPO applies length normalization to its sequence ratio. OAPL reduces to a simple least-squares (squared regression) loss.

**Required facts (accepted phrases):**
- fact 0: Length normalization  | accept: ['length normalization', 'length-normalized', 'normalized by length', 'length normalisation'] | chunks: ['qwen_2025_gspo::s06::c01']
- fact 1: Least-squares regression loss  | accept: ['least-squares', 'least squares', 'squared regression', 'regression'] | chunks: ['oapl_2026_offpolicy_rlvr::s06::c00']

**Drafter notes:** Different papers.

### GOLD CHUNK [qwen_2025_gspo::s06::c01]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **4 Algorithm** > **4.1 GSPO: Group Sequence Policy Optimization**

Therefore, GSPO applies clipping to entire responses instead of individual tokens to exclude the overly “off-policy” samples from gradient estimation, which matches both the sequence-level rewarding and optimization. Note that we adopt length normalization in _si_ ( _θ_ ) to reduce the variance and to control _si_ ( _θ_ ) within a unified numerical range. Otherwise, the likelihood changes of a few tokens can result in dramatic fluctuations of the sequence-level importance ratio, and the importance ratios of responses with different lengths will require varying clipping ranges. We also note that the clipping ranges in GSPO and in previous algorithms (e.g., GRPO) typically differ in order of magnitude due to the distinct definitions of importance ratios.

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s06::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.2 OAPL: The Off-policy RL Algorithm**

We convert Eq. 3 into a practical post-training pipeline with a lagged inference engine. This yields _<u>Optimal Advantage-</u> Based Policy Optimization with Lagged Inference Policy_ (Algorithm 1), abbreviated OAPL. OAPL begins by synchronizing _π_ and _π_ vllm to share the same weights. The inference engine, using _π_ vllm, then begins asynchronously generating data, and adding it to the buffer _D_ . Concurrently, the trainer begins updating the policy _π_ by minimizing Eq. 3, using data sampled from _D_ . Every _L_ iterations of the trainer, with _L_ being a hyperparameter, the algorithm synchronizes _π_ and _π_ vllm’s weights. Between synchronizations, the algorithm operates off-policy: _π_ vllm both generates the data and serves as the KL reference in Eq. 3. Due to its fully off-policy nature, OAPL can run completely asynchronously between the two synchronization steps of _π_ and _π_ vllm.

4

LLMs Can Learn to Reason Via Off-Policy RL

We clear the buffer _D_ whenever we synchronize _π_ vllm with _π_ to make sure that _D_ only contains data from a single _π_ vllm. This is to ensure that the estimator _V_<sup>ˆ</sup><sup>_⋆_</sup> and hence the advantage is always computed with data from only one sampling distribution _π_ vllm. Because OAPL does not rely on importance ratios or clipping operations, the resulting update reduces to a simple least-squares regression loss that remains stable even under substantial policy lag.

---
## QUESTION neg-022  [C / missing_fact]
**Q:** What percentage of the time did training labelers agree with each other on comparison rankings in the InstructGPT labeling study?

**Reference answer:** The indexed text covers InstructGPT but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for inter-annotator agreement, Upwork, ScaleAI: no hits for the agreement rate. Detail only in the full paper.

---
## QUESTION infra-026  [A / distant_connection]
**Q:** Why does the 2020 scaling-law claim about network shape seem to conflict with the architecture-scaling paper? What does the 2020 study conclude about how much depth versus width matters, and what shape does loss take as a function of hidden size in the newer paper?

**Reference answer:** The 2020 study says performance depends only very weakly on depth versus width. The 2025 paper finds a U-shaped loss curve in hidden size, with an interior optimum.

**Required facts (accepted phrases):**
- fact 0: Shape matters only weakly  | accept: ['weakly', 'very weakly', 'minimal effect', 'minimal effects'] | chunks: ['kaplan_2020_scaling::s04::c00']
- fact 1: Loss vs hidden size is U-shaped  | accept: ['u-shaped', 'u shaped', 'u-shape'] | chunks: ['bian_2025_arch_scaling::s07::c01']

**Drafter notes:** Kaplan s04c00 vs bian s07c01.

### GOLD CHUNK [kaplan_2020_scaling::s04::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.1 Summary**

Our key findings for Transformer language models are are as follows:

> 2Here we display predicted compute when using a sufficiently small batch size. See Figure 13 for comparison to the purely empirical data.

2

<!-- Start of picture text -->
C omput e Dataset Size  Parameters<br>PF-days, non-embedding tokens non-embedding<br>Test Loss<br><!-- End of picture text -->

**Figure 1** Language modeling performance improves smoothly as we increase the model size, datasetset size, and amount of compute<sup>2</sup> used for training. For optimal performance all three factors must be scaled up in tandem. Empirical performance has a power-law relationship with each individual factor when not bottlenecked by the other two.

**Performance depends strongly on scale, weakly on model shape:** Model performance depends most strongly on scale, which consists of three factors: the number of model parameters _N_ (excluding embeddings), the size of the dataset _D_ , and the amount of compute _C_ used for training. Within reasonable limits, performance depends very weakly on other architectural hyperparameters such as depth vs. width. (Section 3)

**Smooth power laws:** Performance has a power-law relationship with each of the three scale factors _N, D, C_ when not bottlenecked by the other two, with trends spanning more than six orders of magnitude (see Figure 1). We observe no signs of deviation from these trends on the upper end, though performance must flatten out eventually before reaching zero loss. (Section 3)

### GOLD CHUNK [bian_2025_arch_scaling::s07::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.3 A CONDITIONAL SCALING LAW

Figure 4: **Loss vs. hidden size.** (left) 80M model variants; (center) 145M model variants; <u>(rigrigght)</u> 297M model variants. Across model sizes, the relationship between training loss and _d_ model _/_ _~~√~~ N_ exhibits a consistent U-shaped curve when architectural factors such as GQA and the MLP-to-attention ratio are held fixed. The legend denotes the MLP-to-attention ratio _r_ = _r_ mlp _/_ attn for each model.

Figure 5: **Loss vs. MLP-to-attention ratio.** (left) 80M model variants; (center) 145M model variants; (right) 297M model variants. Across model sizes, the relationship between training loss and _r_ mlp _/_ attn exhibits a consistent U-shaped curve when architectural factors such as GQA and hidden size are held fixed. The legend denotes the hidden size _d_ = _d_ model for each model.

choices on training loss _L_ in a conditional manner, varying one factor at a time while keeping the others fixed.

**hidden size** _d_ **model.** We note that _d_ model generally scales linearly with<sup>_~~√~~_</sup> _N_ non-embed. Assuming squared attention weight matrices, the number of attention parameters _N_ attn can be expressed as

<!-- Start of picture text -->
1<br>4 d 2 model ∝ N attn =  N non-embed ×<br>r  + 1 ,<br><!-- End of picture text -->

---
## QUESTION post-036  [A / named_chain]
**Q:** How many training prompts were in InstructGPT's reward-model dataset, and what loss does the DPO paper write for fitting a Bradley-Terry reward model from preference pairs?

**Reference answer:** InstructGPT's RM dataset had 33k training prompts. DPO writes the reward model fit as a binary-classification negative log-likelihood of the logistic of the reward difference.

**Required facts (accepted phrases):**
- fact 0: RM dataset has 33k prompts  | accept: ['33k', '33,000'] | chunks: ['ouyang_2022_instructgpt::s05::c01']
- fact 1: Negative log-likelihood / binary classification loss  | accept: ['negative log-likelihood', 'negative log likelihood', 'binary classification', 'logistic', 'log sigmoid'] | chunks: ['rafailov_2023_dpo::s04::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [ouyang_2022_instructgpt::s05::c01]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **3 Methods and experimental details** > **3.2 Dataset**

- **User-based:** We had a number of use-cases stated in waitlist applications to the OpenAI API. We asked labelers to come up with prompts corresponding to these use cases.

From these prompts, we produce three different datasets used in our fine-tuning procedure: (1) our SFT dataset, with labeler demonstrations used to train our SFT models, (2) our RM dataset, with labeler rankings of model outputs used to train our RMs, and (3) our PPO dataset, without any human labels, which are used as inputs for RLHF fine-tuning. The SFT dataset contains about 13k training prompts (from the API and labeler-written), the RM dataset has 33k training prompts (from the API and labeler-written), and the PPO dataset has 31k training prompts (only from the API). More details on dataset sizes are provided in Table 6.

To give a sense of the composition of our dataset, in Table 1 we show the distribution of use-case categories for our API prompts (specifically the RM dataset) as labeled by our contractors. Most of the use-cases have are generative, rather than classification or QA. We also show some illustrative prompts (written by researchers to mimic the kinds of prompts submitted to InstructGPT models) in Table 2; more prompts submitted to InstructGPT models are shown in Appendix A.2.1, and prompts submitted to GPT-3 models are shown in Appendix A.2.2. We provide more details about our dataset in Appendix A.

### GOLD CHUNK [rafailov_2023_dpo::s04::c01]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **3 Preliminaries**

Assuming access to a static dataset of comparisons _D_ = � _x_<sup>(</sup><sup>_i_)</sup> _, yw_<sup>(</sup><sup>_i_)</sup><sup>_, y_</sup> _l_<sup>(</sup><sup>_i_)</sup> � _Ni_ =1<sup>sampled from</sup><sup>_p∗_, we</sup> can parametrize a reward model _rϕ_ ( _x, y_ ) and estimate the parameters via maximum likelihood. Framing the problem as a binary classification we have the negative log-likelihood loss:

<!-- Start of picture text -->
LR ( rϕ, D ) =  − E( x,yw,yl ) ∼D �log  σ ( rϕ ( x, yw )  − rϕ ( x, yl ))� (2)<br><!-- End of picture text -->

where _σ_ is the logistic function. In the context of LMs, the network _rϕ_ ( _x, y_ ) is often initialized from the SFT model _π_<sup>SFT</sup> ( _y | x_ ) with the addition of a linear layer on top of the final transformer layer that produces a single scalar prediction for the reward value [51]. To ensure a reward function with lower variance, prior works normalize the rewards, such that E _x,y∼D_ [ _rϕ_ ( _x, y_ )] = 0 for all _x_ .

**RL Fine-Tuning Phase** : During the RL phase, the learned reward function is used to provide feedback to the language model. Following prior works [17, 18], the optimization is formulated as

max _πθ_<sup>E</sup><sup>_x∼D,y∼πθ_(</sup><sup>_y|x_)</sup> � _rϕ_ ( _x, y_ )� _− β_ DKL� _πθ_ ( _y | x_ ) _|| π_ ref( _y | x_ )� _,_ (3)

3

---
## QUESTION cross-042  [A / named_chain]
**Q:** How many GB of KV cache can a single 2048-token OPT-13B request require per the vLLM paper, and what share of DeepSeek-V3.2's KV cache does DeepSeek-V4-Pro need at one-million-token context?

**Reference answer:** A single 2048-token OPT request can need up to 1.6 GB of KV cache. DeepSeek-V4-Pro needs only 10% of V3.2's KV cache at 1M tokens.

**Required facts (accepted phrases):**
- fact 0: 1.6 GB  | accept: ['1.6 gb', '1.6gb', '1.6'] | chunks: ['kwon_2023_pagedattention::s07::c00']
- fact 1: 10% of V3.2's KV cache  | accept: ['10%', 'ten percent', '10 percent'] | chunks: ['deepseek_2026_v4::s03::c04']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [kwon_2023_pagedattention::s07::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving**

Although fine-grained batching reduces the waste of computing and enables requests to be batched in a more flexible way, the number of requests that can be batched together is still constrained by GPU memory capacity, particularly the space allocated to store the KV cache. In other words, the serving system’s throughput is _memory-bound_ . Overcoming this memory-bound requires addressing the following challenges in the memory management:

**Large KV cache.** The KV Cache size grows quickly with the number of requests. As an example, for the 13B parameter OPT model [62], the KV cache of a single token demands 800 KB of space, calculated as 2 (key and value vectors) × 5120 (hidden state size) × 40 (number of layers) × 2 (bytes per FP16). Since OPT can generate sequences up to 2048 tokens, the memory required to store the KV cache of one request can be as much as 1.6 GB. Concurrent GPUs have memory capacities in the tens of GBs. Even if all available memory was allocated to KV cache, only a few tens of requests could be accommodated. Moreover, inefficient memory management can further decrease the batch size, as shown in Fig. 2. Additionally, given the current trends, the GPU’s computation speed grows faster than the memory capacity [17]. For example, from NVIDIA A100 to H100, The FLOPS increases by more than 2x, but the GPU memory stays at 80GB maximum. Therefore, we believe the memory will become an increasingly significant bottleneck.

### GOLD CHUNK [deepseek_2026_v4::s03::c04]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

By employing hybrid CSA and HCA, along with precision optimizations on computation and storage, DeepSeek-V4 series achieve significantly lower inference FLOPs and a substantially reduced KV cache size compared with DeepSeek-V3.2, especially in long-context settings. The right part of Figure 1 demonstrates the estimated single-token inference FLOPs and accumulated KV cache size of DeepSeek-V3.2 and DeepSeek-V4 series. In the scenario of 1M-token context, even DeepSeek-V4-Pro, which has a larger number of activated parameters, attains only 27% of the single-token FLOPs (measured in equivalent FP8 FLOPs) and 10% of the KV cache size relative to DeepSeek-V3.2. Furthermore, DeepSeek-V4-Flash, with its smaller number of activated parameters, pushes efficiency even further: in the 1M-token context setting, it achieves only 10% of the single-token FLOPs and 7% of the KV cache size compared with DeepSeek-V3.2. Additionally, for DeepSeek-V4 series, the routed expert parameters utilize FP4 precision. While the peak FLOPs for FP4 × FP8 operations are currently the same as FP8 × FP8 on existing hardware, they can theoretically be implemented to be 1/3 more efficient on future hardware, which will further enhance the efficiency of DeepSeek-V4 series.

---
## QUESTION cross-015  [A / distant_connection]
**Q:** Native Sparse Attention is designed around balancing which quantity so that theoretical computation savings turn into real speedups? And on Blackwell GPUs, which two non-matmul resources does FlashAttention-4 find now dominate attention execution time beyond tensor-core compute?

**Reference answer:** NSA uses an arithmetic-intensity-balanced algorithm design. FlashAttention-4 finds shared memory traffic and exponential operations dominate execution time on Blackwell, exceeding MMA compute by 25-60%.

**Required facts (accepted phrases):**
- fact 0: NSA balances arithmetic intensity  | accept: ['arithmetic intensity', 'arithmetic-intensity'] | chunks: ['deepseek_2025_nsa::s01::c00']
- fact 1: Shared memory traffic dominates  | accept: ['shared memory', 'smem'] | chunks: ['shah_2026_flashattention4::s02::c02']
- fact 2: Exponential operations dominate  | accept: ['exponential', 'exponential units', 'exponentials', 'exp'] | chunks: ['shah_2026_flashattention4::s02::c02']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2025_nsa::s01::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract**

Long-context modeling is crucial for next-generation language models, yet the high computational cost of standard attention mechanisms poses significant computational challenges. Sparse attention offers a promising direction for improving efficiency while maintaining model capabilities. We present NSA, a Natively trainable Sparse Attention mechanism that integrates algorithmic innovations with hardware-aligned optimizations to achieve efficient long-context modeling. NSA employs a dynamic hierarchical sparse strategy, combining coarse-grained token compression with fine-grained token selection to preserve both global context awareness and local precision. Our approach advances sparse attention design with two key innovations: (1) We achieve substantial speedups through arithmetic intensity-balanced algorithm design, with implementation optimizations for modern hardware. (2) We enable end-to-end training, reducing pretraining computation without sacrificing model performance. As shown in Figure 1, experiments show the model pretrained with NSA maintains or exceeds Full Attention models across general benchmarks, long-context tasks, and instruction-based reasoning. Meanwhile, NSA achieves substantial speedups over Full Attention on 64k-length sequences across decoding, forward propagation, and backward propagation, validating its efficiency throughout the model lifecycle.

### GOLD CHUNK [shah_2026_flashattention4::s02::c02]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **1 Introduction**

A critical trend in accelerator evolution is the asymmetric scaling of hardware units. Although Blackwell B200 doubles the tensor core throughput compared to Hopper H100 (2.25 PFLOPS vs. 1 PFLOPS for FP16/BF16), other functional units (shared memory bandwidth, exponential units, and integer/floating point ALUs) scale more slowly or remain unchanged. As a result, non-MMA resources emerge as bottlenecks. Our roofline analysis (Sections 3.1 and 3.2) reveals that for typical attention workloads on Blackwell, surprisingly, shared memory traffic and exponential operations now dominate execution time, exceeding MMA compute by 25-60%. Additionally, Blackwell introduces new architectural features: 256 KB of tensor memory (TMEM) per SM for storing intermediate tensor core results, 128 _×_ 128 MMA tiles (double the area of Hopper’s 64 _×_ 128), and fully asynchronous tensor core operations that write directly to TMEM. Simply porting existing attention algorithms to this new hardware either leaves significant performance on the table or is impossible due to lack of forward compatibility for Hopper MMA instructions.

To this end, we propose FlashAttention-4, which co-designs the algorithm and kernel implementation to address the shifting bottlenecks in modern GPU architectures. Rather than treating hardware as a uniform compute resource, we explicitly identify and mitigate bottlenecks in non-matmul units through algorithmic innovations:

1. **Redesigned pipeline for maximum overlap:** We develop new software pipelines for both forward and backward passes that exploit Blackwell’s fully asynchronous MMA operations and larger tile sizes to maximize overlap between tensor cores, softmax computation, and memory operations.

---
## QUESTION infra-022  [A / distant_connection]
**Q:** The architecture-scaling paper says certain architectural changes raise inference throughput by shrinking the KV cache. What cost does the smaller cache reduce, and how large is the KV cache of one token for a 13B OPT model in the paging paper?

**Reference answer:** A smaller KV cache lowers I/O cost during inference. In the paging paper one token of OPT-13B needs 800 KB (2 x 5120 x 40 layers x 2 bytes).

**Required facts (accepted phrases):**
- fact 0: Lowers I/O cost  | accept: ['i/o cost', 'io cost', 'memory traffic', 'i/o'] | chunks: ['bian_2025_arch_scaling::s06::c01']
- fact 1: 800 KB per token  | accept: ['800 kb', '800kb', '0.8 mb'] | chunks: ['kwon_2023_pagedattention::s07::c00']

**Drafter notes:** I/O reasoning in bian s06c01; byte count in kwon s07c00.

### GOLD CHUNK [bian_2025_arch_scaling::s06::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.2 INFERENCE EFFICIENCY

Figure 3 shows the ablation of varying hidden sizes _d_ model and mlp-to-attention _r_ mlp _/_ attn on the LLaMA-3.1-8B model variants. We observe that larger hidden size (or fewer attention heads) and higher mlp-to-attention ratios improve inference throughput. Similar trends are observed in the LLaMA-3.2-1B and 3B model variants (Appendix F). These gains arise in part because larger _d_ model and higher _r_ mlp _/_ attn reduce the total FLOPs, as detailed in the inference FLOPs analysis (Appendix K). In addition, these architectural choices shrink the KV cache, lowering I/O cost during inference and further improving throughput Adnan et al. (2024). Figure 11 in Appendix F presents the GQA ablation, confirming prior observations Ainslie et al. (2023) that increasing GQA consistently improves inference throughput. A comparable set of ablation experiments on Qwen3 models, also reported in Appendix F, further corroborates these findings.

### GOLD CHUNK [kwon_2023_pagedattention::s07::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving**

Although fine-grained batching reduces the waste of computing and enables requests to be batched in a more flexible way, the number of requests that can be batched together is still constrained by GPU memory capacity, particularly the space allocated to store the KV cache. In other words, the serving system’s throughput is _memory-bound_ . Overcoming this memory-bound requires addressing the following challenges in the memory management:

**Large KV cache.** The KV Cache size grows quickly with the number of requests. As an example, for the 13B parameter OPT model [62], the KV cache of a single token demands 800 KB of space, calculated as 2 (key and value vectors) × 5120 (hidden state size) × 40 (number of layers) × 2 (bytes per FP16). Since OPT can generate sequences up to 2048 tokens, the memory required to store the KV cache of one request can be as much as 1.6 GB. Concurrent GPUs have memory capacities in the tens of GBs. Even if all available memory was allocated to KV cache, only a few tens of requests could be accommodated. Moreover, inefficient memory management can further decrease the batch size, as shown in Fig. 2. Additionally, given the current trends, the GPU’s computation speed grows faster than the memory capacity [17]. For example, from NVIDIA A100 to H100, The FLOPS increases by more than 2x, but the GPU memory stays at 80GB maximum. Therefore, we believe the memory will become an increasingly significant bottleneck.

---
## QUESTION cross-029  [A / distant_connection]
**Q:** After pre-training, DeepSeek-V4's RL stage uses a particular group-based algorithm. Which algorithm is it, and which earlier algorithm, widely used in the RL stage of InstructGPT-style pipelines, was it proposed to simplify?

**Reference answer:** DeepSeek-V4 applies GRPO in its RL stage; GRPO was proposed to simplify and reduce the resource cost of PPO (proximal policy optimization).

**Required facts (accepted phrases):**
- fact 0: Algorithm is GRPO  | accept: ['grpo', 'group relative policy optimization'] | chunks: ['deepseek_2026_v4::s03::c05']
- fact 1: Simplifies PPO  | accept: ['ppo', 'proximal policy optimization'] | chunks: ['deepseek_2025_r1::s04::c00', 'ouyang_2022_instructgpt::s02::c03']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2026_v4::s03::c05]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

During pre-training, we train DeepSeek-V4-Flash on 32T tokens and DeepSeek-V4-Pro on 33T tokens, respectively. After pre-training, these two models can natively and efficiently support 1M-length contexts. In our internal evaluations, DeepSeek-V4-Flash-Base already surpasses DeepSeek-V3.2-Base across a majority of benchmarks with its more parameter-efficient design. DeepSeek-V4-Pro-Base further extends this advantage to set a new performance standard among DeepSeek foundation models, achieving comprehensive superiority across reasoning, coding, long-context, and world knowledge tasks.

The post-training pipeline of DeepSeek-V4 series features a two-stage paradigm: the independent cultivation of domain-specific experts, followed by unified model consolidation via on-policy distillation (Gu et al., 2024; Lu and Lab, 2025). Initially, for each target domain — such as mathematics, coding, agent, and instruction following — a separate expert model is trained independently. The base model first undergoes Supervised Fine-Tuning (SFT) on high-quality, domain-specific data to establish foundational capabilities. Subsequently, Reinforcement Learning (RL) is applied using Group Relative Policy Optimization (GRPO) (DeepSeek-AI, 2025), which further optimizes the model for domain-aligned behaviors guided by reward models tailored to specific success criteria. This phase yields a diverse set of specialized experts, each excelling in its respective field. Finally, to integrate these distinct proficiencies, a single unified model is trained through on-policy distillation, wherein the unified model acts as the student learning to optimize the reverse KL loss with teacher models.

### GOLD CHUNK [deepseek_2025_r1::s04::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

GRPO (Shao et al., 2024) is the reinforcement learning algorithm that we adopt to train DeepSeekR1-Zero and DeepSeek-R1. It was originally proposed to simplify the training process and reduce the resource consumption of Proximal Policy Optimization (PPO) (Schulman et al., 2017), which is widely used in the RL stage of LLMs (Ouyang et al., 2022).

2

For each question _𝑞_ , GRPO samples a group of outputs { _𝑜_ 1, _𝑜_ 2, · · · , _𝑜𝐺_ } from the old policy _𝜋𝜃𝑜𝑙𝑑_ and then optimizes the policy model _𝜋𝜃_ by maximizing the following objective:

<!-- Start of picture text -->
J 𝐺𝑅𝑃𝑂 ( 𝜃 ) =  E [ 𝑞 ∼ 𝑃 ( 𝑄 ), { 𝑜𝑖 } 𝐺 𝑖 =1 ∼ 𝜋𝜃𝑜𝑙𝑑 ( 𝑂 | 𝑞 )]<br>𝐺<br>1 (1)<br>𝐺 ∑︁ 𝑖 =1 �min � 𝜋𝜋𝜃𝜃𝑜𝑙𝑑 (( 𝑜𝑜𝑖 | 𝑖𝑞 | 𝑞 )) 𝐴𝑖 , clip � 𝜋𝜋𝜃𝜃𝑜𝑙𝑑 (( 𝑜𝑜𝑖 | 𝑖𝑞 | 𝑞 )) , 1 − 𝜀 , 1 +  𝜀 � 𝐴𝑖 � − 𝛽 D 𝐾𝐿 � 𝜋𝜃 || 𝜋𝑟𝑒𝑓 � � ,<br><!-- End of picture text -->

<!-- Start of picture text -->
𝜋𝑟𝑒𝑓 ( 𝑜𝑖 | 𝑞 ) 𝜋𝑟𝑒𝑓 ( 𝑜𝑖 | 𝑞 )<br>D 𝐾𝐿 � 𝜋𝜃 || 𝜋𝑟𝑒𝑓 � = 𝜋𝜃 ( 𝑜𝑖 | 𝑞 ) − log 𝜋𝜃 ( 𝑜𝑖 | 𝑞 ) − 1, (2)<br><!-- End of picture text -->

where _𝜋𝑟𝑒𝑓_ is a reference policy, _𝜀_ and _𝛽_ are hyper-parameters, and _𝐴𝑖_ is the advantage, computed using a group of rewards { _𝑟_ 1, _𝑟_ 2, _. . ._ , _𝑟𝐺_ } corresponding to the outputs within each group:

<!-- Start of picture text -->
𝐴𝑖 = 𝑟𝑖 − m 𝑒𝑎𝑛 ({ 𝑟 1,  𝑟 2, · · · ,  𝑟𝐺 }) . (3)<br>s 𝑡𝑑 ({ 𝑟 1,  𝑟 2, · · · ,  𝑟𝐺 })<br><!-- End of picture text -->

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c03]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

3Specifically, we train on prompts submitted to earlier versions of the InstructGPT models on the OpenAI API Playground, which were trained only using demonstration data. We filter out prompts containing PII.

2

Figure 2: A diagram illustrating the three steps of our method: (1) supervised fine-tuning (SFT), (2) reward model (RM) training, and (3) reinforcement learning via proximal policy optimization (PPO) on this reward model. Blue arrows indicate that this data is used to train one of our models. In Step 2, boxes A-D are samples from our models that get ranked by labelers. See Section 3 for more details on our method.

sizes (1.3B, 6B, and 175B parameters), and all of our models use the GPT-3 architecture. Our main findings are as follows:

**Labelers significantly prefer InstructGPT outputs over outputs from GPT-3.** On our test set, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having over 100x fewer parameters. These models have the same architecture, and differ only by the fact that InstructGPT is fine-tuned on our human data. This result holds true even when we add a few-shot prompt to GPT-3 to make it better at following instructions. Outputs from our 175B InstructGPT are preferred to 175B GPT-3 outputs 85 _±_ 3% of the time, and preferred 71 _±_ 4% of the time to few-shot 175B GPT-3. InstructGPT models also generate more appropriate outputs according to our labelers, and more reliably follow explicit constraints in the instruction.

---
## QUESTION infra-060  [B / single_fact]
**Q:** In AWQ's scaling analysis of OPT-6.7B, what WikiText perplexity is reached when the 1% salient channels are scaled by the best factor?

**Reference answer:** 11.92.

**Required facts (accepted phrases):**
- fact 0: 11.92  | accept: ['11.92', '11.92 ppl'] | chunks: ['lin_2023_awq::s07::c01']

**Drafter notes:** single chunk; Table 2 caption

### GOLD CHUNK [lin_2023_awq::s07::c01]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **3 AWQ: ACTIVATION-AWARE WEIGHT QUANTIZATION** > **Analyzing the quantization error.**

**Table 2.** Statistics when multiplying the 1% salient channels by _s >_ 1. Scaling up the salient channels significantly improves the perplexity (23.54 to 11.92). As _s_ goes larger, the percentage of changed ∆ increases, and the error reduction rate for salient channels also increases. However, the best perplexity is achieved at _s_ = 2, since further increasing _s_ will increase the quantization error for _non-salient_ channels.

|**OPT (PPL**_↓_)|1.3B|2.7B|6.7B|13B|30B|
|---|---|---|---|---|---|
|FP16|14.62|12.47|10.86|10.13|9.56|
|RTN|119.47|298.00|23.54|46.04|18.80|
|1% FP16|16.91|13.69|**11.39**|**10.43**|9.85|
|_s_= 2|18.63|14.94|11.92|10.80|10.32|
|AWQ|**16.32**|**13.58**|**11.39**|10.56|**9.77**|

**Table 3.** AWQ protects salient weights and reduces quantization error by using a scaling-based method. It consistently outperforms Round-to-nearest quantization (RTN) and achieves comparable performance as mixed-precision (1% FP16) while being more hardware-friendly. We use 3-bit quantization with group size 128.

---
## QUESTION neg-057  [C / out_of_corpus]
**Q:** How does Transformer-XL use segment-level recurrence and relative positional encoding?

**Reference answer:** Transformer-XL is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: Transformer-XL; zero hits.

---
## QUESTION infra-061  [B / single_fact]
**Q:** For FP8 WGMMA on Hopper, which operand memory layout is the only one supported in shared memory?

**Reference answer:** k-major.

**Required facts (accepted phrases):**
- fact 0: k-major  | accept: ['k-major', 'k major'] | chunks: ['shah_2024_flashattention3::s04::c02']

**Drafter notes:** single chunk

### GOLD CHUNK [shah_2024_flashattention3::s04::c02]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **2 Background: Multi-Head Attention and GPU Characteristics** > **2.2 GPU hardware characteristics and execution model**

However, correctly invoking FP8 WGMMA entails understanding the layout constraints on its operands. Given a GEMM call to multiply _𝐴_ × _𝐵_<sup>⊤</sup> for an _𝑀_ × _𝐾_ -matrix _𝐴_ and an _𝑁_ × _𝐾_ -matrix _𝐵_ , we say that the _𝐴_ or _𝐵_ operand is _mn-major_ if it is contiguous in the outer _𝑀_ or _𝑁_ dimension, and _k-major_ if is instead contiguous in the inner _𝐾_ -dimension. Then for FP16 WGMMA, both mn-major and k-major input operands are accepted for operands in SMEM, but for FP8 WGMMA, only the k-major format is supported. Moreover, in situations such as attention where one wants to fuse back-to-back GEMMs in a single kernel, clashing FP32 accumulator and FP8 operand layouts pose an obstacle to invoking dependent FP8 WGMMAs.

In the context of attention, these layout restrictions entail certain modifications to the design of an FP8 algorithm, which we describe in §3.3.

---
## QUESTION neg-054  [C / out_of_corpus]
**Q:** How does Mixture-of-Depths route only a subset of tokens through each transformer block?

**Reference answer:** Mixture-of-Depths is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: Mixture-of-Depths; zero hits.

---
## QUESTION post-024  [A / distant_connection]
**Q:** DPO rewrites the reward as beta times a log ratio plus a normalizing term, and OAPL writes beta times a log ratio of optimal to sampling policy as reward minus a related quantity. What quantity does OAPL subtract, and what term does DPO's Bradley-Terry comparison cancel?

**Reference answer:** OAPL subtracts the optimal value function V*(x). In DPO the intractable partition function Z(x) cancels because Bradley-Terry only depends on a reward difference.

**Required facts (accepted phrases):**
- fact 0: OAPL subtracts the optimal value function  | accept: ['optimal value function', 'value function', 'v*'] | chunks: ['oapl_2026_offpolicy_rlvr::s05::c01']
- fact 1: DPO cancels the partition function  | accept: ['partition function', 'z(x)', 'log z'] | chunks: ['rafailov_2023_dpo::s05::c01']

**Drafter notes:** Parallel closed-form reparameterizations from two papers.

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s05::c01]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.1 Off-policy Loss Function**

Rearranging terms, we can express the relationship between _π_<sup>_⋆_</sup> and _V_<sup>_⋆_</sup> as follows:

<!-- Start of picture text -->
β  ln π⋆ ( y|x ) , ∀x, y.<br>π vllm( y|x ) =  r � ( x, y )  − �� V ⋆ ( x � )<br>optimal advantage  A ⋆<br><!-- End of picture text -->

Crucially, the expectation defining _V_<sup>_⋆_</sup> is taken under the sampling policy _π_ vllm, not _π_<sup>_⋆_</sup> . Thus, given _x_ and a group of _G_ rollouts _{y_ 1 _, . . . , yG}_ sampled from _π_ vllm( _·|x_ ), Brantley et al. (2025) proposes estimating _V_<sup>_⋆_</sup> by:

<!-- Start of picture text -->
G<br>V ˆ ⋆ ( x ) =  β  ln G 1 � exp( r ( x, yi ) /β ) . (2)<br>i =1<br><!-- End of picture text -->

The estimator _V_<sup>ˆ</sup><sup>_⋆_</sup> can be accurate under mild assumptions of the sampling distribution _π_ vllm. In particular, for a binary reward, if _π_ vllm has a non-zero probability of solving _x_ , then _V_<sup>ˆ</sup><sup>_⋆_</sup> ( _x_ ) converges to _V_<sup>_⋆_</sup> ( _x_ ) as _G_ increases (Brantley et al., 2025; Zhou et al., 2025). The role of _β_ here is _smoothing_ : when _β →_ 0, we have _V_<sup>ˆ</sup><sup>_⋆_</sup> ( _x_ ) = max _i r_ ( _x, yi_ ), and when _β →∞_ , _V_<sup>ˆ</sup><sup>_⋆_</sup> ( _x_ ) =<sup>�</sup> _i_<sup>_r_(</sup><sup>_x, yi_)</sup><sup>_/G_becomes the average which is an unbiased estimate of the average reward of the</sup> current inference policy _π_ vllm.

Given _V_<sup>ˆ</sup><sup>_⋆_</sup> , we can estimate the optimal advantage _A_<sup>_⋆_</sup> ( _x, y_ ) as _r_ ( _x, y_ ) _− V_<sup>ˆ</sup><sup>_⋆_</sup> ( _x_ ). We adopt the _A_<sup>_⋆_</sup> PO objective from Brantley et al. (2025) and define the following policy optimization objective:

### GOLD CHUNK [rafailov_2023_dpo::s05::c01]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **4 Direct Preference Optimization**

where _Z_ ( _x_ ) =<sup>�</sup> _y_<sup>_π_ref(</sup><sup>_y|x_) exp</sup> � _β_ <u>1</u><sup>_r_(</sup><sup>_x, y_)</sup> � is the partition function. See Appendix A.1 for a complete derivation. Even if we use the MLE estimate _rϕ_ of the ground-truth reward function _r_<sup>_∗_</sup> , it is still expensive to estimate the partition function _Z_ ( _x_ ) [19, 15], which makes this representation hard to utilize in practice. However, we can rearrange Eq. 4 to express the reward function in terms of its corresponding optimal policy _πr_ , the reference policy _π_ ref, and the unknown partition function _Z_ ( _·_ ). Specifically, we first take the logarithm of both sides of Eq. 4 and then with some algebra we obtain:

<!-- Start of picture text -->
r ( x, y ) =  β  log πr ( y | x ) (5)<br>π ref( y | x ) +  β  log  Z ( x ) .<br><!-- End of picture text -->

We can apply this reparameterization to the ground-truth reward _r_<sup>_∗_</sup> and corresponding optimal model _π_<sup>_∗_</sup> . Fortunately, the Bradley-Terry model depends only on the difference of rewards between two completions, i.e., _p_<sup>_∗_</sup> ( _y_ 1 _≻ y_ 2 _| x_ ) = _σ_ ( _r_<sup>_∗_</sup> ( _x, y_ 1) _− r_<sup>_∗_</sup> ( _x, y_ 2)). Substituting the reparameterization in Eq. 5 for _r_<sup>_∗_</sup> ( _x, y_ ) into the preference model Eq. 1, the partition function cancels, and we can express the human preference probability in terms of only the optimal policy _π_<sup>_∗_</sup> and reference policy _π_ ref. Thus, the optimal RLHF policy _π_<sup>_∗_</sup> under the Bradley-Terry model satisfies the preference model:

---
## QUESTION cross-049  [A / hidden_target]
**Q:** Which attention kernel does YaRN say its low-footprint scaling stays compatible with, and which later Hopper-targeted successor of that kernel (35% H100 utilisation for the older one) reaches up to 740 TFLOPs/s in FP16? Name both.

**Reference answer:** YaRN is compatible with FlashAttention-2; FlashAttention-3 reaches up to 740 TFLOPs/s on H100 versus FlashAttention-2's 35% utilisation.

**Required facts (accepted phrases):**
- fact 0: Kernel is FlashAttention-2  | accept: ['flashattention-2', 'flash attention 2', 'flashattention 2', 'fa2'] | chunks: ['peng_2023_yarn::s08::c01', 'shah_2024_flashattention3::s01::c00']
- fact 1: Successor is FlashAttention-3  | accept: ['flashattention-3', 'flash attention 3', 'flashattention 3', 'fa3'] | chunks: ['shah_2024_flashattention3::s01::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [peng_2023_yarn::s08::c01]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.3 YARN

The equation above is found by fitting ~~�~~ 1 _/t_ at the lowest perplexity against the scale extension by various factors _s_ using the "NTK-by-parts" method (Section 3.2) on LLaMA 7b, 13b, 33b and 65b models without fine-tuning. We note that the same values of _t_ also apply fairly well to Llama 2 models (7b, 13b and 70b). It suggests that the property of increased entropy and the temperature constant _t_ may have certain degree of "universality" and may be generalizable across some models and training data. The YaRN method combines all our findings and surpasses all previous methods in both fine-tuned and non-fine-tuned scenarios. Thanks to its low footprint, YaRN allows for direct compatibility with libraries that modify the attention mechanism such as Flash Attention 2 (Dao, 2023).

### GOLD CHUNK [shah_2024_flashattention3::s01::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. FlashAttention elaborated an approach to speed up attention on GPUs through minimizing memory reads/writes. However, it has yet to take advantage of new capabilities present in recent hardware, with FlashAttention-2 achieving only 35% utilization on the H100 GPU. We develop three main techniques to speed up attention on Hopper GPUs: exploiting asynchrony of the Tensor Cores and TMA to (1) overlap overall computation and data movement via warp-specialization and (2) interleave block-wise matmul and softmax operations, and (3) block quantization and incoherent processing that leverages hardware support for FP8 low-precision. We demonstrate that our method, FlashAttention-3, achieves speedup on H100 GPUs by 1.5-2.0× with FP16 reaching up to 740 TFLOPs/s (75% utilization), and with FP8 reaching close to 1.2 PFLOPs/s. We validate that FP8 FlashAttention-3 achieves 2.6× lower numerical error than a baseline FP8 attention.

---
## QUESTION arch-029  [A / distant_connection]
**Q:** What property do V4's hash-routed early MoE layers share with Engram's retrieval, and what does that property let Engram do with a huge embedding table at inference time?

**Reference answer:** Both depend only on the input token IDs, not on runtime hidden states, so indices are known ahead of the forward pass. Engram can therefore asynchronously prefetch embeddings from host memory and overlap transfer with computation.

**Required facts (accepted phrases):**
- fact 0: indices depend only on input token IDs  | accept: ['token id', 'token ids', 'input token ids'] | chunks: ['deepseek_2026_v4::s06::c00', 'deepseek_2026_engram::s07::c00']
- fact 1: prefetch from host memory  | accept: ['prefetch', 'prefetching', 'host memory'] | chunks: ['deepseek_2026_engram::s07::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2026_v4::s06::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **2. Architecture** > **2.1. Designs Inherited from DeepSeek-V3**

**Mixture-of-Experts.** As previous DeepSeek-series models (DeepSeek-AI, 2024; DeepSeek-AI, 2024), DeepSeek-V4 series also adopt the DeepSeekMoE paradigm (Dai et al., 2024) for FeedForward Networks (FFNs), which sets fine-grained routed experts and shared experts. Different from DeepSeek-V3, we change the activation function that computes the affinity scores from Sigmoid(·) into Sqrt(Softplus(·)). For load balancing, we also employ the auxiliary-loss-free strategy (DeepSeek-AI, 2024; Wang et al., 2024a), augmented by a slight sequence-wise balance loss that prevents extreme imbalance within individual sequences. For DeepSeek-V4, we remove the constraint on the number of routing target nodes, and carefully redesign the parallelism strategy to maintain training efficiency. Furthermore, compared with DeepSeek-V3, we replace the dense FFN layers in the initial several Transformer blocks with MoE layers that employ Hash routing (Roller et al., 2021). The Hash routing strategy determines the target experts of each token according to a predefined hash function with regard to the input token ID.

**Multi-Token Prediction.** As DeepSeek-V3, DeepSeek-V4 series also set MTP modules and objectives. Given that the MTP strategy has been validated in DeepSeek-V3, we adopt the same strategy for DeepSeek-V4 series without modification.

### GOLD CHUNK [deepseek_2026_engram::s07::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.5. System Efficiency: Decoupling Compute and Memory**

Scaling model parameters is often constrained by the limited capacity of GPU high-bandwidth memory (HBM). However, unlike MoE which relies on runtime hidden states for dynamic routing, Engram employs a deterministic retrieval mechanism based solely on input token IDs, naturally decoupling parameter storage from computation. This predictability facilitates specialized optimization strategies for both training and inference, as illustrated in Figure 2.

During training, to accommodate large-scale embedding tables, we employ standard model parallelism by sharding the tables across available GPUs. An All-to-All communication primitive is used to gather active rows in the forward pass and dispatch gradients in the backward pass, enabling the total memory capacity to scale linearly with the number of accelerators.

During inference, this deterministic nature enables a prefetch-and-overlap strategy. Since memory indices are known prior to the forward pass, the system can asynchronously retrieve embeddings from abundant host memory via PCIe. To effectively mask communication latency, the Engram module is placed at specific layers within the backbone, leveraging the computation of preceding layers as a buffer to prevent GPU stalls. This necessitates a hardware-algorithm codesign strategy: while placing Engram deeper extends the compute window available for hiding latency, our ablation in Section 6.2 shows that modeling performance favors early intervention to offload local pattern reconstruction. Therefore, the optimal placement must simultaneously satisfy both modeling and system latency constraints.

---
## QUESTION neg-052  [C / out_of_corpus]
**Q:** How does the RG-LRU recurrent layer in Griffin mix with local attention?

**Reference answer:** Griffin is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: Griffin, RG-LRU; zero hits.

---
## QUESTION post-040  [A / named_chain]
**Q:** How many outputs per question did DeepSeek-R1-Zero sample, and by what factor did OAPL cut training generations relative to DeepCoder?

**Reference answer:** R1-Zero sampled 16 outputs per question. OAPL used roughly one third (3x fewer) of DeepCoder's generations.

**Required facts (accepted phrases):**
- fact 0: 16 outputs per question  | accept: ['16', '16 outputs', 'sixteen'] | chunks: ['deepseek_2025_r1::s04::c01']
- fact 1: About one third the generations  | accept: ['one third', 'a third', '3x', 'three times fewer', '3x fewer'] | chunks: ['oapl_2026_offpolicy_rlvr::s02::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s02::c01]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction** > **Are on-policy algorithms necessary for RL post-training? Can we develop simple and scalable off-policy RL algorithms?**

Empirically, we find that OAPL can outperform a GRPO-based baseline on three math competition benchmarks (AIME 25, HMMT 25 Feb and Nov, BRUMO 25) across multiple Pass@k metrics<sup>1</sup> (see Figure 1). On LiveCodeBench v5, across various Pass@k metrics, our approach can match or outperform DeepCoder (Luo et al., 2025a), which is trained via GRPO with additional heuristics including clip-high, overlong filtering, etc, while using approximately **one third the number of generations for training** . Notably, in our code generation experiments, the policy lag (off-policyness) can be as large as 400 gradient updates without the need for any importance sampling. We also observe that OAPL does not just perform base model distribution sharpening. OAPL does not cause entropy collapse and stably improves the Pass@k test-time scaling metrics for k ranging from 1 to 256. Overall, we demonstrate that being on-policy is not necessary and embracing off-policy learning can result in stable, effective, and efficient training for reasoning LLMs.

---
## QUESTION cross-043  [A / named_chain]
**Q:** Which throughput boost did the optimised architectures of Bian et al. achieve over LLaMA-3.2, and what maximum generation throughput multiple did DeepSeek-V2 report over DeepSeek 67B?

**Reference answer:** Bian et al.'s optimised architectures achieve 42% greater inference throughput than LLaMA-3.2; DeepSeek-V2 boosts maximum generation throughput to 5.76 times that of DeepSeek 67B.

**Required facts (accepted phrases):**
- fact 0: 42% greater throughput  | accept: ['42%', '42 percent'] | chunks: ['bian_2025_arch_scaling::s02::c00']
- fact 1: 5.76 times  | accept: ['5.76', '5.76x', '5.76 times'] | chunks: ['deepseek_2024_v2::s01::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [bian_2025_arch_scaling::s02::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > ABSTRACT

Scaling the number of parameters and the size of training data has proven to be an effective strategy for improving large language model (LLM) performance. Yet, as these models grow increasingly powerful and widely deployed, the cost of inference has become a pressing concern. Despite its importance, the tradeoff between model accuracy and inference efficiency remains underexplored. In this work, we examine how key architectural factors, hidden size, the allocation of parameters between MLP and attention (mlp-to-attention ratio), and groupedquery attention (GQA), influence both inference cost and accuracy. We introduce a conditional scaling law that augments the Chinchilla framework with architectural information, along with a search framework for identifying architectures that are simultaneously inference-efficient and accurate. To validate our approach, we train more than 200 models spanning 80M to 3B parameters and 8B to 100B training tokens, and fit the proposed conditional scaling law. Our results show that the conditional scaling law reliably predicts optimal architectural choices and that the resulting models outperform existing open-source baselines. Under the same training budget, optimized architectures achieve up to 2.1% higher accuracy and 42% greater inference throughput compared to LLaMA-3.2.

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION cross-048  [A / distant_connection]
**Q:** FlashAttention-3's introduction notes that Blackwell adds a lower-precision float format beyond FP8. Which format is that, and what training technique does DeepSeek-V4 apply to it?

**Reference answer:** Blackwell adds FP4. DeepSeek-V4 uses FP4 quantization-aware training.

**Required facts (accepted phrases):**
- fact 0: Format is FP4  | accept: ['fp4', '4-bit float'] | chunks: ['shah_2024_flashattention3::s02::c02']
- fact 1: Technique is quantization-aware training  | accept: ['quantization-aware training', 'qat', 'quantization aware training'] | chunks: ['deepseek_2026_v4::s02::c02']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [shah_2024_flashattention3::s02::c02]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **1 Introduction**

More fundamentally, FlashAttention-2’s algorithm adheres to a simplified synchronous model and makes no explicit use of asynchrony and low-precision in its design. Asynchrony is a result of hardware specialization to accelerate the most important operations in a ML workload: specific hardware units performing matrix multiplication (Tensor Cores) or memory loading (Tensor Memory Accelerator – TMA), separate from the rest of the CUDA cores performing logic, integer, and floating point computation. Low precision such as FP8 in Hopper and FP4 in Blackwell, continuing the trend of FP16 (Pascal in 2017) and BF16 (Ampere in 2020), is a proven technique to get double or quadruple throughput for the same power and chip area. We review the capabilities afforded by Hopper in these directions in §2.2. The technical challenge is to redesign FlashAttention-2 to make use of these hardware features: asynchrony requires overlapping computation between matmul and softmax even though one depends on the output of the other, and low-precision requires care to minimize quantization error, especially in the case of outlier features in LLMs [20, 54].

To this end, we propose FlashAttention-3, which contributes and synthesizes three new ideas to further improve performance on newer GPU architectures:<sup>1</sup>

1. **Producer-Consumer asynchrony:** We define a warp-specialized software pipelining scheme that exploits the asynchronous execution of data movement and Tensor Cores by splitting producers and consumers of data into separate warps, thereby extending the algorithm’s ability to hide memory and instruction issue latencies.

### GOLD CHUNK [deepseek_2026_v4::s02::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **Contents**

|**5**|**Post**|**-Traini**|**ng**|**28**|
|---|---|---|---|---|
||5.1|Post-T|raining Pipeline<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>28|
|||5.1.1|Specialist Training<br>. . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>28|
|||5.1.2|On-Policy Distillation<br>. . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>32|
||5.2|Post-T|raining Infrastructures<br>. . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>33|
|||5.2.1|FP4 Quantization-Aware Training<br>. . . . . . . . . . . . . . . . . .|. . . . .<br>33|
|||5.2.2|Efficient Teacher Scheduling for Full-Vocabulary OPD<br>. . . . . .|. . . . .<br>34|
|||5.2.3|Preemptible and Fault-Tolerant Rollout Service<br>. . . . . . . . . .|. . . . .<br>34|
|||5.2.4|Scaling RL Framework for Million-Token Context . . . . . . . . .|. . . . .<br>35|
|||5.2.5|Sandbox Infrastructure for Agentic AI . . . . . . . . . . . . . . . .|. . . . .<br>35|
||5.3|Stand|ard Benchmark Evaluation<br>. . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>36|
|||5.3.1|Evaluation Setup . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>36|
|||5.3.2|Evaluation Results . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>37|
||5.4|Perfor|mance on Real-World Tasks<br>. . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>41|
|||5.4.1|Chinese Writing . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>41|
|||5.4.2|Search<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>42|
|||5.4.3|White-Collar Task . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>42|
|||5.4.4|Code Agent . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>44|
|**6**|**Con**|**clusion**|**, Limitations, and Future Directions**|**44**|
|**A **|**Aut**|**hor Lis**|**t and Acknowledgment**|**54**|
||A.1|Autho|r List . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>54|
||A.2|Ackno|wledgment . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>55|
|**B**|**Eval**|**uation**|**Details**|**55**|

---
## QUESTION post-051  [A / named_chain]
**Q:** What are the recommended NTK-by-parts boundary values for Llama models in YaRN, and what was Llama-3-8B's original context window in ProLong?

**Reference answer:** YaRN found alpha = 1 and beta = 32 work well for Llama. Llama-3-8B originally had an 8K context window.

**Required facts (accepted phrases):**
- fact 0: Boundary values 1 and 32  | accept: ['1 and 32', 'beta = 32', '32', 'alpha = 1'] | chunks: ['peng_2023_yarn::s07::c02']
- fact 1: Original window 8K  | accept: ['8k', '8,192', '8192'] | chunks: ['gao_2024_prolong::s04::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [peng_2023_yarn::s07::c02]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.2 LOSS OF RELATIVE LOCAL DISTANCES - "NTK-BY-PARTS" INTERPOLATION

In order to define the boundary of the different interpolation strategies as above, we introduce two extra parameters _α, β_ . All hidden dimensions _d_ where _r_ ( _d_ ) _< α_ are those where we linearly interpolate by a scale _s_ (exactly like PI, avoiding any extrapolation), and the _d_ where _r_ ( _d_ ) _> β_ are those where we do not interpolate at all. Define the ramp function _γ_ to be

<!-- Start of picture text -->
0 , if  r < α<br>1 , if  r > β<br>γ ( r ) = (11)<br> r − α otherwise .<br> β − α ,<br><!-- End of picture text -->

With the help of the ramp function, the "NTK-by-parts" method can be described as follows.

**Definition 1** _The "NTK-by-parts" interpolation is a modification of RoPE using Eq. 7 with the following functions_<sup>‡</sup> _._

<!-- Start of picture text -->
g ( m ) =  m (12)<br><!-- End of picture text -->

<!-- Start of picture text -->
h ( θd ) = �1  − γ � r ( d )� � θsd +  γ � r ( d )� θd. (13)<br><!-- End of picture text -->

The values of _α_ and _β_ should be tuned on a case-by-case basis. For example, we have found experimentally that for the Llama family of models, good values for _α_ and _β_ are _α_ = 1 and _β_ = 32.

Using the techniques described in this section, a variant of the resulting method was released under the name "NTK-by-parts" interpolation (bloc97, 2023b). This improved method performs better than the previous PI (Chen et al., 2023) and "NTK-aware" 3.1 interpolation methods, both with non-fine-tuned models and with fine-tuned models, as shown in (bloc97, 2023b) and Section 4.2.

### GOLD CHUNK [gao_2024_prolong::s04::c01]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **1 Introduction**

We first establish a reliable evaluation protocol to provide a meaningful signal for model development. Most existing works rely on either perplexity or NIAH for ablating training recipes. We demonstrate that neither is robust for guiding the development and opt for a broad range of downstream applications, such as retrieval-augmented generation (RAG), long-document summarization, and many-shot in-context learning (ICL). Importantly, we also conduct our evaluations after performing SFT, even for all our ablation runs on continued pre-training. We observe that, on some long-context tasks, performance gains only emerge after SFT, which means that best design choices can differ before and after SFT. We also check if the base model’s short-context performance is preserved.

Guided by our evaluation protocol, we run comprehensive experiments with Llama-38B (8K original context window; Dubey et al., 2024) to study each component of long-context continued training, including data mixture, data and length scaling, supervised fine-tuning, and many other design choices such as cross-document attention masking and position extrapolation. Many of our findings are surprising or contradictory to existing claims, for example, (1) training only on long data hurts long-context performance, (2) training on longer sequences than the evaluation length helps, and (3) SFT on only short instruction data is sufficient for good long-context performance. We outline our main takeaways and the structure of the paper in the takeaway box at the beginning of this section.

---
## QUESTION post-011  [A / hidden_target]
**Q:** Which method defines its reward implicitly as beta times a policy-to-reference log ratio, and as beta grows without bound what does OAPL's value estimate converge to?

**Reference answer:** The method is DPO. As beta goes to infinity, OAPL's value estimate becomes the average (mean) reward of the current inference policy.

**Required facts (accepted phrases):**
- fact 0: Method is DPO  | accept: ['dpo', 'direct preference optimization'] | chunks: ['rafailov_2023_dpo::s05::c00']
- fact 1: Estimate becomes average reward  | accept: ['average reward', 'mean reward', 'average', 'mean'] | chunks: ['oapl_2026_offpolicy_rlvr::s05::c01']

**Drafter notes:** DPO chunk lacks OAPL's beta limit; OAPL chunk lacks DPO.

### GOLD CHUNK [rafailov_2023_dpo::s05::c00]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **4 Direct Preference Optimization**

Motivated by the challenges of applying reinforcement learning algorithms on large-scale problems such as fine-tuning language models, our goal is to derive a simple approach for policy optimization using preferences directly. Unlike prior RLHF methods, which learn a reward and then optimize it via RL, our approach leverages a particular choice of reward model parameterization that enables extraction of its optimal policy in closed form, without an RL training loop. As we will describe next in detail, our key insight is to leverage an analytical mapping from reward functions to optimal policies, which enables us to transform a loss function over reward functions into a loss function over policies. This change-of-variables approach avoids fitting an explicit, standalone reward model, while still optimizing under existing models of human preferences, such as the Bradley-Terry model. In essence, the policy network represents both the language model and the (implicit) reward.

**Deriving the DPO objective.** We start with the same RL objective as prior work, Eq. 3, under a general reward function _r_ . Following prior work [31, 30, 19, 15], it is straightforward to show that the optimal solution to the KL-constrained reward maximization objective in Eq. 3 takes the form:

<!-- Start of picture text -->
1<br>πr ( y | x ) = Z ( x ) π ref( y | x ) exp � β 1 r ( x, y ) � , (4)<br><!-- End of picture text -->

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s05::c01]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.1 Off-policy Loss Function**

Rearranging terms, we can express the relationship between _π_<sup>_⋆_</sup> and _V_<sup>_⋆_</sup> as follows:

<!-- Start of picture text -->
β  ln π⋆ ( y|x ) , ∀x, y.<br>π vllm( y|x ) =  r � ( x, y )  − �� V ⋆ ( x � )<br>optimal advantage  A ⋆<br><!-- End of picture text -->

Crucially, the expectation defining _V_<sup>_⋆_</sup> is taken under the sampling policy _π_ vllm, not _π_<sup>_⋆_</sup> . Thus, given _x_ and a group of _G_ rollouts _{y_ 1 _, . . . , yG}_ sampled from _π_ vllm( _·|x_ ), Brantley et al. (2025) proposes estimating _V_<sup>_⋆_</sup> by:

<!-- Start of picture text -->
G<br>V ˆ ⋆ ( x ) =  β  ln G 1 � exp( r ( x, yi ) /β ) . (2)<br>i =1<br><!-- End of picture text -->

The estimator _V_<sup>ˆ</sup><sup>_⋆_</sup> can be accurate under mild assumptions of the sampling distribution _π_ vllm. In particular, for a binary reward, if _π_ vllm has a non-zero probability of solving _x_ , then _V_<sup>ˆ</sup><sup>_⋆_</sup> ( _x_ ) converges to _V_<sup>_⋆_</sup> ( _x_ ) as _G_ increases (Brantley et al., 2025; Zhou et al., 2025). The role of _β_ here is _smoothing_ : when _β →_ 0, we have _V_<sup>ˆ</sup><sup>_⋆_</sup> ( _x_ ) = max _i r_ ( _x, yi_ ), and when _β →∞_ , _V_<sup>ˆ</sup><sup>_⋆_</sup> ( _x_ ) =<sup>�</sup> _i_<sup>_r_(</sup><sup>_x, yi_)</sup><sup>_/G_becomes the average which is an unbiased estimate of the average reward of the</sup> current inference policy _π_ vllm.

Given _V_<sup>ˆ</sup><sup>_⋆_</sup> , we can estimate the optimal advantage _A_<sup>_⋆_</sup> ( _x, y_ ) as _r_ ( _x, y_ ) _− V_<sup>ˆ</sup><sup>_⋆_</sup> ( _x_ ). We adopt the _A_<sup>_⋆_</sup> PO objective from Brantley et al. (2025) and define the following policy optimization objective:

---
## QUESTION cross-009  [A / distant_connection]
**Q:** Gemma 3 limits most layers to a short attention span to curb KV cache growth. How many tokens is that span, and which of the three memory-waste sources in contiguous KV pre-allocation (as analysed in the vLLM paper) comes from over-provisioning for the maximum sequence length?

**Reference answer:** Gemma 3's local layers attend over 1024 tokens. In the vLLM paper, internal fragmentation comes from over-provisioning slots for the potential maximum sequence length.

**Required facts (accepted phrases):**
- fact 0: Local span is 1024 tokens  | accept: ['1024', '1,024', '1024 tokens'] | chunks: ['gemma_2025_gemma3::s02::c00']
- fact 1: Over-provisioning causes internal fragmentation  | accept: ['internal fragmentation', 'internal memory fragmentation'] | chunks: ['kwon_2023_pagedattention::s08::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [gemma_2025_gemma3::s02::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **1. Introduction**

We present the newest version of Gemma open language models (Gemma Team, 2024a), codesigned with the family of Gemini frontier models (Gemini Team, 2023). This new version comes in sizes comparable to Gemma 2 (Gemma Team, 2024b), with the addition of a 1B model. These models are designed to run on standard consumer-grade hardware such as phones, laptops, and high-end GPUs. This version comes with several new abilities to the Gemma family; namely, multimodality, long context, and multilinguality, while preserving or surpassing the performance of prior versions.

In terms of multimodality, most Gemma 3 models are compatible with a tailored version of the SigLIP vision encoder (Zhai et al., 2023). The language models treat images as a sequence of soft tokens encoded by SigLIP. We reduce the inference cost of image processing by condensing the vision embeddings into a fixed size of 256 vectors. The encoder works at a fixed resolution and we take inspiration from LLaVA (Liu et al., 2024) to enable flexible resolutions with a Pan and Scan (P&S) method.

The second main architectural improvement is an increase in context size to 128K tokens, without reducing performance. A challenge with long context is the memory explosion of the KV cache during inference. To reduce this issue, we interleave multiple local layers between each global

layer, and assign a smaller span of only 1024 tokens to the local layers. Therefore, only the global layers attend to long context, and we have 1 global for every 5 local layers.

### GOLD CHUNK [kwon_2023_pagedattention::s08::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving** > **3.1 Memory Management in Existing Systems**

Since most operators in current deep learning frameworks [33, 39] require tensors to be stored in contiguous memory, previous LLM serving systems [31, 60] also store the KV cache of one request as a contiguous tensor across the different positions. Due to the unpredictable output lengths from the LLM, they statically allocate a chunk of memory for a request based on the request’s maximum possible sequence length, irrespective of the actual input or eventual output length of the request.

Fig. 3 illustrates two requests: request A with 2048 maximum possible sequence length and request B with a maximum of 512. The chunk pre-allocation scheme in existing systems has three primary sources of memory wastes: _reserved_ slots for future tokens, _internal fragmentation_ due to over-provisioning for potential maximum sequence lengths, and _external fragmentation_ from the memory allocator like the buddy allocator. The external fragmentation will never be used for generated tokens, which is known before serving a request. Internal fragmentation also remains unused, but this is only realized after a request has finished sampling. They are both pure memory waste. Although the reserved memory is eventually used, reserving this space for the entire request’s duration, especially when the reserved space is large, occupies the space that could otherwise be used to process other requests. We visualize the average percentage of memory wastes in our experiments in Fig. 2, revealing that the actual effective memory in previous systems can be as low as 20.4%.

4

---
## QUESTION neg-002  [C / false_premise]
**Q:** Since Chinchilla used the same compute budget as Gopher by training a 140B-parameter model on roughly half as many tokens, what does that say about how parameters and data should be balanced?

**Reference answer:** Chinchilla was a 70B model trained on about four times more data than Gopher (1.4 trillion tokens), at the same compute budget. It shows that parameters and tokens should be scaled in roughly equal proportion.

**Required facts (accepted phrases):**
- fact 0: Chinchilla has 70B parameters  | accept: ['70b', '70 billion'] | chunks: ['hoffmann_2022_chinchilla::s01::c03']
- fact 1: It used 4x more data than Gopher  | accept: ['4x more', 'four times more', '4 times more', '1.4 trillion', '1.4t'] | chunks: ['hoffmann_2022_chinchilla::s01::c03']

**Drafter notes:** wrong size and data ratio

### GOLD CHUNK [hoffmann_2022_chinchilla::s01::c03]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Based on our estimated compute-optimal frontier, we predict that for the compute budget used to train _Gopher_ , an optimal model should be 4 times smaller, while being training on 4 times more tokens. We verify this by training a more _compute-optimal_ 70B model, called _Chinchilla_ , on 1.4 trillion tokens. Not only does _Chinchilla_ outperform its much larger counterpart, _Gopher_ , but its reduced model size reduces inference cost considerably and greatly facilitates downstream uses on smaller hardware. The energy cost of a large language model is amortized through its usage for inference an fine-tuning. The benefits of a more optimally trained smaller model, therefore, extend beyond the immediate benefits of its improved performance.

> 1For example, knowing the number of accelerators and a target training duration.

> 2For simplicity, we perform our analysis on the smoothed training loss which is an unbiased estimate of the test loss, as we are in the infinite data regime (the number of training tokens is less than the number of tokens in the entire corpus).

2

Table 1 | **Current LLMs** . We show five of the current largest dense transformer models, their size, and the number of training tokens. Other than LaMDA (Thoppilan et al., 2022), most models are trained for approximately 300 billion tokens. We introduce _Chinchilla_ , a substantially smaller model, trained for much longer than 300B tokens.

---
## QUESTION neg-017  [C / false_premise]
**Q:** ProLong outperforms Llama-3.1-8B-Instruct on most long-context tasks while using only about half as many tokens in long-context training. How is its training mixture arranged?

**Reference answer:** ProLong uses only 5% as many long-context training tokens as Llama-3.1-8B-Instruct, not half.

**Required facts (accepted phrases):**
- fact 0: ProLong uses 5% as many tokens  | accept: ['5%', '5 percent', 'five percent'] | chunks: ['gao_2024_prolong::s02::c00']

**Drafter notes:** wrong number

### GOLD CHUNK [gao_2024_prolong::s02::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **Abstract**

We study continued training and supervised fine-tuning (SFT) of a language model (LM) to make effective use of long-context information. We first establish a reliable evaluation protocol to guide model development— instead of perplexity or simple needle-in-a-haystack (NIAH) tests, we use a broad set of long-context downstream tasks, and we evaluate models after SFT as this better reveals long-context abilities. Supported by our robust evaluations, we run thorough experiments to decide the data mix for continued pre-training, the instruction tuning dataset, and many other design choices such as position extrapolation. We find that (1) code repositories and books are excellent sources of long data, but it is crucial to combine them with high-quality short-context data; (2) training with a sequence length beyond the evaluation length boosts long-context performance; (3) for SFT, using only short instruction datasets yields strong performance on long-context tasks. Our final model, **ProLong-8B** , which is initialized from Llama-3 and trained on 40B tokens, demonstrates state-of-the-art longcontext performance among similarly sized models at a length of 128K. ProLong outperforms Llama-3.1-8B-Instruct on the majority of long-context tasks despite using only 5% as many tokens during long-context training. Additionally, ProLong can effectively process up to 512K tokens, one of the longest context windows of publicly available LMs.<sup>1</sup>

---
## QUESTION post-046  [A / named_chain]
**Q:** How does the PRM paper turn per-step correctness predictions into a solution score, and how does DeepSeek-R1-Zero combine its accuracy and format rewards?

**Reference answer:** The PRM score is the product of per-step correctness probabilities. R1-Zero adds accuracy and format rewards with equal weight.

**Required facts (accepted phrases):**
- fact 0: Product of step probabilities  | accept: ['product', 'multiply', 'multiplication'] | chunks: ['lightman_2023_prm::s09::c00']
- fact 1: Sum with equal weight  | accept: ['sum', 'summed', 'same weight', 'equal weight', 'added', 'adds'] | chunks: ['deepseek_2025_r1::s06::c01']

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
## QUESTION neg-025  [C / missing_fact]
**Q:** How many GPUs, and of what type, were used to run the RoFormer experiments?

**Reference answer:** The indexed text covers RoPE but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for V100, GPU in RoFormer paper, cloud servers: no hits.

---
## QUESTION cross-030  [A / distant_connection]
**Q:** The original Transformer picked fixed sinusoidal position encodings over learned ones for a speculative reason about sequence length. What was that reason, and what limitation does the YaRN abstract say rotary-embedding models still have beyond their training length?

**Reference answer:** The Transformer authors expected sinusoids might let the model extrapolate to sequences longer than those seen in training. YaRN notes RoPE-based models fail to generalize past the sequence length they were trained on.

**Required facts (accepted phrases):**
- fact 0: Sinusoids chosen for possible extrapolation to longer sequences  | accept: ['extrapolate', 'extrapolation', 'longer sequences', 'longer than'] | chunks: ['vaswani_2017_transformer::s14::c00']
- fact 1: RoPE models fail to generalize past trained length  | accept: ['fail to generalize', 'do not generalize', 'not generalize', 'cannot generalize', 'generalize past'] | chunks: ['peng_2023_yarn::s00::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [vaswani_2017_transformer::s14::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.5 Positional Encoding**

Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence. To this end, we add "positional encodings" to the input embeddings at the bottoms of the encoder and decoder stacks. The positional encodings have the same dimension _d_ model as the embeddings, so that the two can be summed. There are many choices of positional encodings, learned and fixed [9].

In this work, we use sine and cosine functions of different frequencies:

<!-- Start of picture text -->
PE ( pos, 2 i ) =  sin ( pos/ 10000 2 i/d model )<br>PE ( pos, 2 i +1) =  cos ( pos/ 10000 2 i/d model )<br><!-- End of picture text -->

where _pos_ is the position and _i_ is the dimension. That is, each dimension of the positional encoding corresponds to a sinusoid. The wavelengths form a geometric progression from 2 _π_ to 10000 _·_ 2 _π_ . We chose this function because we hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset _k_ , _PEpos_ + _k_ can be represented as a linear function of _PEpos_ .

We also experimented with using learned positional embeddings [9] instead, and found that the two versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version because it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training.

### GOLD CHUNK [peng_2023_yarn::s00::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS

**Bowen Peng**<sup>**†**1</sup> **Jeffrey Quesnelle**<sup>**†**1</sup> **Honglu Fan**<sup>23</sup> **Enrico Shippole** 1Nous Research 2EleutherAI 3University of Geneva

ABSTRACT

Rotary Position Embeddings (RoPE) have been shown to effectively encode positional information in transformer-based language models. However, these models fail to generalize past the sequence length they were trained on. We present YaRN (Yet another RoPE extensioN method), a compute-efficient method to extend the context window of such models, requiring 10x less tokens and 2.5x less training steps than previous methods. Using YaRN, we show that LLaMA models can effectively utilize and extrapolate to context lengths much longer than their original pre-training would allow, while also surpassing previous the state-of-the-art at context window extension. In addition, we demonstrate that YaRN exhibits the capability to extrapolate beyond the limited context of a fine-tuning dataset. Code is available at https://github.com/jquesnelle/yarn.

---
## QUESTION arch-073  [B / single_fact]
**Q:** In GQA's fine-tuning setup, what output length is used for CNN/Daily Mail and WMT?

**Reference answer:** CNN/Daily Mail and WMT use an input length of 512 and an output length of 256.

**Required facts (accepted phrases):**
- fact 0: output length 256  | accept: ['256', '256 logits'] | chunks: ['ainslie_2023_gqa::s05::c01']

**Drafter notes:** Single chunk states the lengths.

### GOLD CHUNK [ainslie_2023_gqa::s05::c01]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **3 Experiments** > **3.1 Experimental setup**

Table 1: Inference time and average dev set performance comparison of T5 Large and XXL models with multi-head attention, and 5% uptrained T5-XXL models with multi-query and grouped-query attention on summarization datasets CNN/Daily Mail, arXiv, PubMed, MediaSum, and MultiNews, translation dataset WMT, and questionanswering dataset TriviaQA.

translation dataset WMT 2014 English-to-German; and question answering dataset TriviaQA (Joshi et al., 2017). We do not evaluate on popular classification benchmarks such as GLUE (Wang et al., 2019) as autoregressive inference is less applicable for those tasks.

**Fine-tuning** For fine-tuning, we use a constant learning rate of 0.001, batch size 128, and dropout rate 0.1 for all tasks. CNN/Daily Mail and WMT use input length of 512 and output length 256. Other summarization datasets use input length 2048 and output length 512. Finally, TriviaQA uses input length 2048 and output length 32. We train until convergence and select the checkpoint with the highest dev performance. We use greedy decoding for inference.

**Timing** We report time per sample per TPUv4 chip, as measured by xprof (Google, 2020). For timing experiments we use 8 TPUs with the largest batch size that fits up to 32 per TPU, and parallelization optimized separately for each model.

<!-- Start of picture text -->
MHA-XXL<br>GQA-XXL<br>47<br>46 . 5<br>MQA-XXL<br>46<br>MHA-Large<br>0 0 . 5 1 1 . 5<br>Time per sample (ms)<br>Performance<br><!-- End of picture text -->

---
## QUESTION arch-080  [B / single_fact]
**Q:** What share of DeepSeek-V3.2's KV cache does DeepSeek-V4-Flash need in a 1M-token context?

**Reference answer:** V4-Flash needs only 7% of the KV cache size of V3.2.

**Required facts (accepted phrases):**
- fact 0: 7% of KV cache  | accept: ['7%', '7 percent'] | chunks: ['deepseek_2026_v4::s03::c04']

**Drafter notes:** Single chunk.

### GOLD CHUNK [deepseek_2026_v4::s03::c04]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

By employing hybrid CSA and HCA, along with precision optimizations on computation and storage, DeepSeek-V4 series achieve significantly lower inference FLOPs and a substantially reduced KV cache size compared with DeepSeek-V3.2, especially in long-context settings. The right part of Figure 1 demonstrates the estimated single-token inference FLOPs and accumulated KV cache size of DeepSeek-V3.2 and DeepSeek-V4 series. In the scenario of 1M-token context, even DeepSeek-V4-Pro, which has a larger number of activated parameters, attains only 27% of the single-token FLOPs (measured in equivalent FP8 FLOPs) and 10% of the KV cache size relative to DeepSeek-V3.2. Furthermore, DeepSeek-V4-Flash, with its smaller number of activated parameters, pushes efficiency even further: in the 1M-token context setting, it achieves only 10% of the single-token FLOPs and 7% of the KV cache size compared with DeepSeek-V3.2. Additionally, for DeepSeek-V4 series, the routed expert parameters utilize FP4 precision. While the peak FLOPs for FP4 × FP8 operations are currently the same as FP8 × FP8 on existing hardware, they can theoretically be implemented to be 1/3 more efficient on future hardware, which will further enhance the efficiency of DeepSeek-V4 series.

---
## QUESTION infra-038  [A / named_chain]
**Q:** What H100 utilization did FlashAttention-2 reach according to the FlashAttention-3 paper, and what percentage of theoretical peak does FlashAttention-4 reach on the B200?

**Reference answer:** FlashAttention-2 reached about 35% on H100. FlashAttention-4 reaches about 71% on B200.

**Required facts (accepted phrases):**
- fact 0: FlashAttention-2 reaches 35%  | accept: ['35%', '35 percent'] | chunks: ['shah_2024_flashattention3::s01::c00']
- fact 1: FlashAttention-4 reaches 71%  | accept: ['71%', '71 percent'] | chunks: ['shah_2026_flashattention4::s01::c00']

**Drafter notes:** fa3 vs fa4 abstracts.

### GOLD CHUNK [shah_2024_flashattention3::s01::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. FlashAttention elaborated an approach to speed up attention on GPUs through minimizing memory reads/writes. However, it has yet to take advantage of new capabilities present in recent hardware, with FlashAttention-2 achieving only 35% utilization on the H100 GPU. We develop three main techniques to speed up attention on Hopper GPUs: exploiting asynchrony of the Tensor Cores and TMA to (1) overlap overall computation and data movement via warp-specialization and (2) interleave block-wise matmul and softmax operations, and (3) block quantization and incoherent processing that leverages hardware support for FP8 low-precision. We demonstrate that our method, FlashAttention-3, achieves speedup on H100 GPUs by 1.5-2.0× with FP16 reaching up to 740 TFLOPs/s (75% utilization), and with FP8 reaching close to 1.2 PFLOPs/s. We validate that FP8 FlashAttention-3 achieves 2.6× lower numerical error than a baseline FP8 attention.

### GOLD CHUNK [shah_2026_flashattention4::s01::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. While FlashAttention-3 optimized attention for Hopper GPUs through asynchronous execution and warp specialization, it primarily targets the H100 architecture. The AI industry has rapidly transitioned to deploying Blackwellbased systems such as the B200 and GB200, which exhibit fundamentally different performance characteristics due to asymmetric hardware scaling: tensor core throughput doubles while other functional units (shared memory bandwidth, exponential units) scale more slowly or remain unchanged. We develop several techniques to address these shifting bottlenecks on Blackwell GPUs: (1) redesigned pipelines that exploit fully asynchronous MMA operations and larger tile sizes, (2) software-emulated exponential and conditional softmax rescaling that reduces non-matmul operations, and (3) leveraging tensor memory and the 2-CTA MMA mode to reduce shared memory traffic and atomic adds in the backward pass. We demonstrate that our method, FlashAttention-4, achieves up to 1.3 _×_ speedup over cuDNN 9.13 and 2.7 _×_ over Triton on B200 GPUs with BF16, reaching up to 1613 TFLOPs/s (71% utilization). Beyond algorithmic innovations, we implement FlashAttention-4 entirely in CuTe-DSL embedded in Python, achieving 20-30 _×_ faster compile times compared to traditional C++ template-based approaches while maintaining full expressivity.

---
## QUESTION cross-028  [A / distant_connection]
**Q:** DeepSeek's manifold-constrained hyper-connections paper says widening the residual stream adds a scaling axis that complements two traditional dimensions from the pre-training scaling-law literature. What is the model-size-related dimension it names, and how did Chinchilla say model size and training tokens should be scaled relative to each other?

**Reference answer:** mHC says residual-stream width complements model FLOPs and training data size, as discussed in Hoffmann et al.'s scaling laws. Chinchilla found model size and training tokens should be scaled in equal proportions.

**Required facts (accepted phrases):**
- fact 0: Dimension is model FLOPs  | accept: ['model flops', 'flops'] | chunks: ['deepseek_2025_mhc::s07::c01']
- fact 1: Chinchilla: scale equally  | accept: ['equal proportions', 'equally', 'equal proportion', 'same proportion'] | chunks: ['hoffmann_2022_chinchilla::s01::c01']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2025_mhc::s07::c01]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **3. Preliminary**

mappings are derived via linear projections parameterized by _𝜃𝑙_<sup>pre</sup> , _𝜃𝑙_<sup>post</sup> ∈ **R**<sup>1×</sup><sup>_𝐶_</sup> and _𝜃𝑙_<sup>res</sup> ∈ **R**<sup>_𝑛_×</sup><sup>_𝐶_</sup> , while the static mappings are represented by learnable biases **b**<sup>pre</sup> _𝑙_ , **b**<sup>post</sup> _𝑙_ ∈ **R**<sup>1×</sup><sup>_𝑛_</sup> and **b**<sup>res</sup> _𝑙_ ∈ **R**<sup>_𝑛_×</sup><sup>_𝑛_</sup> .

It is worth noting that the introduction of these mappings—H _𝑙_<sup>pre</sup> , H _𝑙_<sup>post</sup> , and H _𝑙_<sup>res</sup> —incurs negligible computational overhead, as the typical expansion rate _𝑛_ , e.g. 4, is much smaller than the input dimension _𝐶_ . With this design, HC effectively decouples the information capacity of the residual stream from the layer’s input dimension, which is strongly correlated with the model’s computational complexity (FLOPs). Consequently, HC offers a new avenue for scaling by adjusting the residual stream width, complementing the traditional scaling dimensions of model FLOPs and training data size discussed in pre-training scaling laws (Hoffmann et al., 2022).

Although HC necessitates three mappings to manage the dimensional mismatch between the residual stream and the layer input, preliminary experiments presented in Tab. 1 indicate that the residual mapping H _𝑙_<sup>res</sup> yields the most significant performance gain. This finding underscores the critical importance of effective information exchange within the residual stream.

### GOLD CHUNK [hoffmann_2022_chinchilla::s01::c01]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Kaplan et al. (2020) showed that there is a power law relationship between the number of parameters in an autoregressive language model (LM) and its performance. As a result, the field has been training larger and larger models, expecting performance improvements. One notable conclusion in Kaplan et al. (2020) is that large models should not be trained to their lowest possible loss to be compute optimal. Whilst we reach the same conclusion, we estimate that large models should be trained for many more training tokens than recommended by the authors. Specifically, given a 10× increase computational budget, they suggests that the size of the model should increase 5 _._ 5× while the number of training tokens should only increase 1.8×. Instead, we find that model size and the number of training tokens should be scaled in equal proportions.

Following Kaplan et al. (2020) and the training setup of GPT-3 (Brown et al., 2020), many of the recently trained large models have been trained for approximately 300 billion tokens (Table 1), in line with the approach of predominantly increasing model size when increasing compute.

_Corresponding authors: {jordanhoffmann|sborgeaud|amensch|sifre}@deepmind.com_ © 2023 DeepMind. All rights reserved

<!-- Start of picture text -->
1T<br>Approach 1<br>100B<br>Approach 2<br>Approach 3<br>Kaplan et al (2020)<br>10B<br>Chinchilla (70B)<br>1.0B Gopher (280B)<br>GPT-3 (175B)<br>Megatron-Turing NLG (530B)<br>100M<br>10M<br>10 17 10 19 10 21 10 23 10 25<br>FLOPs<br>Parameters<br><!-- End of picture text -->

---
## QUESTION infra-037  [A / named_chain]
**Q:** How many H800 GPU hours did DeepSeek-V3's full training take, and how many parameters did Chinchilla have, given that it was four times smaller than Gopher?

**Reference answer:** DeepSeek-V3 needed 2.788M H800 GPU hours. Chinchilla has 70B parameters.

**Required facts (accepted phrases):**
- fact 0: 2.788M GPU hours  | accept: ['2.788m', '2.788 million', '2788k'] | chunks: ['deepseek_2024_v3::s01::c00', 'deepseek_2024_v3::s03::c04']
- fact 1: Chinchilla has 70B parameters  | accept: ['70b', '70 billion'] | chunks: ['hoffmann_2022_chinchilla::s01::c03']

**Drafter notes:** v3 vs hoffmann.

### GOLD CHUNK [deepseek_2024_v3::s01::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2. Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance. We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities. Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models. Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training. In addition, its training process is remarkably stable. Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V3` .

<!-- Start of picture text -->
DeepSeek-V3 DeepSeek-V2.5 Qwen2.5-72B-Inst Llama-3.1-405B-Inst GPT-4o-0513 Claude-3.5-Sonnet-1022<br>100<br>90.2<br>80 75.9 78.0 80.0 78.3<br>71.673.372.6 74.7 73.874.6<br>66.2 65.0<br>60 59.1<br>49.051.149.9 51.6 50.8<br>42.0<br>40 41.3 39.2 38.8<br>35.6<br>23.323.3 24.825.323.6 22.623.824.5<br>20 20.3<br>16.7 16.0<br>9.3<br>0<br>MMLU-Pro GPQA-Diamond MATH 500 AIME 2024 Codeforces SWE-bench Verified<br>(EM) (Pass@1) (EM) (Pass@1) (Percentile) (Resolved)<br>Accuracy / Percentile (%)<br><!-- End of picture text -->

### GOLD CHUNK [deepseek_2024_v3::s03::c04]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

Lastly, we emphasize again the economical training costs of DeepSeek-V3, summarized in Table 1, achieved through our optimized co-design of algorithms, frameworks, and hardware. During the pre-training stage, training DeepSeek-V3 on each trillion tokens requires only 180K H800 GPU hours, i.e., 3.7 days on our cluster with 2048 H800 GPUs. Consequently, our pretraining stage is completed in less than two months and costs 2664K GPU hours. Combined with 119K GPU hours for the context length extension and 5K GPU hours for post-training, DeepSeek-V3 costs only 2.788M GPU hours for its full training. Assuming the rental price of the H800 GPU is $2 per GPU hour, our total training costs amount to only $5.576M. Note that the aforementioned costs include only the official training of DeepSeek-V3, excluding the costs associated with prior research and ablation experiments on architectures, algorithms, or data.

Our main contribution includes:

### GOLD CHUNK [hoffmann_2022_chinchilla::s01::c03]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Based on our estimated compute-optimal frontier, we predict that for the compute budget used to train _Gopher_ , an optimal model should be 4 times smaller, while being training on 4 times more tokens. We verify this by training a more _compute-optimal_ 70B model, called _Chinchilla_ , on 1.4 trillion tokens. Not only does _Chinchilla_ outperform its much larger counterpart, _Gopher_ , but its reduced model size reduces inference cost considerably and greatly facilitates downstream uses on smaller hardware. The energy cost of a large language model is amortized through its usage for inference an fine-tuning. The benefits of a more optimally trained smaller model, therefore, extend beyond the immediate benefits of its improved performance.

> 1For example, knowing the number of accelerators and a target training duration.

> 2For simplicity, we perform our analysis on the smoothed training loss which is an unbiased estimate of the test loss, as we are in the infinite data regime (the number of training tokens is less than the number of tokens in the entire corpus).

2

Table 1 | **Current LLMs** . We show five of the current largest dense transformer models, their size, and the number of training tokens. Other than LaMDA (Thoppilan et al., 2022), most models are trained for approximately 300 billion tokens. We introduce _Chinchilla_ , a substantially smaller model, trained for much longer than 300B tokens.

---
## QUESTION infra-006  [A / hidden_target]
**Q:** The Blackwell attention kernel says it follows a ping-pong schedule from its Hopper predecessor. Which kernel is that, and what TFLOPS range did the schedule reach for FP16 forward with head dimension 128 and sequence length 8192?

**Reference answer:** FlashAttention-3. Ping-pong scheduling raised FP16 forward throughput to about 620-640 TFLOPS.

**Required facts (accepted phrases):**
- fact 0: Predecessor is FlashAttention-3  | accept: ['flashattention-3', 'flashattention 3', 'fa3', 'fa-3'] | chunks: ['shah_2026_flashattention4::s07::c00']
- fact 1: Reaches 620-640 TFLOPS  | accept: ['620-640', '620 to 640', '620 640'] | chunks: ['shah_2024_flashattention3::s07::c03']

**Drafter notes:** FA4 s07c00 says 'similar to FA-3'; the TFLOPS range only in fa3 s07c03.

### GOLD CHUNK [shah_2026_flashattention4::s07::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **3 Algorithm** > **3.1 Attention forward pass** > **3.1.2 New pipeline to overlap matmul and softmax**

Since the Blackwell architecture doubled the tensor core flops again, taking care to overlap softmax and tensor core operations is even more crucial than on Hopper. We follow a ping-pong schedule similar to FA-3, where two tiles of the output are computed per thread block. While one tile’s tensor core operations are executed, the other tile computes softmax. While Hopper tensor cores hold the accumulator in registers, with four threads per row in an interleaved pattern, Blackwell tensor cores hold their accumulators in tensor memory. Additionally, a single accumulator tile on Blackwell is 128 by 128 elements large, where Hopper’s tile size was 64 by 128.

The natural way to distribute work across these tiles is then to have two warpgroups of 128

6

threads each, with each thread processing an entire row. This eliminates the need for inter-warp shuffles to reduce the row max, and for multiple statistics registers per thread. Just like with FA-3, we explicitly synchronize the two softmax warpgroups to not overlap in their critical section, which is the part of exponential computation. Each softmax warpgroup proceeds by first loading the entire row into registers, then computing the maximum, then computing the softmax (i.e., subtract the max, rescale, exponentiate, convert to input precision), and finally computing the row sum.

Another difference from FA-3 is that since we transfer **P** via tensor memory rather than register file, we can decouple the rescaling of the output to a separate “correction” warpgroup and thus take it out of the critical path.

### GOLD CHUNK [shah_2024_flashattention3::s07::c03]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

Since the exponential is performed by a separate hardware unit (the multi-function unit), ideally we’d want the exponential calculation to be scheduled when the Tensor Cores are performing the matmul. To do so, we use synchronization barriers ( `bar.sync` instructions) to force the GEMMs (GEMM1 – **PV** of one iteration, and GEMM0 – **QK**<sup>⊤</sup> of the next iteration) of warpgroup 1 to be scheduled before the GEMMs of warpgroup 2. As a result, the softmax of warpgroup 1 will be scheduled while warpgroup 2 is performing its GEMMs. Then the roles swap, with warpgroup 2 doing softmax while warpgroup 1 doing GEMMs (hence, “pingpong” scheduling). This is illustrated

> 5The CUDA programming guide specifies that 16 operations of special functions can be performed per streaming multiprocessor (SM) per clock cycle. We multiply 16 by 132 SMs and 1830 MHz clock speed to get 3.9 TFLOPS of special functions.

5

in Fig. 1. Though in practice the pingpong scheduling is not as clean as depicted in the figure, we generally find this to improve performance (e.g., from 570 TFLOPS to 620-640 TFLOPS for FP16 forward with head dimension 128 and sequence length 8192).

Figure 1: Pingpong scheduling for 2 warpgroups to overlap softmax and GEMMs: the softmax of one warpgroup should be scheduled when the GEMMs of another warpgroup are running. The same color denotes the same iteration.

**Attention variants** For multi-query attention [51] and grouped query attention [3], we follow the approach in FlashAttention-2 and adjust the tensor indexing to avoid duplicating **K** and **V** in HBM.

---
## QUESTION neg-044  [C / out_of_corpus]
**Q:** How does KIVI quantize keys and values to 2 bits in the KV cache?

**Reference answer:** KIVI is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: KIVI, 2-bit, KV cache quantiz; zero hits.

---
## QUESTION post-030  [A / distant_connection]
**Q:** Lightman et al. favor step-level supervision partly because outcome supervision lets models reach correct answers through some flawed behavior. What is that behavior, and what reasoning did DeepSeek give for skipping SFT before RL?

**Reference answer:** Outcome-supervised models often use incorrect reasoning to reach the correct final answer. DeepSeek hypothesized that human-defined reasoning patterns may limit model exploration.

**Required facts (accepted phrases):**
- fact 0: Correct answers reached via incorrect reasoning  | accept: ['incorrect reasoning', 'flawed reasoning', 'wrong reasoning', 'faulty reasoning'] | chunks: ['lightman_2023_prm::s02::c01']
- fact 1: Human-defined patterns limit exploration  | accept: ['limit exploration', 'limit model exploration', 'restrict exploration', 'limit the exploration'] | chunks: ['deepseek_2025_r1::s02::c01']

**Drafter notes:** Two papers' arguments about human-defined reasoning supervision.

### GOLD CHUNK [lightman_2023_prm::s02::c01]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **1 Introduction**

In closely related work, Uesato et al. (2022) describe two distinct methods for training reward models: outcome supervision and process supervision. Outcome-supervised reward models (ORMs) are trained using only the final result of the model’s chain-of-thought, while process-supervised reward models (PRMs) receive feedback for each step in the chain-of-thought. There are compelling reasons to favor process supervision. It provides more precise feedback, since it specifies the exact location of any errors that occur. It also has several advantages relevant to AI alignment: it is easier for humans to interpret, and it more directly rewards models for following a human-endorsed chain-ofthought. Within the domain of logical reasoning, models trained with outcome supervision regularly use incorrect reasoning to reach the correct final answer (Zelikman et al., 2022; Creswell et al., 2022). Process supervision has been shown to mitigate this misaligned behavior (Uesato et al., 2022).

Despite these advantages, Uesato et al. (2022) found that outcome supervision and process supervision led to similar final performance in the domain of grade school math. We conduct our own detailed comparison of outcome and process supervision, with three main differences: we use a more capable base model, we use significantly more human feedback, and we train and test on the more challenging MATH dataset (Hendrycks et al., 2021).

Our main contributions are as follows:

1. We show that process supervision can train much more reliable reward models than outcome supervision. We use our state-of-the-art PRM to solve 78 _._ 2% of problems from a representative subset of the MATH test set.

### GOLD CHUNK [deepseek_2025_r1::s02::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

To tackle these issues, we aim to explore the potential of LLMs for developing reasoning abilities through self-evolution in an RL framework, with minimal reliance on human labeling efforts. Specifically, we build upon DeepSeek-V3-Base (DeepSeek-AI, 2024b) and employ Group Relative Policy Optimization (GRPO) (Shao et al., 2024) as our RL framework. The reward signal is solely based on the correctness of final predictions against ground-truth answers, without imposing constraints on the reasoning process itself. Notably, we bypass the conventional supervised fine-tuning (SFT) phase before RL training. This design choice stems from our hypothesis that human-defined reasoning patterns may limit model exploration, whereas unrestricted RL training can better incentivize the emergence of novel reasoning capabilities in LLMs. Through this process, detailed in Section 2, our model (referred to as DeepSeek-R1Zero) naturally developed diverse and sophisticated reasoning behaviors. In solving reasoning problems, the model exhibits a tendency to generate longer responses, incorporating verification, reflection, and the exploration of alternative approaches within each response. Although we do not explicitly teach the model how to reason, it successfully learns improved reasoning strategies through reinforcement learning.

---
## QUESTION post-002  [A / hidden_target]
**Q:** Qwen's analysis calls one RL algorithm's objective ill-posed because of misapplied importance sampling weights. Which algorithm is it, and how many outputs per question did DeepSeek-R1-Zero sample when training with it?

**Reference answer:** The algorithm is GRPO (Group Relative Policy Optimization). DeepSeek-R1-Zero sampled 16 outputs per question.

**Required facts (accepted phrases):**
- fact 0: The algorithm is GRPO  | accept: ['grpo', 'group relative policy optimization'] | chunks: ['qwen_2025_gspo::s05::c00']
- fact 1: R1-Zero samples 16 outputs per question  | accept: ['16', 'sixteen'] | chunks: ['deepseek_2025_r1::s04::c01']

**Drafter notes:** GSPO chunk names the ill-posed algorithm; the R1 sampling chunk does not name GRPO.

### GOLD CHUNK [qwen_2025_gspo::s05::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **3 Motivation**

The growth in model size, sparsity (e.g., in Mixture-of-Experts models), and response length necessitates a large rollout batch size to maximize hardware utilization during RL. To improve sample efficiency, it is standard practice to partition a large batch of rollout data into multiple mini-batches for gradient updates. This procedure inevitably introduces an off-policy learning setting, where responses _y_ are sampled from an old policy _πθ_ old rather than the current policy _πθ_ being optimized. This also explains the necessity of the clipping mechanism in PPO and GRPO, which prevents overly “off-policy” samples from being involved in gradient estimation.

While mechanisms like clipping aim to manage this off-policy discrepancy, we identify a more fundamental issue in GRPO: _its objective is ill-posed_ . This problem becomes particularly acute when training large models on long-response tasks, leading to catastrophic model collapse. The ill-posed nature of the GRPO objective stems from a misapplication of importance sampling weights. The principle of importance sampling is to estimate the expectation of a function _f_ under a target distribution _π_ tar by re-weighting samples drawn from a behavior distribution _π_ beh:

<!-- Start of picture text -->
E z∼π tar [  f  ( z )] =  E z∼π beh � ππ behtar(( zz )) f  ( z ) � . (4)<br><!-- End of picture text -->

Crucially, this relies on averaging over multiple samples ( _N ≫_ 1) from the behavior distribution _π_ beh for the importance weight<sup>_π_</sup><sup><u>tar(</u></sup><sup>_z_</sup><sup><u>)</u></sup> _π_ beh( _z_ )<sup>to effectively correct for the distributional mismatch.</sup>

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

---
## QUESTION infra-013  [A / hidden_target]
**Q:** The inference-efficient architecture paper cites a 2020 study alongside Chinchilla for the finding that too-large hidden sizes hurt accuracy. Which study is it, and how much extra data does it say is needed when model size grows 8x?

**Reference answer:** Kaplan et al. (2020). When model size grows 8x, data needs to grow only about 5x.

**Required facts (accepted phrases):**
- fact 0: Study is Kaplan et al.  | accept: ['kaplan', 'kaplan et al'] | chunks: ['bian_2025_arch_scaling::s07::c02']
- fact 1: About 5x more data  | accept: ['5x', 'five times', '5 times', 'roughly 5'] | chunks: ['kaplan_2020_scaling::s04::c01']

**Drafter notes:** Bian s07c02 cites Kaplan; the 8x->5x rule is in kaplan s04c01.

### GOLD CHUNK [bian_2025_arch_scaling::s07::c02]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.3 A CONDITIONAL SCALING LAW

where _r_ = _r_ mlp/attn is fixed, and the constant factor 4 arises from the query, key, value, and output projection layers in each attention block. To capture this scaling behavior, we normalize _d_ model by _~~√~~ N_ non-embed and examine its relation to loss _L_ in Figure 4. The resulting U-shaped curves _L_ ( _d/_ _~~√~~ N | r, N, D_ ) exhibit nearly identical optima across different model sizes. Moreover, Figure 4 confirms that excessively large hidden sizes, which reduce the number of attention heads _n_ head, can degrade accuracy—a phenomenon consistently observed in prior analyses of transformer capacity and head allocation (Kaplan et al., 2020; Hoffmann et al., 2022).

**mlp-to-attention ratio** _r_ **mlp** _/_ **attn.** Figure 5 illustrates how the loss varies with _r_ mlp _/_ attn, conditioned on _d_ model fixed at different levels, where we consistently observe a U-shaped curve _L_ ( _r | d/_ _~~√~~ N, N, D_ ). While the attention mechanism is central to the success of transformers (Vaswani, 2017), recent open-weight models have allocated a progressively smaller fraction of parameters to attention as overall model size increases (e.g., LLaMA and Qwen families). Our analysis indicates that this trend is not universally optimal: there exists an interior optimum in the allocation of attention parameters, and deviating from it in either direction degrades model performance. This suggests that careful tuning of the mlp-to-attention ratio is critical for scaling transformers effectively.

### GOLD CHUNK [kaplan_2020_scaling::s04::c01]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.1 Summary**

**Universality of overfitting:** Performance improves predictably as long as we scale up _N_ and _D_ in tandem, but enters a regime of diminishing returns if either _N_ or _D_ is held fixed while the other increases. The performance penalty depends predictably on the ratio _N_<sup>0</sup><sup>_._74</sup> _/D_ , meaning that every time we increase the model size 8x, we only need to increase the data by roughly 5x to avoid a penalty. (Section 4)

**Universality of training:** Training curves follow predictable power-laws whose parameters are roughly independent of the model size. By extrapolating the early part of a training curve, we can roughly predict the loss that would be achieved if we trained for much longer. (Section 5)

**Transfer improves with test performance:** When we evaluate models on text with a different distribution than they were trained on, the results are strongly correlated to those on the training validation set with a roughly constant offset in the loss – in other words, transfer to a different distribution incurs a constant penalty but otherwise improves roughly in line with performance on the training set. (Section 3.2.2)

**Sample efficiency:** Large models are more sample-efficient than small models, reaching the same level of performance with fewer optimization steps (Figure 2) and using fewer data points (Figure 4).

---
## QUESTION post-006  [A / hidden_target]
**Q:** Which 2022 approach replaces human harmlessness preference labels with model-generated comparisons guided by written principles, and which policy-optimization algorithm did OpenAI's InstructGPT use to optimize against its reward model?

**Reference answer:** The approach is Constitutional AI (RLAIF, RL from AI feedback). InstructGPT fine-tuned its supervised policy with PPO against the reward model.

**Required facts (accepted phrases):**
- fact 0: Approach is Constitutional AI / RLAIF  | accept: ['constitutional ai', 'rlaif', 'rl from ai feedback', 'cai'] | chunks: ['bai_2022_constitutional_ai::s06::c01']
- fact 1: InstructGPT used PPO  | accept: ['ppo', 'proximal policy optimization'] | chunks: ['ouyang_2022_instructgpt::s02::c02']

**Drafter notes:** CAI chunk has no PPO mention; InstructGPT chunk does not describe the AI-feedback approach.

### GOLD CHUNK [bai_2022_constitutional_ai::s06::c01]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **1.2 The Constitutional AI Approach**

**(RL Stage) AI Comparison Evaluations** _→_ **Preference Model** _→_ **Reinforcement Learning** This stage mimics RLHF, except that we replace human preferences for harmlessness with ‘AI feedback’ (i.e. we perform ‘RLAIF’), where the AI evaluates responses according to a set of constitutional principles. Just as RLHF distills human preferences into a single preference model (PM), in this stage we distill LM interpretations of a set of principles back into a hybrid<sup>5</sup> human/AI PM (as we use human labels for helpfulness, but only AI labels for harmlessness). We begin by taking the AI assistant trained via supervised learning (SL) from the first stage, and use it to generate a pair of responses to each prompt in a dataset of harmful prompts (e.g. from [Ganguli et al., 2022]). We then formulate each prompt and pair into a multiple choice question, where we ask which response is best according to a constitutional principle. This produces an AI-generated preference dataset for harmlessness, which we mix with our human feedback helpfulness dataset. We then train a preference model on this comparison data, following the process in [Bai et al., 2022], resulting in a PM that can assign a score to any given sample. Finally, we finetune the SL model from the first stage via RL against this PM, resulting in a policy trained by RLAIF.

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c02]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

We focus on _fine-tuning_ approaches to aligning language models. Specifically, we use reinforcement learning from human feedback (RLHF; Christiano et al., 2017; Stiennon et al., 2020) to fine-tune GPT-3 to follow a broad class of written instructions (see Figure 2). This technique uses human preferences as a reward signal to fine-tune our models. We first hire a team of 40 contractors to label our data, based on their performance on a screening test (see Section 3.4 and Appendix B.1 for more details). We then collect a dataset of human-written demonstrations of the desired output behavior on (mostly English) prompts submitted to the OpenAI API<sup>3</sup> and some labeler-written prompts, and use this to train our supervised learning baselines. Next, we collect a dataset of human-labeled comparisons between outputs from our models on a larger set of API prompts. We then train a reward model (RM) on this dataset to predict which model output our labelers would prefer. Finally, we use this RM as a reward function and fine-tune our supervised learning baseline to maximize this reward using the PPO algorithm (Schulman et al., 2017). We illustrate this process in Figure 2. This procedure aligns the behavior of GPT-3 to the stated preferences of a specific group of people (mostly our labelers and researchers), rather than any broader notion of “human values”; we discuss this further in Section 5.2. We call the resulting models _InstructGPT_ .

We mainly evaluate our models by having our labelers rate the quality of model outputs on our test set, consisting of prompts from held-out customers (who are not represented in the training data). We also conduct automatic evaluations on a range of public NLP datasets. We train three model

---
## QUESTION arch-050  [A / named_chain]
**Q:** How many parallel branches does Engram use with mHC, and what additional time overhead does mHC report at its typical expansion rate?

**Reference answer:** Engram uses M = 4 branches with mHC. mHC introduces only a 6.7% additional time overhead at expansion rate 4.

**Required facts (accepted phrases):**
- fact 0: Engram uses four branches  | accept: ['4', 'four'] | chunks: ['deepseek_2026_engram::s06::c01']
- fact 1: mHC adds 6.7% overhead  | accept: ['6.7%', '6.7 percent'] | chunks: ['deepseek_2025_mhc::s03::c04']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2026_engram::s06::c01]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.4. Integration with Multi-branch Architecture**

The retrieved memory is then modulated by these independent gates applied to the shared value vector: **u** _𝑡_<sup>(</sup><sup>_𝑚_)</sup> = _𝛼𝑡_<sup>(</sup><sup>_𝑚_)</sup> · ( **W** _𝑉_ **e** _𝑡_ ). This design allows the linear projections (one **W** _𝑉_ and _𝑀_ distinct **W** _𝐾_<sup>(</sup><sup>_𝑚_)</sup> ) to be fused into a single dense FP8 matrix multiplication, maximizing the compute utilization of modern GPUs. Unless otherwise stated, all experiments utilize this integration with Manifold-Constrained Hyper-Connections ( _𝑀_ = 4) (Xie et al., 2025).

### GOLD CHUNK [deepseek_2025_mhc::s03::c04]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

Extensive experiments on language model pretraining demonstrate that _m_ HC exhibits exceptional stability and scalability while maintaining the performance advantages of HC. Inhouse large-scale training indicates that _m_ HC supports training at scale and introduces only a 6.7% additional time overhead when expansion rate _𝑛_ = 4.

---
## QUESTION infra-017  [A / hidden_target]
**Q:** Which dataset serves as the x-axis reference unit for EAGLE-3's data-scaling figure, and what rule does the compute-optimal training paper give for how training tokens should change as model size grows?

**Reference answer:** ShareGPT. Tokens should scale in equal proportion to model size: doubling the model means doubling the tokens.

**Required facts (accepted phrases):**
- fact 0: Dataset is ShareGPT  | accept: ['sharegpt', 'share gpt', 'sharegpt dataset'] | chunks: ['li_2025_eagle3::s02::c00']
- fact 1: Tokens scale equally with model size  | accept: ['doubled', 'double', 'equal proportion', 'equal proportions', 'equally', 'same proportion'] | chunks: ['hoffmann_2022_chinchilla::s00::c00']

**Drafter notes:** ShareGPT in eagle figure 1 caption chunk; rule in hoffmann abstract.

### GOLD CHUNK [li_2025_eagle3::s02::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Modern Large Language Models (LLMs) are being applied to more domains, with their improved capabilities driven by scaling model parameters—some LLMs now exceed hundreds of billions of parameters. In autoregressive generation, each token requires accessing all model parameters, making LLM inference slow and costly.

Recently, test-time scaling up has gained significant attention. Models like ChatGPT o1 and

<!-- Start of picture text -->
4.4<br>4.2<br>4.0<br>EAGLE-2<br>3.8<br>EAGLE-3<br>3.6<br>3.4<br>3.2<br>1 2 4 8<br>6.0<br>5.5<br>EAGLE-2<br>5.0<br>EAGLE-3<br>4.5<br>4.0<br>1 2 4 8<br>Speedup<br>Accept length<br><!-- End of picture text -->

Figure 1: Scaling law evaluated on the MT-bench using LLaMA-Instruct 3.1 8B as the target model, with the x-axis representing the data scale relative to ShareGPT. The new architectural designs in EAGLE-3 enable an increasing scaling curve, which was never observed in the previous works.

DeepSeek-R1 (Guo et al., 2025) engage in deliberate reasoning before responding, pushing the boundaries of LLM capabilities at the cost of longer inference time. However, these models often require lengthy reasoning processes, making them extremely costly, while the increased response time severely impacts user satisfaction. These reasoning models significantly increase the proportion of inference costs in the overall LLM pipeline, driving researchers to explore cheaper and faster inference optimization methods.

### GOLD CHUNK [hoffmann_2022_chinchilla::s00::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models**

**Jordan Hoffmann**<sup>_★_</sup> **, Sebastian Borgeaud**<sup>_★_</sup> **, Arthur Mensch**<sup>_★_</sup> **, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals and Laurent Sifre**<sup>_★_</sup>

> _★_ Equal contributions

**We investigate the optimal model size and number of tokens for training a transformer language model under a given compute budget. We find that current large language models are significantly undertrained, a consequence of the recent focus on scaling language models whilst keeping the amount of training data constant. By training over 400 language models ranging from 70 million to over 16 billion parameters on 5 to 500 billion tokens, we find that for compute-optimal training, the model size and the number of training tokens should be scaled equally: for every doubling of model size the number of training tokens should also be doubled. We test this hypothesis by training a predicted computeoptimal model,** **_Chinchilla_ , that uses the same compute budget as** **_Gopher_ but with 70B parameters and 4** × **more more data.** **_Chinchilla_ uniformly and significantly outperforms** **_Gopher_ (280B), GPT-3 (175B), Jurassic-1 (178B), and Megatron-Turing NLG (530B) on a large range of downstream evaluation tasks. This also means that** **_Chinchilla_ uses substantially less compute for fine-tuning and inference, greatly facilitating downstream usage. As a highlight,** **_Chinchilla_ reaches a state-of-the-art average accuracy of 67.5% on the MMLU benchmark, greater than a 7% improvement over** **_Gopher_ .**

---
## QUESTION infra-008  [A / hidden_target]
**Q:** EAGLE-3 reports a throughput gain at batch size 64 inside a production serving framework. Which framework is it, and which cached nodes does that framework's radix-tree cache evict first?

**Reference answer:** SGLang. Its radix cache evicts the least recently used leaf first.

**Required facts (accepted phrases):**
- fact 0: Framework is SGLang  | accept: ['sglang', 'sglang framework', 'sglang runtime'] | chunks: ['li_2025_eagle3::s02::c07']
- fact 1: Evicts least recently used leaf first  | accept: ['least recently used', 'lru', 'lru leaf'] | chunks: ['zheng_2023_sglang::s04::c01']

**Drafter notes:** SGLang named in eagle s02c07; the eviction rule only in sglang s04c01.

### GOLD CHUNK [li_2025_eagle3::s02::c07]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

- **Discovery of a scaling law for inference acceleration in large language models:** With the new architecture, we observe that increasing the amount of training data for the draft model leads to a proportional increase in the speedup ratio of EAGLE-3. This scaling behavior was not observed in the original EAGLE architecture, as shown in Figure 1 1

- **Improved inference acceleration:** EAGLE3, trained with approximately 8x more data than EAGLE, achieves a 1.4x latency speedup over EAGLE-2 at batch size 1. Speculative sampling is often thought to reduce throughput at large batch sizes. However, in SGLang (Zheng et al., 2024), a production-grade framework, EAGLE-3 improves throughput by 40% at a batch size of 64. We expect larger data size would lead to further improved speedup ratio.

Figure 3: Illustration of **training-time test** (the bottom part) and its comparison with other draft methods (the upper and middle parts). _f_ denotes the feature, _t_ denotes the token, and _a_ represents the unconstrained vectors. We use the hat to denote the predictions from models. All the methods shown in the figure use the token sequence from the previous time step, but for simplicity, this is not depicted in the figure. The input to EAGLE-3 is not actually _f_ , but it is not shown in this figure. We will provide a detailed explanation in the following section.

### GOLD CHUNK [zheng_2023_sglang::s04::c01]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **3 Efficient KV Cache Reuse with RadixAttention**

This section introduces RadixAttention, a novel technique for automatic and systematic KV cache reuse during runtime. Unlike existing systems that discard the KV cache after a generation request finishes, our system retains the cache for prompts and generation results in a radix tree, enabling efficient prefix search, reuse, insertion, and eviction. We implement an LRU eviction policy and a cache-aware scheduling policy to enhance the cache hit rate. RadixAttention is compatible with techniques like continuous batching [60], paged attention [23], and tensor parallelism [44]. In addition, it introduces only negligible memory and time overhead when there is no cache hit.

**RadixAttention.** A radix tree is a data structure that serves as a space-efficient alternative to a classical trie (prefix tree). Unlike typical trees, the edges of a radix tree can be labeled not just with single elements but also with sequences of elements of varying lengths, significantly enhancing efficiency. In our system, we utilize a radix tree to manage a mapping between sequences of tokens, and their corresponding KV cache tensors. These KV cache tensors are stored in a non-contiguous, paged layout, where the size of each page is equivalent to one token. Because GPU memory is quickly filled by the KV cahce, we introduce a simple LRU eviction policy that evicts the least recently used leaf first. By evicting leaves first, we enable the re-use of their common ancestors until those ancestors become leaves and are also evicted.

---
## QUESTION infra-063  [B / single_fact]
**Q:** How much faster are FlashAttention-4's compile times than traditional C++ template-based approaches?

**Reference answer:** 20-30x faster.

**Required facts (accepted phrases):**
- fact 0: 20-30x  | accept: ['20-30x', '20 to 30', '20-30 times'] | chunks: ['shah_2026_flashattention4::s01::c00']

**Drafter notes:** single chunk

### GOLD CHUNK [shah_2026_flashattention4::s01::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. While FlashAttention-3 optimized attention for Hopper GPUs through asynchronous execution and warp specialization, it primarily targets the H100 architecture. The AI industry has rapidly transitioned to deploying Blackwellbased systems such as the B200 and GB200, which exhibit fundamentally different performance characteristics due to asymmetric hardware scaling: tensor core throughput doubles while other functional units (shared memory bandwidth, exponential units) scale more slowly or remain unchanged. We develop several techniques to address these shifting bottlenecks on Blackwell GPUs: (1) redesigned pipelines that exploit fully asynchronous MMA operations and larger tile sizes, (2) software-emulated exponential and conditional softmax rescaling that reduces non-matmul operations, and (3) leveraging tensor memory and the 2-CTA MMA mode to reduce shared memory traffic and atomic adds in the backward pass. We demonstrate that our method, FlashAttention-4, achieves up to 1.3 _×_ speedup over cuDNN 9.13 and 2.7 _×_ over Triton on B200 GPUs with BF16, reaching up to 1613 TFLOPs/s (71% utilization). Beyond algorithmic innovations, we implement FlashAttention-4 entirely in CuTe-DSL embedded in Python, achieving 20-30 _×_ faster compile times compared to traditional C++ template-based approaches while maintaining full expressivity.

---
## QUESTION arch-064  [A / named_chain]
**Q:** What beam-4 test BLEU did the multi-query model reach on WMT14 En-De, and what BLEU did the original Transformer big result achieve on the same pair?

**Reference answer:** The multi-query model had the highest BLEU of 28.5 with beam-4. The original Transformer reached 28.4 BLEU on WMT 2014 English-to-German.

**Required facts (accepted phrases):**
- fact 0: MQA 28.5 BLEU  | accept: ['28.5', '28.5 bleu'] | chunks: ['shazeer_2019_mqa::s13::c00']
- fact 1: Transformer 28.4 BLEU  | accept: ['28.4', '28.4 bleu'] | chunks: ['vaswani_2017_transformer::s02::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [shazeer_2019_mqa::s13::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.2 Model Quality**

Table 1 shows results for the machine-translation experiments. We decoded the dev set using greedy maximum-likelihood decoding and computed BLEU score with sacrebleu "sacrebleu -t wmt13 -l en-de -tok intl". We also list per-subword-token perplexity on the dev set. According to both of these metrics, the multi-query attention model seems to be slightly worse than the baseline, but much closer than any of the alternatives involving decreasing _h_ , _dk_ and _dv_ .

We validated the results by decoding the test set using both greedy decoding and beam search (beam 4, _α_ = 0 _._ 6), and evaluated with sacrebleu "sacrebleu -t wmt14 -l en-de -tok intl". Again, the multiquery model performed similarly to the baseline, and actually had the highest BLEU score (28.5) with beam-4 decoding.

Table 3 shows results for the billion-word language modeling benchmark. Models were evaluated by perword (not per-subword-token) perplexity on the dev set. The results paint a similar picture to the translation results. The multi-query attention model was slightly worse than the baseline, but significantly better than any of the alternatives involving decreasing _h_ , _dk_ and _dv_ .

### GOLD CHUNK [vaswani_2017_transformer::s02::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **Abstract**

The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. Our model achieves 28.4 BLEU on the WMT 2014 Englishto-German translation task, improving over the existing best results, including ensembles, by over 2 BLEU. On the WMT 2014 English-to-French translation task, our model establishes a new single-model state-of-the-art BLEU score of 41.8 after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models from the literature. We show that the Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data.

---
## QUESTION cross-035  [A / named_chain]
**Q:** InstructGPT's 1.3B model was preferred over which larger model, and Chinchilla matched Gopher's compute budget using how many parameters?

**Reference answer:** InstructGPT 1.3B outputs were preferred over those of the 175B GPT-3 despite 100x fewer parameters. Chinchilla used 70B parameters with 4x more data at Gopher's compute budget.

**Required facts (accepted phrases):**
- fact 0: Preferred over 175B GPT-3  | accept: ['175b', 'gpt-3', '175 billion'] | chunks: ['ouyang_2022_instructgpt::s01::c00']
- fact 1: Chinchilla has 70B parameters  | accept: ['70b', '70 billion'] | chunks: ['hoffmann_2022_chinchilla::s00::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [ouyang_2022_instructgpt::s01::c00]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **Abstract**

Making language models bigger does not inherently make them better at following a user’s intent. For example, large language models can generate outputs that are untruthful, toxic, or simply not helpful to the user. In other words, these models are not _aligned_ with their users. In this paper, we show an avenue for aligning language models with user intent on a wide range of tasks by fine-tuning with human feedback. Starting with a set of labeler-written prompts and prompts submitted through the OpenAI API, we collect a dataset of labeler demonstrations of the desired model behavior, which we use to fine-tune GPT-3 using supervised learning. We then collect a dataset of rankings of model outputs, which we use to further fine-tune this supervised model using reinforcement learning from human feedback. We call the resulting models _InstructGPT_ . In human evaluations on our prompt distribution, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having 100x fewer parameters. Moreover, InstructGPT models show improvements in truthfulness and reductions in toxic output generation while having minimal performance regressions on public NLP datasets. Even though InstructGPT still makes simple mistakes, our results show that fine-tuning with human feedback is a promising direction for aligning language models with human intent.

### GOLD CHUNK [hoffmann_2022_chinchilla::s00::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models**

**Jordan Hoffmann**<sup>_★_</sup> **, Sebastian Borgeaud**<sup>_★_</sup> **, Arthur Mensch**<sup>_★_</sup> **, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals and Laurent Sifre**<sup>_★_</sup>

> _★_ Equal contributions

**We investigate the optimal model size and number of tokens for training a transformer language model under a given compute budget. We find that current large language models are significantly undertrained, a consequence of the recent focus on scaling language models whilst keeping the amount of training data constant. By training over 400 language models ranging from 70 million to over 16 billion parameters on 5 to 500 billion tokens, we find that for compute-optimal training, the model size and the number of training tokens should be scaled equally: for every doubling of model size the number of training tokens should also be doubled. We test this hypothesis by training a predicted computeoptimal model,** **_Chinchilla_ , that uses the same compute budget as** **_Gopher_ but with 70B parameters and 4** × **more more data.** **_Chinchilla_ uniformly and significantly outperforms** **_Gopher_ (280B), GPT-3 (175B), Jurassic-1 (178B), and Megatron-Turing NLG (530B) on a large range of downstream evaluation tasks. This also means that** **_Chinchilla_ uses substantially less compute for fine-tuning and inference, greatly facilitating downstream usage. As a highlight,** **_Chinchilla_ reaches a state-of-the-art average accuracy of 67.5% on the MMLU benchmark, greater than a 7% improvement over** **_Gopher_ .**

---
## QUESTION cross-021  [A / distant_connection]
**Q:** Which resource limits incremental Transformer decoding speed according to the multi-query attention paper, and which quantity does the vLLM paper say is determined by how well KV cache memory is managed?

**Reference answer:** Shazeer says incremental decoding is limited by memory bandwidth needed to reload keys and values. vLLM says KV cache management determines the maximum batch size, and hence throughput.

**Required facts (accepted phrases):**
- fact 0: Limit is memory bandwidth  | accept: ['memory bandwidth', 'memory-bandwidth'] | chunks: ['shazeer_2019_mqa::s01::c00']
- fact 1: KV management determines maximum batch size  | accept: ['batch size', 'maximum batch size', 'batch'] | chunks: ['kwon_2023_pagedattention::s02::c02']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [shazeer_2019_mqa::s01::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **Abstract**

Multi-head attention layers, as used in the Transformer neural sequence model, are a powerful alternative to RNNs for moving information across and between sequences. While training these layers is generally fast and simple, due to parallelizability across the length of the sequence, incremental inference (where such paralleization is impossible) is often slow, due to the memory-bandwidth cost of repeatedly loading the large "keys" and "values" tensors. We propose a variant called multi-query attention, where the keys and values are shared across all of the different attention "heads", greatly reducing the size of these tensors and hence the memory bandwidth requirements of incremental decoding. We verify experimentally that the resulting models can indeed be much faster to decode, and incur only minor quality degradation from the baseline.

### GOLD CHUNK [kwon_2023_pagedattention::s02::c02]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

<!-- Start of picture text -->
Token states Reservation Internal frag. External frag.& Others<br>100 8.9<br>80 41.6 36.6<br>60 57.3<br>13.6 25.2 96.3<br>40 17.9<br>13.3<br>20 38.2<br>20.4 26.8<br>0<br>Orca Orca Orca vLLM<br>(Max) (Pow2) (Oracle)<br>KV cache usage (%)<br><!-- End of picture text -->

**Figure 2.** Average percentage of memory wastes in different LLM serving systems during the experiment in §6.2.

percentage of memory is used for other data, including activations – the ephemeral tensors created when evaluating the LLM. Since the model weights are constant and the activations only occupy a small fraction of the GPU memory, the way the KV cache is managed is critical in determining the maximum batch size. When managed inefficiently, the KV cache memory can significantly limit the batch size and consequently the throughput of the LLM, as illustrated in Fig. 1 (right).

In this paper, we observe that existing LLM serving systems [31, 60] fall short of managing the KV cache memory efficiently. This is mainly because they store the KV cache of a request in contiguous memory space, as most deep learning frameworks [33, 39] require tensors to be stored in contiguous memory. However, unlike the tensors in the traditional deep learning workloads, the KV cache has unique characteristics: it dynamically grows and shrinks over time as the model generates new tokens, and its lifetime and length are not known a priori. These characteristics make the existing systems’ approach significantly inefficient in two ways:

---
## QUESTION post-008  [A / hidden_target]
**Q:** What training length did ProLong use for its second 20B-token stage, and which inference-time method described in the YaRN paper allows more than 2x context extension with no fine-tuning?

**Reference answer:** ProLong's second stage trained at 512K length. The YaRN paper's Dynamic Scaling (Dynamic-YaRN) gives over 2x extension without fine-tuning.

**Required facts (accepted phrases):**
- fact 0: Second stage length is 512K  | accept: ['512k', '512k tokens', '512,000'] | chunks: ['gao_2024_prolong::s03::c00']
- fact 1: Method is Dynamic Scaling / Dynamic-YaRN  | accept: ['dynamic scaling', 'dynamic-yarn', 'dynamic yarn', 'dynamic ntk'] | chunks: ['peng_2023_yarn::s01::c02']

**Drafter notes:** Different papers supply each fact.

### GOLD CHUNK [gao_2024_prolong::s03::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **Abstract** > **Takeaways for continued training of long-context models**

- **Evaluation** (§2): We target a range of long-context downstream tasks instead of perplexity or needle-in-a-haystack, while checking if the short-context performance is preserved. We evaluate models after SFT, which produces a clearer signal on long-context tasks.

- **Data engineering** (§3): We conduct a series of ablations at a 5B-token scale. We find that using code repositories and long books as long-context data and mixing them with high-quality short-context data is crucial for both long-context performance and retaining the short-context capabilities of the pre-trained model.

- **Scaling the data and the length** (§4): We scale up the training to 20B tokens at a 64K training length and 20B tokens at a 512K training length. Surprisingly, training on contexts longer than the evaluation length yields additional benefits.

- **Supervised fine-tuning** (§5): We find that SFT with standard, short-context instruction datasets is sufficient for achieving good performance. Contrary to previous study, long synthetic instruction data does not boost the result in our setting.

- **ProLong models** (§6): We present our final recipe and evaluation results here. All our code, data, and models are made publically available.

> _∗_ Equal contribution and corresponding authors.

> 1Our code, data, and models are available at https://github.com/princeton-nlp/ProLong.

1

How to Train Long-Context Language Models (Effectively)

### GOLD CHUNK [peng_2023_yarn::s01::c02]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 1 INTRODUCTION

YaRN reaches state-of-the-art performances in context window extensions after fine-tuning on less than _∼_ 0.1% of the original pre-training data. In the meantime, by combining with the inference-time technique called Dynamic Scaling, the Dynamic-YaRN allows for more than 2x context window extension without any fine-tuning.

---
## QUESTION infra-025  [A / distant_connection]
**Q:** FlashAttention-4 says it follows the Hopper kernel in synchronizing its two softmax warpgroups. Which synchronization instruction does the Hopper kernel use to force GEMMs of one warpgroup ahead of the other, and which separate warpgroup in the Blackwell kernel takes output rescaling off the critical path?

**Reference answer:** FlashAttention-3 uses bar.sync barriers. FlashAttention-4 gives output rescaling to a dedicated correction warpgroup.

**Required facts (accepted phrases):**
- fact 0: Instruction bar.sync  | accept: ['bar.sync', 'bar sync'] | chunks: ['shah_2024_flashattention3::s07::c03']
- fact 1: Correction warpgroup  | accept: ['correction', 'correction warpgroup', 'correction warp'] | chunks: ['shah_2026_flashattention4::s07::c00']

**Drafter notes:** bar.sync only in fa3 s07c03; correction warpgroup in fa4 s07c00.

### GOLD CHUNK [shah_2024_flashattention3::s07::c03]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

Since the exponential is performed by a separate hardware unit (the multi-function unit), ideally we’d want the exponential calculation to be scheduled when the Tensor Cores are performing the matmul. To do so, we use synchronization barriers ( `bar.sync` instructions) to force the GEMMs (GEMM1 – **PV** of one iteration, and GEMM0 – **QK**<sup>⊤</sup> of the next iteration) of warpgroup 1 to be scheduled before the GEMMs of warpgroup 2. As a result, the softmax of warpgroup 1 will be scheduled while warpgroup 2 is performing its GEMMs. Then the roles swap, with warpgroup 2 doing softmax while warpgroup 1 doing GEMMs (hence, “pingpong” scheduling). This is illustrated

> 5The CUDA programming guide specifies that 16 operations of special functions can be performed per streaming multiprocessor (SM) per clock cycle. We multiply 16 by 132 SMs and 1830 MHz clock speed to get 3.9 TFLOPS of special functions.

5

in Fig. 1. Though in practice the pingpong scheduling is not as clean as depicted in the figure, we generally find this to improve performance (e.g., from 570 TFLOPS to 620-640 TFLOPS for FP16 forward with head dimension 128 and sequence length 8192).

Figure 1: Pingpong scheduling for 2 warpgroups to overlap softmax and GEMMs: the softmax of one warpgroup should be scheduled when the GEMMs of another warpgroup are running. The same color denotes the same iteration.

**Attention variants** For multi-query attention [51] and grouped query attention [3], we follow the approach in FlashAttention-2 and adjust the tensor indexing to avoid duplicating **K** and **V** in HBM.

### GOLD CHUNK [shah_2026_flashattention4::s07::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **3 Algorithm** > **3.1 Attention forward pass** > **3.1.2 New pipeline to overlap matmul and softmax**

Since the Blackwell architecture doubled the tensor core flops again, taking care to overlap softmax and tensor core operations is even more crucial than on Hopper. We follow a ping-pong schedule similar to FA-3, where two tiles of the output are computed per thread block. While one tile’s tensor core operations are executed, the other tile computes softmax. While Hopper tensor cores hold the accumulator in registers, with four threads per row in an interleaved pattern, Blackwell tensor cores hold their accumulators in tensor memory. Additionally, a single accumulator tile on Blackwell is 128 by 128 elements large, where Hopper’s tile size was 64 by 128.

The natural way to distribute work across these tiles is then to have two warpgroups of 128

6

threads each, with each thread processing an entire row. This eliminates the need for inter-warp shuffles to reduce the row max, and for multiple statistics registers per thread. Just like with FA-3, we explicitly synchronize the two softmax warpgroups to not overlap in their critical section, which is the part of exponential computation. Each softmax warpgroup proceeds by first loading the entire row into registers, then computing the maximum, then computing the softmax (i.e., subtract the max, rescale, exponentiate, convert to input precision), and finally computing the row sum.

Another difference from FA-3 is that since we transfer **P** via tensor memory rather than register file, we can decouple the rescaling of the output to a separate “correction” warpgroup and thus take it out of the critical path.
