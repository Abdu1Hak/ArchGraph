# Chain verification shard 2 of 2 (31 questions)

---
## QUESTION chainC-001  [A / strong_chain]
**Q:** Double throughput on Hopper comes from the 8-bit floating-point tensor-core format that FlashAttention-3 targets. Which cheap scoring module in a later DeepSeek release is said to benefit from that format?

**Reference answer:** The lightning indexer, which scores preceding tokens to select the top-k key-value entries, is cheap because it has only a small number of heads and can be implemented in FP8.

**Bridge entity (unnamed in the question):** FP8  aliases: ['FP8 Tensor Cores']

**Required facts (accepted phrases):**
- fact 0: bridge format is FP8 | accept: ['fp8', '8-bit floating point', 'fp8 tensor cores'] | chunks: ['shah_2024_flashattention3::s02::c02']
- fact 1: component is the lightning indexer | accept: ['fp8', '8-bit floating point'] | chunks: ['deepseek_2025_v32_dsa::s03::c00']
- fact 2: it has few heads | accept: ['small number of heads', 'few heads', 'small head count'] | chunks: ['deepseek_2025_v32_dsa::s03::c00']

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
## QUESTION chainC-017  [A / strong_chain]
**Q:** Which 2025 design targets the units FlashAttention-3 drives via WGMMA and TMA, and balances what quantity?

**Reference answer:** Native Sparse Attention optimizes blockwise sparse attention for Tensor Core utilization and memory access, ensuring balanced arithmetic intensity.

**Bridge entity (unnamed in the question):** Tensor Cores  aliases: ['Tensor Core']

**Required facts (accepted phrases):**
- fact 0: units are Tensor Cores | accept: ['tensor core', 'tensor cores'] | chunks: ['shah_2024_flashattention3::s02::c02']
- fact 1: balanced arithmetic intensity | accept: ['arithmetic intensity', 'balanced arithmetic intensity'] | chunks: ['deepseek_2025_nsa::s02::c03']

### GOLD CHUNK [shah_2024_flashattention3::s02::c02]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **1 Introduction**

More fundamentally, FlashAttention-2’s algorithm adheres to a simplified synchronous model and makes no explicit use of asynchrony and low-precision in its design. Asynchrony is a result of hardware specialization to accelerate the most important operations in a ML workload: specific hardware units performing matrix multiplication (Tensor Cores) or memory loading (Tensor Memory Accelerator – TMA), separate from the rest of the CUDA cores performing logic, integer, and floating point computation. Low precision such as FP8 in Hopper and FP4 in Blackwell, continuing the trend of FP16 (Pascal in 2017) and BF16 (Ampere in 2020), is a proven technique to get double or quadruple throughput for the same power and chip area. We review the capabilities afforded by Hopper in these directions in §2.2. The technical challenge is to redesign FlashAttention-2 to make use of these hardware features: asynchrony requires overlapping computation between matmul and softmax even though one depends on the output of the other, and low-precision requires care to minimize quantization error, especially in the case of outlier features in LLMs [20, 54].

To this end, we propose FlashAttention-3, which contributes and synthesizes three new ideas to further improve performance on newer GPU architectures:<sup>1</sup>

1. **Producer-Consumer asynchrony:** We define a warp-specialized software pipelining scheme that exploits the asynchronous execution of data movement and Tensor Cores by splitting producers and consumers of data into separate warps, thereby extending the algorithm’s ability to hide memory and instruction issue latencies.

### GOLD CHUNK [deepseek_2025_nsa::s02::c03]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

Figure 2 | Overview of NSA’s architecture. Left: The framework processes input sequences through three parallel attention branches: For a given query, preceding keys and values are processed into compressed attention for coarse-grained patterns, selected attention for important token blocks, and sliding attention for local context. Right: Visualization of different attention patterns produced by each branch. Green areas indicate regions where attention scores need to be computed, while white areas represent regions that can be skipped.

we implement specialized kernels to maximize its practical efficiency. NSA introduces two core innovations corresponding to the key requirements above: (1) Hardware-aligned system: Optimize blockwise sparse attention for Tensor Core utilization and memory access, ensuring balanced arithmetic intensity. (2) Training-aware design: Enable stable end-to-end training through efficient algorithms and backward operators. This optimization enables NSA to support both efficient deployment and end-to-end training.

---
## QUESTION chainC-018  [A / strong_chain]
**Q:** Which other paper benchmarks its kernels against the Python-embedded kernel language that FlashAttention-4 beats by 2.7x, and on what GPU?

**Reference answer:** The Native Sparse Attention paper compares kernel speed with optimized Triton implementations on A100 GPUs.

**Bridge entity (unnamed in the question):** Triton  aliases: ['Triton implementation']

**Required facts (accepted phrases):**
- fact 0: language is Triton | accept: ['triton', 'openai triton'] | chunks: ['shah_2026_flashattention4::s01::c00']
- fact 1: A100 GPUs | accept: ['a100', 'a100 gpu', 'a100 gpus'] | chunks: ['deepseek_2025_nsa::s02::c04']

### GOLD CHUNK [shah_2026_flashattention4::s01::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. While FlashAttention-3 optimized attention for Hopper GPUs through asynchronous execution and warp specialization, it primarily targets the H100 architecture. The AI industry has rapidly transitioned to deploying Blackwellbased systems such as the B200 and GB200, which exhibit fundamentally different performance characteristics due to asymmetric hardware scaling: tensor core throughput doubles while other functional units (shared memory bandwidth, exponential units) scale more slowly or remain unchanged. We develop several techniques to address these shifting bottlenecks on Blackwell GPUs: (1) redesigned pipelines that exploit fully asynchronous MMA operations and larger tile sizes, (2) software-emulated exponential and conditional softmax rescaling that reduces non-matmul operations, and (3) leveraging tensor memory and the 2-CTA MMA mode to reduce shared memory traffic and atomic adds in the backward pass. We demonstrate that our method, FlashAttention-4, achieves up to 1.3 _×_ speedup over cuDNN 9.13 and 2.7 _×_ over Triton on B200 GPUs with BF16, reaching up to 1613 TFLOPs/s (71% utilization). Beyond algorithmic innovations, we implement FlashAttention-4 entirely in CuTe-DSL embedded in Python, achieving 20-30 _×_ faster compile times compared to traditional C++ template-based approaches while maintaining full expressivity.

### GOLD CHUNK [deepseek_2025_nsa::s02::c04]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

We evaluate NSA through comprehensive experiments on real-world language corpora. Pretraining on a 27B-parameter transformer backbone with 260B tokens, we assess NSA’s performance across general language evaluations, long-context evaluations, and chain-of-thought reasoning evaluation. We further compare the kernel speed on A100 GPUs with optimized Triton (Tillet et al., 2019) implementations. Experimental results demonstrate that NSA achieves comparable or superior performance to full attention baseline, while outperforming existing sparse attention approaches. Additionally, NSA delivers substantial speedups across decoding, forward, and backward stages compared to Full Attention, with the speedup ratio increasing for longer sequences. These results validate that our hierarchical sparse attention design effectively balances model capability and computational efficiency.

---
## QUESTION chainC-023  [A / strong_chain]
**Q:** FlashAttention-3 re-indexes K and V for two head-sharing variants. Who proposed the earlier one, and what did it relieve?

**Reference answer:** Shazeer (2019) proposed multi-query attention to relieve the memory-bandwidth cost of repeatedly loading the large keys and values tensors during incremental inference.

**Bridge entity (unnamed in the question):** multi-query attention  aliases: ['MQA', 'multi-query']

**Required facts (accepted phrases):**
- fact 0: variant is multi-query attention | accept: ['multi-query attention', 'mqa', 'multi query attention'] | chunks: ['shah_2024_flashattention3::s07::c03']
- fact 1: memory bandwidth bottleneck | accept: ['memory bandwidth', 'memory-bandwidth'] | chunks: ['shazeer_2019_mqa::s01::c00']

### GOLD CHUNK [shah_2024_flashattention3::s07::c03]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

Since the exponential is performed by a separate hardware unit (the multi-function unit), ideally we’d want the exponential calculation to be scheduled when the Tensor Cores are performing the matmul. To do so, we use synchronization barriers ( `bar.sync` instructions) to force the GEMMs (GEMM1 – **PV** of one iteration, and GEMM0 – **QK**<sup>⊤</sup> of the next iteration) of warpgroup 1 to be scheduled before the GEMMs of warpgroup 2. As a result, the softmax of warpgroup 1 will be scheduled while warpgroup 2 is performing its GEMMs. Then the roles swap, with warpgroup 2 doing softmax while warpgroup 1 doing GEMMs (hence, “pingpong” scheduling). This is illustrated

> 5The CUDA programming guide specifies that 16 operations of special functions can be performed per streaming multiprocessor (SM) per clock cycle. We multiply 16 by 132 SMs and 1830 MHz clock speed to get 3.9 TFLOPS of special functions.

5

in Fig. 1. Though in practice the pingpong scheduling is not as clean as depicted in the figure, we generally find this to improve performance (e.g., from 570 TFLOPS to 620-640 TFLOPS for FP16 forward with head dimension 128 and sequence length 8192).

Figure 1: Pingpong scheduling for 2 warpgroups to overlap softmax and GEMMs: the softmax of one warpgroup should be scheduled when the GEMMs of another warpgroup are running. The same color denotes the same iteration.

**Attention variants** For multi-query attention [51] and grouped query attention [3], we follow the approach in FlashAttention-2 and adjust the tensor indexing to avoid duplicating **K** and **V** in HBM.

### GOLD CHUNK [shazeer_2019_mqa::s01::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **Abstract**

Multi-head attention layers, as used in the Transformer neural sequence model, are a powerful alternative to RNNs for moving information across and between sequences. While training these layers is generally fast and simple, due to parallelizability across the length of the sequence, incremental inference (where such paralleization is impossible) is often slow, due to the memory-bandwidth cost of repeatedly loading the large "keys" and "values" tensors. We propose a variant called multi-query attention, where the keys and values are shared across all of the different attention "heads", greatly reducing the size of these tensors and hence the memory bandwidth requirements of incremental decoding. We verify experimentally that the resulting models can indeed be much faster to decode, and incur only minor quality degradation from the baseline.

---
## QUESTION chainC-021  [A / strong_chain]
**Q:** Which 2024 pre-training report claims the first validation of the Hopper-era 8-bit float on an extremely large model, and how many GPU hours did its pre-training take?

**Reference answer:** DeepSeek-V3 claims the first validation of FP8 training at extreme scale, and pre-training took 2.664M H800 GPU hours on 14.8T tokens.

**Bridge entity (unnamed in the question):** FP8  aliases: ['FP8 mixed precision']

**Required facts (accepted phrases):**
- fact 0: format is FP8 | accept: ['fp8', '8-bit floating point'] | chunks: ['shah_2024_flashattention3::s02::c02']
- fact 1: 2.664M GPU hours | accept: ['2.664m', '2.664 million', '2664k'] | chunks: ['deepseek_2024_v3::s05::c00']

### GOLD CHUNK [shah_2024_flashattention3::s02::c02]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **1 Introduction**

More fundamentally, FlashAttention-2’s algorithm adheres to a simplified synchronous model and makes no explicit use of asynchrony and low-precision in its design. Asynchrony is a result of hardware specialization to accelerate the most important operations in a ML workload: specific hardware units performing matrix multiplication (Tensor Cores) or memory loading (Tensor Memory Accelerator – TMA), separate from the rest of the CUDA cores performing logic, integer, and floating point computation. Low precision such as FP8 in Hopper and FP4 in Blackwell, continuing the trend of FP16 (Pascal in 2017) and BF16 (Ampere in 2020), is a proven technique to get double or quadruple throughput for the same power and chip area. We review the capabilities afforded by Hopper in these directions in §2.2. The technical challenge is to redesign FlashAttention-2 to make use of these hardware features: asynchrony requires overlapping computation between matmul and softmax even though one depends on the output of the other, and low-precision requires care to minimize quantization error, especially in the case of outlier features in LLMs [20, 54].

To this end, we propose FlashAttention-3, which contributes and synthesizes three new ideas to further improve performance on newer GPU architectures:<sup>1</sup>

1. **Producer-Consumer asynchrony:** We define a warp-specialized software pipelining scheme that exploits the asynchronous execution of data movement and Tensor Cores by splitting producers and consumers of data into separate warps, thereby extending the algorithm’s ability to hide memory and instruction issue latencies.

### GOLD CHUNK [deepseek_2024_v3::s05::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Pre-Training: Towards Ultimate Training Efficiency**

- We design an FP8 mixed precision training framework and, for the first time, validate the feasibility and effectiveness of FP8 training on an extremely large-scale model.

- Through the co-design of algorithms, frameworks, and hardware, we overcome the communication bottleneck in cross-node MoE training, achieving near-full computationcommunication overlap. This significantly enhances our training efficiency and reduces the training costs, enabling us to further scale up the model size without additional overhead.

- At an economical cost of only 2.664M H800 GPU hours, we complete the pre-training of DeepSeek-V3 on 14.8T tokens, producing the currently strongest open-source base model. The subsequent training stages after pre-training require only 0.1M GPU hours.

---
## QUESTION chainB-002  [A / strong_chain]
**Q:** DeepSeek-V4 strengthens the conventional residual connections between adjacent blocks with a variant of Hyper-Connections that constrains the residual mapping to a manifold. What extra training-time overhead did the original paper of that variant report when the residual stream is widened 4x?

**Reference answer:** The variant is mHC (manifold-constrained hyper-connections). Its paper reports only 6.7% additional training time at expansion rate n=4.

**Bridge entity (unnamed in the question):** mHC  aliases: ['Manifold-Constrained Hyper-Connections']

**Required facts (accepted phrases):**
- fact 0: bridge identity: mHC | accept: ['mhc', 'manifold-constrained hyper-connections'] | chunks: ['deepseek_2026_v4::s07::c00']
- fact 1: 6.7% overhead | accept: ['6.7%', '6.7 percent'] | chunks: ['deepseek_2025_mhc::s03::c04']

### GOLD CHUNK [deepseek_2026_v4::s07::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **2. Architecture** > **2.2. Manifold-Constrained Hyper-Connections**

As shown in Figure 2, DeepSeek-V4 series incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) to strengthen the conventional residual connections between adjacent Transformer blocks. Compared with naive Hyper-Connections (HC) (Zhu et al., 2025), the core idea of _m_ HC is to constrain the residual mapping onto a specific manifold, and thus enhance the stability of signal propagation across layers while preserving model expressivity. This subsection briefly introduces the standard HC and describes how we design _m_ HC for stable training.

**Standard Hyper-Connections.** The standard HC expands the width of the residual stream by a factor of _𝑛_ hc. Specifically, the shape of the residual stream is expanded from **R**<sup>_𝑑_</sup> to **R**<sup>_𝑛_hc×</sup><sup>_𝑑_</sup> , where _𝑑_ is the hidden size of the actual layer input. Let _𝑋𝑙_ = [ **x** _𝑙_ ,1; _. . ._ ; **x** _𝑙_ , _𝑛_ hc]<sup>_𝑇_</sup> ∈ **R**<sup>_𝑛_hc×</sup><sup>_𝑑_</sup> be the residual state before the _𝑙_ -th layer. HC introduces three linear mappings: an input mapping _𝐴𝑙_ ∈ **R**<sup>1×</sup><sup>_𝑛_hc</sup> , a residual transformation _𝐵𝑙_ ∈ **R**<sup>_𝑛_hc×</sup><sup>_𝑛_hc</sup> , and an output mapping _𝐶𝑙_ ∈ **R**<sup>_𝑛_hc×1</sup> . The update of the residual state is then formulated as:

<!-- Start of picture text -->
𝑋𝑙 +1 = 𝐵𝑙 𝑋𝑙 +  𝐶𝑙 F 𝑙 ( 𝐴𝑙 𝑋𝑙 ), (1)<br><!-- End of picture text -->

where F _𝑙_ denotes the _𝑙_ -th layer (e.g., an MoE layer), whose input and output shapes are both **R**<sup>_𝑑_</sup> . Note that the actual layer input _𝐴𝑙 𝑋𝑙_ ∈ **R**<sup>_𝑑_</sup> is also _𝑑_ -dimensional, so the expanded residual

7

### GOLD CHUNK [deepseek_2025_mhc::s03::c04]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

Extensive experiments on language model pretraining demonstrate that _m_ HC exhibits exceptional stability and scalability while maintaining the performance advantages of HC. Inhouse large-scale training indicates that _m_ HC supports training at scale and introduces only a 6.7% additional time overhead when expansion rate _𝑛_ = 4.

---
## QUESTION chainB-007  [A / strong_chain]
**Q:** The uptrained models in the grouped-query attention paper are initialized from public checkpoints of one encoder-decoder family. When a paper tested gated-unit feed-forward variants on that same family's base architecture, which regularization setting did its pre-training recipe drop relative to the original recipe?

**Reference answer:** The family is T5 (T5.1.1 checkpoints). The GLU-variants paper pre-trained with no dropout, its main departure from the original recipe.

**Bridge entity (unnamed in the question):** T5  aliases: ['T5.1.1']

**Required facts (accepted phrases):**
- fact 0: bridge identity: T5 | accept: ['t5', 't5.1.1'] | chunks: ['ainslie_2023_gqa::s05::c00']
- fact 1: no dropout | accept: ['no dropout', 'without dropout', 'dropout'] | chunks: ['shazeer_2020_glu::s06::c00']

### GOLD CHUNK [ainslie_2023_gqa::s05::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **3 Experiments** > **3.1 Experimental setup**

**Configurations** All models are based on the T5.1.1 architecture (Raffel et al., 2020), implemented with JAX (Bradbury et al., 2018), Flax (Heek et al., 2020), and Flaxformer<sup>1</sup> . For our main experiments we consider T5 Large and XXL with multi-head attention, as well as uptrained versions of T5 XXL with multi-query and grouped-query attention. We use the Adafactor optimizer with the same hyperparameters and learning rate schedule as T5 (Raffel et al., 2020). We apply MQA and GQA to decoder self-attention and cross-attention, but not encoder self-attention.

**Uptraining** Uptrained models are initialized from public T5.1.1 checkpoints. The key and value heads are mean-pooled to the appropriate MQA or GQA structure, and then pre-trained for a further _α_ proportion of original pre-training steps with the original pre-training setup and dataset from (Raffel et al., 2020). For _α_ = 0 _._ 05, training took approximately 600 TPUv3 chip-days.

**Data** We evaluate on summarization datasets CNN/Daily Mail (Nallapati et al., 2016), arXiv and PubMed (Cohan et al., 2018), MediaSum (Zhu et al., 2021), and Multi-News (Fabbri et al., 2019);

1https://github.com/google/flaxformer

|**Model**|**Tinfer**|**Average**|**CNN**|**arXiv**|**PubMed**|**MediaSum**|**MultiNews**|**WMT**|**TriviaQA**|
|---|---|---|---|---|---|---|---|---|---|
||**s**||**R1**|**R1**|**R1**|**R1**|**R1**|**BLEU**|**F1**|
|MHA-Large|0.37|46.0|42.9|44.6|46.2|35.5|46.6|27.7|78.2|
|MHA-XXL|1.51|47.2|43.8|45.6|47.5|36.4|46.9|28.4|81.9|
|MQA-XXL|0.24|46.6|43.0|45.0|46.9|36.1|46.5|28.5|81.3|
|GQA-8-XXL|0.28|47.1|43.5|45.4|47.7|36.3|47.2|28.4|81.6|

### GOLD CHUNK [shazeer_2020_glu::s06::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **3 Experiments on Text-to-Text Transfer Transformer (T5)** > **3.2 Pre-Training and Perplexity Results**

Identically to [Raffel et al., 2019], we pre-train for 524,288 steps on the span-filling objective on the C4 dataset. Each training batch consists of 128 examples, each of which has an input of 512 tokens and an output of 114 tokens, the output containing multiple spans of tokens which were deleted from the input<sup>2</sup> . Similarly to [Raffel et al., 2019], we use the Adafactor optimizer [Shazeer and Stern, 2018] and an inversesquare-root learning-rate schedule. We also decay the learning rate linearly for the final 10 percent of the training steps. Our main departure from [Raffel et al., 2019] is that we use no dropout during pre-training. We find this to produce superior results. We compute the log-perplexity on the training objective on a heldout shard of C4, which we believe to be a good indicator of model quality. For each model architecture, we also trained four models for a shorter period (65,536 steps) to measure inter-run variability. The results are listed in table 1. The GEGLU and SwiGLU variants produce the best perplexities.

---
## QUESTION chainA-016  [A / strong_chain]
**Q:** A compute-optimal scaling paper's table lists a 175B model trained on 300B tokens. How much more often did the human-feedback-tuned variant of that model give truthful and informative answers on TruthfulQA?

**Reference answer:** The 175B model is GPT-3. InstructGPT produced truthful and informative answers about twice as often as GPT-3.

**Bridge entity (unnamed in the question):** GPT-3  aliases: []

**Required facts (accepted phrases):**
- fact 0: bridge is GPT-3 | accept: ['gpt-3', 'gpt3'] | chunks: ['hoffmann_2022_chinchilla::s01::c04']
- fact 1: twice as often | accept: ['twice', '2x', 'two times'] | chunks: ['ouyang_2022_instructgpt::s02::c04']

### GOLD CHUNK [hoffmann_2022_chinchilla::s01::c04]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

|Model|Size (# Parameters)|Training Tokens|
|---|---|---|
|LaMDA (Thoppilan et al.,2022)|137 Billion|168 Billion|
|GPT-3 (Brown et al.,2020)|175 Billion|300 Billion|
|Jurassic (Lieber et al.,2021)|178 Billion|300 Billion|
|_Gopher_(Rae et al.,2021)|280 Billion|300 Billion|
|MT-NLG 530B (Smith et al.,2022)|530 Billion|270 Billion|
|_Chinchilla_|70 Billion|1.4 Trillion|

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c04]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

**InstructGPT models show improvements in truthfulness over GPT-3.** On the TruthfulQA benchmark, InstructGPT generates truthful and informative answers about twice as often as GPT-3. Our results are equally strong on the subset of questions that were not adversarially selected against GPT-3. On “closed-domain” tasks from our API prompt distribution, where the output should not contain information that is not present in the input (e.g. summarization and closed-domain QA), InstructGPT models make up information not present in the input about half as often as GPT-3 (a 21% vs. 41% hallucination rate, respectively).

**InstructGPT shows small improvements in toxicity over GPT-3, but not bias.** To measure toxicity, we use the RealToxicityPrompts dataset (Gehman et al., 2020) and conduct both automatic and human evaluations. InstructGPT models generate about 25% fewer toxic outputs than GPT-3 when prompted to be respectful. InstructGPT does not significantly improve over GPT-3 on the Winogender (Rudinger et al., 2018) and CrowSPairs (Nangia et al., 2020) datasets.

**We can minimize performance regressions on public NLP datasets by modifying our RLHF fine-tuning procedure.** During RLHF fine-tuning, we observe performance regressions compared to GPT-3 on certain public NLP datasets, notably SQuAD (Rajpurkar et al., 2018), DROP (Dua et al., 2019), HellaSwag (Zellers et al., 2019), and WMT 2015 French to English translation (Bojar et al., 2015). This is an example of an “alignment tax” since our alignment procedure comes at the cost of

3

---
## QUESTION chainB-015  [A / strong_chain]
**Q:** A paper on rotation-based position encoding reviews an earlier approach that adds a predefined sine-and-cosine function of position to the inputs. In the earlier paper, to how many P100 GPUs and how many hours of training does the strong translation result correspond?

**Reference answer:** The earlier approach comes from the original Transformer paper (sinusoidal positional encoding), which reached a new state of the art after as little as twelve hours on eight P100 GPUs.

**Bridge entity (unnamed in the question):** Transformer  aliases: []

**Required facts (accepted phrases):**
- fact 0: bridge identity: Transformer | accept: ['transformer', 'vaswani'] | chunks: ['su_2021_rope::s04::c00']
- fact 1: eight P100 GPUs | accept: ['eight', '8'] | chunks: ['vaswani_2017_transformer::s03::c01']

### GOLD CHUNK [su_2021_rope::s04::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **2 Background and Related Work** > **2.2 Absolute position embedding**

A typical choice of Equation (1) is

<!-- Start of picture text -->
ft : t∈{q,k,v} ( x i, i ) :=  W  t : t∈{q,k,v} ( x i  +  p i ) , (3)<br><!-- End of picture text -->

where **_p_** _i ∈_ R<sup>_d_</sup> is a d-dimensional vector depending of the position of token **_x_** _i_ . Previous work Devlin et al. [2019], Lan et al. [2020], Clark et al. [2020], Radford et al. [2019], Radford and Narasimhan [2018] introduced the use of a set of trainable vectors **_p_** _i ∈{_ **_p_** _t}_<sup>_L_</sup> _t_ =1<sup>, where</sup><sup>_L_is the maximum sequence length.The authors of Vaswani et al. [2017] have</sup> proposed to generate **_p_** _i_ using the sinusoidal function.

<!-- Start of picture text -->
= sin( k/ 10000 2 t/d )<br>(4)<br>� pp i,i, 22 tt +1 = cos( k/ 10000 2 t/d )<br><!-- End of picture text -->

in which **_p_** _i,_ 2 _t_ is the 2 _t_<sup>_th_</sup> element of the d-dimensional vector **_p_** _i_ . In the next section, we show that our proposed RoPE is related to this intuition from the sinusoidal function perspective. However, instead of directly adding the position to the context representation, RoPE proposes to incorporate the relative position information by multiplying with the sinusoidal functions.

### GOLD CHUNK [vaswani_2017_transformer::s03::c01]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **1 Introduction**

In this work we propose the Transformer, a model architecture eschewing recurrence and instead relying entirely on an attention mechanism to draw global dependencies between input and output. The Transformer allows for significantly more parallelization and can reach a new state of the art in translation quality after being trained for as little as twelve hours on eight P100 GPUs.

---
## QUESTION chainD-006  [A / strong_chain]
**Q:** DeepSeek-V3 introduced a load-balancing approach for expert routing that avoids a dominant auxiliary penalty. In the 2026 successor, which small extra loss supplements it, and which function replaced Sigmoid for computing expert affinity scores?

**Reference answer:** The approach is the auxiliary-loss-free strategy. V4 adds a slight sequence-wise balance loss and computes affinity with Sqrt(Softplus) instead of Sigmoid.

**Bridge entity (unnamed in the question):** auxiliary-loss-free  aliases: ['auxiliary-loss-free strategy']

**Required facts (accepted phrases):**
- fact 0: Bridge is auxiliary-loss-free balancing | accept: ['auxiliary-loss-free', 'aux-loss-free', 'auxiliary loss free'] | chunks: ['deepseek_2024_v3::s04::c00']
- fact 1: Sequence-wise balance loss | accept: ['sequence-wise balance loss', 'sequence-wise', 'sequence wise'] | chunks: ['deepseek_2026_v4::s06::c00']
- fact 2: Sqrt(Softplus) | accept: ['softplus', 'sqrt softplus'] | chunks: ['deepseek_2026_v4::s06::c00']

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

### GOLD CHUNK [deepseek_2026_v4::s06::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **2. Architecture** > **2.1. Designs Inherited from DeepSeek-V3**

**Mixture-of-Experts.** As previous DeepSeek-series models (DeepSeek-AI, 2024; DeepSeek-AI, 2024), DeepSeek-V4 series also adopt the DeepSeekMoE paradigm (Dai et al., 2024) for FeedForward Networks (FFNs), which sets fine-grained routed experts and shared experts. Different from DeepSeek-V3, we change the activation function that computes the affinity scores from Sigmoid(·) into Sqrt(Softplus(·)). For load balancing, we also employ the auxiliary-loss-free strategy (DeepSeek-AI, 2024; Wang et al., 2024a), augmented by a slight sequence-wise balance loss that prevents extreme imbalance within individual sequences. For DeepSeek-V4, we remove the constraint on the number of routing target nodes, and carefully redesign the parallelism strategy to maintain training efficiency. Furthermore, compared with DeepSeek-V3, we replace the dense FFN layers in the initial several Transformer blocks with MoE layers that employ Hash routing (Roller et al., 2021). The Hash routing strategy determines the target experts of each token according to a predefined hash function with regard to the input token ID.

**Multi-Token Prediction.** As DeepSeek-V3, DeepSeek-V4 series also set MTP modules and objectives. Given that the MTP strategy has been validated in DeepSeek-V3, we adopt the same strategy for DeepSeek-V4 series without modification.

---
## QUESTION chainB-008  [A / strong_chain]
**Q:** DeepSeek-V3.2 continues from V3.1-Terminus and instantiates its lightning-indexer sparse attention under a compression scheme from a predecessor. How many parameters does the predecessor activate per token?

**Reference answer:** The scheme is Multi-head Latent Attention (MLA), introduced in DeepSeek-V2, which activates 21B parameters per token out of 236B.

**Bridge entity (unnamed in the question):** MLA  aliases: ['Multi-head Latent Attention']

**Required facts (accepted phrases):**
- fact 0: bridge identity: MLA | accept: ['mla', 'multi-head latent attention'] | chunks: ['deepseek_2025_v32_dsa::s03::c01']
- fact 1: 21B activated parameters | accept: ['21b', '21 billion'] | chunks: ['deepseek_2024_v2::s01::c00']

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

<!-- Start of picture text -->
u 𝑡 = Attn � h 𝑡 , � c 𝑠 �� 𝐼𝑡 , 𝑠 ∈ Top-k� 𝐼𝑡 ,:���. (2)<br><!-- End of picture text -->

**Instantiate DSA Under MLA.** For the consideration of continued training from DeepSeekV3.1-Terminus, we instantiate DSA based on MLA (DeepSeek-AI, 2024) for DeepSeek-V3.2. At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency (Yuan et al., 2025). Therefore, we implement DSA based on the MQA (Shazeer, 2019) mode of MLA<sup>1</sup> , where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token. The DSA architecture based on MLA is illustrated in Figure 2. We also provide an open-source implementation of DeepSeek-V3.2<sup>2</sup> to specify the details unambiguously.

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION chainA-015  [A / strong_chain]
**Q:** A 2025 paper extends a compute-optimal scaling law to cover architectural factors. Over what range of training-token counts did the authors of that law train their model configurations?

**Reference answer:** The law is Chinchilla. Its models were trained on 5B to over 400B tokens.

**Bridge entity (unnamed in the question):** Chinchilla  aliases: []

**Required facts (accepted phrases):**
- fact 0: bridge is Chinchilla | accept: ['chinchilla', 'chinchilla scaling law'] | chunks: ['bian_2025_arch_scaling::s03::c01']
- fact 1: 5B to 400B tokens | accept: ['5b', '400b'] | chunks: ['hoffmann_2022_chinchilla::s01::c02']

### GOLD CHUNK [bian_2025_arch_scaling::s03::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 1 INTRODUCTION

To address this question, a recent study Sardana et al. (2023) proposed scaling laws that incorporate the total FLOPs from both training and inference. However, their formulation requires estimating the total number of tokens generated over a model’s entire lifespan. Because inference is performed repeatedly during deployment, this assumption renders the proposed scaling law impractical for real-world use. Another study Bian et al. (2025) extends Chinchilla scaling laws by incorporating model architecture. However, this work has notable limitations. First, the study considers only the aspect ratio, defined as hidden size over number of layers, as the architectural factor. Yet, as shown in Figure 2, aspect ratio alone fails to capture the full range of factors that influence inference efficiency in large language models. Second, the depth of the model strongly influences accuracy: cutting layers tends to impair the model’s generalization after fine-tuning Petty et al. (2023). Finally, the study lacks a general framework for incorporating broader architectural factors, including hidden size and GQA, into scaling laws.

In this work, we fix the number of layers and study the effect of other architectural factors, including GQA, hidden size, and the mlp-to-attention ratio. This design choice is motivated by recent open-weight models such as LLaMA Touvron et al. (2023), Qwen Yang et al. (2025), Gemma Team et al. (2024a), and Phi Abdin et al. (2024), which, despite having a comparable number of parameters, adopt markedly different architectural designs.

<!-- Start of picture text -->
6000<br>Qwen2.5-1.5B-A100<br>Qwen2.5-1.5B-L40S<br>Qwen3-0.6B-A100<br>4000 Qwen3-0.6B-L40S<br>2000<br>0<br>2 4 2 5 2 6 2 7<br>Batch Size<br>Throughput (tokens/s)<br><!-- End of picture text -->

### GOLD CHUNK [hoffmann_2022_chinchilla::s01::c02]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Figure 1 | **Overlaid predictions.** We overlay the predictions from our three different approaches, along with projections from Kaplan et al. (2020). We find that all three methods predict that current large models should be substantially smaller and therefore trained much longer than is currently done. In Figure A3, we show the results with the predicted optimal tokens plotted against the optimal number of parameters for fixed FLOP budgets. **_Chinchilla_ outperforms** **_Gopher_ and the other large models (see Section 4.2).**

In this work, we revisit the question: _Given a fixed FLOPs budget,_<sup>1</sup> _how should one trade-off model size and the number of training tokens?_ To answer this question, we model the final pre-training loss<sup>2</sup> _𝐿_ ( _𝑁, 𝐷_ ) as a function of the number of model parameters _𝑁_ , and the number of training tokens, _𝐷_ . Since the computational budget _𝐶_ is a deterministic function FLOPs( _𝑁, 𝐷_ ) of the number of seen training tokens and model parameters, we are interested in minimizing _𝐿_ under the constraint FLOPs( _𝑁, 𝐷_ ) = _𝐶_ :

<!-- Start of picture text -->
𝑁𝑜𝑝𝑡 ( 𝐶 ) , 𝐷𝑜𝑝𝑡 ( 𝐶 ) = argmin 𝐿 ( 𝑁, 𝐷 ) . (1)<br>𝑁,𝐷 s.t. FLOPs( 𝑁,𝐷 )= 𝐶<br><!-- End of picture text -->

The functions _𝑁𝑜𝑝𝑡_ ( _𝐶_ ), and _𝐷𝑜𝑝𝑡_ ( _𝐶_ ) describe the optimal allocation of a computational budget _𝐶_ . We empirically estimate these functions based on the losses of over 400 models, ranging from under 70M to over 16B parameters, and trained on 5B to over 400B tokens – with each model configuration trained for several different training horizons. Our approach leads to considerably different results than that of Kaplan et al. (2020). We highlight our results in Figure 1 and how our approaches differ in Section 2.

---
## QUESTION chainC-019  [A / strong_chain]
**Q:** Which earlier head-sharing variant of FlashAttention-3's pair is the kernel-level mode in a DeepSeek release, and why must entries be shared?

**Reference answer:** DeepSeek-V3.2 implements DSA in the MQA mode of MLA because each key-value entry must be shared across multiple queries for computational efficiency.

**Bridge entity (unnamed in the question):** multi-query attention  aliases: ['MQA']

**Required facts (accepted phrases):**
- fact 0: variant is MQA | accept: ['mqa', 'multi-query attention', 'multi query attention'] | chunks: ['shah_2024_flashattention3::s07::c03']
- fact 1: shared across multiple queries for efficiency | accept: ['shared across multiple queries', 'shared across queries', 'multiple queries'] | chunks: ['deepseek_2025_v32_dsa::s03::c01']

### GOLD CHUNK [shah_2024_flashattention3::s07::c03]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

Since the exponential is performed by a separate hardware unit (the multi-function unit), ideally we’d want the exponential calculation to be scheduled when the Tensor Cores are performing the matmul. To do so, we use synchronization barriers ( `bar.sync` instructions) to force the GEMMs (GEMM1 – **PV** of one iteration, and GEMM0 – **QK**<sup>⊤</sup> of the next iteration) of warpgroup 1 to be scheduled before the GEMMs of warpgroup 2. As a result, the softmax of warpgroup 1 will be scheduled while warpgroup 2 is performing its GEMMs. Then the roles swap, with warpgroup 2 doing softmax while warpgroup 1 doing GEMMs (hence, “pingpong” scheduling). This is illustrated

> 5The CUDA programming guide specifies that 16 operations of special functions can be performed per streaming multiprocessor (SM) per clock cycle. We multiply 16 by 132 SMs and 1830 MHz clock speed to get 3.9 TFLOPS of special functions.

5

in Fig. 1. Though in practice the pingpong scheduling is not as clean as depicted in the figure, we generally find this to improve performance (e.g., from 570 TFLOPS to 620-640 TFLOPS for FP16 forward with head dimension 128 and sequence length 8192).

Figure 1: Pingpong scheduling for 2 warpgroups to overlap softmax and GEMMs: the softmax of one warpgroup should be scheduled when the GEMMs of another warpgroup are running. The same color denotes the same iteration.

**Attention variants** For multi-query attention [51] and grouped query attention [3], we follow the approach in FlashAttention-2 and adjust the tensor indexing to avoid duplicating **K** and **V** in HBM.

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

<!-- Start of picture text -->
u 𝑡 = Attn � h 𝑡 , � c 𝑠 �� 𝐼𝑡 , 𝑠 ∈ Top-k� 𝐼𝑡 ,:���. (2)<br><!-- End of picture text -->

**Instantiate DSA Under MLA.** For the consideration of continued training from DeepSeekV3.1-Terminus, we instantiate DSA based on MLA (DeepSeek-AI, 2024) for DeepSeek-V3.2. At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency (Yuan et al., 2025). Therefore, we implement DSA based on the MQA (Shazeer, 2019) mode of MLA<sup>1</sup> , where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token. The DSA architecture based on MLA is illustrated in Figure 2. We also provide an open-source implementation of DeepSeek-V3.2<sup>2</sup> to specify the details unambiguously.

---
## QUESTION chainA-008  [A / strong_chain]
**Q:** A compute-optimal scaling paper lists a 175B model trained on roughly 300B tokens. In a human-feedback fine-tuning study, how many parameters did the preferred fine-tuned model have, and how often was the 175B fine-tuned version preferred over the plain 175B original?

**Reference answer:** The 175B model is GPT-3. Labelers preferred the 1.3B InstructGPT model to the 175B GPT-3, and preferred the 175B InstructGPT to 175B GPT-3 about 85% of the time.

**Bridge entity (unnamed in the question):** GPT-3  aliases: []

**Required facts (accepted phrases):**
- fact 0: bridge is GPT-3 | accept: ['gpt-3', 'gpt3'] | chunks: ['hoffmann_2022_chinchilla::s01::c04']
- fact 1: 1.3B | accept: ['1.3b', '1.3 billion'] | chunks: ['ouyang_2022_instructgpt::s02::c03']
- fact 2: 85% | accept: ['85%', '85 percent'] | chunks: ['ouyang_2022_instructgpt::s02::c03']

### GOLD CHUNK [hoffmann_2022_chinchilla::s01::c04]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

|Model|Size (# Parameters)|Training Tokens|
|---|---|---|
|LaMDA (Thoppilan et al.,2022)|137 Billion|168 Billion|
|GPT-3 (Brown et al.,2020)|175 Billion|300 Billion|
|Jurassic (Lieber et al.,2021)|178 Billion|300 Billion|
|_Gopher_(Rae et al.,2021)|280 Billion|300 Billion|
|MT-NLG 530B (Smith et al.,2022)|530 Billion|270 Billion|
|_Chinchilla_|70 Billion|1.4 Trillion|

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c03]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

3Specifically, we train on prompts submitted to earlier versions of the InstructGPT models on the OpenAI API Playground, which were trained only using demonstration data. We filter out prompts containing PII.

2

Figure 2: A diagram illustrating the three steps of our method: (1) supervised fine-tuning (SFT), (2) reward model (RM) training, and (3) reinforcement learning via proximal policy optimization (PPO) on this reward model. Blue arrows indicate that this data is used to train one of our models. In Step 2, boxes A-D are samples from our models that get ranked by labelers. See Section 3 for more details on our method.

sizes (1.3B, 6B, and 175B parameters), and all of our models use the GPT-3 architecture. Our main findings are as follows:

**Labelers significantly prefer InstructGPT outputs over outputs from GPT-3.** On our test set, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having over 100x fewer parameters. These models have the same architecture, and differ only by the fact that InstructGPT is fine-tuned on our human data. This result holds true even when we add a few-shot prompt to GPT-3 to make it better at following instructions. Outputs from our 175B InstructGPT are preferred to 175B GPT-3 outputs 85 _±_ 3% of the time, and preferred 71 _±_ 4% of the time to few-shot 175B GPT-3. InstructGPT models also generate more appropriate outputs according to our labelers, and more reliably follow explicit constraints in the instruction.

---
## QUESTION chainC-016  [A / strong_chain]
**Q:** Of the two head-sharing variants FlashAttention-3 handles, the later one is searched by a 2025 study. Where does that enumeration halt?

**Reference answer:** The Bian et al. study says GQA lacks a consistent relationship with loss, so it does a local search over feasible GQA values and stops early once performance falls below the GQA=4 baseline.

**Bridge entity (unnamed in the question):** grouped-query attention  aliases: ['GQA', 'grouped query attention', 'group-query attention']

**Required facts (accepted phrases):**
- fact 0: variant is GQA | accept: ['grouped-query attention', 'grouped query attention', 'gqa'] | chunks: ['shah_2024_flashattention3::s07::c03']
- fact 1: early stopping at GQA=4 baseline | accept: ['gqa=4', 'gqa = 4', 'early stopping'] | chunks: ['bian_2025_arch_scaling::s08::c00']

### GOLD CHUNK [shah_2024_flashattention3::s07::c03]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

Since the exponential is performed by a separate hardware unit (the multi-function unit), ideally we’d want the exponential calculation to be scheduled when the Tensor Cores are performing the matmul. To do so, we use synchronization barriers ( `bar.sync` instructions) to force the GEMMs (GEMM1 – **PV** of one iteration, and GEMM0 – **QK**<sup>⊤</sup> of the next iteration) of warpgroup 1 to be scheduled before the GEMMs of warpgroup 2. As a result, the softmax of warpgroup 1 will be scheduled while warpgroup 2 is performing its GEMMs. Then the roles swap, with warpgroup 2 doing softmax while warpgroup 1 doing GEMMs (hence, “pingpong” scheduling). This is illustrated

> 5The CUDA programming guide specifies that 16 operations of special functions can be performed per streaming multiprocessor (SM) per clock cycle. We multiply 16 by 132 SMs and 1830 MHz clock speed to get 3.9 TFLOPS of special functions.

5

in Fig. 1. Though in practice the pingpong scheduling is not as clean as depicted in the figure, we generally find this to improve performance (e.g., from 570 TFLOPS to 620-640 TFLOPS for FP16 forward with head dimension 128 and sequence length 8192).

Figure 1: Pingpong scheduling for 2 warpgroups to overlap softmax and GEMMs: the softmax of one warpgroup should be scheduled when the GEMMs of another warpgroup are running. The same color denotes the same iteration.

**Attention variants** For multi-query attention [51] and grouped query attention [3], we follow the approach in FlashAttention-2 and adjust the tensor indexing to avoid duplicating **K** and **V** in HBM.

### GOLD CHUNK [bian_2025_arch_scaling::s08::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.4 SEARCHING FOR INFERENCE-EFFICIENT ACCURATE MODELS

With the conditional scaling law, we can identify architectures that are both inference-efficient and accurate by solving the following optimization problem: given _N_ , _D_ , and a set of architectural choices _P_ ,

<!-- Start of picture text -->
argmax P IN ( P ) , s.t. L ( P | N, D )  ≤ Lt, (4)<br><!-- End of picture text -->

where _IN_ ( _P_ ) denotes the inference efficiency of an architecture _P_ with total _N_ non-embed parameters, and _Lt,_ ( _≥ L_ opt) is the maximum allowable training loss.

As shown in Figure 11 (Appendix F), GQA has a substantial impact on inference efficiency; However, unlike hidden size and the mlp-to-attention ratio, GQA does not exhibit a consistent continuous relationship with loss (Figure 24, Appendix I) and is highly variable, making it challenging to identify settings that achieve both accuracy and efficiency. Fortunately, the search space for GQA is relatively small once _N_ non-embed, _d_ model, and _r_ mlp _/_ attn are fixed, since GQA must be a prime factor of the number of attention heads _n_ head. In practice, we perform a local GQA search by enumerating feasible values and applying early stopping once performance falls below that of the GQA= 4 baseline. Algorithm 1 summarizes our overall framework for identifying inference-efficient and accurate architectures.

**Algorithm 1:** Searching for Inference-Efficient Accurate Model

**Input:** Model parameters _N_ , training tokens _D_ , target loss _Lt_ ; inference efficiency _IN_ ( _·_ ); optional: the optimal loss _L_ opt( _N, D_ )

---
## QUESTION chainA-004  [A / strong_chain]
**Q:** Which RL algorithm did the human-feedback pipeline for instruction-following GPT-3 use to maximize the learned reward, and which component of it, similar in size to the policy, burdens memory according to the Qwen group-sequence paper?

**Reference answer:** The pipeline used PPO. The Qwen paper says PPO relies heavily on a value model of similar size to the policy, which adds memory and compute burden.

**Bridge entity (unnamed in the question):** PPO  aliases: ['Proximal Policy Optimization']

**Required facts (accepted phrases):**
- fact 0: bridge is PPO | accept: ['ppo', 'proximal policy optimization'] | chunks: ['ouyang_2022_instructgpt::s02::c02']
- fact 1: value model | accept: ['value model', 'value function', 'critic'] | chunks: ['qwen_2025_gspo::s04::c01']

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c02]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

We focus on _fine-tuning_ approaches to aligning language models. Specifically, we use reinforcement learning from human feedback (RLHF; Christiano et al., 2017; Stiennon et al., 2020) to fine-tune GPT-3 to follow a broad class of written instructions (see Figure 2). This technique uses human preferences as a reward signal to fine-tune our models. We first hire a team of 40 contractors to label our data, based on their performance on a screening test (see Section 3.4 and Appendix B.1 for more details). We then collect a dataset of human-written demonstrations of the desired output behavior on (mostly English) prompts submitted to the OpenAI API<sup>3</sup> and some labeler-written prompts, and use this to train our supervised learning baselines. Next, we collect a dataset of human-labeled comparisons between outputs from our models on a larger set of API prompts. We then train a reward model (RM) on this dataset to predict which model output our labelers would prefer. Finally, we use this RM as a reward function and fine-tune our supervised learning baseline to maximize this reward using the PPO algorithm (Schulman et al., 2017). We illustrate this process in Figure 2. This procedure aligns the behavior of GPT-3 to the stated preferences of a specific group of people (mostly our labelers and researchers), rather than any broader notion of “human values”; we discuss this further in Section 5.2. We call the resulting models _InstructGPT_ .

We mainly evaluate our models by having our labelers rate the quality of model outputs on our test set, consisting of prompts from held-out customers (who are not represented in the training data). We also conduct automatic evaluations on a range of public NLP datasets. We train three model

### GOLD CHUNK [qwen_2025_gspo::s04::c01]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **2 Preliminaries**

The core challenge of PPO in practice lies in its heavy reliance on the value model. Specifically, the value model usually has a similar size to the policy model, introducing a considerable memory and computational burden. Furthermore, the algorithmic effectiveness hinges on the reliability of its value estimate. While acquiring a reliable value model is inherently challenging, ensuring its scalability to longer responses and more complex tasks presents an even greater challenge.

**Group Relative Policy Optimization (GRPO)** GRPO (Shao et al., 2024) bypasses the need for the value model by computing the relative advantage of each response within a group of responses to the same query. Specifically, GRPO optimizes the following objective:

<!-- Start of picture text -->
G |yi|<br>1 1<br>J GRPO( θ ) =  E x∼D ,  {yi}iG =1 ∼πθ old ( ·|x ) � G i ∑=1 |yi| t ∑=1 min � wi , t ( θ ) A � i , t , clip ( wi , t ( θ ), 1  − ε , 1 +  ε ) A � i , t � � , (2)<br><!-- End of picture text -->

where _G_ is the number of generated responses to each query _x_ (i.e., the group size), and the importance ratio _wi_ , _t_ ( _θ_ ) and advantage _A_<sup>�</sup> _i_ , _t_ of token _yi_ , _t_ are:

<!-- Start of picture text -->
πθ ( yi , t|x , yi , <t ) � {r ( x , yi ) }iG =1�<br>wi , t ( θ ) = A � i , t = A � i = r ( x , yi )  − mean , (3)<br>πθ old ( yi , t|x ,  yi , <t ) , std � {r ( x ,  yi ) }iG =1�<br><!-- End of picture text -->

respectively, where all the tokens in _yi_ share the same advantage as _A_<sup>�</sup> _i_ .

---
## QUESTION chainC-003  [A / strong_chain]
**Q:** A sparse-attention paper says per-token gathering is incompatible with a kernel family whose aim is minimizing GPU memory reads and writes. What two properties does that family rely on?

**Reference answer:** FlashAttention depends on contiguous memory access and blockwise computation, which token-granular selection from the KV cache (as in HashAttention) violates.

**Bridge entity (unnamed in the question):** FlashAttention  aliases: ['Flash Attention']

**Required facts (accepted phrases):**
- fact 0: kernel is FlashAttention | accept: ['flashattention', 'flash attention'] | chunks: ['shah_2024_flashattention3::s01::c00']
- fact 1: needs contiguous memory access | accept: ['contiguous memory access', 'contiguous memory', 'contiguous access'] | chunks: ['deepseek_2025_nsa::s05::c01']
- fact 2: needs blockwise computation | accept: ['blockwise computation', 'blockwise', 'block-wise'] | chunks: ['deepseek_2025_nsa::s05::c01']

### GOLD CHUNK [shah_2024_flashattention3::s01::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. FlashAttention elaborated an approach to speed up attention on GPUs through minimizing memory reads/writes. However, it has yet to take advantage of new capabilities present in recent hardware, with FlashAttention-2 achieving only 35% utilization on the H100 GPU. We develop three main techniques to speed up attention on Hopper GPUs: exploiting asynchrony of the Tensor Cores and TMA to (1) overlap overall computation and data movement via warp-specialization and (2) interleave block-wise matmul and softmax operations, and (3) block quantization and incoherent processing that leverages hardware support for FP8 low-precision. We demonstrate that our method, FlashAttention-3, achieves speedup on H100 GPUs by 1.5-2.0× with FP16 reaching up to 740 TFLOPs/s (75% utilization), and with FP8 reaching close to 1.2 PFLOPs/s. We validate that FP8 FlashAttention-3 achieves 2.6× lower numerical error than a baseline FP8 attention.

### GOLD CHUNK [deepseek_2025_nsa::s05::c01]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **2. Rethinking Sparse Attention Methods** > **2.2. The Myth of Trainable Sparsity**

from practical training inefficiencies. Token-granular selection strategy used in approaches like HashAttention (Desai et al., 2024) leads to the need to load a large number of individual tokens from the KV cache during attention computation. This non-contiguous memory access prevents efficient adaptation of fast attention techniques like FlashAttention, which rely on contiguous memory access and blockwise computation to achieve high throughput. As a result, implementations are forced to fall back to low hardware utilization, significantly degrading training efficiency.

---
## QUESTION chainA-011  [A / strong_chain]
**Q:** Which model was prompted four times per preference pair, with response positions randomly swapped, to build helpfulness reward-model data in a reasoning-model pipeline? Which strategy does that model pioneer, according to its own report?

**Reference answer:** The model is DeepSeek-V3. Its report says it pioneers an auxiliary-loss-free strategy (for load balancing) and also uses a multi-token prediction objective.

**Bridge entity (unnamed in the question):** DeepSeek-V3  aliases: ['DeepSeek-V3-Base']

**Required facts (accepted phrases):**
- fact 0: bridge is DeepSeek-V3 | accept: ['deepseek-v3', 'deepseek v3'] | chunks: ['deepseek_2025_r1::s09::c01']
- fact 1: auxiliary-loss-free | accept: ['auxiliary-loss-free', 'auxiliary loss free', 'aux-loss-free'] | chunks: ['deepseek_2024_v3::s03::c01']

### GOLD CHUNK [deepseek_2025_r1::s09::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1** > **3.1. Model-based Rewards**

**Helpful Reward Model** Regarding helpful reward model training, we first generate preference pairs by prompting DeepSeek-V3 using the arena-hard prompt format, listed in Supplementary B.2, where each pair consists of a user query along with two candidate responses. For each preference pair, we query DeepSeek-V3 four times, randomly assigning the responses as either Response A or Response B to mitigate positional bias. The final preference score is determined by averaging the four independent judgments, retaining only those pairs where the score difference (Δ) exceeds 1 to ensure meaningful distinctions. Additionally, to minimize length-related biases, we ensure that the chosen and rejected responses of the whole dataset have comparable lengths. In total, we curated 66,000 data pairs for training the reward model. The prompts used in this dataset are all non-reasoning questions and are sourced either from publicly available open-source datasets or from users who have explicitly consented to share their data for the purpose of model improvement. The architecture of our reward model is consistent with that of DeepSeek-R1, with the addition of a reward head designed to predict scalar preference scores.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑ℎ𝑒𝑙𝑝𝑓𝑢𝑙 =  𝑅𝑀ℎ𝑒𝑙𝑝𝑓𝑢𝑙 ( 𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐴 ,  𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐵 ) (5)<br><!-- End of picture text -->

The helpful reward models were trained with a batch size of 256, a learning rate of 6e-6, and for a single epoch over the training dataset. The maximum sequence length during training is set to 8192 tokens, whereas no explicit limit is imposed during reward model inference.

### GOLD CHUNK [deepseek_2024_v3::s03::c01]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

With a forward-looking perspective, we consistently strive for strong model performance and economical costs. Therefore, in terms of architecture, DeepSeek-V3 still adopts Multi-head Latent Attention (MLA) (DeepSeek-AI, 2024c) for efficient inference and DeepSeekMoE (Dai et al., 2024) for cost-effective training. These two architectures have been validated in DeepSeekV2 (DeepSeek-AI, 2024c), demonstrating their capability to maintain robust model performance while achieving efficient training and inference. Beyond the basic architecture, we implement two additional strategies to further enhance the model capabilities. Firstly, DeepSeek-V3 pioneers an auxiliary-loss-free strategy (Wang et al., 2024a) for load balancing, with the aim of minimizing the adverse impact on model performance that arises from the effort to encourage load balancing. Secondly, DeepSeek-V3 employs a multi-token prediction training objective, which we have observed to enhance the overall performance on evaluation benchmarks.

---
## QUESTION chainB-010  [A / strong_chain]
**Q:** Gemma 3 replaces Gemma 2's soft-capping with QK-norm and interleaves five local layers per global layer, using a key-value sharing scheme that interpolates between multi-head attention and a single shared key-value head. In that scheme's original paper, to which attention layers was it not applied?

**Reference answer:** The scheme is grouped-query attention. Its paper does not apply it to encoder self-attention layers.

**Bridge entity (unnamed in the question):** GQA  aliases: ['grouped-query attention']

**Required facts (accepted phrases):**
- fact 0: bridge identity: GQA | accept: ['gqa', 'grouped-query attention', 'grouped query attention'] | chunks: ['gemma_2025_gemma3::s03::c00']
- fact 1: not applied to encoder self-attention | accept: ['encoder self-attention', 'encoder self attention'] | chunks: ['ainslie_2023_gqa::s04::c01']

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

### GOLD CHUNK [ainslie_2023_gqa::s04::c01]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.2 Grouped-query attention**

We note that GQA is not applied to the encoder self-attention layers; encoder representations are computed in parallel, and memory bandwidth is therefore generally not the primary bottleneck.

---
## QUESTION chainA-003  [A / strong_chain]
**Q:** Reinforcement learning from human feedback fine-tuned GPT-3 to follow written instructions by maximizing a learned reward with which algorithm? What training pathology did a later open reasoning system report for its unmodified form?

**Reference answer:** The pipeline used PPO. The later system observed entropy collapse: policy entropy dropped quickly and sampled responses became nearly identical, limiting exploration.

**Bridge entity (unnamed in the question):** PPO  aliases: ['Proximal Policy Optimization']

**Required facts (accepted phrases):**
- fact 0: bridge is PPO | accept: ['ppo', 'proximal policy optimization'] | chunks: ['ouyang_2022_instructgpt::s02::c02']
- fact 1: entropy collapse | accept: ['entropy collapse', 'entropy decreases', 'entropy drops', 'collapse of entropy'] | chunks: ['yu_2025_dapo::s08::c00']

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c02]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

We focus on _fine-tuning_ approaches to aligning language models. Specifically, we use reinforcement learning from human feedback (RLHF; Christiano et al., 2017; Stiennon et al., 2020) to fine-tune GPT-3 to follow a broad class of written instructions (see Figure 2). This technique uses human preferences as a reward signal to fine-tune our models. We first hire a team of 40 contractors to label our data, based on their performance on a screening test (see Section 3.4 and Appendix B.1 for more details). We then collect a dataset of human-written demonstrations of the desired output behavior on (mostly English) prompts submitted to the OpenAI API<sup>3</sup> and some labeler-written prompts, and use this to train our supervised learning baselines. Next, we collect a dataset of human-labeled comparisons between outputs from our models on a larger set of API prompts. We then train a reward model (RM) on this dataset to predict which model output our labelers would prefer. Finally, we use this RM as a reward function and fine-tune our supervised learning baseline to maximize this reward using the PPO algorithm (Schulman et al., 2017). We illustrate this process in Figure 2. This procedure aligns the behavior of GPT-3 to the stated preferences of a specific group of people (mostly our labelers and researchers), rather than any broader notion of “human values”; we discuss this further in Section 5.2. We call the resulting models _InstructGPT_ .

We mainly evaluate our models by having our labelers rate the quality of model outputs on our test set, consisting of prompts from held-out customers (who are not represented in the training data). We also conduct automatic evaluations on a range of public NLP datasets. We train three model

### GOLD CHUNK [yu_2025_dapo::s08::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.1 Raise the Ceiling: Clip-Higher**

In our initial experiments using naive PPO [21] or GRPO [38], we observed the entropy collapse phenomenon: the entropy of the policy decreases quickly as training progresses (Figure 2b). The sampled responses of certain groups tend to be nearly identical. This indicates limited exploration and early deterministic policy, which can hinder the scaling process.

We propose the **Clip-Higher** strategy to address this issue. Clipping over the importance sampling ratio is introduced in Clipped Proximal Policy Optimization (PPO-Clip) [21] to restrict the trust region and enhance the stability of RL. We identify that the upper clip can restrict the exploration of the policy, where making an ‘exploitation’ token more probable is much easier yet the probability of an unlikely ‘exploration’ token is too tightly bounded to be uplifted.

---
## QUESTION chainA-006  [A / strong_chain]
**Q:** Name the RL method that powers the post-training of the reasoning model that kicked off the RLVR wave. What sampling-time remedy did an open large-scale system add on top of it?

**Reference answer:** The method is GRPO. The open system (DAPO) added Dynamic Sampling, which over-samples and filters out prompts whose accuracy is 0 or 1.

**Bridge entity (unnamed in the question):** GRPO  aliases: ['Group Relative Policy Optimization']

**Required facts (accepted phrases):**
- fact 0: bridge is GRPO | accept: ['grpo', 'group relative policy optimization'] | chunks: ['oapl_2026_offpolicy_rlvr::s01::c00']
- fact 1: dynamic sampling | accept: ['dynamic sampling', 'over-sample and filter', 'filter out prompts'] | chunks: ['yu_2025_dapo::s09::c00']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s01::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction**

End-to-end optimization of Large Language Models (LLMs) via Reinforcement Learning (RL) unlocks LLMs’ reasoning capabilities. DeepSeek-R1 (Guo et al., 2025) is one representative work demonstrating that reasoning capabilities emerge naturally via large-scale RL optimization. Since DeepSeek-R1, the literature has mainly focused on improving the training stability of Group Relative Policy Optimization (Shao et al., 2024) (GRPO) – the RL method that powers the post-training of DeepSeek-R1.

A central reason training stability is hard to achieve in practice is that modern RL post-training infrastructures are often not truly on-policy. In particular, the trainer (e.g. a HuggingFace model (Wolf et al., 2020)) and the inference engine (e.g. a vLLM model (Kwon et al., 2023)) may produce different log-probabilities for the same sequence, even when both models have the same weights. This mismatch can arise because of differences between the trainer and inference engine kernel implementations (Yao et al., 2025; Liu et al., 2025b; Team et al., 2025b), or because of asynchronous training pipelines, where the inference engine may contain an older version of the trainer’s weights (Fu et al., 2025).

This discrepancy in log-probabilities makes practical policy-gradient training effectively **off-policy** : the data used to optimize the current policy is not generated by that policy. In contrast, classic policy gradient methods (e.g., REINFORCE (Williams, 1992)) from which modern policy optimization methods like GRPO and its predecessor PPO (Schulman et al., 2017) are derived, work under the assumption that sampling is **on-policy** : the data is generated from the current policy to be optimized.

### GOLD CHUNK [yu_2025_dapo::s09::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.2 The More the Merrier: Dynamic Sampling**

Existing RL algorithm suffers from the gradient-decreasing problem when some prompts have accuracy equal to 1. For example for GRPO, if all outputs _{oi}_<sup>_G_</sup> _i_ =1<sup>ofaparticularpromptarecorrectandreceivethesame</sup> reward, the resulting advantage for this group is _zero_ . A zero advantage results in zero policy gradients, shrinking the magnitude and increasing the noise sensitivity of the batch gradient, thereby degrading sample efficiency. Empirically, the number of samples with accuracy equal to 1 continues to increase, as shown in Figure 3b. This means that the effective number of prompts in each batch keeps decreasing, which can lead to larger variance in gradient and dampens the gradient signals for model training.

To this end, we propose to **over-sample and filter out prompts with the accuracy equal to 1 and 0** as illustrated in Equation 11, leaving all prompts in the batch with effective gradients and keeping a consistent number of prompts. The sampling cost for each batch is dynamic. Before training, we keep sampling until the batch is fully filled with samples whose accuracy is neither 0 nor 1.

<!-- Start of picture text -->
J DAPO( θ ) = E( q,a ) ∼D,{oi}Gi =1 ∼πθ old ( ·|q )<br>G |oi|<br>1<br>� � min � ri,t ( θ )  A ˆ i,t, clip� ri,t ( θ ) ,  1  − ε low ,  1 +  ε high� A ˆ i,t (11)<br>� � Gi =1 |oi| i =1 t =1 � �<br>s.t. 0  <<br>��� {oi |  is_equivalent ( a, oi ) } ��� < G.<br><!-- End of picture text -->

5

---
## QUESTION chainB-004  [A / strong_chain]
**Q:** DeepSeek-V2 had to decouple a particular positional-encoding scheme from its low-rank key-value compression because the scheme could not be folded into the query projection. What name did the original authors give to the enhanced transformer that uses that scheme?

**Reference answer:** The scheme is Rotary Position Embedding (RoPE); its authors call the enhanced transformer RoFormer.

**Bridge entity (unnamed in the question):** RoPE  aliases: ['Rotary Position Embedding', 'rotary position embedding']

**Required facts (accepted phrases):**
- fact 0: bridge identity: RoPE | accept: ['rope', 'rotary position embedding'] | chunks: ['deepseek_2024_v2::s08::c00']
- fact 1: enhanced transformer named RoFormer | accept: ['roformer', 'ro former'] | chunks: ['su_2021_rope::s01::c00']

### GOLD CHUNK [deepseek_2024_v2::s08::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **_2.1.3. Decoupled Rotary Position Embedding_**

Following DeepSeek 67B (DeepSeek-AI, 2024), we intend to use the Rotary Position Embedding (RoPE) (Su et al., 2024) for DeepSeek-V2. However, RoPE is incompatible with low-rank KV compression. To be specific, RoPE is position-sensitive for both keys and queries. If we apply RoPE for the keys **k**<sup>_𝐶_</sup> _𝑡_<sup>,</sup><sup>_𝑊𝑈𝐾_in Equation 10 will be coupled with a position-sensitive RoPE matrix.</sup> In this way, _𝑊_<sup>_𝑈𝐾_</sup> cannot be absorbed into _𝑊_<sup>_𝑄_</sup> any more during inference, since a RoPE matrix related to the currently generating token will lie between _𝑊_<sup>_𝑄_</sup> and _𝑊_<sup>_𝑈𝐾_</sup> and matrix multiplication does not obey a commutative law. As a result, we must recompute the keys for all the prefix tokens during inference, which will significantly hinder the inference efficiency.

As a solution, we propose the decoupled RoPE strategy that uses additional multi-head queries **q** _𝑡_<sup>_𝑅_</sup> , _𝑖_<sup>∈</sup><sup>**R**</sup><sup>_𝑑_</sup> _ℎ_<sup>_𝑅_</sup> and a shared key **k** _𝑡_<sup>_𝑅_∈</sup><sup>**R**</sup><sup>_𝑑_</sup> _ℎ_<sup>_𝑅_</sup> to carry RoPE, where _𝑑ℎ_<sup>_𝑅_denotestheper-head</sup> dimension of the decoupled queries and key. Equipped with the decoupled RoPE strategy, MLA performs the following computation:

<!-- Start of picture text -->
[ q 𝑡 𝑅 ,1 ;  q 𝑡 𝑅 ,2 ; ...;  q 𝑡 𝑅 , 𝑛ℎ ] =  q 𝑡 𝑅 = RoPE( 𝑊 𝑄𝑅 c 𝑡 𝑄 ), (14)<br>k 𝑡 𝑅 = RoPE( 𝑊 𝐾𝑅 h 𝑡 ), (15)<br><!-- End of picture text -->

<!-- Start of picture text -->
q 𝑡 , 𝑖 = [ q 𝐶 𝑡 , 𝑖 ;  q 𝑡 𝑅 , 𝑖 ], (16)<br>k 𝑡 , 𝑖 = [ k 𝐶 𝑡 , 𝑖 ;  k 𝑡 𝑅 ], (17)<br><!-- End of picture text -->

<!-- Start of picture text -->
q 𝑇 𝑡 , 𝑖 k 𝑗 , 𝑖<br>o 𝑡 , 𝑖 = ∑︁ 𝑡 Softmax 𝑗 ( ) v 𝐶 𝑗 , 𝑖 , (18)<br>𝑗 =1 √ 𝑑ℎ +  𝑑ℎ 𝑅<br><!-- End of picture text -->

### GOLD CHUNK [su_2021_rope::s01::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **ABSTRACT**

Position encoding recently has shown effective in the transformer architecture. It enables valuable supervision for dependency modeling between elements at different positions of the sequence. In this paper, we first investigate various methods to integrate positional information into the learning process of transformer-based language models. Then, we propose a novel method named Rotary Position Embedding(RoPE) to effectively leverage the positional information. Specifically, the proposed RoPE encodes the absolute position with a rotation matrix and meanwhile incorporates the explicit relative position dependency in self-attention formulation. Notably, RoPE enables valuable properties, including the flexibility of sequence length, decaying inter-token dependency with increasing relative distances, and the capability of equipping the linear self-attention with relative position encoding. Finally, we evaluate the enhanced transformer with rotary position embedding, also called RoFormer, on various long text classification benchmark datasets. Our experiments show that it consistently overcomes its alternatives. Furthermore, we provide a theoretical analysis to explain some experimental results. RoFormer is already integrated into Huggingface: `https://huggingface.co/docs/transformers/model_doc/roformer` .

**_Keywords_** Pre-trained Language Models _·_ Position Information Encoding _·_ Pre-training _·_ Natural Language Processing.

---
## QUESTION chainA-007  [A / strong_chain]
**Q:** Which model family was the initialization of a recipe that trained on 40B tokens to reach 512K-token windows? By how much does a derived 3B design beat the 3B member of that family's successor generation?

**Reference answer:** The family is Llama-3. The architecture paper reports up to 42% higher inference throughput than the LLaMA-3.2-3B architecture while keeping better accuracy.

**Bridge entity (unnamed in the question):** Llama-3  aliases: ['LLaMA-3']

**Required facts (accepted phrases):**
- fact 0: bridge is Llama-3 | accept: ['llama-3', 'llama 3', 'llama3'] | chunks: ['gao_2024_prolong::s02::c00']
- fact 1: 42% throughput | accept: ['42%', '42 percent'] | chunks: ['bian_2025_arch_scaling::s03::c02']

### GOLD CHUNK [gao_2024_prolong::s02::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **Abstract**

We study continued training and supervised fine-tuning (SFT) of a language model (LM) to make effective use of long-context information. We first establish a reliable evaluation protocol to guide model development— instead of perplexity or simple needle-in-a-haystack (NIAH) tests, we use a broad set of long-context downstream tasks, and we evaluate models after SFT as this better reveals long-context abilities. Supported by our robust evaluations, we run thorough experiments to decide the data mix for continued pre-training, the instruction tuning dataset, and many other design choices such as position extrapolation. We find that (1) code repositories and books are excellent sources of long data, but it is crucial to combine them with high-quality short-context data; (2) training with a sequence length beyond the evaluation length boosts long-context performance; (3) for SFT, using only short instruction datasets yields strong performance on long-context tasks. Our final model, **ProLong-8B** , which is initialized from Llama-3 and trained on 40B tokens, demonstrates state-of-the-art longcontext performance among similarly sized models at a length of 128K. ProLong outperforms Llama-3.1-8B-Instruct on the majority of long-context tasks despite using only 5% as many tokens during long-context training. Additionally, ProLong can effectively process up to 512K tokens, one of the longest context windows of publicly available LMs.<sup>1</sup>

### GOLD CHUNK [bian_2025_arch_scaling::s03::c02]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 1 INTRODUCTION

Our primary goal is to investigate how model architecBatch Size ture influences both inference efficiency and model acFigure 2: Although larger models genercuracy. We begin by comparing the inference efficiency ally achieve lower inference throughput of models with identical parameter counts but varying than smaller ones, Qwen2.5-1.5B outperarchitectures. Next, we train over 200 models, ranging forms Qwen3-0.6B. Despite having the from 80M to 297M parameters on up to 30B tokens, same number of layers, Qwen2.5-1.5B to systematically characterize the relationship between benefits from a higher hidden size, GQA, architectural design and accuracy. Guided by these emand mlp-to-attention ratio. pirical findings, we introduce a conditional extension of the Chinchilla scaling laws that incorporates architectural parameters, establishing a general framework for identifying model architectures that balance inference efficiency and performance.

Finally, we validate this framework by fitting the proposed scaling law on models between 80M and 297M parameters, and evaluating its predictions when scaling up to pretrain 3B-parameter models. Our results demonstrate that, under identical training setups, the derived optimal 3B-parameter ar-

2

Published as a conference paper at ICLR 2026

chitecture achieves up to 42% higher inference throughput than the LLaMA-3.2-3B architecture, while maintaining better accuracy.

---
## QUESTION chainC-010  [A / strong_chain]
**Q:** The 7B/8B model series that EAGLE-3 says used 1T, 2T and then 15T tokens across its generations is the baseline in an architecture-search paper. By what percentage does that paper claim its optimized 3B design beat the series' 3.2 release?

**Reference answer:** The optimized architecture reaches up to 42% higher inference throughput than LLaMA-3.2-3B while keeping better accuracy.

**Bridge entity (unnamed in the question):** LLaMA  aliases: ['Llama', 'LLaMA-3.2', 'LLaMA 3']

**Required facts (accepted phrases):**
- fact 0: series is LLaMA | accept: ['llama', 'llama-3.2', 'llama 3'] | chunks: ['li_2025_eagle3::s02::c03']
- fact 1: 42% higher throughput | accept: ['42%', '42 percent'] | chunks: ['bian_2025_arch_scaling::s03::c02']

### GOLD CHUNK [li_2025_eagle3::s02::c03]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Recent LLMs have increasingly relied on larger training datasets to achieve better performance. For example, LLaMA series models with sizes of 7B (8B) have used 1T, 2T, and 15T tokens of training data for LLaMA 1 (Touvron et al., 2023a), LLaMA 2 (Touvron et al., 2023b), and LLaMA 3 (Dubey et al., 2024), respectively, resulting in significant improvements across various metrics while keeping the model architecture and inference cost largely unchanged. Similarly, we aim to improve the acceptance rate and acceleration ratio of EAGLE by increasing its training data. Unfortunately, we observe that the gains from additional training data for EAGLE are limited. We analyze the reasons behind this phenomenon. As shown in the upper part of Figure 3, EAGLE performs autoregressive prediction at the feature level, predicting the next feature and then feeding the feature into the LM head of the target model to obtain the token distribution. EAGLE’s loss function consists of two components: the feature prediction loss _l_ fea and the token prediction loss _l_ token. Thanks to the feature prediction loss, the draft model trained only at Step

### GOLD CHUNK [bian_2025_arch_scaling::s03::c02]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 1 INTRODUCTION

Our primary goal is to investigate how model architecBatch Size ture influences both inference efficiency and model acFigure 2: Although larger models genercuracy. We begin by comparing the inference efficiency ally achieve lower inference throughput of models with identical parameter counts but varying than smaller ones, Qwen2.5-1.5B outperarchitectures. Next, we train over 200 models, ranging forms Qwen3-0.6B. Despite having the from 80M to 297M parameters on up to 30B tokens, same number of layers, Qwen2.5-1.5B to systematically characterize the relationship between benefits from a higher hidden size, GQA, architectural design and accuracy. Guided by these emand mlp-to-attention ratio. pirical findings, we introduce a conditional extension of the Chinchilla scaling laws that incorporates architectural parameters, establishing a general framework for identifying model architectures that balance inference efficiency and performance.

Finally, we validate this framework by fitting the proposed scaling law on models between 80M and 297M parameters, and evaluating its predictions when scaling up to pretrain 3B-parameter models. Our results demonstrate that, under identical training setups, the derived optimal 3B-parameter ar-

2

Published as a conference paper at ICLR 2026

chitecture achieves up to 42% higher inference throughput than the LLaMA-3.2-3B architecture, while maintaining better accuracy.

---
## QUESTION chainB-023  [A / strong_chain]
**Q:** A residual-stream paper lists three efficient attention variants. The second, from 2023, groups query heads to share keys and values. In that variant's original paper, which checkpoint-conversion operation is applied to key and value projection matrices?

**Reference answer:** The variant is grouped-query attention. Its conversion mean pools the key and value projection matrices.

**Bridge entity (unnamed in the question):** GQA  aliases: ['Grouped-Query Attention']

**Required facts (accepted phrases):**
- fact 0: bridge identity: GQA | accept: ['gqa', 'grouped-query attention', 'grouped query attention'] | chunks: ['deepseek_2025_mhc::s05::c00']
- fact 1: mean pooling | accept: ['mean pool', 'mean pooled', 'mean pooling', 'mean-pool'] | chunks: ['ainslie_2023_gqa::s03::c00']

### GOLD CHUNK [deepseek_2025_mhc::s05::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **2. Related Works** > **2.1. Micro Design**

Driven by parameter sharing and translation invariance, convolution initially dominated the processing of structured signals. While subsequent variations such as depthwise separable (Chollet, 2017) and grouped convolutions (Xie et al., 2017) optimized efficiency, the advent of Transformers (Vaswani et al., 2017) established Attention and Feed-Forward Networks (FFNs) as the fundamental building blocks of modern architecture. Attention mechanisms facilitate global information propagation, while FFNs enhance the representational capacity of individual features. To balance performance with the computational demands of LLMs, attention mechanisms have evolved towards efficient variants such as Multi-Query Attention (MQA) (Shazeer, 2019), Grouped-Query Attention (GQA) (Ainslie et al., 2023), and Multi-Head Latent Attention

4

(MLA) (Liu et al., 2024a). Simultaneously, FFNs have been generalized into sparse computing paradigms via Mixture-of-Experts (MoE) (Fedus et al., 2022; Lepikhin et al., 2020; Shazeer et al., 2017), allowing for massive parameter scaling without proportional computational costs.

### GOLD CHUNK [ainslie_2023_gqa::s03::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.1 Uptraining**

Generating a multi-query model from a multi-head model takes place in two steps: first, converting the checkpoint, and second, additional pre-training to allow the model to adapt to its new structure. Figure 1 shows the process for converting a multi-head checkpoint into a multi-query checkpoint. The projection matrices for key and value heads are mean pooled into single projection matrices, which we find works better than selecting a single key and value head or randomly initializing new key and value heads from scratch.

Figure 1: Overview of conversion from multi-head to multi-query attention. Key and value projection matrices from all heads are mean pooled into a single head.

The converted checkpoint is then pre-trained for

Figure 2: Overview of grouped-query method. Multi-head attention has H query, key, and value heads. Multi-query attention shares single key and value heads across all query heads. Grouped-query attention instead shares single key and value heads for each _group_ of query heads, interpolating between multi-head and multi-query attention.

a small proportion _α_ of its original training steps on the same pre-training recipe.

---
## QUESTION chainA-012  [A / strong_chain]
**Q:** In the standard human-feedback formulation, what divergence-based penalty keeps the optimized LM from drifting far from the original model, according to the direct-preference paper? What coefficient value was set for it when training the pure-RL reasoning model?

**Reference answer:** The penalty is a KL divergence term to the reference model. DeepSeek-R1-Zero used a KL coefficient of 0.001.

**Bridge entity (unnamed in the question):** KL  aliases: ['KL divergence', 'KL coefficient']

**Required facts (accepted phrases):**
- fact 0: bridge is KL penalty | accept: ['kl', 'kl divergence', 'kl penalty'] | chunks: ['rafailov_2023_dpo::s02::c02']
- fact 1: 0.001 | accept: ['0.001', '1e-3'] | chunks: ['deepseek_2025_r1::s04::c01']

### GOLD CHUNK [rafailov_2023_dpo::s02::c02]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **1 Introduction**

In this paper, we show how to directly optimize a language model to adhere to human preferences, without explicit reward modeling or reinforcement learning. We propose _Direct Preference Optimization (DPO)_ , an algorithm that implicitly optimizes the same objective as existing RLHF algorithms (reward maximization with a KL-divergence constraint) but is simple to implement and straightforward to train. Intuitively, the DPO update increases the relative log probability of preferred to dispreferred responses, but it incorporates a dynamic, per-example importance weight that prevents the model degeneration that we find occurs with a naive probability ratio objective. Like existing algorithms, DPO relies on a theoretical preference model (such as the Bradley-Terry model; [5]) that measures how well a given reward function aligns with empirical preference data. However, while existing methods use the preference model to define a preference loss to train a reward model and then train a policy that optimizes the learned reward model, DPO uses a change of variables to define the preference loss as a function of the policy directly. Given a dataset of human preferences over model responses, DPO can therefore optimize a policy using a simple binary cross entropy objective, producing the optimal policy to an implicit reward function fit to the preference data.

Our main contribution is Direct Preference Optimization (DPO), a simple RL-free algorithm for training language models from preferences. Our experiments show that DPO is at least as effective as existing methods, including PPO-based RLHF, for learning from preferences in tasks such as sentiment modulation, summarization, and dialogue, using language models with up to 6B parameters.

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

---
## QUESTION chainC-008  [A / strong_chain]
**Q:** FlashAttention-3 re-indexes tensors to avoid duplicating K and V for two head-sharing variants. For the earlier 2019 variant, where every query head shares one K/V projection, what two problems does the later multi-head-checkpoint conversion paper cite?

**Reference answer:** Multi-query attention (a single key-value head) can lead to quality degradation and training instability.

**Bridge entity (unnamed in the question):** multi-query attention  aliases: ['MQA']

**Required facts (accepted phrases):**
- fact 0: variant is multi-query attention | accept: ['multi-query attention', 'mqa', 'multi query attention'] | chunks: ['shah_2024_flashattention3::s07::c03']
- fact 1: quality degradation | accept: ['quality degradation', 'degraded quality', 'lower quality'] | chunks: ['ainslie_2023_gqa::s02::c00']
- fact 2: training instability | accept: ['training instability', 'unstable training', 'instability'] | chunks: ['ainslie_2023_gqa::s02::c00']

### GOLD CHUNK [shah_2024_flashattention3::s07::c03]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

Since the exponential is performed by a separate hardware unit (the multi-function unit), ideally we’d want the exponential calculation to be scheduled when the Tensor Cores are performing the matmul. To do so, we use synchronization barriers ( `bar.sync` instructions) to force the GEMMs (GEMM1 – **PV** of one iteration, and GEMM0 – **QK**<sup>⊤</sup> of the next iteration) of warpgroup 1 to be scheduled before the GEMMs of warpgroup 2. As a result, the softmax of warpgroup 1 will be scheduled while warpgroup 2 is performing its GEMMs. Then the roles swap, with warpgroup 2 doing softmax while warpgroup 1 doing GEMMs (hence, “pingpong” scheduling). This is illustrated

> 5The CUDA programming guide specifies that 16 operations of special functions can be performed per streaming multiprocessor (SM) per clock cycle. We multiply 16 by 132 SMs and 1830 MHz clock speed to get 3.9 TFLOPS of special functions.

5

in Fig. 1. Though in practice the pingpong scheduling is not as clean as depicted in the figure, we generally find this to improve performance (e.g., from 570 TFLOPS to 620-640 TFLOPS for FP16 forward with head dimension 128 and sequence length 8192).

Figure 1: Pingpong scheduling for 2 warpgroups to overlap softmax and GEMMs: the softmax of one warpgroup should be scheduled when the GEMMs of another warpgroup are running. The same color denotes the same iteration.

**Attention variants** For multi-query attention [51] and grouped query attention [3], we follow the approach in FlashAttention-2 and adjust the tensor indexing to avoid duplicating **K** and **V** in HBM.

### GOLD CHUNK [ainslie_2023_gqa::s02::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **1 Introduction**

Autoregressive decoder inference is a severe bottleneck for Transformer models due to the memory bandwidth overhead from loading decoder weights and all attention keys and values at every decoding step (Shazeer, 2019; Pope et al., 2022; de Jong et al., 2022). The memory bandwidth from loading keys and values can be sharply reduced through _multi-query attention_ (Shazeer, 2019), which uses multiple query heads but single key and value heads.

However, multi-query attention (MQA) can lead to quality degradation and training instability, and it may not be feasible to train separate models optimized for quality and inference. Moreover, while some language models already use multiquery attention, such as PaLM (Chowdhery et al., 2022), many do not, including publicly available language models such as T5 (Raffel et al., 2020) and LLaMA (Touvron et al., 2023).

This work contains two contributions for faster inference with large language models. First, we

> _∗_ Equal contribution.

> _†_ University of Southern California. Work done at Google Research.

show that language model checkpoints with multihead attention (MHA) can be _uptrained_ (Komatsuzaki et al., 2022) to use MQA with a small fraction of original training compute. This presents a cost-effective method to obtain fast multi-query as well as high-quality MHA checkpoints.

Second, we propose grouped-query attention (GQA), an interpolation between multi-head and multi-query attention with single key and value heads _per subgroup of query heads_ . We show that uptrained GQA achieves quality close to multihead attention while being almost as fast as multiquery attention.

---
## QUESTION chainC-002  [A / strong_chain]
**Q:** Which fractions of its predecessor's per-token compute and cache does a million-token-context model quote, when compute is counted in the unit of the 2x-throughput format of Hopper WGMMA?

**Reference answer:** DeepSeek-V4-Pro needs about 27% of V3.2's single-token FLOPs (in equivalent FP8 FLOPs) and about 10% of its KV cache size at 1M-token context.

**Bridge entity (unnamed in the question):** FP8  aliases: ['FP8 Tensor Cores']

**Required facts (accepted phrases):**
- fact 0: format is FP8 | accept: ['fp8', '8-bit floating point', 'fp8 flops'] | chunks: ['shah_2024_flashattention3::s04::c01']
- fact 1: 27% of FLOPs | accept: ['27%', '27 percent'] | chunks: ['deepseek_2026_v4::s03::c04']
- fact 2: 10% of KV cache | accept: ['10%', '10 percent'] | chunks: ['deepseek_2026_v4::s03::c04']

### GOLD CHUNK [shah_2024_flashattention3::s04::c01]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **2 Background: Multi-Head Attention and GPU Characteristics** > **2.2 GPU hardware characteristics and execution model**

**Asynchrony and warp-specialization:** GPUs are throughput processors that rely on concurrency and asynchrony to hide memory and execution latencies. For async memory copy between GMEM and SMEM, Hopper has the Tensor Memory Accelerator (TMA) as a dedicated hardware unit [38, §7.29]. Furthermore, unlike prior architectures such as Ampere, the Tensor Core of Hopper, exposed via the warpgroup-wide WGMMA instruction [40, §9.7.14], is also asynchronous and can source its inputs directly from shared memory.

> 4Luo et al. [34] reports shared memory bandwidth of 128 bytes per clock cycle per SM, and we multiply that by 132 SMs and the boost clock of 1830 MHz.

3

Hardware support for asynchrony allows for warp-specialized kernels, where the warps of a CTA are divided into producer or consumer roles that only ever issue either data movement or computation. Generically, this improves the compiler’s ability to generate optimal instruction schedules [4]. In addition, Hopper supports the dynamic reallocation of registers between warpgroups via `setmaxnreg` [40, §9.7.17.1], so those warps doing MMAs can obtain a larger share of RMEM than those just issuing TMA (for which only a single thread is needed).

**Low-precision number formats:** Modern GPUs have specialized hardware units for accelerating low-precision computation. For example, the WGMMA instruction can target the FP8 Tensor Cores on Hopper to deliver 2x the throughput per SM when compared to FP16 or BF16.

### GOLD CHUNK [deepseek_2026_v4::s03::c04]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

By employing hybrid CSA and HCA, along with precision optimizations on computation and storage, DeepSeek-V4 series achieve significantly lower inference FLOPs and a substantially reduced KV cache size compared with DeepSeek-V3.2, especially in long-context settings. The right part of Figure 1 demonstrates the estimated single-token inference FLOPs and accumulated KV cache size of DeepSeek-V3.2 and DeepSeek-V4 series. In the scenario of 1M-token context, even DeepSeek-V4-Pro, which has a larger number of activated parameters, attains only 27% of the single-token FLOPs (measured in equivalent FP8 FLOPs) and 10% of the KV cache size relative to DeepSeek-V3.2. Furthermore, DeepSeek-V4-Flash, with its smaller number of activated parameters, pushes efficiency even further: in the 1M-token context setting, it achieves only 10% of the single-token FLOPs and 7% of the KV cache size compared with DeepSeek-V3.2. Additionally, for DeepSeek-V4 series, the routed expert parameters utilize FP4 precision. While the peak FLOPs for FP4 × FP8 operations are currently the same as FP8 × FP8 on existing hardware, they can theoretically be implemented to be 1/3 more efficient on future hardware, which will further enhance the efficiency of DeepSeek-V4 series.

---
## QUESTION chainB-022  [A / strong_chain]
**Q:** A residual-stream paper lists three efficient attention variants, the third being a 2024 latent-compression one. To what multiple of the 67B baseline's did the model that introduced it boost maximum generation throughput?

**Reference answer:** The variant is Multi-head Latent Attention (MLA), introduced in DeepSeek-V2, which boosted maximum generation throughput to 5.76 times.

**Bridge entity (unnamed in the question):** MLA  aliases: ['Multi-head Latent Attention']

**Required facts (accepted phrases):**
- fact 0: bridge identity: MLA | accept: ['mla', 'multi-head latent attention'] | chunks: ['deepseek_2025_mhc::s05::c00']
- fact 1: 5.76 times throughput | accept: ['5.76', '5.76x', '5.76 times'] | chunks: ['deepseek_2024_v2::s01::c00']

### GOLD CHUNK [deepseek_2025_mhc::s05::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **2. Related Works** > **2.1. Micro Design**

Driven by parameter sharing and translation invariance, convolution initially dominated the processing of structured signals. While subsequent variations such as depthwise separable (Chollet, 2017) and grouped convolutions (Xie et al., 2017) optimized efficiency, the advent of Transformers (Vaswani et al., 2017) established Attention and Feed-Forward Networks (FFNs) as the fundamental building blocks of modern architecture. Attention mechanisms facilitate global information propagation, while FFNs enhance the representational capacity of individual features. To balance performance with the computational demands of LLMs, attention mechanisms have evolved towards efficient variants such as Multi-Query Attention (MQA) (Shazeer, 2019), Grouped-Query Attention (GQA) (Ainslie et al., 2023), and Multi-Head Latent Attention

4

(MLA) (Liu et al., 2024a). Simultaneously, FFNs have been generalized into sparse computing paradigms via Mixture-of-Experts (MoE) (Fedus et al., 2022; Lepikhin et al., 2020; Shazeer et al., 2017), allowing for massive parameter scaling without proportional computational costs.

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION chainD-002  [A / strong_chain]
**Q:** DeepSeek-V2 Chat's final RL alignment stage used an algorithm borrowed from DeepSeekMath. According to the Qwen team, what fundamental design flaw makes that algorithm unstable on long responses?

**Reference answer:** The algorithm is GRPO. Qwen argues its objective is ill-posed because it misapplies importance sampling weights at the token level, accumulating high-variance noise over long sequences.

**Bridge entity (unnamed in the question):** GRPO  aliases: ['Group Relative Policy Optimization']

**Required facts (accepted phrases):**
- fact 0: Bridge is GRPO | accept: ['grpo', 'group relative policy optimization'] | chunks: ['deepseek_2024_v2::s03::c02']
- fact 1: Misapplied importance sampling weights | accept: ['importance sampling', 'importance weights', 'importance weight', 'importance ratio', 'importance ratios'] | chunks: ['qwen_2025_gspo::s05::c00']

### GOLD CHUNK [deepseek_2024_v2::s03::c02]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

We construct a high-quality and multi-source pre-training corpus consisting of 8.1T tokens. Compared with the corpus used in DeepSeek 67B (our previous release) (DeepSeek-AI, 2024), this corpus features an extended amount of data, especially Chinese data, and higher data quality. We first pretrain DeepSeek-V2 on the full pre-training corpus. Then, we collect 1.5M conversational sessions, which encompass various domains such as math, code, writing, reasoning, safety, and more, to perform Supervised Fine-Tuning (SFT) for DeepSeek-V2 Chat (SFT). Finally, we follow DeepSeekMath (Shao et al., 2024) to employ Group Relative Policy Optimization (GRPO) to further align the model with human preference and produce DeepSeek-V2 Chat (RL).

We evaluate DeepSeek-V2 on a wide range of benchmarks in English and Chinese, and compare it with representative open-source models. Evaluation results show that even with only 21B activated parameters, DeepSeek-V2 still achieves top-tier performance among open-source models and becomes the strongest open-source MoE language model. Figure 1(a) highlights that, on MMLU, DeepSeek-V2 achieves top-ranking performance with only a small number of activated parameters. In addition, as shown in Figure 1(b), compared with DeepSeek 67B, DeepSeek-V2 saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We also evaluate DeepSeek-V2 Chat (SFT) and

4

### GOLD CHUNK [qwen_2025_gspo::s05::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **3 Motivation**

The growth in model size, sparsity (e.g., in Mixture-of-Experts models), and response length necessitates a large rollout batch size to maximize hardware utilization during RL. To improve sample efficiency, it is standard practice to partition a large batch of rollout data into multiple mini-batches for gradient updates. This procedure inevitably introduces an off-policy learning setting, where responses _y_ are sampled from an old policy _πθ_ old rather than the current policy _πθ_ being optimized. This also explains the necessity of the clipping mechanism in PPO and GRPO, which prevents overly “off-policy” samples from being involved in gradient estimation.

While mechanisms like clipping aim to manage this off-policy discrepancy, we identify a more fundamental issue in GRPO: _its objective is ill-posed_ . This problem becomes particularly acute when training large models on long-response tasks, leading to catastrophic model collapse. The ill-posed nature of the GRPO objective stems from a misapplication of importance sampling weights. The principle of importance sampling is to estimate the expectation of a function _f_ under a target distribution _π_ tar by re-weighting samples drawn from a behavior distribution _π_ beh:

<!-- Start of picture text -->
E z∼π tar [  f  ( z )] =  E z∼π beh � ππ behtar(( zz )) f  ( z ) � . (4)<br><!-- End of picture text -->

Crucially, this relies on averaging over multiple samples ( _N ≫_ 1) from the behavior distribution _π_ beh for the importance weight<sup>_π_</sup><sup><u>tar(</u></sup><sup>_z_</sup><sup><u>)</u></sup> _π_ beh( _z_ )<sup>to effectively correct for the distributional mismatch.</sup>

---
## QUESTION chainD-003  [A / strong_chain]
**Q:** DeepSeek-R1-Zero was trained with RL directly on top of an existing base model from the same lab. How many tokens was that base model pre-trained on, and what maximum context length did its second extension stage reach?

**Reference answer:** The base is DeepSeek-V3-Base, pre-trained on 14.8T tokens, with context extended in two stages to 32K then 128K.

**Bridge entity (unnamed in the question):** DeepSeek-V3  aliases: ['DeepSeek-V3-Base', 'DeepSeek-V3 Base']

**Required facts (accepted phrases):**
- fact 0: Bridge is DeepSeek-V3 | accept: ['deepseek-v3', 'deepseek v3', 'v3'] | chunks: ['deepseek_2025_r1::s02::c01']
- fact 1: 14.8T tokens | accept: ['14.8t', '14.8 trillion'] | chunks: ['deepseek_2024_v3::s03::c03']
- fact 2: 128K context | accept: ['128k', '128,000'] | chunks: ['deepseek_2024_v3::s03::c03']

### GOLD CHUNK [deepseek_2025_r1::s02::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

To tackle these issues, we aim to explore the potential of LLMs for developing reasoning abilities through self-evolution in an RL framework, with minimal reliance on human labeling efforts. Specifically, we build upon DeepSeek-V3-Base (DeepSeek-AI, 2024b) and employ Group Relative Policy Optimization (GRPO) (Shao et al., 2024) as our RL framework. The reward signal is solely based on the correctness of final predictions against ground-truth answers, without imposing constraints on the reasoning process itself. Notably, we bypass the conventional supervised fine-tuning (SFT) phase before RL training. This design choice stems from our hypothesis that human-defined reasoning patterns may limit model exploration, whereas unrestricted RL training can better incentivize the emergence of novel reasoning capabilities in LLMs. Through this process, detailed in Section 2, our model (referred to as DeepSeek-R1Zero) naturally developed diverse and sophisticated reasoning behaviors. In solving reasoning problems, the model exhibits a tendency to generate longer responses, incorporating verification, reflection, and the exploration of alternative approaches within each response. Although we do not explicitly teach the model how to reason, it successfully learns improved reasoning strategies through reinforcement learning.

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
