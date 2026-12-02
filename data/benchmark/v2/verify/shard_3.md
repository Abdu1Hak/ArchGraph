# Verification shard 3 of 6 (56 questions)

---
## QUESTION infra-032  [A / distant_connection]
**Q:** The paging paper argues compute is growing faster than memory capacity. By what factor did FLOPS rise from A100 to H100 in its example, and what BF16 tensor-core throughput in PFLOPS does the Blackwell paper give for B200?

**Reference answer:** FLOPS rose by more than 2x from A100 to H100 while memory stayed at 80GB. The B200 reaches 2.25 PFLOPS for FP16/BF16.

**Required facts (accepted phrases):**
- fact 0: More than 2x  | accept: ['2x', 'more than 2x', 'over 2x', 'two times'] | chunks: ['kwon_2023_pagedattention::s07::c00']
- fact 1: 2.25 PFLOPS  | accept: ['2.25', '2.25 pflops', '2.25 petaflops'] | chunks: ['shah_2026_flashattention4::s04::c02']

**Drafter notes:** kwon s07c00 vs fa4 s04c02.

### GOLD CHUNK [kwon_2023_pagedattention::s07::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving**

Although fine-grained batching reduces the waste of computing and enables requests to be batched in a more flexible way, the number of requests that can be batched together is still constrained by GPU memory capacity, particularly the space allocated to store the KV cache. In other words, the serving system’s throughput is _memory-bound_ . Overcoming this memory-bound requires addressing the following challenges in the memory management:

**Large KV cache.** The KV Cache size grows quickly with the number of requests. As an example, for the 13B parameter OPT model [62], the KV cache of a single token demands 800 KB of space, calculated as 2 (key and value vectors) × 5120 (hidden state size) × 40 (number of layers) × 2 (bytes per FP16). Since OPT can generate sequences up to 2048 tokens, the memory required to store the KV cache of one request can be as much as 1.6 GB. Concurrent GPUs have memory capacities in the tens of GBs. Even if all available memory was allocated to KV cache, only a few tens of requests could be accommodated. Moreover, inefficient memory management can further decrease the batch size, as shown in Fig. 2. Additionally, given the current trends, the GPU’s computation speed grows faster than the memory capacity [17]. For example, from NVIDIA A100 to H100, The FLOPS increases by more than 2x, but the GPU memory stays at 80GB maximum. Therefore, we believe the memory will become an increasingly significant bottleneck.

### GOLD CHUNK [shah_2026_flashattention4::s04::c02]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **2 Background** > **2.2 GPU Hardware Characteristics and Execution Model**

**2-CTA tensor core:** Blackwell supports a 2-CTA tensor core MMA mode in which a CTA pair within the same thread block cluster cooperatively executes a single MMA, allowing the operation to read and write tensor memory from both CTAs. One thread in the pair initiates the MMA, but the peer CTA must be launched and remain active while the operation is in flight. Compared to single CTA MMAs that limit the dimension M to 128, the paired mode supports M = 128 or 256 by partitioning the A tile and the accumulator across the pair in dimension M and partitioning the B tile across the two CTAs in dimension N so that each CTA stages only half of B in its own shared memory while the hardware consumes the combined B tile during the multiply. This reduces redundant shared memory capacity and bandwidth, but since these operations touch tensor memory across the CTA pair, kernels must launch CTAs in fixed pairs and use a consistent 2-CTA mode for tensor memory and tensor core operations throughout the kernel.

**Shifting bottlenecks:** A key trend reflected in Blackwell is that tensor core throughput scales faster than other functional units. Blackwell doubles the FP16/BF16 tensor core throughput compared to Hopper (2.25 PFLOPS [19] vs 1 PFLOPS [17] per GPU), but shared memory bandwidth and exponential unit throughput remain unchanged or scale more slowly. This imbalance shifts the performance bottleneck away from matrix multiplication toward shared memory traffic and non-matmul operations like softmax. As our roofline analysis in Sections 3.1 and 3.2 shows, this requires careful kernel design to maximize overlap between MMA operations and these bottleneck resources.

The throughput of several hardware components on B200 (and GB200) is listed below.

---
## QUESTION arch-009  [A / hidden_target]
**Q:** DeepSeek-V3.2 builds its sparse attention on an earlier DeepSeek attention scheme, chosen to continue training from V3.1-Terminus. Name the scheme, and what does it compress to shrink the cache?

**Reference answer:** The scheme is Multi-head Latent Attention (MLA). It applies low-rank joint compression to keys and values, so only a latent vector is cached.

**Required facts (accepted phrases):**
- fact 0: scheme is MLA  | accept: ['mla', 'multi-head latent attention'] | chunks: ['deepseek_2025_v32_dsa::s03::c01']
- fact 1: low-rank joint KV compression  | accept: ['low-rank', 'latent vector', 'joint compression', 'key-value joint'] | chunks: ['deepseek_2024_v2::s07::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

<!-- Start of picture text -->
u 𝑡 = Attn � h 𝑡 , � c 𝑠 �� 𝐼𝑡 , 𝑠 ∈ Top-k� 𝐼𝑡 ,:���. (2)<br><!-- End of picture text -->

**Instantiate DSA Under MLA.** For the consideration of continued training from DeepSeekV3.1-Terminus, we instantiate DSA based on MLA (DeepSeek-AI, 2024) for DeepSeek-V3.2. At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency (Yuan et al., 2025). Therefore, we implement DSA based on the MQA (Shazeer, 2019) mode of MLA<sup>1</sup> , where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token. The DSA architecture based on MLA is illustrated in Figure 2. We also provide an open-source implementation of DeepSeek-V3.2<sup>2</sup> to specify the details unambiguously.

### GOLD CHUNK [deepseek_2024_v2::s07::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **_2.1.2. Low-Rank Key-Value Joint Compression_**

The core of MLA is the low-rank joint compression for keys and values to reduce KV cache:

<!-- Start of picture text -->
c 𝑡 𝐾𝑉 =  𝑊 𝐷𝐾𝑉 h 𝑡 , (9)<br>k 𝐶 𝑡 =  𝑊𝑈𝐾 c 𝑡 𝐾𝑉 , (10)<br><!-- End of picture text -->

<!-- Start of picture text -->
v 𝐶 𝑡 =  𝑊𝑈𝑉 c 𝑡 𝐾𝑉 , (11)<br><!-- End of picture text -->

where **c** _𝑡_<sup>_𝐾𝑉_</sup> ∈ **R**<sup>_𝑑𝑐_</sup> is the compressed latent vector for keys and values; _𝑑𝑐_ (≪ _𝑑ℎ𝑛ℎ_ ) denotes the KV compression dimension; _𝑊_<sup>_𝐷𝐾𝑉_</sup> ∈ **R**<sup>_𝑑𝑐_×</sup><sup>_𝑑_</sup> is the down-projection matrix; and _𝑊_<sup>_𝑈𝐾_</sup> , _𝑊_<sup>_𝑈𝑉_</sup> ∈ **R**<sup>_𝑑ℎ𝑛ℎ_×</sup><sup>_𝑑𝑐_</sup> are the up-projection matrices for keys and values, respectively. During inference, MLA only needs to cache **c** _𝑡_<sup>_𝐾𝑉_, so its KV cache has only</sup><sup>_𝑑𝑐𝑙_elements, where</sup><sup>_𝑙_denotes the number of layers.</sup> In addition, during inference, since _𝑊_<sup>_𝑈𝐾_</sup> can be absorbed into _𝑊_<sup>_𝑄_</sup> , and _𝑊_<sup>_𝑈𝑉_</sup> can be absorbed into _𝑊_<sup>_𝑂_</sup> , we even do not need to compute keys and values out for attention. Figure 3 intuitively illustrates how the KV joint compression in MLA reduces the KV cache.

Moreover, in order to reduce the activation memory during training, we also perform

7

low-rank compression for the queries, even if it cannot reduce the KV cache:

<!-- Start of picture text -->
c 𝑡 𝑄 =  𝑊 𝐷𝑄 h 𝑡 , (12)<br><!-- End of picture text -->

<!-- Start of picture text -->
q 𝐶 𝑡 =  𝑊𝑈𝑄 c 𝑡 𝑄 , (13)<br><!-- End of picture text -->

---
## QUESTION post-018  [A / hidden_target]
**Q:** Which long-context recipe used roughly 5% of Llama-3.1's long-context data budget, and what fraction of original pretraining data did YaRN's fine-tuning need?

**Reference answer:** The recipe is ProLong. YaRN reaches state of the art after fine-tuning on less than about 0.1% of the original pretraining data.

**Required facts (accepted phrases):**
- fact 0: Recipe is ProLong  | accept: ['prolong', 'prolong-8b'] | chunks: ['gao_2024_prolong::s04::c02']
- fact 1: YaRN needs under 0.1% of pretraining data  | accept: ['0.1%', '0.1 percent'] | chunks: ['peng_2023_yarn::s01::c02']

**Drafter notes:** Different papers.

### GOLD CHUNK [gao_2024_prolong::s04::c02]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **1 Introduction**

Our final model, **ProLong** , achieves the best performance at a 128K context length among 10B-parameter models, while taking only 5% of the data budget compared to Llama-3.1’s long-context training (Dubey et al., 2024). ProLong has a maximum context length of 512K tokens, making it one of the longest-context LMs available.<sup>2</sup>

### GOLD CHUNK [peng_2023_yarn::s01::c02]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 1 INTRODUCTION

YaRN reaches state-of-the-art performances in context window extensions after fine-tuning on less than _∼_ 0.1% of the original pre-training data. In the meantime, by combining with the inference-time technique called Dynamic Scaling, the Dynamic-YaRN allows for more than 2x context window extension without any fine-tuning.

---
## QUESTION post-057  [B / single_fact]
**Q:** On Qwen2.5-32B, what AIME score did DAPO's authors get from their initial naive GRPO run?

**Reference answer:** About 30 points.

**Required facts (accepted phrases):**
- fact 0: Naive GRPO scored 30  | accept: ['30', '30 points'] | chunks: ['yu_2025_dapo::s02::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [yu_2025_dapo::s02::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **1 Introduction**

Test-time scaling such as OpenAI’s o1 [1] and DeepSeek’s R1 [2] brings a profound paradigm shift to Large Language Models (LLMs) [3–7]. Test-time scaling enables longer Chain-of-Thought thinking and induces sophisticated reasoning behaviors, which makes the models superior in competitive math and coding tasks like AIME and Codeforces.

The central technique driving the revolution is large-scale Reinforcement Learning (RL), which elicits complex reasoning behaviors such as self-verification and iterative refinement. However, the actual algorithm and key recipe for scalable RL training remains a myth, hidden from technical reports of existing reasoning models [1, 2, 8–11]. In this paper, we reveal significant obstacles in large-scale RL training and open-source a scalable RL system with fully open-sourced algorithm, training code and dataset that provides democratized solutions with industry-level RL results.

We experiment over Qwen2.5-32B [12] as the pretrained model for RL. In our initial GRPO run, we achieved only 30 points on AIME — a performance significantly below DeepSeek’s RL (47 points). A thorough analysis reveals that the naive GRPO baseline suffers from several key issues such as entropy collapse, reward noise, and training instability. The broader community has encountered similar challenges in reproducing DeepSeek’s results [13–19] suggesting that critical training details may have been omitted in the R1 paper that are required to develop an industry-level, large-scale, and reproducible RL system.

---
## QUESTION post-022  [A / distant_connection]
**Q:** GSPO divides the log-likelihood sum by response length inside its sequence ratio, while DAPO changes how GRPO aggregates loss over tokens. Why does GSPO need that normalization, and what problem in GRPO's per-sample averaging does DAPO's change address?

**Reference answer:** GSPO length-normalizes to reduce variance and keep ratios in a common numerical range regardless of response length. DAPO's token-level loss fixes that under per-sample averaging, tokens in long responses contribute disproportionately little to the loss.

**Required facts (accepted phrases):**
- fact 0: GSPO normalizes to reduce variance  | accept: ['variance', 'reduce variance', 'unified numerical range'] | chunks: ['qwen_2025_gspo::s06::c01']
- fact 1: Long responses' tokens get lower weight under sample-level averaging  | accept: ['lower contribution', 'less weight', 'less influence', 'disproportionately', 'smaller contribution'] | chunks: ['yu_2025_dapo::s10::c00']

**Drafter notes:** Two length-handling designs from different papers; each chunk gives only its half.

### GOLD CHUNK [qwen_2025_gspo::s06::c01]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **4 Algorithm** > **4.1 GSPO: Group Sequence Policy Optimization**

Therefore, GSPO applies clipping to entire responses instead of individual tokens to exclude the overly “off-policy” samples from gradient estimation, which matches both the sequence-level rewarding and optimization. Note that we adopt length normalization in _si_ ( _θ_ ) to reduce the variance and to control _si_ ( _θ_ ) within a unified numerical range. Otherwise, the likelihood changes of a few tokens can result in dramatic fluctuations of the sequence-level importance ratio, and the importance ratios of responses with different lengths will require varying clipping ranges. We also note that the clipping ranges in GSPO and in previous algorithms (e.g., GRPO) typically differ in order of magnitude due to the distinct definitions of importance ratios.

### GOLD CHUNK [yu_2025_dapo::s10::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.3 Rebalancing Act: Token-Level Policy Gradient Loss**

The original GRPO algorithm employs a sample-level loss calculation, which involves first averaging the losses by token within each sample and then aggregating the losses across samples. In this approach, each sample is assigned an equal weight in the final loss computation. However, we find that this method of loss reduction introduces several challenges in the context of long-CoT RL scenarios.

Since all samples are assigned the same weight in the loss calculation, tokens within longer responses (which contain more tokens) may have a disproportionately lower contribution to the overall loss, which can lead to two adverse effects. First, for high-quality long samples, this effect can impede the model’s ability to learn reasoning-relevant patterns within them. Second, we observe that excessively long samples often exhibit low-quality patterns such as gibberish and repetitive words. Thus, sample-level loss calculation, due to its inability to effectively penalize those undesirable patterns in long samples, leads to an unhealthy increase in entropy and response length, as shown in Figure 4a and Figure 4b.

We introduce a **Token-level Policy Gradient Loss** in the long-CoT RL scenario to address the above limitations:

<!-- Start of picture text -->
J DAPO( θ ) = E( q,a ) ∼D,{oi}Gi =1 ∼πθ old ( ·|q )<br>G |oi|<br>1<br>� � min � ri,t ( θ )  A ˆ i,t, clip� ri,t ( θ ) ,  1  − ε low ,  1 +  ε high� A ˆ i,t , (12)<br>� � Gi =1 |oi| i =1 t =1 � �<br>s.t. 0  <<br>��� {oi |  is_equivalent ( a, oi ) } ��� < G.<br><!-- End of picture text -->

---
## QUESTION arch-035  [A / distant_connection]
**Q:** Gemma 3 gives only one type of layer the long-range job and raises the RoPE base only there. How many tokens of span do the other layers get, and what does RoPE's design imply happens to query-key inner products as their separation grows?

**Reference answer:** The local layers have a span of 1024 tokens. RoPE's inner product decays as the relative distance increases.

**Required facts (accepted phrases):**
- fact 0: local layers span 1024 tokens  | accept: ['1024', '1,024', '1k'] | chunks: ['gemma_2025_gemma3::s02::c00']
- fact 1: RoPE inner products decay with distance  | accept: ['decay', 'decays', 'decreases'] | chunks: ['su_2021_rope::s10::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [gemma_2025_gemma3::s02::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **1. Introduction**

We present the newest version of Gemma open language models (Gemma Team, 2024a), codesigned with the family of Gemini frontier models (Gemini Team, 2023). This new version comes in sizes comparable to Gemma 2 (Gemma Team, 2024b), with the addition of a 1B model. These models are designed to run on standard consumer-grade hardware such as phones, laptops, and high-end GPUs. This version comes with several new abilities to the Gemma family; namely, multimodality, long context, and multilinguality, while preserving or surpassing the performance of prior versions.

In terms of multimodality, most Gemma 3 models are compatible with a tailored version of the SigLIP vision encoder (Zhai et al., 2023). The language models treat images as a sequence of soft tokens encoded by SigLIP. We reduce the inference cost of image processing by condensing the vision embeddings into a fixed size of 256 vectors. The encoder works at a fixed resolution and we take inspiration from LLaVA (Liu et al., 2024) to enable flexible resolutions with a Pan and Scan (P&S) method.

The second main architectural improvement is an increase in context size to 128K tokens, without reducing performance. A challenge with long context is the memory explosion of the KV cache during inference. To reduce this issue, we interleave multiple local layers between each global

layer, and assign a smaller span of only 1024 tokens to the local layers. Therefore, only the global layers attend to long context, and we have 1 global for every 5 local layers.

### GOLD CHUNK [su_2021_rope::s10::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **3 Proposed approach** > **3.3 Properties of RoPE**

**Long-term decay:** Following Vaswani et al. [2017], we set _θi_ = 10000<sup>_−_2</sup><sup>_i/d_</sup> . One can prove that this setting provides a long-term decay property (refer to Section **(3.4.3)** for more details), which means the inner-product will decay when the relative position increase. This property coincides with the intuition that a pair of tokens with a long relative distance should have less connection.

**RoPE with linear attention:** The self-attention can be rewritten in a more general form.

5

RoFormer

<!-- Start of picture text -->
� Nn =1 sim( q m ,  k n ) v n<br>Attention( Q ,  K ,  V ) m = . (17)<br>� Nn =1 sim( q m ,  k n )<br><!-- End of picture text -->

The original self-attention chooses sim( **_q_** _m,_ **_k_** _n_ ) = exp( **_q_**<sup>⊺</sup> _m_<sup>**_k_**</sup><sup>_n/_</sup> _~~√~~ d_ ). Note that the original self-attention should compute the inner product of query and key for every pair of tokens, which has a quadratic complexity O( _N_<sup>2</sup> ). Follow Katharopoulos et al. [2020], the linear attentions reformulate Equation (17) as

<!-- Start of picture text -->
� Nn =1 ϕ ( q m )⊺ φ ( k n ) v n<br>Attention( Q ,  K ,  V  ) m = , (18)<br>� Nn =1 ϕ ( q m )⊺ φ ( k n )<br><!-- End of picture text -->

---
## QUESTION post-038  [A / named_chain]
**Q:** What AIME 2024 pass@1 did DeepSeek-R1-Zero reach at the end of RL, and what AIME 2024 score did DAPO attain on Qwen2.5-32B?

**Reference answer:** R1-Zero reached 77.9% pass@1. DAPO reached 50 points with Qwen2.5-32B.

**Required facts (accepted phrases):**
- fact 0: R1-Zero reached 77.9%  | accept: ['77.9', '77.9%'] | chunks: ['deepseek_2025_r1::s07::c00']
- fact 1: DAPO reached 50 points  | accept: ['50 points', '50'] | chunks: ['yu_2025_dapo::s01::c00']

**Drafter notes:** Different papers.

### GOLD CHUNK [deepseek_2025_r1::s07::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.3. Incentivize Reasoning Capability in LLMs**

Specifically, we apply the RL technique on the DeepSeek-V3 base to train DeepSeek-R1-Zero. During training, we design a straightforward template, to require DeepSeek-R1-Zero to first produce a reasoning process, followed by the final answer. We intentionally limit our constraints to this structural format, avoiding any content-specific biases to ensure that we can accurately observe the model’s natural progression during the RL process.

Figure 1(a) depicts the performance trajectory of DeepSeek-R1-Zero on the AIME 2024 benchmark throughout the RL training process, where the average pass@1 score on AIME 2024 shows a significant increase, jumping from an initial 15.6% to 77.9%. In addition, by leveraging the self-consistency decoding (Wang et al., 2023c), the model’s performance can be

4

Table 2 | An interesting “aha moment” of an intermediate version of DeepSeek-R1-Zero. The model learns to rethink using an anthropomorphic tone. This is also an aha moment for us, allowing us to witness the power and beauty of reinforcement learning.

Question: If _𝑎>_ 1, then the sum of the real solutions of ~~<u>√</u>~~ _𝑎_ −<sup>~~<u>√</u>~~</sup> _𝑎_ + _𝑥_ = _𝑥_ is equal to

### GOLD CHUNK [yu_2025_dapo::s01::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **Abstract**

Inference scaling empowers LLMs with unprecedented reasoning ability, with reinforcement learning as the core technique to elicit complex reasoning. However, key technical details of state-of-the-art reasoning LLMs are concealed (such as in OpenAI o1 blog and DeepSeek R1 technical report), thus the community still struggles to reproduce their RL training results. We propose the **D** ecoupled Clip and **D** ynamic s **A** mpling **P** olicy **O** ptimization ( **DAPO** ) algorithm, and fully open-source a state-of-the-art large-scale RL system that achieves 50 points on AIME 2024 using Qwen2.5-32B base model. Unlike previous works that withhold training details, we introduce four key techniques of our algorithm that make large-scale LLM RL a success. In addition, we open-source our training code, which is built on the **verl** framework<sup>_a_</sup> , along with a carefully curated and processed dataset. These components of our open-source system enhance reproducibility and support future research in large-scale LLM RL.

**Date:** March 17, 2025 **Correspondence:** `zhouhao@air.tsinghua.edu.cn` , `wangmingxuan.89@bytedance.com` **Project Page:** `https://dapo-sia.github.io/`

> _a_ `https://github.com/volcengine/verl`

<!-- Start of picture text -->
80<br>70<br>60<br>DAPO<br>50<br>DeepSeek-R1-Zero-Qwen-32B<br>40<br>30<br>20<br>DAPO avg@32<br>10 DAPO pass@32<br>DAPO cons@32<br>0<br>0 2000 4000 6000 8000 10000<br>Training Steps<br>AIME 2024 Accuracy (%)<br><!-- End of picture text -->

**Figure 1** AIME 2024 scores of **DAPO** on the Qwen2.5-32B base model, outperforming the previous SoTA DeepSeekR1-Zero-Qwen-32B using 50% training steps. The x-axis represents the gradient update steps.

1

---
## QUESTION arch-087  [B / single_fact]
**Q:** What beta values for Adam did Xiong et al. follow from the original Transformer paper in their IWSLT14 experiments?

**Reference answer:** They set beta to (0.9, 0.98).

**Required facts (accepted phrases):**
- fact 0: beta (0.9, 0.98)  | accept: ['0.98', '0.9 0.98'] | chunks: ['xiong_2020_preln::s04::c02']

**Drafter notes:** Single chunk.

### GOLD CHUNK [xiong_2020_preln::s04::c02]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.2. The learning rate warm-up stage**

task. We mainly investigate two aspects: whether the learning rate warm-up stage is essential and whether the final model performance is sensitive to the value of _T_ warmup. To study the first aspect, we train the model with the Adam optimizer (Kingma & Ba, 2014) and the vanilla SGD optimizer (Ruder, 2016) respectively. For both optimziers, we check whether the warm-up stage can be removed. We follow Vaswani et al. (2017) to set hyper-parameter _β_ to be (0 _._ 9 _,_ 0 _._ 98) in Adam. We also test different lr _max_ for both optimizers. For Adam, we set lr _max_ = 5 _e_<sup>_−_4</sup> or 1 _e_<sup>_−_3</sup> , and for SGD, we set lr _max_ = 5 _e_<sup>_−_3</sup> or 1 _e_<sup>_−_3</sup> . When the warm-up stage is used, we set _T_ warmup = 4000 as suggested by the original paper (Vaswani et al., 2017). To study the second aspect, we set _T_ warmup to be 1/500/4000 (“1” refers to the no warm-up setting) and use lr _max_ = 5 _e_<sup>_−_4</sup> or 1 _e_<sup>_−_3</sup> with Adam. For all experiments, a same inverse square root learning rate scheduler is used after the warm-up stage. We use both validation loss and BLEU (Papineni et al., 2002) as the evaluation measure of the model performance.

**Results and discussions** We record the model checkpoints for every epoch during training and calculate the validation loss and BLEU score. The performance of the models are plotted in Figure 2(a) and Figure 2(b). The x-axis is the epoch number and the y-axis is the BLEU score/validation loss. "w/o warm-up" indicates “without

the warm-up stage” while "w/ warm-up" indicates “with the warm-up stage”.

---
## QUESTION post-059  [B / single_fact]
**Q:** By roughly what order of magnitude did the fraction of clipped tokens differ between GSPO and GRPO?

**Reference answer:** About two orders of magnitude, with GSPO clipping far more tokens.

**Required facts (accepted phrases):**
- fact 0: Two orders of magnitude  | accept: ['two orders', 'two orders of magnitude', '100x', '100 times', 'hundred'] | chunks: ['qwen_2025_gspo::s10::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [qwen_2025_gspo::s10::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.2 Curious Observation on Clipping Fractions**

A key distinction of GSPO compared to GRPO is its practice of clipping entire responses rather than individual tokens. Particularly, as shown in Figure 2, we observe a difference of two orders of magnitude in the fractions of clipped tokens between GSPO and GRPO (while adjusting the clipping ranges does not alter the disparity in magnitude). However, despite clipping significantly more tokens and consequently using fewer for training (or gradient estimation), GSPO still achieves higher training efficiency than GRPO. This counter-intuitive finding — that clipping a much larger fraction of tokens leads to superior training efficiency — further indicates that GRPO’s token-level gradient estimates are inherently noisy and inefficient for sample exploitation. In contrast, GSPO’s sequence-level approach provides a more reliable and effective learning signal.

<!-- Start of picture text -->
GSPO 0.15<br>GRPO 0.0013<br>0.00 0.02 0.04 0.06 0.08 0.10 0.12 0.14<br>Clipping Fraction<br><!-- End of picture text -->

Figure 2: Average fractions of clipped tokens over the RL training of GSPO and GRPO.

5

---
## QUESTION neg-042  [C / out_of_corpus]
**Q:** What supervised fine-tuning data mixture does Tulu 3 use before its preference tuning stage?

**Reference answer:** Tulu 3 is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: Tulu, T\u00fclu; zero hits.

---
## QUESTION cross-023  [A / distant_connection]
**Q:** FlashAttention-4's deterministic backward mode is meant to enable reproducible training for which kind of application, and which DAPO technique raises the upper clipping bound to avoid entropy collapse in that kind of training?

**Reference answer:** The deterministic mode targets reinforcement learning applications. DAPO's Clip-Higher avoids entropy collapse and promotes diversity.

**Required facts (accepted phrases):**
- fact 0: Application is reinforcement learning  | accept: ['reinforcement learning', 'rl'] | chunks: ['shah_2026_flashattention4::s02::c03']
- fact 1: DAPO technique is Clip-Higher  | accept: ['clip-higher', 'clip higher'] | chunks: ['yu_2025_dapo::s02::c01']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [shah_2026_flashattention4::s02::c03]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **1 Introduction**

2. **Exponential unit bottleneck mitigation:** For the forward pass, we implement softwareemulated exponential functions using polynomial approximation on FMA units, increasing exponential throughput. We also introduce conditional softmax rescaling that skips unnecessary rescaling operations.

3. **Shared memory traffic reduction:** For the backward pass, we leverage tensor memory to store more intermediate results, reducing shared memory traffic. We also leverage Blackwell’s 2-CTA MMA mode, so each CTA stages and loads half of operand B to further reduce shared memory traffic, which we exploit to restructure the dQ step to halve the number of atomic reductions. We also implement a deterministic execution mode with minimal performance overhead, enabling reproducible training for reinforcement learning applications.

4. **Improved scheduling and resource allocation:** We develop new CTA scheduling strategies and register allocation schemes tailored to Blackwell’s resource constraints and larger tile sizes. Beyond algorithmic innovations, we implement FlashAttention-4 entirely in CuTe-DSL

embedded in Python, achieving 20-30 _×_ faster compile times compared to traditional C++ templatebased approaches while maintaining full expressivity. This framework significantly improves developer

2

productivity and lowers the barrier to entry, enabling researchers to rapidly prototype and deploy new attention variants without deep expertise in C++ template metaprogramming.

### GOLD CHUNK [yu_2025_dapo::s02::c01]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **1 Introduction**

To close this gap, we release an open-source state-of-the-art system for large-scale LLM RL, which achieves 50 points on AIME 2024 based on Qwen2.5-32B model, outperforming previous state-of-the-art results achieved by DeepSeek-R1-Zero-Qwen-32B [2] (47 points) using 50% training steps (Figure 1). We propose the **D** ecoupled Clip and **D** ynamic s **A** mpling **P** olicy **O** ptimization ( **DAPO** ) algorithm, and introduce 4 key techniques to make RL shine in the long-CoT RL scenario. Details are presented in Section 3.

1. **Clip-Higher** , which promotes the diversity of the system and avoids entropy collapse;

2. **Dynamic Sampling** , which improves training efficiency and stability;

3. **Token-Level Policy Gradient Loss** , which is critical in long-CoT RL scenarios;

4. **Overlong Reward Shaping** , which reduces reward noise and stabilizes training.

Our implementation is based on verl [20]. By fully releasing our state-of-the-art RL system including training code and data, we aim to reveal valuable insights to large-scale LLM RL that benefit the larger community.

---
## QUESTION neg-058  [C / out_of_corpus]
**Q:** How does Mooncake organize a KVCache-centric disaggregated architecture for serving Kimi?

**Reference answer:** Mooncake is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: Mooncake; zero hits.

---
## QUESTION infra-048  [A / named_chain]
**Q:** What throughput gain range does vLLM report over earlier systems, and what average speedup over the Huggingface FP16 implementation does AWQ's TinyChat report on desktop, laptop and mobile GPUs?

**Reference answer:** vLLM reports 2-4x throughput gains. TinyChat reports a 3.2-3.3x average speedup over the Huggingface FP16 implementation.

**Required facts (accepted phrases):**
- fact 0: vLLM 2-4x  | accept: ['2-4x', '2 to 4', '2-4 times'] | chunks: ['kwon_2023_pagedattention::s01::c00']
- fact 1: TinyChat 3.2-3.3x  | accept: ['3.2-3.3x', '3.2-3.3', '3.2 to 3.3'] | chunks: ['lin_2023_awq::s02::c03']

**Drafter notes:** kwon s01c00 vs awq s02c03.

### GOLD CHUNK [kwon_2023_pagedattention::s01::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **Abstract**

High throughput serving of large language models (LLMs) requires batching sufficiently many requests at a time. However, existing systems struggle because the key-value cache (KV cache) memory for each request is huge and grows and shrinks dynamically. When managed inefficiently, this memory can be significantly wasted by fragmentation and redundant duplication, limiting the batch size. To address this problem, we propose PagedAttention, an attention algorithm inspired by the classical virtual memory and paging techniques in operating systems. On top of it, we build vLLM, an LLM serving system that achieves (1) near-zero waste in KV cache memory and (2) flexible sharing of KV cache within and across requests to further reduce memory usage. Our evaluations show that vLLM improves the throughput of popular LLMs by 2-4× with the same level of latency compared to the state-of-the-art systems, such as FasterTransformer and Orca. The improvement is more pronounced with longer sequences, larger models, and more complex decoding algorithms. vLLM’s source code is publicly available at https://github.com/vllm-project/vllm.

### GOLD CHUNK [lin_2023_awq::s02::c03]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **1 INTRODUCTION**

To implement AWQ, we designed TinyChat, an efficient inference framework to convert theoretical memory savings from 4-bit LLM to measured speedup. Our framework significantly speeds up linear layers through on-the-fly dequantization. We also take advantage of efficient 4-bit weight packing and kernel fusion to minimize the inference overhead ( _e.g_ ., intermediate DRAM access and kernel launch overhead), such that we can better realize the speed up from quantizing the weights to 4-bit, despite the computer is byte-aligned.

Experiments show that AWQ outperforms existing work on various tasks for different model families ( _e.g_ ., LLaMA (Touvron et al., 2023a), OPT (Zhang et al., 2022)) and model sizes. Thanks to better generalization, it also achieves good quantization performance for _instructiontuned_ LMs ( _e.g_ ., Vicuna) and, for the first time, _multi-modal_ LMs (OpenFlamingo (Awadalla et al., 2023)). TinyChat further translates the _∼_ 4 _×_ lower memory footprint to mea-

sured speedup. On desktop, laptop and mobile GPUs, we consistently observe a **3.2-3.3** _×_ average speedup compared to the FP16 implementation by Huggingface across a diverse spectrum of LLMs. Furthermore, it facilitates effortless deployment of the Llama-2-70B model on a single NVIDIA Jetson Orin with 64GB of memory. It also democratizes 13 billion parameter LLM at an interactive pace of 30 tokens/second on a laptop RTX 4070 GPU with only 8GB of memory. AWQ has been widely adopted by industry and open-source community: HuggingFace Transformers, NVIDIA TensorRT-LLM, Microsfot DirectML, Google Vertex AI, Intel Neural Compressor, Amazon Sagemaker, AMD, FastChat, vLLM, LMDeploy, and enables Falcon180B deployable on a single H200 GPU.

---
## QUESTION arch-079  [B / single_fact]
**Q:** By what percentage does Engram's tokenizer compression reduce the effective vocabulary of a 128k tokenizer?

**Reference answer:** It achieves a 23% reduction in effective vocabulary size.

**Required facts (accepted phrases):**
- fact 0: 23% reduction  | accept: ['23%', '23 percent'] | chunks: ['deepseek_2026_engram::s04::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [deepseek_2026_engram::s04::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.2. Sparse Retrieval via Hashed** _𝑁_ **-grams**

The first phase maps local contexts to static memory entries, involving tokenizer compression and retrieving embeddings via deterministic hashing.

3

**Tokenizer Compression** While _𝑁_ -gram models typically operate directly on tokenizer outputs, standard subword tokenizers prioritize _lossless reconstruction_ , often assigning disjoint IDs to semantically equivalent terms (e.g., `Apple` vs. `␣apple` ) (Kudo and Richardson, 2018; Li et al., 2023b). To maximize semantic density, we implement a vocabulary projection layer. Specifically, we pre-compute a surjective function P : _𝑉_ → _𝑉_<sup>′</sup> that collapses raw token IDs into canonical identifiers based on normalized textual equivalence (using NFKC (Whistler, 2025), lowercasing, etc.). In practice, this process achieves a 23% reduction in the effective vocabulary size for a 128k tokenizer (see Appendix C). Formally, for a token at position _𝑡_ , we map its raw ID _𝑥𝑡_ to a canonical ID _𝑥𝑡_<sup>′= P(</sup><sup>_𝑥𝑡_)to form the suffix</sup><sup>_𝑁_-gram</sup><sup>_𝑔𝑡_,</sup><sup>_𝑛_= (</sup><sup>_𝑥_</sup> _𝑡_<sup>′</sup> − _𝑛_ +1<sup>,</sup><sup>_. . ._,</sup><sup>_𝑥_</sup> _𝑡_<sup>′).</sup>

**Multi-Head Hashing.** Directly parameterizing the combinatorial space of all possible _𝑁_ -grams is intractable. Following Tito Svenstrup et al. (2017), we adopt a hashing-based approach. To mitigate collisions, we employ _𝐾_ distinct hash heads for each _𝑁_ -gram order _𝑛_ . Each head _𝑘_ maps the compressed context to an index within an embedding table **E** _𝑛_ , _𝑘_ (of prime size _𝑀𝑛_ , _𝑘_ ) via a deterministic function _𝜑𝑛_ , _𝑘_ :

<!-- Start of picture text -->
𝑧𝑡 , 𝑛 , 𝑘 ≜ 𝜑𝑛 , 𝑘 ( 𝑔𝑡 , 𝑛 ), e 𝑡 , 𝑛 , 𝑘 =  E 𝑛 , 𝑘 [ 𝑧𝑡 , 𝑛 , 𝑘 ]. (1)<br><!-- End of picture text -->

---
## QUESTION post-035  [A / named_chain]
**Q:** How does DAPO's Clip-Higher change PPO-style clipping, and what right-side clip range did the tuned GRPO baseline in the GSPO experiments use?

**Reference answer:** Clip-Higher decouples the lower and upper clip bounds and raises the upper one so low-probability tokens can grow. The tuned GRPO baseline in the GSPO experiments used 0.2 on the left and 0.27 on the right.

**Required facts (accepted phrases):**
- fact 0: Upper clip bound is raised/decoupled  | accept: ['upper clip', 'upper bound', 'upper clipping', 'epsilon high', 'raises the upper', 'higher upper'] | chunks: ['yu_2025_dapo::s08::c02']
- fact 1: Baseline right clip is 0.27  | accept: ['0.27', '0.27 right'] | chunks: ['qwen_2025_gspo::s09::c00']

**Drafter notes:** Clip-Higher mechanism from DAPO; numeric baseline from GSPO.

### GOLD CHUNK [yu_2025_dapo::s08::c02]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.1 Raise the Ceiling: Clip-Higher**

<!-- Start of picture text -->
J DAPO( θ ) = E( q,a ) ∼D,{oi}Gi =1 ∼πθ old ( ·|q )<br>G |oi|<br>1<br>� � min � ri,t ( θ )  A ˆ i,t, clip� ri,t ( θ ) ,  1  − ε low ,  1 +  ε high� A ˆ i,t (10)<br>� � Gi =1 |oi| i =1 t =1 � �<br>s.t. 0  <<br>��� {oi |  is_equivalent ( a, oi ) } ��� < G.<br><!-- End of picture text -->

We increase the value of _ε_ high to leave more room for the increase of low-probability tokens. As shown in Figure 2, this adjustment effectively enhances the policy’s entropy and facilitates the generation of more diverse samples. We keep _ε_ low as it is, because increasing it will suppress the probability of these tokens to 0, resulting in the collapse of the sampling space.

### GOLD CHUNK [qwen_2025_gspo::s09::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.1 Empirical Results**

We experiment with a cold-start model fine-tuned from Qwen3-30B-A3B-Base, and report the training reward curves as well as the model performance curves on the AIME’24 (average Pass@1 over 32 samplings), LiveCodeBench (202410-202502, average Pass@1 over 8 samplings), and CodeForces (Elo Rating) benchmarks. During the RL training, each batch of rollout data is partitioned into four minibatches for gradient updates. In GSPO, we set the left and right clipping ranges in Equation (5) to 3e-4 and 4e-4, respectively. We compare against GRPO as the baseline and set the left and right clipping ranges in Equation (2) to 0.2 and 0.27, respectively, which we have carefully tuned to ensure a fair comparison.

4

Note that GRPO necessitates the Routing Replay training strategy for the normal convergence of MoE RL, which we will additionally discuss in § 5.3, while _GSPO has obviated the need for this strategy_ .

Figure 1 shows that the training with GSPO proceeds stably throughout. We observe that **GSPO can deliver continuous performance improvement through increasing the training compute, regularly updating the query set, and extending the generation length** . Moreover, GSPO also demonstrates superior training efficiency over GRPO, achieving better training accuracy and benchmark performance under the same training compute and consumed queries. Finally, we have successfully applied GSPO to the RL training of the latest Qwen3 models, strongly proving the efficacy of GSPO in unleashing the power of RL scaling for large language models.

---
## QUESTION neg-046  [C / out_of_corpus]
**Q:** How does SmoothQuant migrate quantization difficulty from activations to weights for W8A8 inference?

**Reference answer:** SmoothQuant is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: SmoothQuant; zero hits.

---
## QUESTION infra-046  [A / named_chain]
**Q:** In the abstract, what throughput improvement does EAGLE-3 report in the SGLang framework at batch size 64, and besides the A100, which smaller NVIDIA GPU did the SGLang authors evaluate on?

**Reference answer:** EAGLE-3 gives a 1.38x throughput improvement at batch size 64. SGLang was also evaluated on the NVIDIA A10G.

**Required facts (accepted phrases):**
- fact 0: 1.38x throughput gain  | accept: ['1.38x', '1.38', '38%'] | chunks: ['li_2025_eagle3::s01::c00']
- fact 1: A10G GPU  | accept: ['a10g', 'nvidia a10g', 'a10g gpu'] | chunks: ['zheng_2023_sglang::s02::c05']

**Drafter notes:** eagle abstract vs sglang s02c05.

### GOLD CHUNK [li_2025_eagle3::s01::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **Abstract**

The sequential nature of modern LLMs makes them expensive and slow, and speculative sampling has proven to be an effective solution to this problem. Methods like EAGLE perform autoregression at the feature level, reusing toplayer features from the target model to achieve better results than vanilla speculative sampling. A growing trend in the LLM community is scaling up training data to improve model intelligence without increasing inference costs. However, we observe that scaling up data provides limited improvements for EAGLE. We identify that this limitation arises from EAGLE’s feature prediction constraints. In this paper, we introduce EAGLE-3, which abandons feature prediction in favor of direct token prediction and replaces reliance on top-layer features with multi-layer feature fusion via a technique named training-time test. These improvements significantly enhance performance and enable the draft model to fully benefit from scaling up training data. Our experiments include both chat models and reasoning models, evaluated on five tasks. The results show that EAGLE-3 achieves a speedup ratio up to 6.5x, with about 1.4x improvement over EAGLE-2. In the SGLang framework, EAGLE3 achieves a 1.38x throughput improvement at a batch size of 64. The code is available at https://github.com/SafeAILab/EAGLE.

### GOLD CHUNK [zheng_2023_sglang::s02::c05]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **1 Introduction**

Using SGLang, we implemented various LLM applications, including agent control, logical reasoning, few-shot learning benchmarks, JSON decoding, retrieval-augmented generation pipelines, multiturn chat, and multi-modality processing. We tested the performance on models including Llama7B/70B [49], Mistral-8x7B [17], LLaVA-v1.5-7B (image) [28], and LLaVA-NeXT-34B (video) [62] on NVIDIA A10G and A100 GPUs. Experimental results show that SGLang achieves up to 6 _._ 4 _×_ higher throughput across a wide range of workloads, models, and hardware setups, compared to existing programming and inference systems, including Guidance [13], vLLM [23], and LMQL [4].

2

---
## QUESTION infra-033  [A / named_chain]
**Q:** For GPT-3 (175B parameters), how many training tokens does Chinchilla's comparison table list, and how large in FP16 does AWQ's introduction say the model is?

**Reference answer:** GPT-3 was trained on about 300 billion tokens, and its weights take about 350GB in FP16.

**Required facts (accepted phrases):**
- fact 0: About 300 billion training tokens  | accept: ['300 billion', '300b', '300 b'] | chunks: ['hoffmann_2022_chinchilla::s01::c04']
- fact 1: About 350GB in FP16  | accept: ['350gb', '350 gb'] | chunks: ['lin_2023_awq::s02::c01']

**Drafter notes:** Token count in hoffmann s01c04 table; footprint in awq s02c01.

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

### GOLD CHUNK [lin_2023_awq::s02::c01]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **1 INTRODUCTION**

**Figure 1.** We introduce **AWQ** , a versatile weight quantization method for LLM. To implement AWQ, we developed **TinyChat** to deploy 4-bit quantized LLMs into various edge platforms, achieving a **3-4** _×_ performance boost compared to FP16. Notably, we’ve also manufactured a **TinyChat computer** , powered by TinyChat, which contains an NVIDIA Jetson Orin Nano with only 8GB of memory and 15W power consumption. Demo: https://youtu.be/z91a8DrfgEw.

et al., 2023a; Scao et al., 2022). However, the large model size leads to the high serving costs. For example, GPT-3 has 175B parameters, which is 350GB in FP16, while the latest B200 GPU only has 192GB memory, let alone edge devices.

**AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration**

Low-bit weight quantization for LLMs can significantly reduce the memory footprint of on-device LLM inference but is hard. Quantization-aware training (QAT) is not efficient due to the high training cost, while post-training quantization (PTQ) suffers from large accuracy degradation under a low-bit setting. The closest work is GPTQ (Frantar et al., 2022), which uses second-order information to perform error compensation. However, it may overfit the calibration set during reconstruction, distorting the learned features on out-of-distribution domains (Figure 8), which is problematic since LLMs are _generalist_ models.

---
## QUESTION infra-065  [B / single_fact]
**Q:** When GPU memory fills, which cached nodes does RadixAttention evict first?

**Reference answer:** The least recently used leaf.

**Required facts (accepted phrases):**
- fact 0: LRU leaf first  | accept: ['least recently used leaf', 'lru leaf', 'least recently used'] | chunks: ['zheng_2023_sglang::s04::c01']

**Drafter notes:** single chunk

### GOLD CHUNK [zheng_2023_sglang::s04::c01]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **3 Efficient KV Cache Reuse with RadixAttention**

This section introduces RadixAttention, a novel technique for automatic and systematic KV cache reuse during runtime. Unlike existing systems that discard the KV cache after a generation request finishes, our system retains the cache for prompts and generation results in a radix tree, enabling efficient prefix search, reuse, insertion, and eviction. We implement an LRU eviction policy and a cache-aware scheduling policy to enhance the cache hit rate. RadixAttention is compatible with techniques like continuous batching [60], paged attention [23], and tensor parallelism [44]. In addition, it introduces only negligible memory and time overhead when there is no cache hit.

**RadixAttention.** A radix tree is a data structure that serves as a space-efficient alternative to a classical trie (prefix tree). Unlike typical trees, the edges of a radix tree can be labeled not just with single elements but also with sequences of elements of varying lengths, significantly enhancing efficiency. In our system, we utilize a radix tree to manage a mapping between sequences of tokens, and their corresponding KV cache tensors. These KV cache tensors are stored in a non-contiguous, paged layout, where the size of each page is equivalent to one token. Because GPU memory is quickly filled by the KV cahce, we introduce a simple LRU eviction policy that evicts the least recently used leaf first. By evicting leaves first, we enable the re-use of their common ancestors until those ancestors become leaves and are also evicted.

---
## QUESTION post-003  [A / hidden_target]
**Q:** Which dataset of step-level human labels did OpenAI's process-supervision study release, and what failure mode led DeepSeek to avoid neural reward models for R1-Zero's reasoning RL?

**Reference answer:** The dataset is PRM800K. DeepSeek avoided neural reward models for reasoning because they are susceptible to reward hacking during large-scale RL.

**Required facts (accepted phrases):**
- fact 0: Dataset is PRM800K  | accept: ['prm800k', 'prm 800k'] | chunks: ['lightman_2023_prm::s07::c00']
- fact 1: Neural reward models suffer reward hacking  | accept: ['reward hacking', 'hack the reward', 'reward hack'] | chunks: ['deepseek_2025_r1::s06::c01']

**Drafter notes:** The reward-hacking rationale is only in the R1 chunk; the dataset name only in the PRM chunk.

### GOLD CHUNK [lightman_2023_prm::s07::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.4 Data Collection**

To collect process supervision data, we present human data-labelers with stepby-step solutions to MATH problems sampled by the large-scale generator. Their task is to assign each step in the solution a label of _positive_ , _negative_ , or _neutral_ , as shown in Figure 1. A positive label indicates that the step is correct and reasonable. A negative label indicates that the step is either incorrect or unreasonable. A neutral label indicates ambiguity. In practice, a step may be labelled neutral if it is subtly misleading, or if it is a poor suggestion that is technically still valid. We permit neutral labels since this allows us to defer the decision about how to handle ambiguity: at test time, we can treat neutral labels as either positive or negative. A more detailed description of the labelling instructions is provided in Appendix D.

We label solutions exclusively from the large-scale generator in order to maximize the value of our limited human-data resource. We refer to the entire dataset of step-level labels collected as PRM800K. The PRM800K training set contains 800K step-level labels across 75K solutions to 12K problems. To

4

minimize overfitting, we include data from 4.5K MATH test problems in the PRM800K training set, and we therefore evaluate our models only on the remaining 500 MATH test problems. More details about this test set can be found in Appendix C.

### GOLD CHUNK [deepseek_2025_r1::s06::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.2. Reward Design**

responses against a suite of predefined test cases, thereby generating objective feedback on correctness.

**Format rewards** complement the accuracy reward model by enforcing specific formatting requirements. In particular, the model is incentivized to encapsulate its reasoning process within designated tags, specifically ‘ `<think>` ’ and ‘ `</think>` ’. This ensures that the model’s thought process is explicitly delineated, enhancing interpretability and facilitating subsequent analysis.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑 rule =  𝑅𝑒𝑤𝑎𝑟𝑑 acc +  𝑅𝑒𝑤𝑎𝑟𝑑 format (4)<br><!-- End of picture text -->

The accuracy, reward and format reward are combined with the same weight. Notably, we abstain from applying neural reward models—whether outcome-based or process-based—to reasoning tasks. This decision is predicated on our observation that neural reward models are susceptible to reward hacking during large-scale reinforcement learning. Moreover, retraining such models necessitates substantial computational resources and introduces additional complexity into the training pipeline, thereby complicating the overall optimization process.

---
## QUESTION neg-028  [C / missing_fact]
**Q:** What beam size and length penalty were used when decoding translations in the Pre-LN Transformer paper?

**Reference answer:** The indexed text covers Pre-LN but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for beam size, length penalty: no hits.

---
## QUESTION post-001  [A / hidden_target]
**Q:** Reasoning-RL runs such as DeepSeek-R1-Zero keep a KL penalty against a frozen reference model. Which open-source recipe from ByteDance Seed and Tsinghua argued this penalty can be dropped for long chain-of-thought training, and what KL coefficient did R1-Zero use?

**Reference answer:** DAPO removes the KL term because a long-CoT reasoning model's distribution diverges far from the initial model anyway. DeepSeek-R1-Zero used a KL coefficient of 0.001.

**Required facts (accepted phrases):**
- fact 0: The recipe is DAPO  | accept: ['dapo', 'decoupled clip'] | chunks: ['yu_2025_dapo::s05::c00']
- fact 1: R1-Zero KL coefficient is 0.001  | accept: ['0.001', '1e-3'] | chunks: ['deepseek_2025_r1::s04::c01']

**Drafter notes:** DAPO chunk gives the KL removal but no coefficient; R1 chunk gives 0.001 but does not name DAPO.

### GOLD CHUNK [yu_2025_dapo::s05::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **2 Preliminary** > **2.3 Removing KL Divergence**

The KL penalty term is used to regulate the divergence between the online policy and the frozen reference policy. In the RLHF scenario [23], the goal of RL is to align the model behavior without diverging too far from the initial model. However, during training the long-CoT reasoning model, the model distribution can diverge significantly from the initial model, thus this restriction is not necessary. Therefore, we will exclude the KL term from our proposed algorithm.

3

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

---
## QUESTION arch-019  [A / hidden_target]
**Q:** DeepSeek-V4 combines two attention types. Which one compresses the KV cache more aggressively but keeps dense attention, and what is the third branch of NSA alongside compression and selection?

**Reference answer:** Heavily Compressed Attention (HCA) compresses more aggressively with dense attention. NSA's third branch is sliding-window attention for local context.

**Required facts (accepted phrases):**
- fact 0: V4 component is HCA  | accept: ['hca', 'heavily compressed attention'] | chunks: ['deepseek_2026_v4::s03::c02']
- fact 1: NSA third branch is sliding window  | accept: ['sliding window', 'sliding windows', 'sliding attention'] | chunks: ['deepseek_2025_nsa::s02::c03']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2026_v4::s03::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

Compared with the DeepSeek-V3 architecture (DeepSeek-AI, 2024), DeepSeek-V4 series retain the DeepSeekMoE framework (Dai et al., 2024) and Multi-Token Prediction (MTP) strategy, while introducing several key innovations in architecture and optimization. To enhance longcontext efficiency, we design a hybrid attention mechanism combining Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA). CSA compresses the KV caches along the sequence dimension and then performs DeepSeek Sparse Attention (DSA) (DeepSeekAI, 2025), whereas HCA applies more aggressive compression to the KV caches but keeps dense attention. To strengthen modeling capability, we incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) that upgrade conventional residual connections. Additionally, we introduce the Muon (Jordan et al., 2024; Liu et al., 2025) optimizer to the training of DeepSeek-V4 series, leading to faster convergence and improved training stability.

### GOLD CHUNK [deepseek_2025_nsa::s02::c03]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

Figure 2 | Overview of NSA’s architecture. Left: The framework processes input sequences through three parallel attention branches: For a given query, preceding keys and values are processed into compressed attention for coarse-grained patterns, selected attention for important token blocks, and sliding attention for local context. Right: Visualization of different attention patterns produced by each branch. Green areas indicate regions where attention scores need to be computed, while white areas represent regions that can be skipped.

we implement specialized kernels to maximize its practical efficiency. NSA introduces two core innovations corresponding to the key requirements above: (1) Hardware-aligned system: Optimize blockwise sparse attention for Tensor Core utilization and memory access, ensuring balanced arithmetic intensity. (2) Training-aware design: Enable stable end-to-end training through efficient algorithms and backward operators. This optimization enables NSA to support both efficient deployment and end-to-end training.

---
## QUESTION arch-001  [A / hidden_target]
**Q:** DeepSeek-V2 contrasts its attention design with a scheme in which every subgroup of query heads shares one key/value head. What is that scheme called, and what single object does V2's own mechanism cache per token in place of per-head keys and values?

**Reference answer:** The scheme is grouped-query attention (GQA). DeepSeek-V2's MLA instead caches only a compressed latent vector for keys and values.

**Required facts (accepted phrases):**
- fact 0: scheme is GQA  | accept: ['gqa', 'grouped-query attention', 'grouped query attention'] | chunks: ['ainslie_2023_gqa::s04::c00', 'deepseek_2024_v2::s05::c00']
- fact 1: MLA caches a compressed latent vector  | accept: ['latent vector', 'compressed latent', 'latent kv', 'compressed vector'] | chunks: ['deepseek_2024_v2::s07::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [ainslie_2023_gqa::s04::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.2 Grouped-query attention**

Grouped-query attention divides query heads into _G groups_ , each of which shares a single key head and value head. GQA-G refers to grouped-query with _G_ groups. GQA-1, with a single group and therefore single key and value head, is equivalent to MQA, while GQA-H, with groups equal to number of heads, is equivalent to MHA. Figure 2 shows a comparison of grouped-query attention and multihead/multi-query attention. When converting a multi-head checkpoint to a GQA checkpoint, we construct each group key and value head by meanpooling all the original heads within that group.

An intermediate number of groups leads to an interpolated model that is higher quality than MQA but faster than MHA, and, as we will show, represents a favorable trade-off. Going from MHA to MQA reduces _H_ key and value heads to a single key and value head, reducing the size of the key-value cache and therefore amount of data that needs to be loaded by a factor of _H_ . However, larger models generally scale the number of heads, such that multi-query attention represents a more aggressive cut in both memory bandwidth and capacity. GQA lets us keep the same proportional decrease in bandwidth and capacity as model size increases.

Moreover, larger models suffer relatively less from memory bandwidth overhead from attention, as the KV-cache scales with model dimension while model FLOPs and parameters scale with the square of model dimension. Finally, standard sharding for large models replicates the single key and value head by the number of model partitions (Pope

et al., 2022); GQA removes the waste from such partitioning. Therefore, we expect GQA to present a particularly good trade-off for larger models.

### GOLD CHUNK [deepseek_2024_v2::s05::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **2.1. Multi-Head Latent Attention: Boosting Inference Efficiency**

Conventional Transformer models usually adopts Multi-Head Attention (MHA) (Vaswani et al., 2017), but during generation, its heavy Key-Value (KV) cache will become the bottleneck that limit the inference efficiency. In order to reduce the KV cache, Multi-Query Attention (MQA) (Shazeer, 2019) and Grouped-Query Attention (GQA) (Ainslie et al., 2023) are proposed. They require a smaller magnitude of KV cache, but their performance does not match MHA (we provide the ablation of MHA, GQA and MQA in Appendix D.1).

For DeepSeek-V2, we design an innovative attention mechanism called Multi-head Latent Attention (MLA). Equipped with low-rank key-value joint compression, MLA achieves better performance than MHA, but requires a significantly smaller amount of KV cache. We introduce its architecture in the following, and also provide a comparison between MLA and MHA in Appendix D.2.

### GOLD CHUNK [deepseek_2024_v2::s07::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **_2.1.2. Low-Rank Key-Value Joint Compression_**

The core of MLA is the low-rank joint compression for keys and values to reduce KV cache:

<!-- Start of picture text -->
c 𝑡 𝐾𝑉 =  𝑊 𝐷𝐾𝑉 h 𝑡 , (9)<br>k 𝐶 𝑡 =  𝑊𝑈𝐾 c 𝑡 𝐾𝑉 , (10)<br><!-- End of picture text -->

<!-- Start of picture text -->
v 𝐶 𝑡 =  𝑊𝑈𝑉 c 𝑡 𝐾𝑉 , (11)<br><!-- End of picture text -->

where **c** _𝑡_<sup>_𝐾𝑉_</sup> ∈ **R**<sup>_𝑑𝑐_</sup> is the compressed latent vector for keys and values; _𝑑𝑐_ (≪ _𝑑ℎ𝑛ℎ_ ) denotes the KV compression dimension; _𝑊_<sup>_𝐷𝐾𝑉_</sup> ∈ **R**<sup>_𝑑𝑐_×</sup><sup>_𝑑_</sup> is the down-projection matrix; and _𝑊_<sup>_𝑈𝐾_</sup> , _𝑊_<sup>_𝑈𝑉_</sup> ∈ **R**<sup>_𝑑ℎ𝑛ℎ_×</sup><sup>_𝑑𝑐_</sup> are the up-projection matrices for keys and values, respectively. During inference, MLA only needs to cache **c** _𝑡_<sup>_𝐾𝑉_, so its KV cache has only</sup><sup>_𝑑𝑐𝑙_elements, where</sup><sup>_𝑙_denotes the number of layers.</sup> In addition, during inference, since _𝑊_<sup>_𝑈𝐾_</sup> can be absorbed into _𝑊_<sup>_𝑄_</sup> , and _𝑊_<sup>_𝑈𝑉_</sup> can be absorbed into _𝑊_<sup>_𝑂_</sup> , we even do not need to compute keys and values out for attention. Figure 3 intuitively illustrates how the KV joint compression in MLA reduces the KV cache.

Moreover, in order to reduce the activation memory during training, we also perform

7

low-rank compression for the queries, even if it cannot reduce the KV cache:

<!-- Start of picture text -->
c 𝑡 𝑄 =  𝑊 𝐷𝑄 h 𝑡 , (12)<br><!-- End of picture text -->

<!-- Start of picture text -->
q 𝐶 𝑡 =  𝑊𝑈𝑄 c 𝑡 𝑄 , (13)<br><!-- End of picture text -->

---
## QUESTION cross-024  [A / distant_connection]
**Q:** ProLong evaluates its long-context checkpoints only after a specific post-pretraining stage, because some gains only show up there. Which stage is that, and in the InstructGPT recipe, which RL algorithm is applied after that stage and the reward-model stage?

**Reference answer:** ProLong evaluates after supervised fine-tuning (SFT). In InstructGPT the pipeline is SFT, reward model training, then PPO (proximal policy optimization).

**Required facts (accepted phrases):**
- fact 0: Stage is supervised fine-tuning  | accept: ['supervised fine-tuning', 'sft', 'instruction tuning'] | chunks: ['gao_2024_prolong::s07::c00']
- fact 1: Algorithm is PPO  | accept: ['ppo', 'proximal policy optimization'] | chunks: ['ouyang_2022_instructgpt::s02::c03']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [gao_2024_prolong::s07::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations** > **2.2 Evaluating after supervised fine-tuning**

Supervised fine-tuning (SFT; Ouyang et al., 2022) is an additional training stage that finetunes the model on a small amount of natural-language instructions and corresponding responses; it enables a base LM to address user queries in a chat format and has become a standard step for producing frontier LMs. Here, we consider the difference between evaluating a model _before_ or _after_ SFT.

In preliminary experiments, we continue training Llama-3-8B-Base on 5B-token subsets from the data mix by Fu et al. (2024). The mix is based on SlimPajama (Soboleva et al., 2023) and upsamples long documents to constitute roughly 70% of tokens, while retaining the

3

How to Train Long-Context Language Models (Effectively)

original domain proportions. Then we conduct SFT on several intermediate checkpoints with UltraChat (Ding et al., 2023).

We show the benchmarking results before and after SFT in Figure 2. Long-context evaluation shows clearer signals when it is conducted after SFT: (1) SFT shows that the model continues to improve with more training tokens on RAG and re-ranking, while the improvement is less clear or does not exist when evaluated before SFT. (2) SFT enables evaluation on realistic applications like QA and summarization, which require instruction following and would otherwise fail completely. We also note that the variance from two random training runs is not substantially higher after the additional SFT phase. Therefore, unless otherwise specified, we report the long-context performance _after_ SFT.

<!-- Start of picture text -->
Before SFT After SFT<br>RAG Re-rank<br>53 26<br>45 15<br>1 2 3 4 5 1 2 3 4 5<br>#Training Tokens (B)<br><!-- End of picture text -->

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c03]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

3Specifically, we train on prompts submitted to earlier versions of the InstructGPT models on the OpenAI API Playground, which were trained only using demonstration data. We filter out prompts containing PII.

2

Figure 2: A diagram illustrating the three steps of our method: (1) supervised fine-tuning (SFT), (2) reward model (RM) training, and (3) reinforcement learning via proximal policy optimization (PPO) on this reward model. Blue arrows indicate that this data is used to train one of our models. In Step 2, boxes A-D are samples from our models that get ranked by labelers. See Section 3 for more details on our method.

sizes (1.3B, 6B, and 175B parameters), and all of our models use the GPT-3 architecture. Our main findings are as follows:

**Labelers significantly prefer InstructGPT outputs over outputs from GPT-3.** On our test set, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having over 100x fewer parameters. These models have the same architecture, and differ only by the fact that InstructGPT is fine-tuned on our human data. This result holds true even when we add a few-shot prompt to GPT-3 to make it better at following instructions. Outputs from our 175B InstructGPT are preferred to 175B GPT-3 outputs 85 _±_ 3% of the time, and preferred 71 _±_ 4% of the time to few-shot 175B GPT-3. InstructGPT models also generate more appropriate outputs according to our labelers, and more reliably follow explicit constraints in the instruction.

---
## QUESTION post-052  [A / named_chain]
**Q:** In YaRN's NTK-by-parts scheme, what happens to RoPE dimensions whose wavelength is much shorter than the context, and what long-to-short data ratio gave ProLong its best average performance?

**Reference answer:** Those dimensions are not interpolated. ProLong's best average came at 60% long and 40% short data.

**Required facts (accepted phrases):**
- fact 0: Short-wavelength dimensions are not interpolated  | accept: ['do not interpolate', 'not interpolated', 'no interpolation', 'left unchanged', 'unchanged'] | chunks: ['peng_2023_yarn::s07::c01']
- fact 1: 60% long data  | accept: ['60%', '60:40', '60/40', '60 percent'] | chunks: ['gao_2024_prolong::s11::c00']

**Drafter notes:** Different papers.

### GOLD CHUNK [peng_2023_yarn::s07::c01]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.2 LOSS OF RELATIVE LOCAL DISTANCES - "NTK-BY-PARTS" INTERPOLATION

Given these observations, we can see that it is important to not touch the dimensions that only encode relative positional information, as they are crucial for the network to distinguish the relative order of nearby tokens. Meanwhile, dimensions that only encode absolute positional information should always be interpolated, as larger distances will be out of distribution. Instead of arbitrarily changing the base in "NTK-aware" interpolation (which basically does something similar to what is described here), we can formulate an explicit and targeted interpolation method that takes in account all of the above.

In other words,

- if the wavelength _λ_ is much smaller than the context size _L_ , we do not interpolate;

- if the wavelength _λ_ is equal to or bigger than the context size _L_ , we want to only interpolate and avoid any extrapolation (unlike the previous "NTK-aware" method);

- dimensions in-between can have a bit of both, similar to the "NTK-aware" interpolation.

As a result, it is more convenient to introduce the ratio _r_ =<sup>_<u>L</u>_</sup> _λ_<sup>between the original context size</sup><sup>_L_and</sup> the wavelength _λ_ . This ratio represents the number of rotations a certain RoPE dimension makes given a fixed pretrained context length _L_ . In the _d_ -th hidden state, the ratio _r_ depends on _d_ in the following way:

<!-- Start of picture text -->
L<br>=<br>r ( d ) = L 2 d (10)<br>λd 2 πb |D| .<br><!-- End of picture text -->

### GOLD CHUNK [gao_2024_prolong::s11::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **3 Long-Context Data Curation** > **3.2 Training only on long data hurts long-context performance**

The ratio between short/long data is another crucial factor for downstream performance. Prior work either trains only on long data (Peng et al., 2024) or adds some short training data (Yen et al., 2024; Fu et al., 2024). However, we are the first to systematically study the impact of short/long ratio.

Figure 3 shows that short task performance monotonically decreases as the long data increases. The trends for long-context vary by tasks and are further complicated by SFT: On tasks like recall and RAG, the performance before SFT prefers high proportions of long data, while the performance after SFT drastically deteriorates with more long data. We hypothesize that specializing the model only on long data makes it a poor initialization for generic SFT—highlighting the importance of evaluating checkpoints after SFT (§2.2). While some long-context tasks benefit from more long data consistently (ICL) or show no clear pattern (re-ranking), the best average performance is achieved at 60% long data and 40% short data, which we adopt for our final ProLong model.

5

How to Train Long-Context Language Models (Effectively)

<!-- Start of picture text -->
Before SFT After SFT<br>Recall RAG Re-rank ICL Long Task Avg. Short Task Avg.<br>100 57 32 84 56 68<br>Llama-3-8B<br>80 42 20 69 48 62<br>20 40 60 80 100 20 40 60 80 100 20 40 60 80 100 20 40 60 80 100 20 40 60 80 100 20 40 60 80 100<br>Long-Context Data (%)<br>Scores (%)<br><!-- End of picture text -->

Figure 3: Impact of short/long data ratio. All models are trained on books/repos long data and our ShortMix for 5B tokens. More long data initially improves long-context performance, but then becomes impairing. More long data also consistently degrades the short-context performance.

---
## QUESTION infra-003  [A / hidden_target]
**Q:** Which scaling-law framework does the 2025 inference-efficient-architecture paper extend with hidden-size and mlp-to-attention terms, and what Huber-loss delta did that framework's authors use when fitting their parametric loss?

**Reference answer:** It extends the Chinchilla scaling law. The Hoffmann et al. parametric fit used a Huber loss with delta = 10^-3.

**Required facts (accepted phrases):**
- fact 0: Framework extended is Chinchilla  | accept: ['chinchilla', 'chinchilla 70b', 'chinchilla model'] | chunks: ['bian_2025_arch_scaling::s03::c01', 'bian_2025_arch_scaling::s04::c00']
- fact 1: Huber delta is 10^-3  | accept: ['10^-3', '10-3', '1e-3', '0.001'] | chunks: ['hoffmann_2022_chinchilla::s06::c00']

**Drafter notes:** Bian chunks name Chinchilla; the delta value is only in hoffmann s06c00.

### GOLD CHUNK [bian_2025_arch_scaling::s03::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 1 INTRODUCTION

To address this question, a recent study Sardana et al. (2023) proposed scaling laws that incorporate the total FLOPs from both training and inference. However, their formulation requires estimating the total number of tokens generated over a model’s entire lifespan. Because inference is performed repeatedly during deployment, this assumption renders the proposed scaling law impractical for real-world use. Another study Bian et al. (2025) extends Chinchilla scaling laws by incorporating model architecture. However, this work has notable limitations. First, the study considers only the aspect ratio, defined as hidden size over number of layers, as the architectural factor. Yet, as shown in Figure 2, aspect ratio alone fails to capture the full range of factors that influence inference efficiency in large language models. Second, the depth of the model strongly influences accuracy: cutting layers tends to impair the model’s generalization after fine-tuning Petty et al. (2023). Finally, the study lacks a general framework for incorporating broader architectural factors, including hidden size and GQA, into scaling laws.

In this work, we fix the number of layers and study the effect of other architectural factors, including GQA, hidden size, and the mlp-to-attention ratio. This design choice is motivated by recent open-weight models such as LLaMA Touvron et al. (2023), Qwen Yang et al. (2025), Gemma Team et al. (2024a), and Phi Abdin et al. (2024), which, despite having a comparable number of parameters, adopt markedly different architectural designs.

<!-- Start of picture text -->
6000<br>Qwen2.5-1.5B-A100<br>Qwen2.5-1.5B-L40S<br>Qwen3-0.6B-A100<br>4000 Qwen3-0.6B-L40S<br>2000<br>0<br>2 4 2 5 2 6 2 7<br>Batch Size<br>Throughput (tokens/s)<br><!-- End of picture text -->

### GOLD CHUNK [bian_2025_arch_scaling::s04::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 2 BACKGROUND

Accurately predicting the performance of large language models during scaling is essential. This enables us to answer key questions: (i) what is the optimal allocation of available resources between model size and training tokens, and (ii) what performance gains can be expected from additional resources? Fortunately, the model loss has been observed to follow a power-law relationship with respect to the number of parameters _N_ and training tokens _D_ Hoffmann et al. (2022); Muennighoff et al. (2023) with:

<!-- Start of picture text -->
L ( N, D ) =  E  + N Aα + D Bβ (1)<br><!-- End of picture text -->

where _L_ is the model loss, _N_ is the number of total parameters and _D_ is the number of tokens used for training and _A_ , _B_ , _E_ , _α_ , _β_ are parameters to be learned.

To fit the learnable parameters in Eq. (1), Chinchilla Hoffmann et al. (2022) employs two strategies: (i) training models with a fixed number of parameters while varying the number of training tokens, and (ii) training models under a fixed compute budget<sup>1</sup> , varying both parameters and tokens. The resulting data are combined to fit the learned parameters in Eq. (1). With the fitted scaling laws, Chinchilla addresses the following question to determine optimal allocation:

<!-- Start of picture text -->
arg min N,D L ( N, D ) s.t. FLOPs( N, D ) =  C (2)<br><!-- End of picture text -->

where _C_ denotes the resource constraint, _N_ the total number of parameters, and _D_ the number of training tokens.

### GOLD CHUNK [hoffmann_2022_chinchilla::s06::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **3. Estimating the optimal parameter/training tokens allocation** > **3.3. Approach 3: Fitting a parametric loss function**

Lastly, we model all final losses from experiments in Approach 1 & 2 as a parametric function of model parameter count and the number of seen tokens. Following a classical risk decomposition (see Section D.2), we propose the following functional form

<!-- Start of picture text -->
𝐿 ˆ( 𝑁, 𝐷 ) ≜ 𝐸 + 𝑁 𝐴𝛼 + 𝐷 𝐵𝛽 . (2)<br><!-- End of picture text -->

The first term captures the loss for an ideal generative process on the data distribution, and should correspond to the entropy of natural text. The second term captures the fact that a perfectly trained transformer with _𝑁_ parameters underperforms the ideal generative process. The final term captures the fact that the transformer is not trained to convergence, as we only make a finite number of optimisation steps, on a sample of the dataset distribution.

**Model fitting.** To estimate ( _𝐴, 𝐵, 𝐸, 𝛼, 𝛽_ ), we minimize the Huber loss (Huber, 1964) between the predicted and observed log loss using the L-BFGS algorithm (Nocedal, 1980):

<!-- Start of picture text -->
𝐴,𝐵,𝐸,𝛼,𝛽 min ∑︁ Huber 𝛿 � log  𝐿 ˆ ( 𝑁𝑖, 𝐷𝑖 ) − log  𝐿𝑖 � (3)<br>Runs 𝑖<br><!-- End of picture text -->

We account for possible local minima by selecting the best fit from a grid of initialisations. The Huber loss ( _𝛿_ = 10<sup>−3</sup> ) is robust to outliers, which we find important for good predictive performance over held-out data points. Section D.2 details the fitting procedure and the loss decomposition.

6

---
## QUESTION arch-082  [B / single_fact]
**Q:** Roughly how many blocks does Block AttnRes need to recover most of the benefit of full AttnRes across model scales?

**Reference answer:** About N = 8 blocks recover most of the benefit.

**Required facts (accepted phrases):**
- fact 0: N about 8  | accept: ['8', 'eight'] | chunks: ['kimi_2026_attnres::s09::c02']

**Drafter notes:** Single chunk.

### GOLD CHUNK [kimi_2026_attnres::s09::c02]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **3 Attention Residuals: A Unified View of Time and Depth** > **3.2 Block Attention Residuals**

**Inter-Block Attention.** In Full AttnRes, the input to layer _l_ is computed by attending over all outputs up to _fl−_ 1( **_h_** _l−_ 1). The block-wise variant replaces these individual outputs with block representations, defining **_b_** 0 = **_h_** 1 so that the token embedding is always included as a source. For the _i_ -th layer in block _n_ , the value matrix is:

<!-- Start of picture text -->
if  i  = 1 (first layer of block  n )<br>V  = (6)<br>�[[ bb 00 ,,  b b 11 , . . . ,, . . . ,  b b nn−− 11 , ] ⊤  b i n − 1 ] ⊤ if  i ≥ 2 (subsequent layers)<br><!-- End of picture text -->

Keys and attention weights follow Eq. 3 and Eq. 2. The input of the very first layer of the network is the token embeddings, i.e. **_b_** 0 = **_h_** 1. In each block, the first layer receives the previous block representations and the token embeddings, and the subsequent layers additionally attend to the partial sum **_b_**<sup>_i_</sup> _n_<sup>_−_1</sup> . The final output layer aggregates all _N_ block representations. Fig. 2 provides PyTorch-style pseudocode for Block AttnRes.

**Efficiency.** Since each layer now attends over _N_ block representations rather than _L_ individual outputs, memory reduces from _O_ ( _L_ ) to _O_ ( _N_ ) and computation from _O_ ( _L_<sup>2</sup> ) to _O_ ( _N_<sup>2</sup> ). The block count _N_ interpolates between two extremes: _N_ = _L_ recovers Full AttnRes, while _N_ = 1 reduces to standard residual connections with the embedding isolated as **_b_** 0. Empirically, we find that _N ≈_ 8 recovers most of the benefit across model scales, requiring only eight stored hidden states per token (see § 5).

---
## QUESTION neg-059  [C / out_of_corpus]
**Q:** How does QLoRA use 4-bit NormalFloat and double quantization to fine-tune large models on one GPU?

**Reference answer:** QLoRA is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: QLoRA; zero hits.

---
## QUESTION post-007  [A / hidden_target]
**Q:** In ProLong's ablations, what MMLU score did Llama-3-8B fall to after applying position extrapolation by changing the RoPE base, and which interpolation method in YaRN's lineage corresponds to Code Llama's 'adjusted base frequency'?

**Reference answer:** MMLU fell from 66.5 to 64.7. Code Llama's adjusted base frequency is the NTK-aware scaling method.

**Required facts (accepted phrases):**
- fact 0: MMLU drops to 64.7  | accept: ['64.7', '64.7%'] | chunks: ['gao_2024_prolong::s08::c00']
- fact 1: Method is NTK-aware interpolation  | accept: ['ntk-aware', 'ntk aware'] | chunks: ['peng_2023_yarn::s07::c00']

**Drafter notes:** The ABF to NTK-aware identification is only in YaRN; the 64.7 only in ProLong.

### GOLD CHUNK [gao_2024_prolong::s08::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations** > **2.3 Checking that short-context performance is preserved**

Long-context abilities should not come at the expense of short-context performance, particularly since short-context evaluations cover a wider range of capabilities, e.g., world knowledge, commonsense, and mathematical reasoning. However, short-context evaluation has largely been neglected by previous long-context research. We report on 5 tasks from the the Open LLM Leaderboard (Beeching et al., 2023): HellaSwag (Zellers et al., 2019), MMLU (Hendrycks et al., 2021), ARC-challenge (Clark et al., 2018), WinoGrande (Sakaguchi et al., 2021), and GSM8K (Cobbe et al., 2021). We evaluate short-context performance _before_ SFT, since this allows for a direct comparison to the base model which was used as initialization for the long-context training.

**Previous techniques deteriorate short-context performance.** We show in Table 2 that both trainingfree position extrapolation, as well as fine-tuning with an existing long data mixture (Fu et al., 2024) do not preserve the strong performance of Llama-3-8B on standard short-context tasks. This motivates us to find data sources which retain the initial model’s strong short-context performance.

Table 2: Applying position extrapolation (PE) to Llama-3-8B by changing the RoPE frequency base (§B.1) or fine-tuning it on a long-context SlimPajama mixture (Fu et al., 2024; Soboleva et al., 2023) deteriorates the performance of this top-shelf pre-trained LM on short-context tasks.

||HSwag|MMLU|ARC-c|WG|GSM8K|
|---|---|---|---|---|---|
|_Llama-3-8B_|82.1|66.5|59.4|77.1|44.7|
|+ PE|81.5|64.7|58.1|75.5|40.1|
|+ SlimPajama|81.0|63.1|57.8|75.1|40.6|

### GOLD CHUNK [peng_2023_yarn::s07::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.2 LOSS OF RELATIVE LOCAL DISTANCES - "NTK-BY-PARTS" INTERPOLATION

To understand why "NTK-aware" interpolation works better than PI and to eliminate its disadvantages, we have to take a closer look at RoPE. In this section, we think heavily in terms of the wavelengths _λd_ defined in Eq. 8 in the formula of RoPE. For simplicity, we omit the subscript _d_ in _λd_ and the reader is encouraged to think about _λ_ as the wavelength of an arbitrary periodic function.

In theory, as RoPE is a relative position embedding, it should be quite surprising that it fails to generalize to unseen longer context sizes. However, we can show that in practice, RoPE does not only encode relative position. One observation we can make is that given a context size _L_ , there are some dimensions _d_ where the wavelength is longer than the maximum context length seen during pretraining ( _λ > L_ ), this suggests that some dimensions’ rotary embeddings might not be distributed evenly in the rotational domain (i.e. does not perform a full rotation for the entire training context size). In such cases, we presume having unique position pairs<sup>†</sup> implies that the absolute positional

> *We note that shortly before the release of this article, Code Llama (Rozière et al., 2023) was released and uses "NTK-aware" scaling by manually scaling the base _b_ to 1M, in which they call this method as RoPE "adjusted base frequency" (ABF).

> †Since the dimension never rotates fully at least once during pre-training, if we pick the first token as the anchor, every other token during pre-training has an unique distance to it, which the neural network can use to determine its absolute position.

4

information remains intact in those dimensions. On the contrary, when the wavelength is short, only relative positional information is accessible to the network.

---
## QUESTION arch-046  [A / named_chain]
**Q:** DeepSeek-V2 says MQA and GQA shrink the KV cache but fall short of MHA. What shortcoming does V2 name, and how many key/value groups did the GQA authors settle on for their T5 XXL model?

**Reference answer:** V2 says their performance does not match MHA. The GQA authors chose 8 groups as a favorable middle ground.

**Required facts (accepted phrases):**
- fact 0: V2: MQA/GQA performance does not match MHA  | accept: ['does not match', 'not match mha', 'compromise performance', 'lower performance'] | chunks: ['deepseek_2024_v2::s05::c00']
- fact 1: GQA picked 8 groups  | accept: ['8', 'eight', '8 groups'] | chunks: ['ainslie_2023_gqa::s07::c01']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2024_v2::s05::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **2.1. Multi-Head Latent Attention: Boosting Inference Efficiency**

Conventional Transformer models usually adopts Multi-Head Attention (MHA) (Vaswani et al., 2017), but during generation, its heavy Key-Value (KV) cache will become the bottleneck that limit the inference efficiency. In order to reduce the KV cache, Multi-Query Attention (MQA) (Shazeer, 2019) and Grouped-Query Attention (GQA) (Ainslie et al., 2023) are proposed. They require a smaller magnitude of KV cache, but their performance does not match MHA (we provide the ablation of MHA, GQA and MQA in Appendix D.1).

For DeepSeek-V2, we design an innovative attention mechanism called Multi-head Latent Attention (MLA). Equipped with low-rank key-value joint compression, MLA achieves better performance than MHA, but requires a significantly smaller amount of KV cache. We introduce its architecture in the following, and also provide a comparison between MLA and MHA in Appendix D.2.

### GOLD CHUNK [ainslie_2023_gqa::s07::c01]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **3 Experiments** > **3.3 Ablations**

<!-- Start of picture text -->
57<br>56<br>MHA<br>GQA<br>55<br>MQA<br>54<br>0 0 . 02 0 . 04 0 . 06 0 . 08 0 . 1<br>Uptraining proportion  α<br>Performance<br><!-- End of picture text -->

Figure 5: Performance as a function of uptraining proportion for T5 XXL models with MQA and GQA-8.

**Number of groups** Figure 6 demonstrates the effect of the number of GQA groups on inference speed. For larger models the memory bandwidth overhead from the KV cache is less constraining (Shazeer, 2019), while the reduction in key-value size is sharper due to the increased number of heads. As a result, increasing the number of groups from MQA only results in modest slowdowns initially, with increasing cost as we move closer to MHA. We selected 8 groups as a favorable middle ground.

---
## QUESTION cross-003  [A / distant_connection]
**Q:** Which YaRN sub-method leaves short-wavelength RoPE dimensions untouched and only linearly interpolates the long-wavelength ones, and why can plain RoPE not simply be attached to the compressed keys in DeepSeek-V2's low-rank KV attention?

**Reference answer:** That is the "NTK-by-parts" interpolation. In DeepSeek-V2, applying RoPE to the compressed keys puts a position-dependent rotation matrix between the key up-projection and the query projection, so the up-projection can no longer be absorbed into the query projection during inference. V2 therefore uses decoupled RoPE.

**Required facts (accepted phrases):**
- fact 0: YaRN sub-method is NTK-by-parts  | accept: ['ntk-by-parts', 'ntk by parts', 'ntk-by parts'] | chunks: ['peng_2023_yarn::s07::c01', 'peng_2023_yarn::s07::c02']
- fact 1: The key up-projection cannot be absorbed into the query projection if RoPE is applied to compressed keys  | accept: ['cannot be absorbed', "can't be absorbed", 'absorbed', 'absorb', 'absorption'] | chunks: ['deepseek_2024_v2::s08::c00']

**Drafter notes:** Two papers in two chunk files; the RoPE-extension method and the MLA-RoPE conflict are in separate chunks.

### GOLD CHUNK [peng_2023_yarn::s07::c01]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.2 LOSS OF RELATIVE LOCAL DISTANCES - "NTK-BY-PARTS" INTERPOLATION

Given these observations, we can see that it is important to not touch the dimensions that only encode relative positional information, as they are crucial for the network to distinguish the relative order of nearby tokens. Meanwhile, dimensions that only encode absolute positional information should always be interpolated, as larger distances will be out of distribution. Instead of arbitrarily changing the base in "NTK-aware" interpolation (which basically does something similar to what is described here), we can formulate an explicit and targeted interpolation method that takes in account all of the above.

In other words,

- if the wavelength _λ_ is much smaller than the context size _L_ , we do not interpolate;

- if the wavelength _λ_ is equal to or bigger than the context size _L_ , we want to only interpolate and avoid any extrapolation (unlike the previous "NTK-aware" method);

- dimensions in-between can have a bit of both, similar to the "NTK-aware" interpolation.

As a result, it is more convenient to introduce the ratio _r_ =<sup>_<u>L</u>_</sup> _λ_<sup>between the original context size</sup><sup>_L_and</sup> the wavelength _λ_ . This ratio represents the number of rotations a certain RoPE dimension makes given a fixed pretrained context length _L_ . In the _d_ -th hidden state, the ratio _r_ depends on _d_ in the following way:

<!-- Start of picture text -->
L<br>=<br>r ( d ) = L 2 d (10)<br>λd 2 πb |D| .<br><!-- End of picture text -->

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

---
## QUESTION post-053  [A / named_chain]
**Q:** What percentage of the time were 175B InstructGPT outputs preferred to 175B GPT-3, and how many preference pairs did DeepSeek curate for its helpfulness reward model?

**Reference answer:** 175B InstructGPT was preferred 85% of the time. DeepSeek curated 66,000 preference pairs.

**Required facts (accepted phrases):**
- fact 0: 85% preference  | accept: ['85%', '85 percent', '85'] | chunks: ['ouyang_2022_instructgpt::s02::c03']
- fact 1: 66,000 pairs  | accept: ['66,000', '66000', '66k'] | chunks: ['deepseek_2025_r1::s09::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c03]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

3Specifically, we train on prompts submitted to earlier versions of the InstructGPT models on the OpenAI API Playground, which were trained only using demonstration data. We filter out prompts containing PII.

2

Figure 2: A diagram illustrating the three steps of our method: (1) supervised fine-tuning (SFT), (2) reward model (RM) training, and (3) reinforcement learning via proximal policy optimization (PPO) on this reward model. Blue arrows indicate that this data is used to train one of our models. In Step 2, boxes A-D are samples from our models that get ranked by labelers. See Section 3 for more details on our method.

sizes (1.3B, 6B, and 175B parameters), and all of our models use the GPT-3 architecture. Our main findings are as follows:

**Labelers significantly prefer InstructGPT outputs over outputs from GPT-3.** On our test set, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having over 100x fewer parameters. These models have the same architecture, and differ only by the fact that InstructGPT is fine-tuned on our human data. This result holds true even when we add a few-shot prompt to GPT-3 to make it better at following instructions. Outputs from our 175B InstructGPT are preferred to 175B GPT-3 outputs 85 _±_ 3% of the time, and preferred 71 _±_ 4% of the time to few-shot 175B GPT-3. InstructGPT models also generate more appropriate outputs according to our labelers, and more reliably follow explicit constraints in the instruction.

### GOLD CHUNK [deepseek_2025_r1::s09::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1** > **3.1. Model-based Rewards**

**Helpful Reward Model** Regarding helpful reward model training, we first generate preference pairs by prompting DeepSeek-V3 using the arena-hard prompt format, listed in Supplementary B.2, where each pair consists of a user query along with two candidate responses. For each preference pair, we query DeepSeek-V3 four times, randomly assigning the responses as either Response A or Response B to mitigate positional bias. The final preference score is determined by averaging the four independent judgments, retaining only those pairs where the score difference (Δ) exceeds 1 to ensure meaningful distinctions. Additionally, to minimize length-related biases, we ensure that the chosen and rejected responses of the whole dataset have comparable lengths. In total, we curated 66,000 data pairs for training the reward model. The prompts used in this dataset are all non-reasoning questions and are sourced either from publicly available open-source datasets or from users who have explicitly consented to share their data for the purpose of model improvement. The architecture of our reward model is consistent with that of DeepSeek-R1, with the addition of a reward head designed to predict scalar preference scores.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑ℎ𝑒𝑙𝑝𝑓𝑢𝑙 =  𝑅𝑀ℎ𝑒𝑙𝑝𝑓𝑢𝑙 ( 𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐴 ,  𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐵 ) (5)<br><!-- End of picture text -->

The helpful reward models were trained with a batch size of 256, a learning rate of 6e-6, and for a single epoch over the training dataset. The maximum sequence length during training is set to 8192 tokens, whereas no explicit limit is imposed during reward model inference.

---
## QUESTION neg-050  [C / out_of_corpus]
**Q:** How does Math-Shepherd label reasoning steps automatically without human annotation?

**Reference answer:** Math-Shepherd is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: Math-Shepherd, Shepherd; zero hits.

---
## QUESTION arch-034  [A / distant_connection]
**Q:** Which stage of V3.2's sparse attention still scales quadratically with sequence length, and how does DeepSeek-V4's CSA reduce the amount that stage must process?

**Reference answer:** The lightning indexer still has O(L^2) complexity. CSA first compresses the KV cache along the sequence dimension before applying DSA.

**Required facts (accepted phrases):**
- fact 0: lightning indexer remains O(L^2)  | accept: ['lightning indexer', 'indexer'] | chunks: ['deepseek_2025_v32_dsa::s06::c00']
- fact 1: CSA compresses KV along sequence dimension first  | accept: ['compress', 'compresses the kv', 'compressed kv', 'sequence dimension'] | chunks: ['deepseek_2026_v4::s03::c02']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_v32_dsa::s06::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.3. Inference Costs**

DSA reduces the core attention complexity of the main model from O<sup>�</sup> _𝐿_<sup>2�</sup> to O( _𝐿𝑘_ ), where _𝑘_ (≪ _𝐿_ ) is the number of selected tokens. Although the lightning indexer still has a complexity of O<sup>�</sup> _𝐿_<sup>2�</sup> , it requires much less computation compared with MLA in DeepSeek-V3.1-Terminus. Combined with our optimized implementation, DSA achieves a significant end-to-end speedup in long-context scenarios. Figure 3 presents how token costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2 vary with the token position in the sequence. These costs are estimated from benchmarking the actual service deployed on H800 GPUs, at a rental price of 2 USD per GPU hour. Note that for short-sequence prefilling, we specially implement a masked MHA mode to simulate DSA, which can achieve higher efficiency under short-context conditions.

### GOLD CHUNK [deepseek_2026_v4::s03::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

Compared with the DeepSeek-V3 architecture (DeepSeek-AI, 2024), DeepSeek-V4 series retain the DeepSeekMoE framework (Dai et al., 2024) and Multi-Token Prediction (MTP) strategy, while introducing several key innovations in architecture and optimization. To enhance longcontext efficiency, we design a hybrid attention mechanism combining Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA). CSA compresses the KV caches along the sequence dimension and then performs DeepSeek Sparse Attention (DSA) (DeepSeekAI, 2025), whereas HCA applies more aggressive compression to the KV caches but keeps dense attention. To strengthen modeling capability, we incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) that upgrade conventional residual connections. Additionally, we introduce the Muon (Jordan et al., 2024; Liu et al., 2025) optimizer to the training of DeepSeek-V4 series, leading to faster convergence and improved training stability.

---
## QUESTION post-060  [B / single_fact]
**Q:** What was the training batch size per step for DeepSeek-R1-Zero's RL, given 32 unique questions per step?

**Reference answer:** 512.

**Required facts (accepted phrases):**
- fact 0: Batch size 512  | accept: ['512', '512 samples'] | chunks: ['deepseek_2025_r1::s04::c01']

**Drafter notes:** Single chunk.

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

---
## QUESTION arch-089  [B / single_fact]
**Q:** To what value does Gemma 3 raise the RoPE base frequency on its global self-attention layers?

**Reference answer:** From 10k to 1M on the global layers, while local layers stay at 10k.

**Required facts (accepted phrases):**
- fact 0: base frequency 1M  | accept: ['1m', '1 million', '1,000,000'] | chunks: ['gemma_2025_gemma3::s03::c00']

**Drafter notes:** Single chunk.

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

---
## QUESTION neg-004  [C / false_premise]
**Q:** DeepSeek-V3 has 671B total parameters of which only 21B are active for each token. How does that sparsity affect its serving cost?

**Reference answer:** DeepSeek-V3 activates 37B parameters per token out of 671B total, not 21B.

**Required facts (accepted phrases):**
- fact 0: 37B parameters are activated per token  | accept: ['37b', '37 billion'] | chunks: ['deepseek_2024_v3::s01::c00']

**Drafter notes:** wrong active parameter count

### GOLD CHUNK [deepseek_2024_v3::s01::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2. Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance. We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities. Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models. Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training. In addition, its training process is remarkably stable. Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V3` .

<!-- Start of picture text -->
DeepSeek-V3 DeepSeek-V2.5 Qwen2.5-72B-Inst Llama-3.1-405B-Inst GPT-4o-0513 Claude-3.5-Sonnet-1022<br>100<br>90.2<br>80 75.9 78.0 80.0 78.3<br>71.673.372.6 74.7 73.874.6<br>66.2 65.0<br>60 59.1<br>49.051.149.9 51.6 50.8<br>42.0<br>40 41.3 39.2 38.8<br>35.6<br>23.323.3 24.825.323.6 22.623.824.5<br>20 20.3<br>16.7 16.0<br>9.3<br>0<br>MMLU-Pro GPQA-Diamond MATH 500 AIME 2024 Codeforces SWE-bench Verified<br>(EM) (Pass@1) (EM) (Pass@1) (Percentile) (Resolved)<br>Accuracy / Percentile (%)<br><!-- End of picture text -->

---
## QUESTION post-062  [B / single_fact]
**Q:** On how many MATH test problems did the Let's Verify Step by Step paper evaluate its models?

**Reference answer:** 500 problems.

**Required facts (accepted phrases):**
- fact 0: 500 test problems  | accept: ['500', '500 problems'] | chunks: ['lightman_2023_prm::s07::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [lightman_2023_prm::s07::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.4 Data Collection**

To collect process supervision data, we present human data-labelers with stepby-step solutions to MATH problems sampled by the large-scale generator. Their task is to assign each step in the solution a label of _positive_ , _negative_ , or _neutral_ , as shown in Figure 1. A positive label indicates that the step is correct and reasonable. A negative label indicates that the step is either incorrect or unreasonable. A neutral label indicates ambiguity. In practice, a step may be labelled neutral if it is subtly misleading, or if it is a poor suggestion that is technically still valid. We permit neutral labels since this allows us to defer the decision about how to handle ambiguity: at test time, we can treat neutral labels as either positive or negative. A more detailed description of the labelling instructions is provided in Appendix D.

We label solutions exclusively from the large-scale generator in order to maximize the value of our limited human-data resource. We refer to the entire dataset of step-level labels collected as PRM800K. The PRM800K training set contains 800K step-level labels across 75K solutions to 12K problems. To

4

minimize overfitting, we include data from 4.5K MATH test problems in the PRM800K training set, and we therefore evaluate our models only on the remaining 500 MATH test problems. More details about this test set can be found in Appendix C.

---
## QUESTION arch-070  [A / named_chain]
**Q:** What per-head key dimension d_k does the original Transformer use, and what d_k did Shazeer's multi-query baseline use?

**Reference answer:** The original Transformer uses d_k = d_v = 64, whereas Shazeer's baseline used d_k = d_v = 128.

**Required facts (accepted phrases):**
- fact 0: original d_k 64  | accept: ['64', '64 dimensions'] | chunks: ['vaswani_2017_transformer::s10::c00']
- fact 1: Shazeer d_k 128  | accept: ['128', '128 dimensions'] | chunks: ['shazeer_2019_mqa::s12::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [vaswani_2017_transformer::s10::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.2.2 Multi-Head Attention**

Instead of performing a single attention function with _d_ model-dimensional keys, values and queries, we found it beneficial to linearly project the queries, keys and values _h_ times with different, learned linear projections to _dk_ , _dk_ and _dv_ dimensions, respectively. On each of these projected versions of queries, keys and values we then perform the attention function in parallel, yielding _dv_ -dimensional

> 4To illustrate why the dot products get large, assume that the components of _q_ and _k_ are independent random variables with mean 0 and variance 1. Then their dot product, _q · k_ =<sup>�</sup><sup>_d_</sup> _i_ =1<sup>_kqiki_, has mean 0 and variance</sup><sup>_dk_.</sup>

4

output values. These are concatenated and once again projected, resulting in the final values, as depicted in Figure 2.

Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this.

<!-- Start of picture text -->
MultiHead( Q, K, V  ) = Concat(head1 , ...,  headh) W O<br>where headi = Attention( QWi Q, KW K i , V W V i )<br><!-- End of picture text -->

Where the projections are parameter matrices _Wi_<sup>_Q_</sup> _∈_ R<sup>_d_model</sup><sup>_×dk_</sup> , _Wi_<sup>_K_</sup> _∈_ R<sup>_d_model</sup><sup>_×dk_</sup> , _Wi_<sup>_V_</sup> _∈_ R<sup>_d_model</sup><sup>_×dv_</sup> and _W_<sup>_O_</sup> _∈_ R<sup>_hdv×d_model</sup> .

In this work we employ _h_ = 8 parallel attention layers, or heads. For each of these we use _dk_ = _dv_ = _d_ model _/h_ = 64. Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality.

### GOLD CHUNK [shazeer_2019_mqa::s12::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.1 Experimental Setup**

Following [Vaswani et al., 2017], we evaluate on the WMT 2014 English-German translation task. As a baseline, we use an encoder-decoder Transformer model with 6 layers, using _dmodel_ = 1024 _dff_ = 4096, _h_ = 8, _dk_ = _dv_ = 128, learned positional embeddings, and weight-sharing between the token-embedding and output layers. The baseline model and all variations have 211 million parameters. All models were trained for 100,000 steps ( 20 epochs). Each training batch consisted of 128 examples, each of which consisted of a 256-token input sequence and a 256-token target sequence (multiple training sentences were concatenated together to reach this length). Models were trained on a 32-core TPUv3 cluster, with each model taking about 2 hours to train. We used an implementation from the tensor2tensor and mesh-tensorflow libraries.

6

The configurations used can be found at [to be added before publication] , including details about learning rates, dropout, label smoothing, etc.

In our "multi-query" model, we replace all of the attention layers in the model to multi-query attention. This includes the encoder-self-attention, decoder-self-attention and encoder-decoder-attention layers. We widen the feed-forward hidden layers from 4096 to 5440 to make the total parameter-count equal to that of the baseline.

To demonstrate that local-attention and multi-query attention are orthogonal, we also trained "local" versions of the baseline and multi-query models, where the decoder-self-attention layers (but not the other attention layers) restrict attention to the current position and the previous 31 positions.

---
## QUESTION post-034  [A / distant_connection]
**Q:** Using YaRN's definition of the scale factor as extended length over original length, what scale factor does ProLong's final 512K maximum context correspond to relative to Llama-3-8B's original window?

**Reference answer:** YaRN defines s = L'/L. Llama-3-8B originally had an 8K window and ProLong reaches 512K, so s = 64.

**Required facts (accepted phrases):**
- fact 0: Original Llama-3-8B window is 8K  | accept: ['8k', '8,192', '8192'] | chunks: ['gao_2024_prolong::s04::c01']
- fact 1: Scale factor is 64  | accept: ['64', 's = 64', 's=64', 'scale factor of 64', '64x'] | chunks: ['gao_2024_prolong::s04::c01', 'gao_2024_prolong::s04::c02', 'peng_2023_yarn::s03::c00']

**Drafter notes:** Needs 8K original window, 512K max, and YaRN's scale factor definition; computed 512/8 = 64.

### GOLD CHUNK [gao_2024_prolong::s04::c01]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **1 Introduction**

We first establish a reliable evaluation protocol to provide a meaningful signal for model development. Most existing works rely on either perplexity or NIAH for ablating training recipes. We demonstrate that neither is robust for guiding the development and opt for a broad range of downstream applications, such as retrieval-augmented generation (RAG), long-document summarization, and many-shot in-context learning (ICL). Importantly, we also conduct our evaluations after performing SFT, even for all our ablation runs on continued pre-training. We observe that, on some long-context tasks, performance gains only emerge after SFT, which means that best design choices can differ before and after SFT. We also check if the base model’s short-context performance is preserved.

Guided by our evaluation protocol, we run comprehensive experiments with Llama-38B (8K original context window; Dubey et al., 2024) to study each component of long-context continued training, including data mixture, data and length scaling, supervised fine-tuning, and many other design choices such as cross-document attention masking and position extrapolation. Many of our findings are surprising or contradictory to existing claims, for example, (1) training only on long data hurts long-context performance, (2) training on longer sequences than the evaluation length helps, and (3) SFT on only short instruction data is sufficient for good long-context performance. We outline our main takeaways and the structure of the paper in the takeaway box at the beginning of this section.

### GOLD CHUNK [gao_2024_prolong::s04::c02]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **1 Introduction**

Our final model, **ProLong** , achieves the best performance at a 128K context length among 10B-parameter models, while taking only 5% of the data budget compared to Llama-3.1’s long-context training (Dubey et al., 2024). ProLong has a maximum context length of 512K tokens, making it one of the longest-context LMs available.<sup>2</sup>

### GOLD CHUNK [peng_2023_yarn::s03::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 2 BACKGROUND AND RELATED WORK > 2.2 ADDITIONAL NOTATIONS

Given the pretrained maximal context length _L_ , our goal is to extend it to _L_<sup>_′_</sup> _> L_ either with or without finetuning. We introduce the notion of _scale factor s_ defined by _s_ =<sup>_<u>L</u>_</sup> _L_<sup>_′_.</sup>

For the convenience of some discussions, we also introduce _wavelength λd_ associated with the _d_ -th hidden dimension of RoPE as follows:

<!-- Start of picture text -->
2 d<br>λd = 2 π = 2 πb |D| . (8)<br>θd<br><!-- End of picture text -->

The wavelength describes the length of tokens needed in order for the rotary position embedding at dimension _d_ to perform a full rotation (2 _π_ ).

---
## QUESTION arch-081  [B / single_fact]
**Q:** What input resolution does the SigLIP-based vision encoder of Gemma 3 operate at?

**Reference answer:** Square images are resized to 896 x 896.

**Required facts (accepted phrases):**
- fact 0: 896  | accept: ['896', '896x896', '896 x 896'] | chunks: ['gemma_2025_gemma3::s04::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [gemma_2025_gemma3::s04::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **2. Model Architecture** > **2.1. Vision modality**

**Vision encoder.** We use a 400M variant of the SigLIP encoder (Zhai et al., 2023), a Vision Transformer (Dosovitskiy, 2020) trained with a variation of the CLIP loss (Radford et al., 2021). The Gemma vision encoder takes as input square images resized to 896 x 896, and is finetuned on data from visual assistant tasks. For simplicity, we share the vision encoder across our 4B, 12B, and 27B models, keeping it frozen during training.

**Pan & Scan (P&S).** The Gemma vision encoder operates at a fixed resolution of 896 × 896. This results in artifacts when processing non-square aspect ratios and high-resolution images, leading to unreadable text, or small objects disappearing. We address this issue with an adaptive windowing algorithm during inference. This algorithm segments images into non-overlapping crops of equal size, covering the whole image, and resize them to 896×896 pixels to pass them to the encoder. This windowing is applied only when necessary, and control for the maximum number of crops. It is an inference-time only optimization and can be disabled for faster inference.

2

Gemma 3 Technical Report

|||||Shard|s|
|---|---|---|---|---|---|
|Model|Type|#Chips|Data|Seq.|Replica|
|**1B**|TPUv5e|512|16|16|2|
|**4B**|TPUv5e|2048|16|16|8|
|**12B**|TPUv4|6144|16|16|24|
|**27B**|TPUv5p|6144|24|8|32|

Table 2 | Training infrastructure with sharding by data, sequence (Seq.), and replica.

||Raw (GB)|<br>Q|uantized (G|B)|
|---|---|---|---|---|
|Model|bf16|Int4|Int4blocks=3|2<br>SFP8|
|**1B**|2.0|0.5|0.7|1.0|
|+KV|2.9|1.4|1.6|1.9|
|**4B**|8.0|2.6|2.9|4.4|
|+KV|12.7|7.3|7.6|9.1|
|**12B**|24.0|6.6|7.1|12.4|
|+KV|38.9|21.5|22.0|27.3|
|**27B**|54.0|14.1|15.3|27.4|
|+KV|72.7|32.8|34.0|46.1|

---
## QUESTION infra-055  [B / single_fact]
**Q:** How many steps of linear warmup does the learning-rate schedule in Kaplan et al.'s training runs have?

**Reference answer:** 3000 steps.

**Required facts (accepted phrases):**
- fact 0: 3000 steps  | accept: ['3000', '3,000'] | chunks: ['kaplan_2020_scaling::s09::c00']

**Drafter notes:** single chunk

### GOLD CHUNK [kaplan_2020_scaling::s09::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **2 Background and Methods** > **2.2 Training Procedures**

Unless otherwise noted, we train models with the Adam optimizer [KB14] for a fixed 2 _._ 5 _×_ 10<sup>5</sup> steps with a batch size of 512 sequences of 1024 tokens. Due to memory constraints, our largest models (more than 1B parameters) were trained with Adafactor [SS18]. We experimented with a variety of learning rates and schedules, as discussed in Appendix D.6. We found that results at convergence were largely independent of learning rate schedule. Unless otherwise noted, all training runs included in our data used a learning rate schedule with a 3000 step linear warmup followed by a cosine decay to zero.

---
## QUESTION post-004  [A / hidden_target]
**Q:** Which sequence-level algorithm was compared against a GRPO baseline whose clip range was tuned to 0.2 on the left and 0.27 on the right, and which DAPO technique does that asymmetric setting resemble?

**Reference answer:** The sequence-level algorithm is GSPO (Group Sequence Policy Optimization). The asymmetric clip range resembles DAPO's Clip-Higher, which decouples and raises the upper bound.

**Required facts (accepted phrases):**
- fact 0: Algorithm is GSPO  | accept: ['gspo', 'group sequence policy optimization'] | chunks: ['qwen_2025_gspo::s09::c00']
- fact 1: Resembles DAPO Clip-Higher  | accept: ['clip-higher', 'clip higher', 'decoupled clip'] | chunks: ['yu_2025_dapo::s08::c02']

**Drafter notes:** GSPO chunk has the 0.2/0.27 baseline but never mentions Clip-Higher; DAPO chunk defines the decoupled bounds.

### GOLD CHUNK [qwen_2025_gspo::s09::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.1 Empirical Results**

We experiment with a cold-start model fine-tuned from Qwen3-30B-A3B-Base, and report the training reward curves as well as the model performance curves on the AIME’24 (average Pass@1 over 32 samplings), LiveCodeBench (202410-202502, average Pass@1 over 8 samplings), and CodeForces (Elo Rating) benchmarks. During the RL training, each batch of rollout data is partitioned into four minibatches for gradient updates. In GSPO, we set the left and right clipping ranges in Equation (5) to 3e-4 and 4e-4, respectively. We compare against GRPO as the baseline and set the left and right clipping ranges in Equation (2) to 0.2 and 0.27, respectively, which we have carefully tuned to ensure a fair comparison.

4

Note that GRPO necessitates the Routing Replay training strategy for the normal convergence of MoE RL, which we will additionally discuss in § 5.3, while _GSPO has obviated the need for this strategy_ .

Figure 1 shows that the training with GSPO proceeds stably throughout. We observe that **GSPO can deliver continuous performance improvement through increasing the training compute, regularly updating the query set, and extending the generation length** . Moreover, GSPO also demonstrates superior training efficiency over GRPO, achieving better training accuracy and benchmark performance under the same training compute and consumed queries. Finally, we have successfully applied GSPO to the RL training of the latest Qwen3 models, strongly proving the efficacy of GSPO in unleashing the power of RL scaling for large language models.

### GOLD CHUNK [yu_2025_dapo::s08::c02]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.1 Raise the Ceiling: Clip-Higher**

<!-- Start of picture text -->
J DAPO( θ ) = E( q,a ) ∼D,{oi}Gi =1 ∼πθ old ( ·|q )<br>G |oi|<br>1<br>� � min � ri,t ( θ )  A ˆ i,t, clip� ri,t ( θ ) ,  1  − ε low ,  1 +  ε high� A ˆ i,t (10)<br>� � Gi =1 |oi| i =1 t =1 � �<br>s.t. 0  <<br>��� {oi |  is_equivalent ( a, oi ) } ��� < G.<br><!-- End of picture text -->

We increase the value of _ε_ high to leave more room for the increase of low-probability tokens. As shown in Figure 2, this adjustment effectively enhances the policy’s entropy and facilitates the generation of more diverse samples. We keep _ε_ low as it is, because increasing it will suppress the probability of these tokens to 0, resulting in the collapse of the sampling space.

---
## QUESTION infra-007  [A / hidden_target]
**Q:** Which earlier scaling-law study used one fixed learning-rate schedule and token budget for every model, a choice the Chinchilla authors say made model size look more important than data? In that study, by what factor does loss shrink when the parameter count is doubled?

**Reference answer:** Kaplan et al. (2020). Doubling the parameters multiplies loss by about 0.95.

**Required facts (accepted phrases):**
- fact 0: Study is Kaplan et al.  | accept: ['kaplan', 'kaplan et al'] | chunks: ['hoffmann_2022_chinchilla::s02::c01']
- fact 1: Loss factor is 0.95  | accept: ['0.95', '0.95x', 'factor of 0.95'] | chunks: ['kaplan_2020_scaling::s05::c01']

**Drafter notes:** Critique and name in hoffmann s02c01; 0.95 in kaplan s05c01.

### GOLD CHUNK [hoffmann_2022_chinchilla::s02::c01]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **2. Related Work**

**Modelling the scaling behavior.** Understanding the scaling behaviour of language models and their transfer properties has been important in the development of recent large models (Hernandez et al., 2021; Kaplan et al., 2020). Kaplan et al. (2020) first showed a predictable relationship between model size and loss over many orders of magnitude. The authors investigate the question of choosing the optimal model size to train for a given compute budget. Similar to us, they address this question by training various models. Our work differs from Kaplan et al. (2020) in several important ways. First, the authors use a fixed number of training tokens and learning rate schedule for all models; this prevents them from modelling the impact of these hyperparameters on the loss. In contrast, we find that setting the learning rate schedule to approximately match the number of training tokens results in the best final loss regardless of model size—see Figure A1. For a fixed learning rate cosine schedule to 130B tokens, the intermediate loss estimates (for _𝐷_<sup>′</sup> _<<_ 130B) are therefore overestimates of the loss of a model trained with a schedule length matching _𝐷_<sup>′</sup> . Using these intermediate losses results in underestimating the effectiveness of training models on less data than 130B tokens, and eventually contributes to the conclusion that model size should increase faster than training data size as compute budget increases. In contrast, our analysis predicts that both quantities should scale at roughly the same rate. Secondly, we include models with up to 16B parameters, as we observe that there is slight curvature in the FLOP-loss frontier (see Appendix E)—in fact, the majority of the models used in our analysis have more than 500 million parameters, in contrast the majority of runs in Kaplan et al. (2020) are significantly smaller—many being less than 100M parameters.

### GOLD CHUNK [kaplan_2020_scaling::s05::c01]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.2 Summary of Scaling Laws**

**Figure 4 Left** : The early-stopped test loss _L_ ( _N, D_ ) varies predictably with the dataset size _D_ and model size _N_ according to Equation (1.5). **Right** : After an initial transient period, learning curves for all model sizes _N_ can be fit with Equation (1.6), which is parameterized in terms of _S_ min, the number of steps when training at large batch size (details in Section 5.1).

These relations hold across eight orders of magnitude in _C_ min, six orders of magnitude in _N_ , and over two orders of magnitude in _D_ . They depend very weakly on model shape and other Transformer hyperparameters (depth, width, number of self-attention heads), with specific numerical values associated with the Webtext2 training set [RWC<sup>+</sup> 19]. The power laws _α_ N _, α_ D _, αC_<sup>min</sup> specify the degree of performance improvement expected as we scale up _N_ , _D_ , or _C_ min; for example, doubling the number of parameters yields a loss that is smaller by a factor 2<sup>_−αN_</sup> = 0 _._ 95. The precise numerical values of _N_ c _, C_ c<sup>min</sup> _,_ and _D_ c depend on the vocabulary size and tokenization and hence do not have a fundamental meaning.

The critical batch size, which determines the speed/efficiency tradeoff for data parallelism ([MKAT18]), also roughly obeys a power law in _L_ :

<!-- Start of picture text -->
B∗<br>B crit ( L ) = B∗ ∼ 2  ·  10 8 tokens , αB ∼ 0 . 21 (1.4)<br>L 1 /αB ,<br><!-- End of picture text -->

---
## QUESTION arch-042  [A / distant_connection]
**Q:** Which attention layers did GQA leave as multi-head and why, and which additional layer type, beyond decoder self-attention, did Shazeer's multi-query translation model convert?

**Reference answer:** GQA leaves encoder self-attention unchanged because encoder representations are computed in parallel so memory bandwidth is not the main bottleneck. Shazeer's multi-query model also converted encoder-decoder attention.

**Required facts (accepted phrases):**
- fact 0: GQA exempts encoder self-attention  | accept: ['encoder self-attention', 'computed in parallel', 'encoder'] | chunks: ['ainslie_2023_gqa::s04::c01']
- fact 1: MQA model converts encoder-decoder attention  | accept: ['encoder-decoder attention', 'encoder-decoder', 'cross-attention'] | chunks: ['shazeer_2019_mqa::s12::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [ainslie_2023_gqa::s04::c01]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.2 Grouped-query attention**

We note that GQA is not applied to the encoder self-attention layers; encoder representations are computed in parallel, and memory bandwidth is therefore generally not the primary bottleneck.

### GOLD CHUNK [shazeer_2019_mqa::s12::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.1 Experimental Setup**

Following [Vaswani et al., 2017], we evaluate on the WMT 2014 English-German translation task. As a baseline, we use an encoder-decoder Transformer model with 6 layers, using _dmodel_ = 1024 _dff_ = 4096, _h_ = 8, _dk_ = _dv_ = 128, learned positional embeddings, and weight-sharing between the token-embedding and output layers. The baseline model and all variations have 211 million parameters. All models were trained for 100,000 steps ( 20 epochs). Each training batch consisted of 128 examples, each of which consisted of a 256-token input sequence and a 256-token target sequence (multiple training sentences were concatenated together to reach this length). Models were trained on a 32-core TPUv3 cluster, with each model taking about 2 hours to train. We used an implementation from the tensor2tensor and mesh-tensorflow libraries.

6

The configurations used can be found at [to be added before publication] , including details about learning rates, dropout, label smoothing, etc.

In our "multi-query" model, we replace all of the attention layers in the model to multi-query attention. This includes the encoder-self-attention, decoder-self-attention and encoder-decoder-attention layers. We widen the feed-forward hidden layers from 4096 to 5440 to make the total parameter-count equal to that of the baseline.

To demonstrate that local-attention and multi-query attention are orthogonal, we also trained "local" versions of the baseline and multi-query models, where the decoder-self-attention layers (but not the other attention layers) restrict attention to the current position and the previous 31 positions.

---
## QUESTION neg-026  [C / missing_fact]
**Q:** Which SGLang version was used when the SGLang team benchmarked EAGLE-3 at large batch sizes?

**Reference answer:** The indexed text covers EAGLE-3 but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for v0.4.4, SGLang version strings: no hits. Detail only in appendix.

---
## QUESTION cross-017  [A / hidden_target]
**Q:** Which model, trained with RL alone and no supervised fine-tuning, showed language mixing and poor readability in its chains of thought, and into which 671B-parameter MoE was the reasoning ability of its successor family distilled during post-training?

**Reference answer:** DeepSeek-R1-Zero trained purely with RL and suffered language mixing and poor readability. Reasoning from the R1 series was distilled into DeepSeek-V3.

**Required facts (accepted phrases):**
- fact 0: Model is DeepSeek-R1-Zero  | accept: ['r1-zero', 'r1 zero', 'deepseek-r1-zero'] | chunks: ['deepseek_2025_r1::s02::c02', 'deepseek_2025_r1::s03::c00']
- fact 1: Distilled into DeepSeek-V3  | accept: ['deepseek-v3', 'deepseek v3', 'v3'] | chunks: ['deepseek_2024_v3::s06::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2025_r1::s02::c02]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

Although DeepSeek-R1-Zero demonstrates excellent reasoning capabilities, it faces challenges such as poor readability and language mixing, occasionally combining English and Chinese within a single chain-of-thought response. Furthermore, the rule-based RL training stage of DeepSeek-R1-Zero is narrowly focused on reasoning tasks, resulting in limited performance in broader areas such as writing and open-domain question answering. To address these challenges, we introduce DeepSeek-R1, a model trained through a multi-stage learning framework that integrates rejection sampling, reinforcement learning, and supervised finetuning, detailed in Section 3. This training pipeline enables DeepSeek-R1 to inherit the reasoning capabilities of its predecessor, DeepSeek-R1-Zero, while aligning model behavior with human preferences through additional non-reasoning data.

To enable broader access to powerful AI at a lower energy cost, we have distilled several smaller models and made them publicly available. These distilled models exhibit strong reasoning capabilities, surpassing the performance of their original instruction-tuned counterparts. We believe that these instruction-tuned versions will also significantly contribute to the research community by providing a valuable resource for understanding the mechanisms underlying long chain-of-thought (CoT) reasoning models and for fostering the development of more powerful reasoning models. We release DeepSeek-R1 series models to the public at `https://huggingface.co/deepseek-ai` .

### GOLD CHUNK [deepseek_2025_r1::s03::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero**

We begin by elaborating on the training of DeepSeek-R1-Zero, which relies exclusively on reinforcement learning without supervised fine-tuning. To facilitate large-scale RL efficiency, we adopt Group Relative Policy Optimization (GRPO) (Shao et al., 2024).

### GOLD CHUNK [deepseek_2024_v3::s06::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Post-Training: Knowledge Distillation from DeepSeek-R1**

- We introduce an innovative methodology to distill reasoning capabilities from the longChain-of-Thought (CoT) model, specifically from one of the DeepSeek R1 series models, into standard LLMs, particularly DeepSeek-V3. Our pipeline elegantly incorporates the

5

verification and reflection patterns of R1 into DeepSeek-V3 and notably improves its reasoning performance. Meanwhile, we also maintain control over the output style and length of DeepSeek-V3.

---
## QUESTION cross-008  [A / distant_connection]
**Q:** DeepSeek's study of how to split sparse capacity between MoE experts and a second component produces a U-shaped curve. What is that second component, and what rule did Chinchilla give for how model size and training tokens should grow when compute increases?

**Reference answer:** The second component is conditional memory (Engram, an N-gram lookup module). Chinchilla found model size and training tokens should be scaled in equal proportions.

**Required facts (accepted phrases):**
- fact 0: Second sparse component is conditional memory / Engram N-gram lookup  | accept: ['conditional memory', 'engram', 'n-gram', 'static memory'] | chunks: ['deepseek_2026_engram::s01::c00']
- fact 1: Chinchilla: scale parameters and tokens equally  | accept: ['equal proportions', 'equally', 'equal proportion', 'same proportion'] | chunks: ['hoffmann_2022_chinchilla::s01::c01']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2026_engram::s01::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract**

While Mixture-of-Experts (MoE) scales capacity via conditional computation, Transformers lack a native primitive for knowledge lookup, forcing them to inefficiently simulate retrieval through computation. To address this, we introduce conditional memory as a complementary sparsity axis, instantiated via **Engram** , a module that modernizes classic _𝑁_ -gram embedding for O(1) lookup. By formulating the _Sparsity Allocation_ problem, we uncover a U-shaped scaling law that optimizes the trade-off between neural computation (MoE) and static memory (Engram). Guided by this law, we scale Engram to 27B parameters, achieving superior performance over a strictly iso-parameter and iso-FLOPs MoE baseline. Most notably, while the memory module is expected to aid knowledge retrieval (e.g., MMLU +3.4; CMMLU +4.0), we observe even larger gains in general reasoning (e.g., BBH +5.0; ARC-Challenge +3.7) and code/math domains (HumanEval +3.0; MATH +2.4). Mechanistic analyses reveal that Engram relieves the backbone’s early layers from static reconstruction, effectively deepening the network for complex reasoning. Furthermore, by delegating local dependencies to lookups, it frees up attention capacity for global context, substantially boosting long-context retrieval (e.g., MultiQuery NIAH: 84.2 → 97.0). Finally, Engram establishes infrastructure-aware efficiency: its deterministic addressing enables runtime prefetching from host memory, incurring negligible overhead. We envision conditional memory as an indispensable modeling primitive for nextgeneration sparse models. Code available at: `https://github.com/deepseek-ai/Engram` .

### GOLD CHUNK [hoffmann_2022_chinchilla::s01::c01]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Kaplan et al. (2020) showed that there is a power law relationship between the number of parameters in an autoregressive language model (LM) and its performance. As a result, the field has been training larger and larger models, expecting performance improvements. One notable conclusion in Kaplan et al. (2020) is that large models should not be trained to their lowest possible loss to be compute optimal. Whilst we reach the same conclusion, we estimate that large models should be trained for many more training tokens than recommended by the authors. Specifically, given a 10× increase computational budget, they suggests that the size of the model should increase 5 _._ 5× while the number of training tokens should only increase 1.8×. Instead, we find that model size and the number of training tokens should be scaled in equal proportions.

Following Kaplan et al. (2020) and the training setup of GPT-3 (Brown et al., 2020), many of the recently trained large models have been trained for approximately 300 billion tokens (Table 1), in line with the approach of predominantly increasing model size when increasing compute.

_Corresponding authors: {jordanhoffmann|sborgeaud|amensch|sifre}@deepmind.com_ © 2023 DeepMind. All rights reserved

<!-- Start of picture text -->
1T<br>Approach 1<br>100B<br>Approach 2<br>Approach 3<br>Kaplan et al (2020)<br>10B<br>Chinchilla (70B)<br>1.0B Gopher (280B)<br>GPT-3 (175B)<br>Megatron-Turing NLG (530B)<br>100M<br>10M<br>10 17 10 19 10 21 10 23 10 25<br>FLOPs<br>Parameters<br><!-- End of picture text -->

---
## QUESTION arch-061  [A / named_chain]
**Q:** How many tokens did V4-Pro pre-train on, and how many tokens was DeepSeek-V2's corpus?

**Reference answer:** DeepSeek-V4-Pro pre-trained on 33T tokens, versus 8.1T for DeepSeek-V2.

**Required facts (accepted phrases):**
- fact 0: V4-Pro 33T tokens  | accept: ['33t', '33 trillion'] | chunks: ['deepseek_2026_v4::s03::c05']
- fact 1: V2 8.1T tokens  | accept: ['8.1t', '8.1 trillion'] | chunks: ['deepseek_2024_v2::s01::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2026_v4::s03::c05]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

During pre-training, we train DeepSeek-V4-Flash on 32T tokens and DeepSeek-V4-Pro on 33T tokens, respectively. After pre-training, these two models can natively and efficiently support 1M-length contexts. In our internal evaluations, DeepSeek-V4-Flash-Base already surpasses DeepSeek-V3.2-Base across a majority of benchmarks with its more parameter-efficient design. DeepSeek-V4-Pro-Base further extends this advantage to set a new performance standard among DeepSeek foundation models, achieving comprehensive superiority across reasoning, coding, long-context, and world knowledge tasks.

The post-training pipeline of DeepSeek-V4 series features a two-stage paradigm: the independent cultivation of domain-specific experts, followed by unified model consolidation via on-policy distillation (Gu et al., 2024; Lu and Lab, 2025). Initially, for each target domain — such as mathematics, coding, agent, and instruction following — a separate expert model is trained independently. The base model first undergoes Supervised Fine-Tuning (SFT) on high-quality, domain-specific data to establish foundational capabilities. Subsequently, Reinforcement Learning (RL) is applied using Group Relative Policy Optimization (GRPO) (DeepSeek-AI, 2025), which further optimizes the model for domain-aligned behaviors guided by reward models tailored to specific success criteria. This phase yields a diverse set of specialized experts, each excelling in its respective field. Finally, to integrate these distinct proficiencies, a single unified model is trained through on-policy distillation, wherein the unified model acts as the student learning to optimize the reverse KL loss with teacher models.

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION post-019  [A / hidden_target]
**Q:** Which RoPE extension method claims to need 10x fewer tokens than earlier approaches, and how many tokens was ProLong-8B trained on during long-context training?

**Reference answer:** The method is YaRN. ProLong-8B was trained on 40B tokens.

**Required facts (accepted phrases):**
- fact 0: Method is YaRN  | accept: ['yarn', 'yarn method'] | chunks: ['peng_2023_yarn::s00::c00']
- fact 1: ProLong trained on 40B tokens  | accept: ['40b', '40 billion'] | chunks: ['gao_2024_prolong::s02::c00']

**Drafter notes:** Different papers.

### GOLD CHUNK [peng_2023_yarn::s00::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS

**Bowen Peng**<sup>**†**1</sup> **Jeffrey Quesnelle**<sup>**†**1</sup> **Honglu Fan**<sup>23</sup> **Enrico Shippole** 1Nous Research 2EleutherAI 3University of Geneva

ABSTRACT

Rotary Position Embeddings (RoPE) have been shown to effectively encode positional information in transformer-based language models. However, these models fail to generalize past the sequence length they were trained on. We present YaRN (Yet another RoPE extensioN method), a compute-efficient method to extend the context window of such models, requiring 10x less tokens and 2.5x less training steps than previous methods. Using YaRN, we show that LLaMA models can effectively utilize and extrapolate to context lengths much longer than their original pre-training would allow, while also surpassing previous the state-of-the-art at context window extension. In addition, we demonstrate that YaRN exhibits the capability to extrapolate beyond the limited context of a fine-tuning dataset. Code is available at https://github.com/jquesnelle/yarn.

### GOLD CHUNK [gao_2024_prolong::s02::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **Abstract**

We study continued training and supervised fine-tuning (SFT) of a language model (LM) to make effective use of long-context information. We first establish a reliable evaluation protocol to guide model development— instead of perplexity or simple needle-in-a-haystack (NIAH) tests, we use a broad set of long-context downstream tasks, and we evaluate models after SFT as this better reveals long-context abilities. Supported by our robust evaluations, we run thorough experiments to decide the data mix for continued pre-training, the instruction tuning dataset, and many other design choices such as position extrapolation. We find that (1) code repositories and books are excellent sources of long data, but it is crucial to combine them with high-quality short-context data; (2) training with a sequence length beyond the evaluation length boosts long-context performance; (3) for SFT, using only short instruction datasets yields strong performance on long-context tasks. Our final model, **ProLong-8B** , which is initialized from Llama-3 and trained on 40B tokens, demonstrates state-of-the-art longcontext performance among similarly sized models at a length of 128K. ProLong outperforms Llama-3.1-8B-Instruct on the majority of long-context tasks despite using only 5% as many tokens during long-context training. Additionally, ProLong can effectively process up to 512K tokens, one of the longest context windows of publicly available LMs.<sup>1</sup>

---
## QUESTION post-029  [A / distant_connection]
**Q:** PRM800K labelers were shown solutions that the current reward model rated highly despite a flaw in their final result. Meanwhile GRPO-style training gets no learning signal from a group whose sampled outputs all earn the same reward. What kind of solution did labelers see, and what advantage value results for such a uniform group?

**Reference answer:** Labelers saw convincing wrong-answer solutions. A group with identical rewards has zero advantage, hence zero policy gradient.

**Required facts (accepted phrases):**
- fact 0: Convincing wrong-answer solutions  | accept: ['convincing wrong-answer', 'wrong-answer', 'wrong answer', 'convincing wrong answer', 'incorrect final answer'] | chunks: ['lightman_2023_prm::s07::c01']
- fact 1: Uniform group has zero advantage  | accept: ['zero', 'zero advantage'] | chunks: ['yu_2025_dapo::s09::c00']

**Drafter notes:** Both papers prioritize informative samples; facts split across papers.

### GOLD CHUNK [lightman_2023_prm::s07::c01]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.4 Data Collection**

During data collection, we must decide which solutions to surface to datalabelers. The most straightforward strategy is to uniformly surface solutions produced by the generator. However, if we surface solutions that make obvious errors, the human feedback we get is less valuable. We would prefer to surface solutions that are more likely to fool our best reward model. To that end, we attempt to strategically select which solutions to show data-labelers. Specifically, we choose to surface _convincing wrong-answer_ solutions. We use the term _convincing_ to refer to solutions that are rated highly by our current best PRM, and we use _wrong-answer_ to refer to solutions that reach an incorrect final answer. We use this slightly verbose phrasing to emphasize the fact that correctness is determined solely by checking the final answer, a process which occasionally leads to misgraded solutions. We expect to gain more information from labeling convincing wrong-answer solutions, since we know the PRM is mistaken about at least one step in each such solution.

### GOLD CHUNK [yu_2025_dapo::s09::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.2 The More the Merrier: Dynamic Sampling**

Existing RL algorithm suffers from the gradient-decreasing problem when some prompts have accuracy equal to 1. For example for GRPO, if all outputs _{oi}_<sup>_G_</sup> _i_ =1<sup>ofaparticularpromptarecorrectandreceivethesame</sup> reward, the resulting advantage for this group is _zero_ . A zero advantage results in zero policy gradients, shrinking the magnitude and increasing the noise sensitivity of the batch gradient, thereby degrading sample efficiency. Empirically, the number of samples with accuracy equal to 1 continues to increase, as shown in Figure 3b. This means that the effective number of prompts in each batch keeps decreasing, which can lead to larger variance in gradient and dampens the gradient signals for model training.

To this end, we propose to **over-sample and filter out prompts with the accuracy equal to 1 and 0** as illustrated in Equation 11, leaving all prompts in the batch with effective gradients and keeping a consistent number of prompts. The sampling cost for each batch is dynamic. Before training, we keep sampling until the batch is fully filled with samples whose accuracy is neither 0 nor 1.

<!-- Start of picture text -->
J DAPO( θ ) = E( q,a ) ∼D,{oi}Gi =1 ∼πθ old ( ·|q )<br>G |oi|<br>1<br>� � min � ri,t ( θ )  A ˆ i,t, clip� ri,t ( θ ) ,  1  − ε low ,  1 +  ε high� A ˆ i,t (11)<br>� � Gi =1 |oi| i =1 t =1 � �<br>s.t. 0  <<br>��� {oi |  is_equivalent ( a, oi ) } ��� < G.<br><!-- End of picture text -->

5

---
## QUESTION arch-031  [A / distant_connection]
**Q:** Why does Kimi's depth-wise attention apply a norm to keys before the exponential kernel, and which property of that norm keeps the output unchanged when inputs are randomly scaled?

**Reference answer:** The norm stops layers with large-magnitude outputs from dominating the attention weights. RMSNorm is invariant to re-scaling of its inputs and weights.

**Required facts (accepted phrases):**
- fact 0: prevents large-magnitude layers dominating the weights  | accept: ['dominating', 'dominate', 'large-magnitude', 'large magnitude'] | chunks: ['kimi_2026_attnres::s08::c00']
- fact 1: re-scaling invariance of RMSNorm  | accept: ['re-scaling invariance', 'rescaling invariance', 'invariant to re-scaling', 're-scaling'] | chunks: ['zhang_2019_rmsnorm::s05::c00', 'zhang_2019_rmsnorm::s06::c00']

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

### GOLD CHUNK [zhang_2019_rmsnorm::s06::c00]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **4 RMSNorm** > **4.1 Invariance Analysis**

Invariance measures whether model output after normalization changes highly in accordance with its input and weight matrix. Ba et al. [3] show that different normalization methods reveal different invariance properties, which contributes considerably to the model’s robustness. In this section, we theoretically examine the invariance properties of RMSNorm.

We consider the following general form of RMSNorm:

<!-- Start of picture text -->
Wx<br>y  =  f � RMS( a ) ⊙ g  +  b � , (5)<br><!-- End of picture text -->

where _⊙_ denotes element-wise multiplication. Our main results are summarized in Table 1. RMSNorm is invariant to both weight matrix and input re-scaling, because of the following linearity property of RMS:

<!-- Start of picture text -->
RMS( α x ) =  α RMS( x ) , (6)<br><!-- End of picture text -->

where _α_ is a scale value. Suppose the weight matrix is scaled by a factor of _δ_ , i.e. **W**<sup>_′_</sup> = _δ_ **W** , then this change does not affect the final layer output:

<!-- Start of picture text -->
W ′ x δ Wx<br>y ′ =  f � RMS( a ′ ) ⊙ g  +  b � =  f � δ RMS( a ) ⊙ g  +  b � =  y . (7)<br><!-- End of picture text -->

By contrast, if the scaling is only performed on individual weight vectors, this property does not hold anymore as different scaling factors break the linearity property of RMS. Similarly, if we enforce a scale on the input with a factor of _δ_ , i.e. **x**<sup>_′_</sup> = _δ_ **x** , the output of RMSNorm remains through an analysis analogous to that in Eq. 7. We can easily extend the equality to batch-based inputs as well as the whole dataset. Therefore, RMSNorm is invariant to the scaling of its inputs.

---
## QUESTION neg-008  [C / false_premise]
**Q:** EAGLE-3 is reported to give speedups of up to about 3.5x over standard decoding. What does it change relative to EAGLE-2 to get that?

**Reference answer:** EAGLE-3 reaches a speedup of up to 6.5x, about 1.4x better than EAGLE-2, not 3.5x.

**Required facts (accepted phrases):**
- fact 0: Speedup is up to 6.5x  | accept: ['6.5x', '6.5 times', '6.5'] | chunks: ['li_2025_eagle3::s01::c00']

**Drafter notes:** wrong number

### GOLD CHUNK [li_2025_eagle3::s01::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **Abstract**

The sequential nature of modern LLMs makes them expensive and slow, and speculative sampling has proven to be an effective solution to this problem. Methods like EAGLE perform autoregression at the feature level, reusing toplayer features from the target model to achieve better results than vanilla speculative sampling. A growing trend in the LLM community is scaling up training data to improve model intelligence without increasing inference costs. However, we observe that scaling up data provides limited improvements for EAGLE. We identify that this limitation arises from EAGLE’s feature prediction constraints. In this paper, we introduce EAGLE-3, which abandons feature prediction in favor of direct token prediction and replaces reliance on top-layer features with multi-layer feature fusion via a technique named training-time test. These improvements significantly enhance performance and enable the draft model to fully benefit from scaling up training data. Our experiments include both chat models and reasoning models, evaluated on five tasks. The results show that EAGLE-3 achieves a speedup ratio up to 6.5x, with about 1.4x improvement over EAGLE-2. In the SGLang framework, EAGLE3 achieves a 1.38x throughput improvement at a batch size of 64. The code is available at https://github.com/SafeAILab/EAGLE.

---
## QUESTION arch-030  [A / distant_connection]
**Q:** Why do GQA's authors argue that collapsing to a single key/value head becomes a more aggressive cut as models grow, and what different route does DeepSeek-V2 take to shrink the cache without losing quality relative to multi-head attention?

**Reference answer:** Larger models scale up the number of heads, so a single KV head removes proportionally more. DeepSeek-V2 instead uses low-rank joint compression of keys and values (MLA).

**Required facts (accepted phrases):**
- fact 0: larger models scale the number of heads  | accept: ['number of heads', 'more heads', 'scale the number'] | chunks: ['ainslie_2023_gqa::s04::c00']
- fact 1: V2 uses low-rank joint KV compression  | accept: ['low-rank', 'joint compression', 'latent attention', 'mla'] | chunks: ['deepseek_2024_v2::s05::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [ainslie_2023_gqa::s04::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.2 Grouped-query attention**

Grouped-query attention divides query heads into _G groups_ , each of which shares a single key head and value head. GQA-G refers to grouped-query with _G_ groups. GQA-1, with a single group and therefore single key and value head, is equivalent to MQA, while GQA-H, with groups equal to number of heads, is equivalent to MHA. Figure 2 shows a comparison of grouped-query attention and multihead/multi-query attention. When converting a multi-head checkpoint to a GQA checkpoint, we construct each group key and value head by meanpooling all the original heads within that group.

An intermediate number of groups leads to an interpolated model that is higher quality than MQA but faster than MHA, and, as we will show, represents a favorable trade-off. Going from MHA to MQA reduces _H_ key and value heads to a single key and value head, reducing the size of the key-value cache and therefore amount of data that needs to be loaded by a factor of _H_ . However, larger models generally scale the number of heads, such that multi-query attention represents a more aggressive cut in both memory bandwidth and capacity. GQA lets us keep the same proportional decrease in bandwidth and capacity as model size increases.

Moreover, larger models suffer relatively less from memory bandwidth overhead from attention, as the KV-cache scales with model dimension while model FLOPs and parameters scale with the square of model dimension. Finally, standard sharding for large models replicates the single key and value head by the number of model partitions (Pope

et al., 2022); GQA removes the waste from such partitioning. Therefore, we expect GQA to present a particularly good trade-off for larger models.

### GOLD CHUNK [deepseek_2024_v2::s05::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **2.1. Multi-Head Latent Attention: Boosting Inference Efficiency**

Conventional Transformer models usually adopts Multi-Head Attention (MHA) (Vaswani et al., 2017), but during generation, its heavy Key-Value (KV) cache will become the bottleneck that limit the inference efficiency. In order to reduce the KV cache, Multi-Query Attention (MQA) (Shazeer, 2019) and Grouped-Query Attention (GQA) (Ainslie et al., 2023) are proposed. They require a smaller magnitude of KV cache, but their performance does not match MHA (we provide the ablation of MHA, GQA and MQA in Appendix D.1).

For DeepSeek-V2, we design an innovative attention mechanism called Multi-head Latent Attention (MLA). Equipped with low-rank key-value joint compression, MLA achieves better performance than MHA, but requires a significantly smaller amount of KV cache. We introduce its architecture in the following, and also provide a comparison between MLA and MHA in Appendix D.2.

---
## QUESTION arch-025  [A / distant_connection]
**Q:** In an attention design that caches only a compressed latent vector, the key up-projection is meant to be folded into the query projection at inference. Why does applying RoPE to the decompressed keys break this folding, what must then be recomputed, and what geometric operation does RoPE perform on the vectors?

**Reference answer:** RoPE multiplies by a position-dependent matrix that lands between the query projection and the key up-projection, and matrix multiplication is not commutative, so the up-projection can no longer be absorbed and keys for all prefix tokens must be recomputed. RoPE works by rotating vectors by an angle proportional to position.

**Required facts (accepted phrases):**
- fact 0: matrix multiplication non-commutative blocks absorption  | accept: ['commutative', 'commutative law', 'does not commute'] | chunks: ['deepseek_2024_v2::s08::c00']
- fact 1: keys of prefix tokens must be recomputed  | accept: ['recompute the keys', 'recompute keys', 'prefix tokens', 'recomputing'] | chunks: ['deepseek_2024_v2::s08::c00']
- fact 2: RoPE rotates vectors by position-dependent angle  | accept: ['rotation', 'rotates', 'rotate', 'rotating'] | chunks: ['su_2021_rope::s08::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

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

### GOLD CHUNK [su_2021_rope::s08::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **3 Proposed approach** > **3.2.1 A 2D case**

We begin with a simple case with a dimension _d_ = 2. Under these settings, we make use of the geometric property of vectors on a 2D plane and its complex form to prove (refer Section **(3.4.1)** for more details) that a solution to our formulation Equation (11) is:

<!-- Start of picture text -->
fq ( x m, m ) = ( W  q x m ) e imθ<br>fk ( x n, n ) = ( W  k x n ) e inθ (12)<br>g ( x m,  x n, m − n ) = Re[( W  q x m )( W  k x n ) ∗ e i ( m−n ) θ ]<br><!-- End of picture text -->

where Re[ _·_ ] is the real part of a complex number and ( **_W_** _k_ **_x_** _n_ )<sup>_∗_</sup> represents the conjugate complex number of ( **_W_** _k_ **_x_** _n_ ). _θ ∈_ R is a preset non-zero constant. We can further write _f{q,k}_ in a multiplication matrix:

<!-- Start of picture text -->
f{q,k} ( x m, m ) = � cossin  mθ mθ − cossin  mθ mθ � � WW{{ (21)(11) q,kq,k}} WW{{ (22)(12) q,kq,k}} �� xx (1) m (2) m � (13)<br><!-- End of picture text -->

where ( _xm_<sup>(1)</sup><sup>_, x_(2)</sup> _m_<sup>) is</sup><sup>**_x_**</sup> _m_<sup>expressed in the 2D coordinates.Similarly,</sup><sup>_g_can be viewed as a matrix and thus enables the</sup> solution of formulation in Section **(3.1)** under the 2D case. Specifically, incorporating the relative position embedding is straightforward: simply rotate the affine-transformed word embedding vector by amount of angle multiples of its position index and thus interprets the intuition behind _Rotary Position Embedding_ .

4

RoFormer
