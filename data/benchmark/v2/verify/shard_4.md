# Verification shard 4 of 6 (56 questions)

---
## QUESTION cross-045  [A / hidden_target]
**Q:** Which interpolation method, tuned with two ramp thresholds (1 and 32 for Llama models), leaves short-wavelength RoPE dimensions alone, and which component did DeepSeek-V2 add so that rotary position can coexist with compressed keys? Name both.

**Reference answer:** The method is NTK-by-parts interpolation (the basis of YaRN); DeepSeek-V2 added decoupled RoPE using extra multi-head queries and a shared key to carry RoPE.

**Required facts (accepted phrases):**
- fact 0: NTK-by-parts  | accept: ['ntk-by-parts', 'ntk by parts'] | chunks: ['peng_2023_yarn::s07::c02']
- fact 1: Decoupled RoPE  | accept: ['decoupled rope', 'decoupled rotary', 'decoupled'] | chunks: ['deepseek_2024_v2::s08::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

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
## QUESTION neg-013  [C / false_premise]
**Q:** GQA lets you convert an existing multi-head checkpoint to multi-query attention by uptraining with about 40% of the original pre-training compute. Why is that considered cheap?

**Reference answer:** The uptraining recipe uses only 5% of the original pre-training compute, not 40%.

**Required facts (accepted phrases):**
- fact 0: Uptraining uses 5% of original compute  | accept: ['5%', '5 percent', 'five percent'] | chunks: ['ainslie_2023_gqa::s01::c00']

**Drafter notes:** wrong number

### GOLD CHUNK [ainslie_2023_gqa::s01::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **Abstract**

Multi-query attention (MQA), which only uses a single key-value head, drastically speeds up decoder inference. However, MQA can lead to quality degradation, and moreover it may not be desirable to train a separate model just for faster inference. We (1) propose a recipe for uptraining existing multi-head language model checkpoints into models with MQA using 5% of original pre-training compute, and (2) introduce grouped-query attention (GQA), a generalization of multi-query attention which uses an intermediate (more than one, less than number of query heads) number of key-value heads. We show that uptrained GQA achieves quality close to multi-head attention with comparable speed to MQA.

---
## QUESTION post-012  [A / hidden_target]
**Q:** What AIME 2024 pass@1 did DeepSeek-R1-Zero reach by the end of RL, and which open recipe later beat the R1-Zero-Qwen-32B replication using half the training steps?

**Reference answer:** R1-Zero's AIME 2024 pass@1 rose to 77.9%. DAPO surpassed the DeepSeek-R1-Zero-Qwen-32B replication with 50% of the steps.

**Required facts (accepted phrases):**
- fact 0: AIME pass@1 reached 77.9%  | accept: ['77.9', '77.9%'] | chunks: ['deepseek_2025_r1::s07::c00']
- fact 1: The recipe is DAPO  | accept: ['dapo', 'decoupled clip'] | chunks: ['yu_2025_dapo::s02::c01']

**Drafter notes:** Two papers each supply one fact.

### GOLD CHUNK [deepseek_2025_r1::s07::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.3. Incentivize Reasoning Capability in LLMs**

Specifically, we apply the RL technique on the DeepSeek-V3 base to train DeepSeek-R1-Zero. During training, we design a straightforward template, to require DeepSeek-R1-Zero to first produce a reasoning process, followed by the final answer. We intentionally limit our constraints to this structural format, avoiding any content-specific biases to ensure that we can accurately observe the model’s natural progression during the RL process.

Figure 1(a) depicts the performance trajectory of DeepSeek-R1-Zero on the AIME 2024 benchmark throughout the RL training process, where the average pass@1 score on AIME 2024 shows a significant increase, jumping from an initial 15.6% to 77.9%. In addition, by leveraging the self-consistency decoding (Wang et al., 2023c), the model’s performance can be

4

Table 2 | An interesting “aha moment” of an intermediate version of DeepSeek-R1-Zero. The model learns to rethink using an anthropomorphic tone. This is also an aha moment for us, allowing us to witness the power and beauty of reinforcement learning.

Question: If _𝑎>_ 1, then the sum of the real solutions of ~~<u>√</u>~~ _𝑎_ −<sup>~~<u>√</u>~~</sup> _𝑎_ + _𝑥_ = _𝑥_ is equal to

### GOLD CHUNK [yu_2025_dapo::s02::c01]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **1 Introduction**

To close this gap, we release an open-source state-of-the-art system for large-scale LLM RL, which achieves 50 points on AIME 2024 based on Qwen2.5-32B model, outperforming previous state-of-the-art results achieved by DeepSeek-R1-Zero-Qwen-32B [2] (47 points) using 50% training steps (Figure 1). We propose the **D** ecoupled Clip and **D** ynamic s **A** mpling **P** olicy **O** ptimization ( **DAPO** ) algorithm, and introduce 4 key techniques to make RL shine in the long-CoT RL scenario. Details are presented in Section 3.

1. **Clip-Higher** , which promotes the diversity of the system and avoids entropy collapse;

2. **Dynamic Sampling** , which improves training efficiency and stability;

3. **Token-Level Policy Gradient Loss** , which is critical in long-CoT RL scenarios;

4. **Overlong Reward Shaping** , which reduces reward noise and stabilizes training.

Our implementation is based on verl [20]. By fully releasing our state-of-the-art RL system including training code and data, we aim to reveal valuable insights to large-scale LLM RL that benefit the larger community.

---
## QUESTION infra-023  [A / distant_connection]
**Q:** The paging paper says autoregressive generation underuses GPUs because of the type of matrix operation it relies on. Which operation is that, and by what factor does AWQ's bottleneck analysis say 4-bit weight-only quantization raises the arithmetic intensity of this stage?

**Reference answer:** Generation uses matrix-vector multiplication, which is inefficient. AWQ's W4A16 quantization improves arithmetic intensity by about 4x.

**Required facts (accepted phrases):**
- fact 0: Matrix-vector multiplication  | accept: ['matrix-vector', 'matrix vector'] | chunks: ['kwon_2023_pagedattention::s05::c01']
- fact 1: Arithmetic intensity improves 4x  | accept: ['4x', '4 times', 'four times'] | chunks: ['lin_2023_awq::s08::c02']

**Drafter notes:** Phase description in kwon s05c01; 4x intensity in awq s08c02.

### GOLD CHUNK [kwon_2023_pagedattention::s05::c01]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **2 Background** > **2.2 LLM Service & Autoregressive Generation**

**The autoregressive generation phase** generates the remaining new tokens sequentially. At iteration _𝑡_ , the model takes one token _𝑥𝑛_ + _𝑡_ as input and computes the probability _𝑃_ ( _𝑥𝑛_ + _𝑡_ +1 | _𝑥_ 1 _, . . . ,𝑥𝑛_ + _𝑡_ ) with the key vectors _𝑘_ 1 _, . . . ,𝑘𝑛_ + _𝑡_ and value vectors _𝑣_ 1 _, . . . , 𝑣𝑛_ + _𝑡_ . Note that the key and value vectors at positions 1 to _𝑛_ + _𝑡_ − 1 are cached at previous iterations, only the new key and value vector _𝑘𝑛_ + _𝑡_ and _𝑣𝑛_ + _𝑡_ are computed at this iteration. This phase completes either when the sequence reaches a maximum length (specified by users or limited by LLMs) or when an end-of-sequence ( _<eos>_ ) token is emitted. The computation at different iterations cannot be parallelized due to the data dependency and often uses matrix-vector multiplication, which is less efficient. As a result, this phase severely underutilizes GPU computation and becomes memory-bound, being responsible for most portion of the latency of a single request.

### GOLD CHUNK [lin_2023_awq::s08::c02]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **3 AWQ: ACTIVATION-AWARE WEIGHT QUANTIZATION** > function is defined as:

<!-- Start of picture text -->
180 Generation Stage:  10 3 Weight Activation<br>10 ms 144108 4TFLOPS Arith. Inten. (W4A16= 4,  ) Arith. Inten. >= 16 Context stage:   5 1010 2 134 79x 271 1700x<br>Context (200 tokens) 72<br>Generation (20 tokens) 36 Arith. Inten. = 1Generation Stage: , 1TFLOPS (W16A16) 1 1.7<br>0 10 -1 0.2<br>310 ms 0 75 150 225 300<br>Arithmetic Intensity (FLOPs/Byte) 10 -2 Attention FFN<br>(a) Generation stage is slower (b) Generation stage is bounded by memory bandwidth (c) Weight loading is more expensive<br>Peak TFLOPS<br>Memory footprint (MB)<br><!-- End of picture text -->

**Figure 3.** Bottleneck analysis for Llama-2-7B on NVIDIA RTX 4090. **Left** : In on-device LLM applications, generation stage is much slower than the context stage. **Middle** : The generation stage is memory bound and has low arithmetic intensity. W4A16 quantization can effectively improve the arithmetic intensity by 4 _×_ . **Right** : The amount of weight access is orders of magnitude larger than the amount of activation access. Thus, weight-only quantization is more effective for on-device LLMs.

Formally, we want to optimize the following objective:

<!-- Start of picture text -->
s ∗ = arg min L ( s )<br>s (4)<br>L ( s ) =  ∥Q ( W  ·  diag( s ))(diag( s ) − 1 ·  X )  − WX ∥<br><!-- End of picture text -->

---
## QUESTION arch-005  [A / hidden_target]
**Q:** Which layer-normalization placement, with the norm sitting inside the residual branch, does Kimi's Attention Residuals paper blame for diluting layer contributions as depth grows, and which training-schedule stage did Xiong et al. show can be dropped with it?

**Reference answer:** The placement is Pre-LN (PreNorm). Xiong et al. showed the learning-rate warm-up stage can be removed for Pre-LN Transformers.

**Required facts (accepted phrases):**
- fact 0: placement is Pre-LN / PreNorm  | accept: ['pre-ln', 'prenorm', 'pre-norm', 'pre-layer normalization', 'pre-layer norm'] | chunks: ['kimi_2026_attnres::s03::c00']
- fact 1: learning-rate warm-up can be removed  | accept: ['warm-up', 'warmup', 'warm up'] | chunks: ['xiong_2020_preln::s01::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [kimi_2026_attnres::s03::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **1 Introduction**

Standard residual connections [12] are the _de facto_ building block of modern LLMs [35, 51, 9]. The update **_h_** _l_ = **_h_** _l−_ 1 + _fl−_ 1( **_h_** _l−_ 1) is widely understood as a _gradient highway_ that lets gradients bypass transformations via identity mappings, enabling stable training at depth. Yet residuals also play a second role that has received less attention. Unrolling the recurrence shows that every layer receives the same uniformly-weighted sum of all prior layer outputs; residuals define how information aggregates across depth. Unlike sequence mixing and expert routing, which now employ learnable input-dependent weighting [53, 20, 9], this depth-wise aggregation remains governed by fixed unit weights, with no mechanism to selectively emphasize or suppress individual layer contributions.

In practice, PreNorm [60] has become the dominant paradigm, yet its unweighted accumulation causes hidden-state magnitudes to grow as _O_ ( _L_ ) with depth, progressively diluting each layer’s relative contribution [27]. Early-layer information is buried and cannot be selectively retrieved; empirically, a significant fraction of layers can be pruned with minimal loss [11]. Recent efforts such as scaled residual paths [54] and multi-stream recurrences [72] remain bound to the additive recurrence, while methods that do introduce cross-layer access [36, 56] are difficult to scale. The situation parallels the challenges that recurrent neural networks (RNNs) faced over the sequence dimension before attention mechanism provided an alternative.

### GOLD CHUNK [xiong_2020_preln::s01::c00]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **1. Introduction**

The Transformer is widely used in natural language processing tasks. To train a Transformer however, one usually needs a carefully designed learning rate warm-up stage, which is shown to be crucial to the final performance but will slow down the optimization and bring more hyperparameter tunings. In this paper, we first study theoretically why the learning rate warm-up stage is essential and show that the location of layer normalization matters. Specifically, we prove with mean field theory that at initialization, for the original-designed Post-LN Transformer, which places the layer normalization between the residual blocks, the expected gradients of the parameters near the output layer are large. Therefore, using a large learning rate on those gradients makes the training unstable. The warm-up stage is practically helpful for avoiding this problem. On the other hand, our theory also shows that if the layer normalization is put inside the residual blocks (recently proposed as Pre-LN Transformer), the gradients are well-behaved at initialization. This motivates us to remove the warm-up stage for the training of Pre-LN Transformers. We show in our experiments that Pre-LN Transformers without the warm-up stage can reach comparable results with baselines while requiring significantly less training time and hyper-parameter tuning on a wide range of applications.

---
## QUESTION arch-077  [B / single_fact]
**Q:** For how many steps is the lightning indexer trained in DSA's dense warm-up stage?

**Reference answer:** The indexer is trained for 1000 steps (16 sequences of 128K tokens per step, 2.1B tokens total).

**Required facts (accepted phrases):**
- fact 0: 1000 steps  | accept: ['1000', '1,000'] | chunks: ['deepseek_2025_v32_dsa::s04::c01']

**Drafter notes:** Single chunk.

### GOLD CHUNK [deepseek_2025_v32_dsa::s04::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **_2.1.1. Continued Pre-Training_**

**Dense Warm-up Stage.** We first use a short warm-up stage to initialize the lightning indexer. In this stage, we keep dense attention and freeze all model parameters except for the lightning indexer. To align the indexer outputs with the main attention distribution, for the _𝑡_ -th query token, we first aggregate the main attention scores by summing across all attention heads. This sum is then L1-normalized along the sequence dimension to produce a target distribution _𝑝𝑡_ ,: ∈ **R**<sup>_𝑡_</sup> . Based on _𝑝𝑡_ ,:, we set a KL-divergence loss as the training objective of the indexer:

<!-- Start of picture text -->
L 𝐼 = ∑︁ D KL � 𝑝𝑡 ,: �� Softmax� 𝐼𝑡 ,:��. (3)<br>𝑡<br><!-- End of picture text -->

For warm-up, we use a learning rate of 10<sup>−3</sup> . We train the indexer for only 1000 steps, with each step consisting of 16 sequences of 128K tokens, resulting in a total of 2.1B tokens.

**Sparse Training Stage.** Following indexer warm-up, we introduce the fine-grained token selection mechanism and optimize all model parameters to adapt the model to the sparse pattern of DSA. In this stage, we also keep aligning the indexer outputs to the main attention distribution, but considering only the selected token set S _𝑡_ = � _𝑠_ �� _𝐼𝑡_ , _𝑠_ ∈ Top-k� _𝐼𝑡_ ,:��:

<!-- Start of picture text -->
L 𝐼 = ∑︁ D KL � 𝑝𝑡 ,S 𝑡 �� Softmax� 𝐼𝑡 ,S 𝑡 ��. (4)<br>𝑡<br><!-- End of picture text -->

---
## QUESTION infra-009  [A / hidden_target]
**Q:** The Blackwell paper recaps that a Hopper kernel adapted FlashAttention to H100 with warp specialization and FP8 support. Which kernel is that, and which instruction lets the MMA warps on Hopper claim more registers from the data-moving warps?

**Reference answer:** FlashAttention-3. The setmaxnreg instruction dynamically reallocates registers between warpgroups.

**Required facts (accepted phrases):**
- fact 0: Kernel is FlashAttention-3  | accept: ['flashattention-3', 'flashattention 3', 'fa3', 'fa-3'] | chunks: ['shah_2026_flashattention4::s02::c01']
- fact 1: Instruction is setmaxnreg  | accept: ['setmaxnreg', 'setmaxnreg instruction', 'setmaxnreg ptx'] | chunks: ['shah_2024_flashattention3::s04::c01']

**Drafter notes:** Name via fa4 s02c01; setmaxnreg only in fa3 s04c01.

### GOLD CHUNK [shah_2026_flashattention4::s02::c01]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **1 Introduction**

novel tiling and kernel fusion. Dao [5] restructured this as FlashAttention-2 to parallelize over the sequence length dimension, improving GPU occupancy. Shah et al. [23] further adapted the algorithm for Hopper GPUs as FlashAttention-3, exploiting asynchronous execution through warp specialization and incorporating FP8 support. Recent work has also explored low-precision attention: SageAttention [13] achieves speedups through INT8 quantization, SageAttention2 [12] extends this with INT4/FP8 quantization, and SageAttention3 [14] demonstrates FP4 quantization on Blackwell consumer GPUs. However, these approaches primarily target consumer GPUs, while most AI compute is deployed on datacenter GPUs. Meanwhile, FlashAttention-3 primarily targets the NVIDIA Hopper H100 architecture, while the AI industry has rapidly transitioned to deploying Blackwell-based datacenter systems [19] such as the B200 and GB200, which represent a new generation of GPUs with fundamentally different performance characteristics.

### GOLD CHUNK [shah_2024_flashattention3::s04::c01]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **2 Background: Multi-Head Attention and GPU Characteristics** > **2.2 GPU hardware characteristics and execution model**

**Asynchrony and warp-specialization:** GPUs are throughput processors that rely on concurrency and asynchrony to hide memory and execution latencies. For async memory copy between GMEM and SMEM, Hopper has the Tensor Memory Accelerator (TMA) as a dedicated hardware unit [38, §7.29]. Furthermore, unlike prior architectures such as Ampere, the Tensor Core of Hopper, exposed via the warpgroup-wide WGMMA instruction [40, §9.7.14], is also asynchronous and can source its inputs directly from shared memory.

> 4Luo et al. [34] reports shared memory bandwidth of 128 bytes per clock cycle per SM, and we multiply that by 132 SMs and the boost clock of 1830 MHz.

3

Hardware support for asynchrony allows for warp-specialized kernels, where the warps of a CTA are divided into producer or consumer roles that only ever issue either data movement or computation. Generically, this improves the compiler’s ability to generate optimal instruction schedules [4]. In addition, Hopper supports the dynamic reallocation of registers between warpgroups via `setmaxnreg` [40, §9.7.17.1], so those warps doing MMAs can obtain a larger share of RMEM than those just issuing TMA (for which only a single thread is needed).

**Low-precision number formats:** Modern GPUs have specialized hardware units for accelerating low-precision computation. For example, the WGMMA instruction can target the FP8 Tensor Cores on Hopper to deliver 2x the throughput per SM when compared to FP16 or BF16.

---
## QUESTION arch-048  [A / named_chain]
**Q:** For how many steps does Gemma 3 fine-tune its quantization-aware checkpoints, and besides the indexer QK path, which V4 weights receive FP4 quantization-aware training?

**Reference answer:** Gemma 3 runs QAT for typically 5,000 steps. DeepSeek-V4 applies FP4 QAT to the MoE expert weights.

**Required facts (accepted phrases):**
- fact 0: QAT runs about 5,000 steps  | accept: ['5000', '5,000'] | chunks: ['gemma_2025_gemma3::s06::c00']
- fact 1: V4 FP4 QAT on MoE expert weights  | accept: ['expert weights', 'moe expert weights', 'moe experts'] | chunks: ['deepseek_2026_v4::s03::c03']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [gemma_2025_gemma3::s06::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **2. Model Architecture** > **2.3. Quantization Aware Training**

Along with the raw checkpoints, we also provide quantized versions of our models in different standard formats. These versions are obtained by finetuning each model for a small number of steps, typically 5,000, using Quantization Aware Training (QAT) (Jacob et al., 2018). We use probabilities from the non-quantized checkpoint as targets, and adapt the data to match the pretraining and post-training distributions. Based on the most popular open source quantization inference engines (e.g. llama.cpp), we focus on three weight representations: per-channel int4, per-block int4, and switched fp8. In Table 3, we report the memory filled by raw and quantized models for each weight representation with and without a KV-cache for a sequence of 32k tokens.

### GOLD CHUNK [deepseek_2026_v4::s03::c03]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

To enable efficient training and inference for DeepSeek-V4 series as well as productive development, we introduce several infrastructure optimizations. First, we design and implement a single fused kernel for MoE modules that fully overlaps computation, communication, and memory access. Second, we employ TileLang (Wang et al., 2026), a Domain-Specific Language (DSL) to balance development productivity and runtime efficiency. Third, we provide efficient batch-invariant and deterministic kernel libraries to ensure bitwise reproducibility across training and inference. Fourth, for the training framework, we extend the autograd framework with tensor-level checkpointing for fine-grained recomputation control; and we enhance training efficiency with a hybrid ZeRO strategy for the Muon optimizer, cost-effective _m_ HC implementations via recomputation and fused kernels, and two-stage contextual parallelism to manage compressed attention. Fifth, for the inference framework, we design a heterogeneous KV cache structure with on-disk storage strategies to enable efficient shared-prefix reuse. In addition, during the post-training stage, we incorporate FP4 quantization-aware training for MoE expert weights and the indexer QK path to reduce memory and computation.

4

---
## QUESTION cross-031  [A / named_chain]
**Q:** How did NTK-aware interpolation try to fix Position Interpolation's problem, in terms of which RoPE frequencies get scaled less, and what rotary base does Gemma 3 use on its global layers?

**Reference answer:** NTK-aware interpolation spreads the interpolation pressure by scaling high frequencies less and low frequencies more (via a change of base). Gemma 3 uses a RoPE base of 1M on global attention layers.

**Required facts (accepted phrases):**
- fact 0: High frequencies are scaled less  | accept: ['high frequencies less', 'scaling high frequencies less', 'high frequency', 'high frequencies'] | chunks: ['peng_2023_yarn::s06::c00']
- fact 1: Gemma 3 global base is 1M  | accept: ['1m', '1 million', '1,000,000'] | chunks: ['gemma_2025_gemma3::s03::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [peng_2023_yarn::s06::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.1 LOSS OF HIGH FREQUENCY INFORMATION - "NTK-AWARE" INTERPOLATION

If we look at rotary position embeddings (RoPE) only from an information encoding perspective, it was shown in (Tancik et al., 2020), using Neural Tangent Kernel (NTK) theory, that deep neural networks have trouble learning high frequency information if the input dimension is low and the corresponding embeddings lack high frequency components. Here we can see the similarities: a token’s positional information is one-dimensional, and RoPE expands it to an n-dimensional complex vector embedding. RoPE closely resembles Fourier Features (Tancik et al., 2020) in many aspects, as it is possible to define RoPE as a special 1D case of a Fourier Feature.

In the case of Positional Interpolation (PI), as we strech all dimensions equally by a factor _s_ , it removes the high frequency components of RoPE. This degradation is worsened as the scaling factor _s_ grows, and at some point, the network will not be able to recover. Previous fine-tunes (kaiokendev, 2023) (Chen et al., 2023) (Together.ai, 2023) (Quesnelle et al., 2023) using PI were only able to achieve a scaling factor of roughly _s_ = 8 before the LLM’s outputs starts to degrade, even after fine-tuning.

In order to alleviate this issue, the "NTK-aware" interpolation was developed in (bloc97, 2023a). Instead of scaling every dimension of RoPE equally by a factor _s_ , we spread out the interpolation pressure across multiple dimensions by scaling high frequencies less and low frequencies more. One can obtain such a transformation in many ways, but the simplest would be to perform a base change on the value of _θ_ . The details are described in the Appendix A.2 and the method has seen some open-source adoptions<sup>*</sup> .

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
## QUESTION cross-034  [A / named_chain]
**Q:** How did RoPE change the way position is encoded compared with the original Transformer's sinusoidal encodings, and what does YaRN say RoPE models cannot do beyond their trained length?

**Reference answer:** RoPE encodes absolute position with a rotation matrix so that attention depends on relative position, instead of adding sinusoidal vectors to the embeddings. YaRN says RoPE models fail to generalize past the trained sequence length.

**Required facts (accepted phrases):**
- fact 0: RoPE multiplies by a rotation instead of adding position vectors  | accept: ['rotation matrix', 'rotation', 'rotating', 'rotate', 'multiplying'] | chunks: ['su_2021_rope::s01::c00', 'su_2021_rope::s04::c00']
- fact 1: RoPE models fail to generalize past training length  | accept: ['fail to generalize', 'not generalize', 'cannot generalize', 'generalize past', 'do not generalize'] | chunks: ['peng_2023_yarn::s00::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [su_2021_rope::s01::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **ABSTRACT**

Position encoding recently has shown effective in the transformer architecture. It enables valuable supervision for dependency modeling between elements at different positions of the sequence. In this paper, we first investigate various methods to integrate positional information into the learning process of transformer-based language models. Then, we propose a novel method named Rotary Position Embedding(RoPE) to effectively leverage the positional information. Specifically, the proposed RoPE encodes the absolute position with a rotation matrix and meanwhile incorporates the explicit relative position dependency in self-attention formulation. Notably, RoPE enables valuable properties, including the flexibility of sequence length, decaying inter-token dependency with increasing relative distances, and the capability of equipping the linear self-attention with relative position encoding. Finally, we evaluate the enhanced transformer with rotary position embedding, also called RoFormer, on various long text classification benchmark datasets. Our experiments show that it consistently overcomes its alternatives. Furthermore, we provide a theoretical analysis to explain some experimental results. RoFormer is already integrated into Huggingface: `https://huggingface.co/docs/transformers/model_doc/roformer` .

**_Keywords_** Pre-trained Language Models _·_ Position Information Encoding _·_ Pre-training _·_ Natural Language Processing.

### GOLD CHUNK [su_2021_rope::s04::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **2 Background and Related Work** > **2.2 Absolute position embedding**

A typical choice of Equation (1) is

<!-- Start of picture text -->
ft : t∈{q,k,v} ( x i, i ) :=  W  t : t∈{q,k,v} ( x i  +  p i ) , (3)<br><!-- End of picture text -->

where **_p_** _i ∈_ R<sup>_d_</sup> is a d-dimensional vector depending of the position of token **_x_** _i_ . Previous work Devlin et al. [2019], Lan et al. [2020], Clark et al. [2020], Radford et al. [2019], Radford and Narasimhan [2018] introduced the use of a set of trainable vectors **_p_** _i ∈{_ **_p_** _t}_<sup>_L_</sup> _t_ =1<sup>, where</sup><sup>_L_is the maximum sequence length.The authors of Vaswani et al. [2017] have</sup> proposed to generate **_p_** _i_ using the sinusoidal function.

<!-- Start of picture text -->
= sin( k/ 10000 2 t/d )<br>(4)<br>� pp i,i, 22 tt +1 = cos( k/ 10000 2 t/d )<br><!-- End of picture text -->

in which **_p_** _i,_ 2 _t_ is the 2 _t_<sup>_th_</sup> element of the d-dimensional vector **_p_** _i_ . In the next section, we show that our proposed RoPE is related to this intuition from the sinusoidal function perspective. However, instead of directly adding the position to the context representation, RoPE proposes to incorporate the relative position information by multiplying with the sinusoidal functions.

### GOLD CHUNK [peng_2023_yarn::s00::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS

**Bowen Peng**<sup>**†**1</sup> **Jeffrey Quesnelle**<sup>**†**1</sup> **Honglu Fan**<sup>23</sup> **Enrico Shippole** 1Nous Research 2EleutherAI 3University of Geneva

ABSTRACT

Rotary Position Embeddings (RoPE) have been shown to effectively encode positional information in transformer-based language models. However, these models fail to generalize past the sequence length they were trained on. We present YaRN (Yet another RoPE extensioN method), a compute-efficient method to extend the context window of such models, requiring 10x less tokens and 2.5x less training steps than previous methods. Using YaRN, we show that LLaMA models can effectively utilize and extrapolate to context lengths much longer than their original pre-training would allow, while also surpassing previous the state-of-the-art at context window extension. In addition, we demonstrate that YaRN exhibits the capability to extrapolate beyond the limited context of a fine-tuning dataset. Code is available at https://github.com/jquesnelle/yarn.

---
## QUESTION arch-066  [A / named_chain]
**Q:** Over how many previous positions did Shazeer's local multi-query variant restrict decoder self-attention, and what span do Gemma 3's local layers use?

**Reference answer:** Shazeer's local models attend to the current position and the previous 31 positions. Gemma 3's local layers span 1024 tokens.

**Required facts (accepted phrases):**
- fact 0: previous 31 positions  | accept: ['31', '31 positions'] | chunks: ['shazeer_2019_mqa::s12::c00']
- fact 1: Gemma local span 1024  | accept: ['1024', '1,024'] | chunks: ['gemma_2025_gemma3::s02::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [shazeer_2019_mqa::s12::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.1 Experimental Setup**

Following [Vaswani et al., 2017], we evaluate on the WMT 2014 English-German translation task. As a baseline, we use an encoder-decoder Transformer model with 6 layers, using _dmodel_ = 1024 _dff_ = 4096, _h_ = 8, _dk_ = _dv_ = 128, learned positional embeddings, and weight-sharing between the token-embedding and output layers. The baseline model and all variations have 211 million parameters. All models were trained for 100,000 steps ( 20 epochs). Each training batch consisted of 128 examples, each of which consisted of a 256-token input sequence and a 256-token target sequence (multiple training sentences were concatenated together to reach this length). Models were trained on a 32-core TPUv3 cluster, with each model taking about 2 hours to train. We used an implementation from the tensor2tensor and mesh-tensorflow libraries.

6

The configurations used can be found at [to be added before publication] , including details about learning rates, dropout, label smoothing, etc.

In our "multi-query" model, we replace all of the attention layers in the model to multi-query attention. This includes the encoder-self-attention, decoder-self-attention and encoder-decoder-attention layers. We widen the feed-forward hidden layers from 4096 to 5440 to make the total parameter-count equal to that of the baseline.

To demonstrate that local-attention and multi-query attention are orthogonal, we also trained "local" versions of the baseline and multi-query models, where the decoder-self-attention layers (but not the other attention layers) restrict attention to the current position and the previous 31 positions.

### GOLD CHUNK [gemma_2025_gemma3::s02::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **1. Introduction**

We present the newest version of Gemma open language models (Gemma Team, 2024a), codesigned with the family of Gemini frontier models (Gemini Team, 2023). This new version comes in sizes comparable to Gemma 2 (Gemma Team, 2024b), with the addition of a 1B model. These models are designed to run on standard consumer-grade hardware such as phones, laptops, and high-end GPUs. This version comes with several new abilities to the Gemma family; namely, multimodality, long context, and multilinguality, while preserving or surpassing the performance of prior versions.

In terms of multimodality, most Gemma 3 models are compatible with a tailored version of the SigLIP vision encoder (Zhai et al., 2023). The language models treat images as a sequence of soft tokens encoded by SigLIP. We reduce the inference cost of image processing by condensing the vision embeddings into a fixed size of 256 vectors. The encoder works at a fixed resolution and we take inspiration from LLaVA (Liu et al., 2024) to enable flexible resolutions with a Pan and Scan (P&S) method.

The second main architectural improvement is an increase in context size to 128K tokens, without reducing performance. A challenge with long context is the memory explosion of the KV cache during inference. To reduce this issue, we interleave multiple local layers between each global

layer, and assign a smaller span of only 1024 tokens to the local layers. Therefore, only the global layers attend to long context, and we have 1 global for every 5 local layers.

---
## QUESTION infra-054  [B / single_fact]
**Q:** Which optimization algorithm does Chinchilla use to minimize the Huber loss when fitting its parametric loss?

**Reference answer:** L-BFGS.

**Required facts (accepted phrases):**
- fact 0: L-BFGS  | accept: ['l-bfgs', 'lbfgs', 'l bfgs'] | chunks: ['hoffmann_2022_chinchilla::s06::c00']

**Drafter notes:** single chunk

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
## QUESTION cross-050  [A / hidden_target]
**Q:** Which DeepSeek model family combines compressed sparse attention with heavily compressed attention for one-million-token contexts, and which draft-and-verify inference technique does its retained multi-token prediction objective make possible? Name the model family and the technique.

**Reference answer:** The DeepSeek-V4 series uses CSA and HCA; its retained multi-token prediction objective supports speculative decoding.

**Required facts (accepted phrases):**
- fact 0: Model family is DeepSeek-V4  | accept: ['deepseek-v4', 'deepseek v4', 'v4'] | chunks: ['deepseek_2026_v4::s03::c02']
- fact 1: Technique is speculative decoding  | accept: ['speculative decoding', 'speculative sampling'] | chunks: ['deepseek_2024_v3::s04::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2026_v4::s03::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

Compared with the DeepSeek-V3 architecture (DeepSeek-AI, 2024), DeepSeek-V4 series retain the DeepSeekMoE framework (Dai et al., 2024) and Multi-Token Prediction (MTP) strategy, while introducing several key innovations in architecture and optimization. To enhance longcontext efficiency, we design a hybrid attention mechanism combining Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA). CSA compresses the KV caches along the sequence dimension and then performs DeepSeek Sparse Attention (DSA) (DeepSeekAI, 2025), whereas HCA applies more aggressive compression to the KV caches but keeps dense attention. To strengthen modeling capability, we incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) that upgrade conventional residual connections. Additionally, we introduce the Muon (Jordan et al., 2024; Liu et al., 2025) optimizer to the training of DeepSeek-V4 series, leading to faster convergence and improved training stability.

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

---
## QUESTION infra-021  [A / distant_connection]
**Q:** Both AWQ and FlashAttention-3 must cope with outliers when lowering precision. Why does AWQ stop scaling up salient channels at a moderate factor, and which two techniques does FlashAttention-3 apply for FP8 attention?

**Reference answer:** AWQ stops at s=2 because larger scales inflate the quantization error of the non-salient channels. FlashAttention-3 uses block quantization and incoherent processing to reduce FP8 error.

**Required facts (accepted phrases):**
- fact 0: Larger scale raises error of non-salient channels  | accept: ['non-salient', 'nonsalient', 'non salient'] | chunks: ['lin_2023_awq::s08::c01']
- fact 1: FlashAttention-3 uses incoherent processing  | accept: ['incoherent processing', 'incoherent', 'incoherent processing technique'] | chunks: ['shah_2024_flashattention3::s02::c03']
- fact 2: FlashAttention-3 uses block quantization  | accept: ['block quantization', 'block-wise quantization', 'blockwise quantization'] | chunks: ['shah_2024_flashattention3::s02::c03']

**Drafter notes:** AWQ reasoning in awq s08c01; FP8 techniques in fa3 s02c03.

### GOLD CHUNK [lin_2023_awq::s08::c01]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **3 AWQ: ACTIVATION-AWARE WEIGHT QUANTIZATION** > function is defined as:

To verify the idea, we multiply the 1% salient channels with _s >_ 1 for the OPT-6.7B model, and measure the change in ∆ for each group in Table 2. We find that scaling up the salient channels is quite effective: the perplexity improves from 23.54 for _s_ = 1 (simply RTN) to 11.92 for _s_ = 2. As _s_ goes larger, the percentage of changed ∆ generally gets larger, but the percentage is still quite small for _s <_ 2 (less than 5%); the relative error for the salient channels continues to go smaller as _s_ increases. Nonetheless, the best PPL actually appears at _s_ = 2. This is because if we use a very large _s_ , it will increase the relative error for the _nonsalient_ channels when ∆ increases (the error of non-salient channels will be amplified by<sup><u>∆</u></sup> ∆ _′_<sup>,andtheratioislarger</sup> than 1 for 21.2% of the channels under _s_ = 4), which can damage the model’s overall accuracy. Therefore, we need to also consider the error from non-salient channels when protecting salient ones.

**Searching to scale.** To consider both salient and nonsalient weights, we choose to automatically search for an optimal (per input channel) scaling factor that minimizes the output difference after quantization for a certain layer.

**AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration**

### GOLD CHUNK [shah_2024_flashattention3::s02::c03]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **1 Introduction**

2. **Hiding softmax under asynchronous block-wise GEMMs:** We overlap the comparatively low-throughput non-GEMM operations involved in softmax, such as floating point multiply-add and exponential, with the asynchronous WGMMA instructions for GEMM. As part of this, we rework the FlashAttention-2 algorithm to circumvent certain sequential dependencies between softmax and the GEMMs. For example, in the 2-stage version of our algorithm, while softmax executes on one block of the scores matrix, WGMMA executes in the asynchronous proxy to compute the next block.

3. **Hardware-accelerated low-precision GEMM:** We adapt the forward pass algorithm to allow for targeting the FP8 Tensor Cores for GEMM, nearly doubling the measured TFLOPs/s. This requires bridging the different layout conformance requirements of WGMMA in terms of how blocks of FP32 accumulator and FP8 operand matrices are assumed to be laid out in memory. We use the techniques of block quantization and incoherent processing to mitigate the loss of accuracy that results from moving to FP8 precision.

---
## QUESTION neg-021  [C / missing_fact]
**Q:** How many optimizer steps does DPO use to linearly warm up the learning rate from zero in its default training setup?

**Reference answer:** The indexed text covers DPO but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for RMSprop, 150 steps, 1e-6: no hits. Detail only in the DPO appendix.

---
## QUESTION neg-039  [C / missing_fact]
**Q:** What validation loss does Full AttnRes reach in the 16-layer block-size ablation of Attention Residuals?

**Reference answer:** The indexed text covers AttnRes but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for 1.737, block size, ablation figure: no hits for this value.

---
## QUESTION neg-040  [C / missing_fact]
**Q:** What BLEU score does RoFormer reach on WMT 2014 English-to-German translation?

**Reference answer:** The indexed text covers RoPE but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for WMT, 27.5, BLEU table for RoFormer: no hits.

---
## QUESTION infra-001  [A / hidden_target]
**Q:** Earlier LLM serving systems used only about 20-38% of their KV-cache memory for real token states. Which OS-inspired attention technique fixed that, and in the radix-tree prefix cache built by the SGLang authors, under what condition may a node be evicted?

**Reference answer:** The fix is PagedAttention (paged KV blocks, as in vLLM). In SGLang's radix tree a node can be evicted only when its reference counter is zero, meaning no running request uses it.

**Required facts (accepted phrases):**
- fact 0: Identifies PagedAttention  | accept: ['pagedattention', 'paged attention', 'paging'] | chunks: ['kwon_2023_pagedattention::s02::c03', 'kwon_2023_pagedattention::s02::c04']
- fact 1: Node evictable when reference counter is zero  | accept: ['counter is zero', 'counter of zero', 'count of zero', 'counter reaches zero', 'no running requests', 'zero references'] | chunks: ['zheng_2023_sglang::s04::c02']

**Drafter notes:** Name only in kwon s02c04 (and s02c03 gives 20.4-38.2%); eviction rule only in sglang s04c02.

### GOLD CHUNK [kwon_2023_pagedattention::s02::c03]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

First, the existing systems [31, 60] suffer from internal and external memory fragmentation. To store the KV cache of a request in contiguous space, they _pre-allocate_ a contiguous chunk of memory with the request’s maximum length (e.g., 2048 tokens). This can result in severe internal fragmentation, since the request’s actual length can be much shorter than its maximum length (e.g., Fig. 11). Moreover, even if the actual length is known a priori, the pre-allocation is still inefficient: As the entire chunk is reserved during the request’s lifetime, other shorter requests cannot utilize any part of the chunk that is currently unused. Besides, external memory fragmentation can also be significant, since the preallocated size can be different for each request. Indeed, our profiling results in Fig. 2 show that only 20.4% - 38.2% of the KV cache memory is used to store the actual token states in the existing systems.

Second, the existing systems cannot exploit the opportunities for memory sharing. LLM services often use advanced

decoding algorithms, such as parallel sampling and beam search, that generate multiple outputs per request. In these scenarios, the request consists of multiple sequences that can partially share their KV cache. However, memory sharing is not possible in the existing systems because the KV cache of the sequences is stored in separate contiguous spaces.

### GOLD CHUNK [kwon_2023_pagedattention::s02::c04]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

To address the above limitations, we propose _PagedAttention_ , an attention algorithm inspired by the operating system’s (OS) solution to memory fragmentation and sharing: _virtual memory with paging_ . PagedAttention divides the request’s KV cache into blocks, each of which can contain the attention keys and values of a fixed number of tokens. In PagedAttention, the blocks for the KV cache are not necessarily stored in contiguous space. Therefore, we can manage the KV cache in a more flexible way as in OS’s virtual memory: one can think of blocks as pages, tokens as bytes, and requests as processes. This design alleviates internal fragmentation by using relatively small blocks and allocating them on demand. Moreover, it eliminates external fragmentation as all blocks have the same size. Finally, it enables memory sharing at the granularity of a block, across the different sequences associated with the same request or even across the different requests.

In this work, we build _vLLM_ , a high-throughput distributed LLM serving engine on top of PagedAttention that achieves near-zero waste in KV cache memory. vLLM uses block-level memory management and preemptive request scheduling that are co-designed with PagedAttention. vLLM supports popular LLMs such as GPT [5], OPT [62], and LLaMA [52] with varying sizes, including the ones exceeding the memory capacity of a single GPU. Our evaluations on various models and workloads show that vLLM improves the LLM serving throughput by 2-4× compared to the state-of-the-art systems [31, 60], without affecting the model accuracy at all. The improvements are more pronounced with longer sequences, larger models, and more complex decoding algorithms (§4.3). In summary, we make the following contributions:

### GOLD CHUNK [zheng_2023_sglang::s04::c02]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **3 Efficient KV Cache Reuse with RadixAttention**

In the continuous batching setting, we cannot evict nodes used by the currently running batch. Therefore, each node maintains a reference counter indicating how many running requests are using it. A node is evictable if its reference counter is zero. Note that we do not preallocate a fixed-size memory pool as a cache. Instead, we let the cached tokens and the currently running requests share the same memory pool. Therefore, the system dynamically allocates memory for cache and running requests. When enough waiting requests run, the system will evict all cached tokens in favor of a larger batch size. Fig. 3 shows how the radix tree is maintained for several incoming requests. The

4

---
## QUESTION cross-032  [A / named_chain]
**Q:** How does PagedAttention cut KV-cache waste in vLLM, and how does DeepSeek-V2's Multi-head Latent Attention cut KV cache differently? Name the unit each one operates on.

**Reference answer:** PagedAttention divides each request's KV cache into fixed-size blocks that need not be contiguous, avoiding fragmentation. MLA jointly compresses keys and values into a low-rank latent vector so only that latent is cached.

**Required facts (accepted phrases):**
- fact 0: PagedAttention stores KV in non-contiguous blocks  | accept: ['blocks', 'block', 'pages', 'paged'] | chunks: ['kwon_2023_pagedattention::s02::c04']
- fact 1: MLA caches a compressed latent vector  | accept: ['low-rank', 'low rank', 'joint compression', 'compress', 'compressed', 'compression'] | chunks: ['deepseek_2024_v2::s06::c00', 'deepseek_2024_v2::s07::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [kwon_2023_pagedattention::s02::c04]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

To address the above limitations, we propose _PagedAttention_ , an attention algorithm inspired by the operating system’s (OS) solution to memory fragmentation and sharing: _virtual memory with paging_ . PagedAttention divides the request’s KV cache into blocks, each of which can contain the attention keys and values of a fixed number of tokens. In PagedAttention, the blocks for the KV cache are not necessarily stored in contiguous space. Therefore, we can manage the KV cache in a more flexible way as in OS’s virtual memory: one can think of blocks as pages, tokens as bytes, and requests as processes. This design alleviates internal fragmentation by using relatively small blocks and allocating them on demand. Moreover, it eliminates external fragmentation as all blocks have the same size. Finally, it enables memory sharing at the granularity of a block, across the different sequences associated with the same request or even across the different requests.

In this work, we build _vLLM_ , a high-throughput distributed LLM serving engine on top of PagedAttention that achieves near-zero waste in KV cache memory. vLLM uses block-level memory management and preemptive request scheduling that are co-designed with PagedAttention. vLLM supports popular LLMs such as GPT [5], OPT [62], and LLaMA [52] with varying sizes, including the ones exceeding the memory capacity of a single GPU. Our evaluations on various models and workloads show that vLLM improves the LLM serving throughput by 2-4× compared to the state-of-the-art systems [31, 60], without affecting the model accuracy at all. The improvements are more pronounced with longer sequences, larger models, and more complex decoding algorithms (§4.3). In summary, we make the following contributions:

### GOLD CHUNK [deepseek_2024_v2::s06::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **_2.1.1. Preliminaries: Standard Multi-Head Attention_**

We first introduce the standard MHA mechanism as background. Let _𝑑_ be the embedding dimension, _𝑛ℎ_ be the number of attention heads, _𝑑ℎ_ be the dimension per head, and **h** _𝑡_ ∈ **R**<sup>_𝑑_</sup> be the attention input of the _𝑡_ -th token at an attention layer. Standard MHA first produces **q** _𝑡_ , **k** _𝑡_ , **v** _𝑡_ ∈ **R**<sup>_𝑑ℎ𝑛ℎ_</sup> through three matrices _𝑊_<sup>_𝑄_</sup> , _𝑊_<sup>_𝐾_</sup> , _𝑊_<sup>_𝑉_</sup> ∈ **R**<sup>_𝑑ℎ𝑛ℎ_×</sup><sup>_𝑑_</sup> , respectively:

<!-- Start of picture text -->
q 𝑡 =  𝑊 𝑄 h 𝑡 , (1)<br><!-- End of picture text -->

<!-- Start of picture text -->
k 𝑡 =  𝑊 𝐾 h 𝑡 , (2)<br><!-- End of picture text -->

<!-- Start of picture text -->
v 𝑡 =  𝑊 𝑉 h 𝑡 , (3)<br><!-- End of picture text -->

6

<!-- Start of picture text -->
Cached During Inference<br>Multi-Head Attention (MHA) Grouped-Query Attention (GQA) Multi-Query Attention (MQA) Multi-Head Latent Attention (MLA)<br>projection<br><!-- End of picture text -->

<!-- Start of picture text -->
Values<br>Keys<br>Queries<br><!-- End of picture text -->

<!-- Start of picture text -->
projection<br>Compressed<br>Latent KV<br><!-- End of picture text -->

Figure 3 | Simplified illustration of Multi-Head Attention (MHA), Grouped-Query Attention (GQA), Multi-Query Attention (MQA), and Multi-head Latent Attention (MLA). Through jointly compressing the keys and values into a latent vector, MLA significantly reduces the KV cache during inference.

Then, **q** _𝑡_ , **k** _𝑡_ , **v** _𝑡_ will be sliced into _𝑛ℎ_ heads for the multi-head attention computation:

<!-- Start of picture text -->
[ q 𝑡 ,1; q 𝑡 ,2; ...;  q 𝑡 , 𝑛ℎ ] =  q 𝑡 , (4)<br><!-- End of picture text -->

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
## QUESTION cross-046  [A / distant_connection]
**Q:** In the architecture search of Bian et al., what must the grouped-query attention group count be with respect to the number of attention heads, and which group setting makes GQA equivalent to ordinary multi-head attention?

**Reference answer:** The GQA group count must be a (prime) factor of the number of attention heads. Setting the number of groups equal to the number of heads (GQA-H) recovers multi-head attention.

**Required facts (accepted phrases):**
- fact 0: Group count is a factor of the head count  | accept: ['factor', 'divisor', 'divides'] | chunks: ['bian_2025_arch_scaling::s08::c00']
- fact 1: Groups equal to number of heads gives MHA  | accept: ['gqa-h', 'groups equal', 'one group per head', 'h groups'] | chunks: ['ainslie_2023_gqa::s04::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [bian_2025_arch_scaling::s08::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.4 SEARCHING FOR INFERENCE-EFFICIENT ACCURATE MODELS

With the conditional scaling law, we can identify architectures that are both inference-efficient and accurate by solving the following optimization problem: given _N_ , _D_ , and a set of architectural choices _P_ ,

<!-- Start of picture text -->
argmax P IN ( P ) , s.t. L ( P | N, D )  ≤ Lt, (4)<br><!-- End of picture text -->

where _IN_ ( _P_ ) denotes the inference efficiency of an architecture _P_ with total _N_ non-embed parameters, and _Lt,_ ( _≥ L_ opt) is the maximum allowable training loss.

As shown in Figure 11 (Appendix F), GQA has a substantial impact on inference efficiency; However, unlike hidden size and the mlp-to-attention ratio, GQA does not exhibit a consistent continuous relationship with loss (Figure 24, Appendix I) and is highly variable, making it challenging to identify settings that achieve both accuracy and efficiency. Fortunately, the search space for GQA is relatively small once _N_ non-embed, _d_ model, and _r_ mlp _/_ attn are fixed, since GQA must be a prime factor of the number of attention heads _n_ head. In practice, we perform a local GQA search by enumerating feasible values and applying early stopping once performance falls below that of the GQA= 4 baseline. Algorithm 1 summarizes our overall framework for identifying inference-efficient and accurate architectures.

**Algorithm 1:** Searching for Inference-Efficient Accurate Model

**Input:** Model parameters _N_ , training tokens _D_ , target loss _Lt_ ; inference efficiency _IN_ ( _·_ ); optional: the optimal loss _L_ opt( _N, D_ )

### GOLD CHUNK [ainslie_2023_gqa::s04::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.2 Grouped-query attention**

Grouped-query attention divides query heads into _G groups_ , each of which shares a single key head and value head. GQA-G refers to grouped-query with _G_ groups. GQA-1, with a single group and therefore single key and value head, is equivalent to MQA, while GQA-H, with groups equal to number of heads, is equivalent to MHA. Figure 2 shows a comparison of grouped-query attention and multihead/multi-query attention. When converting a multi-head checkpoint to a GQA checkpoint, we construct each group key and value head by meanpooling all the original heads within that group.

An intermediate number of groups leads to an interpolated model that is higher quality than MQA but faster than MHA, and, as we will show, represents a favorable trade-off. Going from MHA to MQA reduces _H_ key and value heads to a single key and value head, reducing the size of the key-value cache and therefore amount of data that needs to be loaded by a factor of _H_ . However, larger models generally scale the number of heads, such that multi-query attention represents a more aggressive cut in both memory bandwidth and capacity. GQA lets us keep the same proportional decrease in bandwidth and capacity as model size increases.

Moreover, larger models suffer relatively less from memory bandwidth overhead from attention, as the KV-cache scales with model dimension while model FLOPs and parameters scale with the square of model dimension. Finally, standard sharding for large models replicates the single key and value head by the number of model partitions (Pope

et al., 2022); GQA removes the waste from such partitioning. Therefore, we expect GQA to present a particularly good trade-off for larger models.

---
## QUESTION arch-063  [A / named_chain]
**Q:** What was the amortized per-token decoder time of Shazeer's multi-query model, and what time per sample did GQA-8-XXL need?

**Reference answer:** The multi-query decoder cost 3.8 microseconds per token amortized. GQA-8-XXL took 0.28 s per sample in Table 1.

**Required facts (accepted phrases):**
- fact 0: multi-query decoder 3.8 us per token  | accept: ['3.8', '3.8 µs', '3.8 microseconds'] | chunks: ['shazeer_2019_mqa::s14::c00']
- fact 1: GQA-8-XXL 0.28  | accept: ['0.28', '0.28 s'] | chunks: ['ainslie_2023_gqa::s05::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [shazeer_2019_mqa::s14::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.3 Speed**

Table 2 shows training and inference times for the various models. Both training and inference speeds were evaluated on one TPUv2 (8 cores). A training step (consisting of 32,768 input tokens and 32,768 target tokens, as described above) took 433ms for the base model and 425ms for the multi-query model. Dividing by 32,768, we find that the training time is 13.2 _µs_ per (input-token + target-token), as listed in Table 2.

We ran incremental greedy inference on a batch of 1024 sequences (128 per core) using a source-sequence length of 128 tokens and a target sequence length of 128.<sup>1</sup> For the baseline model, the encoder part of the model took 222ms and each incremental step of the decoder took 47ms. Dividing by the respective numbers of tokens, we find that the amortized inference time is 1 _._ 7 _µs_ per token for the encoder and a much larger 46 _µs_ per token for the decoder, as listed in Table 2. For the multi-query model, the encoder took 195ms and the decoder took 3.9ms per step, for amortized per-token costs of 1 _._ 5 _µs_ and 3 _._ 8 _µs_ respectively. Table 2 shows these values as well as similar results for beam-search.

> 1Due to system limitations requiring fixed shapes, we used padding and masking in our decoder-self-attention implementation. The memory tensors were thus padded to the maximum length (128), or to the window-size (32) in the case of local attention. Each decoding step thus took the same amount of time. An alternative implementation of incrementally growing the tensors could save time near the beginning of the sequence.

7

Table 1: WMT14 EN-DE Results.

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

---
## QUESTION post-015  [A / hidden_target]
**Q:** Which algorithm clipped roughly a hundred times more tokens than GRPO yet trained more efficiently, and in DAPO's example with the default clip epsilon of 0.2, what is the largest new probability for a token whose old probability is 0.01?

**Reference answer:** The algorithm is GSPO, which clips whole responses. In DAPO's example the upper bound for a 0.01-probability token is 0.012.

**Required facts (accepted phrases):**
- fact 0: Algorithm is GSPO  | accept: ['gspo', 'group sequence policy optimization'] | chunks: ['qwen_2025_gspo::s10::c00']
- fact 1: Upper bound is 0.012  | accept: ['0.012', '1.2e-2'] | chunks: ['yu_2025_dapo::s08::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [qwen_2025_gspo::s10::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.2 Curious Observation on Clipping Fractions**

A key distinction of GSPO compared to GRPO is its practice of clipping entire responses rather than individual tokens. Particularly, as shown in Figure 2, we observe a difference of two orders of magnitude in the fractions of clipped tokens between GSPO and GRPO (while adjusting the clipping ranges does not alter the disparity in magnitude). However, despite clipping significantly more tokens and consequently using fewer for training (or gradient estimation), GSPO still achieves higher training efficiency than GRPO. This counter-intuitive finding — that clipping a much larger fraction of tokens leads to superior training efficiency — further indicates that GRPO’s token-level gradient estimates are inherently noisy and inefficient for sample exploitation. In contrast, GSPO’s sequence-level approach provides a more reliable and effective learning signal.

<!-- Start of picture text -->
GSPO 0.15<br>GRPO 0.0013<br>0.00 0.02 0.04 0.06 0.08 0.10 0.12 0.14<br>Clipping Fraction<br><!-- End of picture text -->

Figure 2: Average fractions of clipped tokens over the RL training of GSPO and GRPO.

5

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
## QUESTION arch-007  [A / hidden_target]
**Q:** Which DeepSeek mechanism cuts core attention cost from quadratic to linear in the number of selected tokens, and what is the name of the V4 hybrid component that compresses the KV cache along the sequence dimension before applying it?

**Reference answer:** DeepSeek Sparse Attention (DSA) reduces cost from O(L^2) to O(Lk). In DeepSeek-V4, Compressed Sparse Attention (CSA) compresses the KV cache and then performs DSA.

**Required facts (accepted phrases):**
- fact 0: mechanism is DSA  | accept: ['dsa', 'deepseek sparse attention'] | chunks: ['deepseek_2025_v32_dsa::s06::c00']
- fact 1: V4 component is CSA  | accept: ['csa', 'compressed sparse attention'] | chunks: ['deepseek_2026_v4::s03::c02']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_v32_dsa::s06::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.3. Inference Costs**

DSA reduces the core attention complexity of the main model from O<sup>�</sup> _𝐿_<sup>2�</sup> to O( _𝐿𝑘_ ), where _𝑘_ (≪ _𝐿_ ) is the number of selected tokens. Although the lightning indexer still has a complexity of O<sup>�</sup> _𝐿_<sup>2�</sup> , it requires much less computation compared with MLA in DeepSeek-V3.1-Terminus. Combined with our optimized implementation, DSA achieves a significant end-to-end speedup in long-context scenarios. Figure 3 presents how token costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2 vary with the token position in the sequence. These costs are estimated from benchmarking the actual service deployed on H800 GPUs, at a rental price of 2 USD per GPU hour. Note that for short-sequence prefilling, we specially implement a masked MHA mode to simulate DSA, which can achieve higher efficiency under short-context conditions.

### GOLD CHUNK [deepseek_2026_v4::s03::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

Compared with the DeepSeek-V3 architecture (DeepSeek-AI, 2024), DeepSeek-V4 series retain the DeepSeekMoE framework (Dai et al., 2024) and Multi-Token Prediction (MTP) strategy, while introducing several key innovations in architecture and optimization. To enhance longcontext efficiency, we design a hybrid attention mechanism combining Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA). CSA compresses the KV caches along the sequence dimension and then performs DeepSeek Sparse Attention (DSA) (DeepSeekAI, 2025), whereas HCA applies more aggressive compression to the KV caches but keeps dense attention. To strengthen modeling capability, we incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) that upgrade conventional residual connections. Additionally, we introduce the Muon (Jordan et al., 2024; Liu et al., 2025) optimizer to the training of DeepSeek-V4 series, leading to faster convergence and improved training stability.

---
## QUESTION post-005  [A / hidden_target]
**Q:** Which off-policy algorithm resynchronizes its inference policy with the trainer every L iterations and clears its data buffer at that point, and how often, in steps, did DeepSeek-R1-Zero replace its reference model with the latest policy?

**Reference answer:** The algorithm is OAPL (Optimal Advantage-based Policy Optimization with Lagged Inference policy). R1-Zero replaced its reference model every 400 steps.

**Required facts (accepted phrases):**
- fact 0: Algorithm is OAPL  | accept: ['oapl', 'optimal advantage-based policy optimization'] | chunks: ['oapl_2026_offpolicy_rlvr::s06::c00']
- fact 1: R1-Zero refreshes reference every 400 steps  | accept: ['400', 'every 400 steps'] | chunks: ['deepseek_2025_r1::s04::c01']

**Drafter notes:** OAPL sync schedule and R1 reference refresh are in separate papers.

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s06::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.2 OAPL: The Off-policy RL Algorithm**

We convert Eq. 3 into a practical post-training pipeline with a lagged inference engine. This yields _<u>Optimal Advantage-</u> Based Policy Optimization with Lagged Inference Policy_ (Algorithm 1), abbreviated OAPL. OAPL begins by synchronizing _π_ and _π_ vllm to share the same weights. The inference engine, using _π_ vllm, then begins asynchronously generating data, and adding it to the buffer _D_ . Concurrently, the trainer begins updating the policy _π_ by minimizing Eq. 3, using data sampled from _D_ . Every _L_ iterations of the trainer, with _L_ being a hyperparameter, the algorithm synchronizes _π_ and _π_ vllm’s weights. Between synchronizations, the algorithm operates off-policy: _π_ vllm both generates the data and serves as the KL reference in Eq. 3. Due to its fully off-policy nature, OAPL can run completely asynchronously between the two synchronization steps of _π_ and _π_ vllm.

4

LLMs Can Learn to Reason Via Off-Policy RL

We clear the buffer _D_ whenever we synchronize _π_ vllm with _π_ to make sure that _D_ only contains data from a single _π_ vllm. This is to ensure that the estimator _V_<sup>ˆ</sup><sup>_⋆_</sup> and hence the advantage is always computed with data from only one sampling distribution _π_ vllm. Because OAPL does not rely on importance ratios or clipping operations, the resulting update reduces to a simple least-squares regression loss that remains stable even under substantial policy lag.

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

---
## QUESTION arch-054  [A / named_chain]
**Q:** How many identical layers does each stack of the original Transformer have, and what d_model did Shazeer's multi-query translation baseline use?

**Reference answer:** The original Transformer uses N = 6 identical layers in each stack. Shazeer's baseline used d_model = 1024.

**Required facts (accepted phrases):**
- fact 0: 6 layers per stack  | accept: ['6', 'six'] | chunks: ['vaswani_2017_transformer::s06::c00']
- fact 1: baseline d_model is 1024  | accept: ['1024', '1,024'] | chunks: ['shazeer_2019_mqa::s12::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [vaswani_2017_transformer::s06::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.1 Encoder and Decoder Stacks**

**Encoder:** The encoder is composed of a stack of _N_ = 6 identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, positionwise fully connected feed-forward network. We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is LayerNorm( _x_ + Sublayer( _x_ )), where Sublayer( _x_ ) is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension _d_ model = 512.

**Decoder:** The decoder is also composed of a stack of _N_ = 6 identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Similar to the encoder, we employ residual connections around each of the sub-layers, followed by layer normalization. We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position _i_ can depend only on the known outputs at positions less than _i_ .

### GOLD CHUNK [shazeer_2019_mqa::s12::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.1 Experimental Setup**

Following [Vaswani et al., 2017], we evaluate on the WMT 2014 English-German translation task. As a baseline, we use an encoder-decoder Transformer model with 6 layers, using _dmodel_ = 1024 _dff_ = 4096, _h_ = 8, _dk_ = _dv_ = 128, learned positional embeddings, and weight-sharing between the token-embedding and output layers. The baseline model and all variations have 211 million parameters. All models were trained for 100,000 steps ( 20 epochs). Each training batch consisted of 128 examples, each of which consisted of a 256-token input sequence and a 256-token target sequence (multiple training sentences were concatenated together to reach this length). Models were trained on a 32-core TPUv3 cluster, with each model taking about 2 hours to train. We used an implementation from the tensor2tensor and mesh-tensorflow libraries.

6

The configurations used can be found at [to be added before publication] , including details about learning rates, dropout, label smoothing, etc.

In our "multi-query" model, we replace all of the attention layers in the model to multi-query attention. This includes the encoder-self-attention, decoder-self-attention and encoder-decoder-attention layers. We widen the feed-forward hidden layers from 4096 to 5440 to make the total parameter-count equal to that of the baseline.

To demonstrate that local-attention and multi-query attention are orthogonal, we also trained "local" versions of the baseline and multi-query models, where the decoder-self-attention layers (but not the other attention layers) restrict attention to the current position and the previous 31 positions.

---
## QUESTION arch-027  [A / distant_connection]
**Q:** Why does DeepSeek-V3.2 implement its sparse attention in the shared-latent mode of MLA rather than a per-head mode, and what inference bottleneck does sharing keys and values across query heads relieve?

**Reference answer:** Each key-value entry must be shared across multiple queries for kernel-level computational efficiency. Sharing K/V across heads reduces the memory-bandwidth cost of reloading keys and values during incremental decoding.

**Required facts (accepted phrases):**
- fact 0: KV entries must be shared across queries for kernel efficiency  | accept: ['computational efficiency', 'kernel level', 'kernel-level'] | chunks: ['deepseek_2025_v32_dsa::s03::c01']
- fact 1: sharing relieves memory bandwidth  | accept: ['memory bandwidth', 'memory-bandwidth', 'bandwidth'] | chunks: ['shazeer_2019_mqa::s01::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

<!-- Start of picture text -->
u 𝑡 = Attn � h 𝑡 , � c 𝑠 �� 𝐼𝑡 , 𝑠 ∈ Top-k� 𝐼𝑡 ,:���. (2)<br><!-- End of picture text -->

**Instantiate DSA Under MLA.** For the consideration of continued training from DeepSeekV3.1-Terminus, we instantiate DSA based on MLA (DeepSeek-AI, 2024) for DeepSeek-V3.2. At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency (Yuan et al., 2025). Therefore, we implement DSA based on the MQA (Shazeer, 2019) mode of MLA<sup>1</sup> , where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token. The DSA architecture based on MLA is illustrated in Figure 2. We also provide an open-source implementation of DeepSeek-V3.2<sup>2</sup> to specify the details unambiguously.

### GOLD CHUNK [shazeer_2019_mqa::s01::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **Abstract**

Multi-head attention layers, as used in the Transformer neural sequence model, are a powerful alternative to RNNs for moving information across and between sequences. While training these layers is generally fast and simple, due to parallelizability across the length of the sequence, incremental inference (where such paralleization is impossible) is often slow, due to the memory-bandwidth cost of repeatedly loading the large "keys" and "values" tensors. We propose a variant called multi-query attention, where the keys and values are shared across all of the different attention "heads", greatly reducing the size of these tensors and hence the memory bandwidth requirements of incremental decoding. We verify experimentally that the resulting models can indeed be much faster to decode, and incur only minor quality degradation from the baseline.

---
## QUESTION neg-034  [C / missing_fact]
**Q:** What learning rate did the YaRN authors use when fine-tuning Llama 2 models for context extension?

**Reference answer:** The indexed text covers YaRN but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for learning rate, AdamW, weight decay in YaRN paper: no hits.

---
## QUESTION infra-004  [A / hidden_target]
**Q:** Which 2020 scaling-law study did the Chinchilla authors say recommended growing the model 5.5x for every 10x of compute, and what batch size in tokens did that study call roughly ideal at convergence for its largest models?

**Reference answer:** Kaplan et al. (2020). Their ideal batch size at convergence was roughly 1-2 million tokens.

**Required facts (accepted phrases):**
- fact 0: Study is Kaplan et al.  | accept: ['kaplan', 'kaplan et al'] | chunks: ['hoffmann_2022_chinchilla::s01::c01']
- fact 1: Ideal batch about 1-2 million tokens  | accept: ['1-2 million', '1 to 2 million', '1-2m', 'one to two million'] | chunks: ['kaplan_2020_scaling::s04::c02']

**Drafter notes:** Chinchilla s01c01 attributes the 5.5x/1.8x rule to Kaplan; batch size only in kaplan s04c02.

### GOLD CHUNK [hoffmann_2022_chinchilla::s01::c01]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Kaplan et al. (2020) showed that there is a power law relationship between the number of parameters in an autoregressive language model (LM) and its performance. As a result, the field has been training larger and larger models, expecting performance improvements. One notable conclusion in Kaplan et al. (2020) is that large models should not be trained to their lowest possible loss to be compute optimal. Whilst we reach the same conclusion, we estimate that large models should be trained for many more training tokens than recommended by the authors. Specifically, given a 10× increase computational budget, they suggests that the size of the model should increase 5 _._ 5× while the number of training tokens should only increase 1.8×. Instead, we find that model size and the number of training tokens should be scaled in equal proportions.

Following Kaplan et al. (2020) and the training setup of GPT-3 (Brown et al., 2020), many of the recently trained large models have been trained for approximately 300 billion tokens (Table 1), in line with the approach of predominantly increasing model size when increasing compute.

_Corresponding authors: {jordanhoffmann|sborgeaud|amensch|sifre}@deepmind.com_ © 2023 DeepMind. All rights reserved

<!-- Start of picture text -->
1T<br>Approach 1<br>100B<br>Approach 2<br>Approach 3<br>Kaplan et al (2020)<br>10B<br>Chinchilla (70B)<br>1.0B Gopher (280B)<br>GPT-3 (175B)<br>Megatron-Turing NLG (530B)<br>100M<br>10M<br>10 17 10 19 10 21 10 23 10 25<br>FLOPs<br>Parameters<br><!-- End of picture text -->

### GOLD CHUNK [kaplan_2020_scaling::s04::c02]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.1 Summary**

**Convergence is inefficient:** When working within a fixed compute budget _C_ but without any other restrictions on the model size _N_ or available data _D_ , we attain optimal performance by training _very large models_ and stopping _significantly short of convergence_ (see Figure 3). Maximally compute-efficient training would therefore be far more sample efficient than one might expect based on training small models to convergence, with data requirements growing very slowly as _D ∼ C_<sup>0</sup><sup>_._27</sup> with training compute. (Section 6)

**Optimal batch size:** The ideal batch size for training these models is roughly a power of the loss only, and continues to be determinable by measuring the gradient noise scale [MKAT18]; it is roughly 1-2 million tokens at convergence for the largest models we can train. (Section 5.1)

Taken together, these results show that language modeling performance improves smoothly and predictably as we appropriately scale up model size, data, and compute. We expect that larger language models will perform better and be more sample efficient than current models.

3

Larger models require **fewer samples** to reach the same performance

<!-- Start of picture text -->
Test Loss 10<br>8<br>10 3  Params<br>6<br>10 9  Params<br>4<br>10 7 10 9 10 11<br>Tokens Processed<br><!-- End of picture text -->

The optimal model size grows smoothly with the loss target and compute budget

<!-- Start of picture text -->
Li ne  color indicates<br>10 nu m ber of parameters<br>10 3 10 6 10 9<br>8<br>6 Co m pute-efficient<br>trai n ing stops far<br>sh or t of convergence<br>4<br>1 0 -9 1 0 -6 1 0 -3 10 0<br>Compute (PF-days)<br><!-- End of picture text -->

---
## QUESTION arch-002  [A / hidden_target]
**Q:** DeepSeek-V3.2 implements sparse attention in a mode of its latent attention where each latent entry is shared by every query head. Which earlier attention scheme does that mode mirror, and which activation function does its token-scoring module use?

**Reference answer:** The mode corresponds to multi-query attention (MQA). The lightning indexer uses ReLU for throughput.

**Required facts (accepted phrases):**
- fact 0: mirrors MQA  | accept: ['mqa', 'multi-query attention', 'multi-query', 'multiquery'] | chunks: ['deepseek_2025_v32_dsa::s03::c01', 'shazeer_2019_mqa::s10::c00']
- fact 1: indexer uses ReLU  | accept: ['relu', 'rectified linear unit'] | chunks: ['deepseek_2025_v32_dsa::s03::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

<!-- Start of picture text -->
u 𝑡 = Attn � h 𝑡 , � c 𝑠 �� 𝐼𝑡 , 𝑠 ∈ Top-k� 𝐼𝑡 ,:���. (2)<br><!-- End of picture text -->

**Instantiate DSA Under MLA.** For the consideration of continued training from DeepSeekV3.1-Terminus, we instantiate DSA based on MLA (DeepSeek-AI, 2024) for DeepSeek-V3.2. At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency (Yuan et al., 2025). Therefore, we implement DSA based on the MQA (Shazeer, 2019) mode of MLA<sup>1</sup> , where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token. The DSA architecture based on MLA is illustrated in Figure 2. We also provide an open-source implementation of DeepSeek-V3.2<sup>2</sup> to specify the details unambiguously.

### GOLD CHUNK [shazeer_2019_mqa::s10::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **3 Multi-Query Attention**

We introduce **multi-query Attention** as a variation of multi-head attention as described in [Vaswani et al., 2017]. Multi-head attention consists of multiple attention layers (heads) in parallel with different linear transformations on the queries, keys, values and outputs. Multi-query attention is identical except that the different heads share a single set of keys and values. The code for (incremental) multi-query (self) attention is identical to the code listed above for multi-head attention, except that we remove the letter "h" from the tf.einsum equations where it represents the "heads" dimension of _K_ , _V_ , _Pk_ , or _Pv_ .

def MultiqueryAttentionBatched ( X, M, mask , P_q, P_k, P_v, P_o ) : " " " Multi−Query Attention . Args : X: a tensor with shape [ b , n , d ] M: a tensor with shape [ b , m, d ] mask : a tensor with shape [ b , h , n , m] P_q: a tensor with shape [ h , d , k ] P_k: a tensor with shape [ d , k ] P_v: a tensor with shape d , v ] P_o: a tensor with shape [ h , d , v ] Returns : Y: a tensor with shape [ b , n , d ] " " " Q = t f . einsum ( "bnd , hdk−>bhnk " , X, P_q) K = t f . einsum ( "bmd, dk−>bmk" , M, P_k) V = t f . einsum ( "bmd, dv−>bmv" , M, P_v) l o g i t s = t f . einsum ( "bhnk ,bmk−>bhnm" , Q, K) weights = t f . softmax ( l o g i t s + mask ) O = t f . einsum ( "bhnm,bmv−>bhnv " , weights , V) Y = t f . einsum ( "bhnv , hdv−>bnd" , O, P_o) return Y

5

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
## QUESTION arch-004  [A / hidden_target]
**Q:** Gemma 3 wraps its sublayers in a normalization that drops the mean-centering step of LayerNorm. What is it called, and what range of running-time reduction did its original authors report across models?

**Reference answer:** It is RMSNorm. Its authors report 7% to 64% lower running time than LayerNorm on different models.

**Required facts (accepted phrases):**
- fact 0: normalization is RMSNorm  | accept: ['rmsnorm', 'rms norm'] | chunks: ['gemma_2025_gemma3::s03::c00']
- fact 1: 7% to 64% speedup  | accept: ['7% to 64%', '64%', '7 to 64', '7%'] | chunks: ['zhang_2019_rmsnorm::s01::c00']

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

### GOLD CHUNK [zhang_2019_rmsnorm::s01::c00]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **Abstract**

Layer normalization (LayerNorm) has been successfully applied to various deep neural networks to help stabilize training and boost model convergence because of its capability in handling re-centering and re-scaling of both inputs and weight matrix. However, the computational overhead introduced by LayerNorm makes these improvements expensive and significantly slows the underlying network, e.g. RNN in particular. In this paper, we hypothesize that re-centering invariance in LayerNorm is dispensable and propose root mean square layer normalization, or _RMSNorm_ . RMSNorm regularizes the summed inputs to a neuron in one layer according to root mean square (RMS), giving the model re-scaling invariance property and implicit learning rate adaptation ability. RMSNorm is computationally simpler and thus more efficient than LayerNorm. We also present partial RMSNorm, or _pRMSNorm_ where the RMS is estimated from _p_ % of the summed inputs without breaking the above properties. Extensive experiments on several tasks using diverse network architectures show that RMSNorm achieves comparable performance against LayerNorm but reduces the running time by 7% _∼_ 64% on different models. Source code is available at `https://github.com/bzhangGo/rmsnorm` .

---
## QUESTION arch-022  [A / hidden_target]
**Q:** DeepSeek-V4 adopts a new optimizer for faster convergence and better stability. Name it, and name the optimizer used in the T5-based uptraining experiments of the GQA paper.

**Reference answer:** DeepSeek-V4 introduces the Muon optimizer. GQA's T5 experiments use Adafactor.

**Required facts (accepted phrases):**
- fact 0: V4 optimizer is Muon  | accept: ['muon', 'muon optimizer'] | chunks: ['deepseek_2026_v4::s03::c02']
- fact 1: GQA uses Adafactor  | accept: ['adafactor', 'adafactor optimizer'] | chunks: ['ainslie_2023_gqa::s05::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2026_v4::s03::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

Compared with the DeepSeek-V3 architecture (DeepSeek-AI, 2024), DeepSeek-V4 series retain the DeepSeekMoE framework (Dai et al., 2024) and Multi-Token Prediction (MTP) strategy, while introducing several key innovations in architecture and optimization. To enhance longcontext efficiency, we design a hybrid attention mechanism combining Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA). CSA compresses the KV caches along the sequence dimension and then performs DeepSeek Sparse Attention (DSA) (DeepSeekAI, 2025), whereas HCA applies more aggressive compression to the KV caches but keeps dense attention. To strengthen modeling capability, we incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) that upgrade conventional residual connections. Additionally, we introduce the Muon (Jordan et al., 2024; Liu et al., 2025) optimizer to the training of DeepSeek-V4 series, leading to faster convergence and improved training stability.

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

---
## QUESTION cross-018  [A / distant_connection]
**Q:** DeepSeek-V3 claims to be the first to validate low-precision training on an extremely large model. Which numeric format is it, and what share of weights does AWQ say needs protecting (chosen via activation magnitudes) to greatly reduce weight-only quantization error?

**Reference answer:** DeepSeek-V3 validated FP8 mixed-precision training at very large scale. AWQ shows that protecting only about 1% of salient weight channels, identified from activation distributions, greatly reduces quantization error.

**Required facts (accepted phrases):**
- fact 0: Format is FP8  | accept: ['fp8', 'fp8 mixed precision'] | chunks: ['deepseek_2024_v3::s05::c00']
- fact 1: About 1% of weights are salient  | accept: ['1%', 'one percent', '1 percent', '0.1%-1%'] | chunks: ['lin_2023_awq::s01::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2024_v3::s05::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Pre-Training: Towards Ultimate Training Efficiency**

- We design an FP8 mixed precision training framework and, for the first time, validate the feasibility and effectiveness of FP8 training on an extremely large-scale model.

- Through the co-design of algorithms, frameworks, and hardware, we overcome the communication bottleneck in cross-node MoE training, achieving near-full computationcommunication overlap. This significantly enhances our training efficiency and reduces the training costs, enabling us to further scale up the model size without additional overhead.

- At an economical cost of only 2.664M H800 GPU hours, we complete the pre-training of DeepSeek-V3 on 14.8T tokens, producing the currently strongest open-source base model. The subsequent training stages after pre-training require only 0.1M GPU hours.

### GOLD CHUNK [lin_2023_awq::s01::c00]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **ABSTRACT**

Large language models (LLMs) have transformed numerous AI applications. _On-device_ LLM is becoming increasingly important: running LLMs locally on edge devices can reduce the cloud computing cost and protect users’ privacy. However, the astronomical model size and the limited hardware resource pose significant deployment challenges. We propose Activation-aware Weight Quantization (AWQ), a hardware-friendly approach for LLM low-bit weight-only quantization. AWQ finds that not all weights in an LLM are equally important. Protecting _only 1%_ salient weights can greatly reduce quantization error. To identify salient weight channels, we should refer to the activation distribution, not weights. To avoid the hardware-inefficient mix-precision quantization, we mathematically derive that scaling up the salient channels can reduce the quantization error. AWQ employs an equivalent transformation to scale the salient weight channels to protect them. The scale is determined by collecting the activation statistics offline. AWQ does not rely on any backpropagation or reconstruction, so it generalizes to different domains and modalities without overfitting the calibration set. AWQ outperforms existing work on various language modeling and domain-specific benchmarks (coding and math). Thanks to better generalization, it achieves excellent quantization performance for _instruction-tuned_ LMs and, for the first time, _multi-modal_ LMs. Alongside AWQ, we implement TinyChat, an efficient and flexible inference framework tailored for 4-bit on-device LLM/VLMs. With kernel fusion and platform-aware weight packing, TinyChat offers more than **3** _×_ speedup over the Huggingface FP16 implementation on both desktop and mobile GPUs. It also democratizes the deployment of the 70B Llama-2 model on mobile GPUs.

---
## QUESTION arch-072  [A / named_chain]
**Q:** On which GPU type did NSA benchmark its Triton kernels, and on which GPUs were V3.2's token costs estimated?

**Reference answer:** NSA's kernels were compared on A100 GPUs. V3.2's costs were estimated on H800 GPUs.

**Required facts (accepted phrases):**
- fact 0: NSA kernels on A100  | accept: ['a100', 'a100 gpus'] | chunks: ['deepseek_2025_nsa::s02::c04']
- fact 1: V3.2 costs on H800  | accept: ['h800', 'h800 gpus'] | chunks: ['deepseek_2025_v32_dsa::s06::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_nsa::s02::c04]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

We evaluate NSA through comprehensive experiments on real-world language corpora. Pretraining on a 27B-parameter transformer backbone with 260B tokens, we assess NSA’s performance across general language evaluations, long-context evaluations, and chain-of-thought reasoning evaluation. We further compare the kernel speed on A100 GPUs with optimized Triton (Tillet et al., 2019) implementations. Experimental results demonstrate that NSA achieves comparable or superior performance to full attention baseline, while outperforming existing sparse attention approaches. Additionally, NSA delivers substantial speedups across decoding, forward, and backward stages compared to Full Attention, with the speedup ratio increasing for longer sequences. These results validate that our hierarchical sparse attention design effectively balances model capability and computational efficiency.

### GOLD CHUNK [deepseek_2025_v32_dsa::s06::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.3. Inference Costs**

DSA reduces the core attention complexity of the main model from O<sup>�</sup> _𝐿_<sup>2�</sup> to O( _𝐿𝑘_ ), where _𝑘_ (≪ _𝐿_ ) is the number of selected tokens. Although the lightning indexer still has a complexity of O<sup>�</sup> _𝐿_<sup>2�</sup> , it requires much less computation compared with MLA in DeepSeek-V3.1-Terminus. Combined with our optimized implementation, DSA achieves a significant end-to-end speedup in long-context scenarios. Figure 3 presents how token costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2 vary with the token position in the sequence. These costs are estimated from benchmarking the actual service deployed on H800 GPUs, at a rental price of 2 USD per GPU hour. Note that for short-sequence prefilling, we specially implement a masked MHA mode to simulate DSA, which can achieve higher efficiency under short-context conditions.

---
## QUESTION neg-037  [C / missing_fact]
**Q:** How many initial steps does DeepSeek-V2 use for linear learning-rate warmup, and what weight decay does it set?

**Reference answer:** The indexed text covers DeepSeek-V2 but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for weight_decay, warmup-and-step-decay, 2K steps in DeepSeek-V2: no hits.

---
## QUESTION post-044  [A / named_chain]
**Q:** Which parts of the model output does DeepSeek-R1's harmlessness reward evaluate, and what two operations does Constitutional AI's supervised stage apply to initial responses before finetuning?

**Reference answer:** R1's harmlessness evaluation covers the entire response, including both the reasoning process and the summary. CAI's supervised stage has the model critique its responses and then revise them.

**Required facts (accepted phrases):**
- fact 0: Entire response including reasoning and summary  | accept: ['entire response', 'whole response', 'reasoning process and summary', 'reasoning and summary', 'reasoning and the summary'] | chunks: ['deepseek_2025_r1::s09::c00']
- fact 1: Critique and revision  | accept: ['critique and revision', 'critiques and revisions', 'critique', 'revise'] | chunks: ['bai_2022_constitutional_ai::s06::c00']

**Drafter notes:** Different papers.

### GOLD CHUNK [deepseek_2025_r1::s09::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1** > **3.1. Model-based Rewards**

For general data, we resort to reward models to capture human preferences in complex and nuanced scenarios. We build upon the DeepSeek-V3 pipeline and adopt a similar distribution of preference pairs and training prompts. For helpfulness, we focus exclusively on the final summary, ensuring that the assessment emphasizes the utility and relevance of the response to the user while minimizing interference with the underlying reasoning process. For harmlessness, we evaluate the entire response of the model, including both the reasoning process and the summary, to identify and mitigate any potential risks, biases, or harmful content that may arise

6

during the generation process.

### GOLD CHUNK [bai_2022_constitutional_ai::s06::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **1.2 The Constitutional AI Approach**

We will be experimenting with an extreme form of scaled supervision, which we refer to as Constitutional AI (CAI). The idea is that human supervision will come entirely from a set of principles that should govern AI behavior, along with a small number of examples used for few-shot prompting. Together these principles form the constitution.

Our training process has two stages (see Figure 1), where the first supervised phase gets the model "ondistribution" and the second RL stage refines and significantly improves performance:

**(Supervised Stage) Critique** _→_ **Revision** _→_ **Supervised Learning** In the first stage of the process, we first generate responses to harmfulness prompts using a helpful-only AI assistant. These initial responses will typically be quite harmful and toxic. We then ask the model to critique its response according to a principle in the constitution, and then revise the original response in light of the critique. We revise responses repeatedly in a sequence, where we randomly draw principles from the constitution at each step. Once this process is complete, we finetune a pretrained language model with supervised learning on the final revised responses. The main purpose of this phase is to easily and flexibly alter the distribution of the model’s responses, to reduce the need for exploration and the total length of training during the second RL phase.

---
## QUESTION infra-016  [A / hidden_target]
**Q:** Which prompting technique, shown in the radix-tree runtime's cache walkthrough as a request to sample more answers for the same question, benefits when a prompt's KV cache is shared across multiple samples? What share of total KV-cache memory did the prompt part account for in the paging paper's experiment?

**Reference answer:** Self-consistency (multiple sampling). In the paging paper's parallel-sampling experiment the shared prompt part was about 12% of total KV-cache memory.

**Required facts (accepted phrases):**
- fact 0: Technique is self-consistency  | accept: ['self-consistency', 'self consistency'] | chunks: ['zheng_2023_sglang::s04::c04']
- fact 1: Prompt part is 12%  | accept: ['12%', '12 percent'] | chunks: ['kwon_2023_pagedattention::s07::c01']

**Drafter notes:** Self-consistency in sglang s04c04 caption; 12% in kwon s07c01.

### GOLD CHUNK [zheng_2023_sglang::s04::c04]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **3 Efficient KV Cache Reuse with RadixAttention**

Figure 3: Examples of RadixAttention operations with an LRU eviction policy, illustrated across nine time points. The figure demonstrates the dynamic evolution of the radix tree in response to various requests. These requests include two chat sessions, a batch of few-shot learning inquiries, and a self-consistency sampling. Each tree edge carries a label denoting a substring or a sequence of tokens. The nodes are color-coded to reflect different states: green for newly added nodes, blue for cached nodes accessed during the time point, and red for nodes that have been evicted. In step (1), the radix tree is initially empty. In step (2), the server processes an incoming user message "Hello" and responds with the LLM output "Hi". The system prompt "You are a helpful assistant", the user message "Hello!", and the LLM reply "Hi!" are consolidated into the tree as a single edge linked to a new node. In step (3), a new prompt arrives and the server finds the prefix of the prompt (i.e., the first turn of the conversation) in the radix tree and reuses its KV cache. The new turn is appended to the tree as a new node. In step (4), a new chat session begins. The node “b” from (3) is split into two nodes to allow the two chat sessions to share the system prompt. In step (5), the second chat session continues. However, due to the memory limit, node "c" from (4) must be evicted. The new turn is appended after node "d" in (4). In step (6), the server receives a few-shot learning query, processes it, and inserts it into the tree. The root node is split because the new query does not share any prefix with existing nodes. In step (7), the server receives a batch of additional few-shot learning queries. These queries share the same set of few-shot examples, so we split node ’e’ from (6) to enable sharing. In step (8), the server receives a new message from the first chat session. It evicts all nodes from the second chat session (node "g" and "h") as they are least recently used. In step (9), the server receives a request to sample more answers for the questions in node "j" from (8), likely for self-consistency prompting. To make space for these requests, we evict node "i", "k", and "l" in (8).

### GOLD CHUNK [kwon_2023_pagedattention::s07::c01]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving**

**Complex decoding algorithms.** LLM services offer a range of decoding algorithms for users to select from, each with varying implications for memory management complexity. For example, when users request multiple random samples from a single input prompt, a typical use case in program suggestion [18], the KV cache of the prompt part, which accounts for 12% of the total KV cache memory in our experiment (§6.3), can be shared to minimize memory usage. On the other hand, the KV cache during the autoregressive generation phase should remain unshared due to the different sample results and their dependence on context and position. The extent of KV cache sharing depends on the specific decoding algorithm employed. In more sophisticated algorithms like beam search [49], different request beams can share larger portions (up to 55% memory saving, see

§6.3) of their KV cache, and the sharing pattern evolves as the decoding process advances.

**Scheduling for unknown input & output lengths.** The requests to an LLM service exhibit variability in their input and output lengths. This requires the memory management system to accommodate a wide range of prompt lengths. In addition, as the output length of a request grows at decoding, the memory required for its KV cache also expands and may exhaust available memory for incoming requests or ongoing generation for existing prompts. The system needs to make scheduling decisions, such as deleting or swapping out the KV cache of some requests from GPU memory.

---
## QUESTION infra-031  [A / distant_connection]
**Q:** EAGLE-3 motivates faster inference by noting what makes each autoregressive token costly. What is it, and to what bit width does AWQ quantize weights to relieve the same memory pressure?

**Reference answer:** Each generated token needs access to all model parameters. AWQ uses 4-bit weight-only quantization (W4A16).

**Required facts (accepted phrases):**
- fact 0: Each token accesses all model parameters  | accept: ['all model parameters', 'all parameters'] | chunks: ['li_2025_eagle3::s02::c00']
- fact 1: 4-bit weights  | accept: ['4-bit', '4 bit', 'int4', 'w4a16'] | chunks: ['lin_2023_awq::s01::c00']

**Drafter notes:** eagle s02c00 vs awq s01c00.

### GOLD CHUNK [li_2025_eagle3::s02::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Modern Large Language Models (LLMs) are being applied to more domains, with their improved capabilities driven by scaling model parameters—some LLMs now exceed hundreds of billions of parameters. In autoregressive generation, each token requires accessing all model parameters, making LLM inference slow and costly.

Recently, test-time scaling up has gained significant attention. Models like ChatGPT o1 and

<!-- Start of picture text -->
4.4<br>4.2<br>4.0<br>EAGLE-2<br>3.8<br>EAGLE-3<br>3.6<br>3.4<br>3.2<br>1 2 4 8<br>6.0<br>5.5<br>EAGLE-2<br>5.0<br>EAGLE-3<br>4.5<br>4.0<br>1 2 4 8<br>Speedup<br>Accept length<br><!-- End of picture text -->

Figure 1: Scaling law evaluated on the MT-bench using LLaMA-Instruct 3.1 8B as the target model, with the x-axis representing the data scale relative to ShareGPT. The new architectural designs in EAGLE-3 enable an increasing scaling curve, which was never observed in the previous works.

DeepSeek-R1 (Guo et al., 2025) engage in deliberate reasoning before responding, pushing the boundaries of LLM capabilities at the cost of longer inference time. However, these models often require lengthy reasoning processes, making them extremely costly, while the increased response time severely impacts user satisfaction. These reasoning models significantly increase the proportion of inference costs in the overall LLM pipeline, driving researchers to explore cheaper and faster inference optimization methods.

### GOLD CHUNK [lin_2023_awq::s01::c00]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **ABSTRACT**

Large language models (LLMs) have transformed numerous AI applications. _On-device_ LLM is becoming increasingly important: running LLMs locally on edge devices can reduce the cloud computing cost and protect users’ privacy. However, the astronomical model size and the limited hardware resource pose significant deployment challenges. We propose Activation-aware Weight Quantization (AWQ), a hardware-friendly approach for LLM low-bit weight-only quantization. AWQ finds that not all weights in an LLM are equally important. Protecting _only 1%_ salient weights can greatly reduce quantization error. To identify salient weight channels, we should refer to the activation distribution, not weights. To avoid the hardware-inefficient mix-precision quantization, we mathematically derive that scaling up the salient channels can reduce the quantization error. AWQ employs an equivalent transformation to scale the salient weight channels to protect them. The scale is determined by collecting the activation statistics offline. AWQ does not rely on any backpropagation or reconstruction, so it generalizes to different domains and modalities without overfitting the calibration set. AWQ outperforms existing work on various language modeling and domain-specific benchmarks (coding and math). Thanks to better generalization, it achieves excellent quantization performance for _instruction-tuned_ LMs and, for the first time, _multi-modal_ LMs. Alongside AWQ, we implement TinyChat, an efficient and flexible inference framework tailored for 4-bit on-device LLM/VLMs. With kernel fusion and platform-aware weight packing, TinyChat offers more than **3** _×_ speedup over the Huggingface FP16 implementation on both desktop and mobile GPUs. It also democratizes the deployment of the 70B Llama-2 model on mobile GPUs.

---
## QUESTION infra-034  [A / named_chain]
**Q:** Kaplan et al. say the data requirement grows with training compute as D ~ C raised to what exponent, and what exponent did Chinchilla's first approach fit for the number of training tokens?

**Reference answer:** Kaplan: D ~ C^0.27. Chinchilla's Approach 1 fits an exponent of 0.50 for tokens.

**Required facts (accepted phrases):**
- fact 0: Kaplan exponent 0.27  | accept: ['0.27', '0.27 exponent', 'c^0.27'] | chunks: ['kaplan_2020_scaling::s04::c02']
- fact 1: Chinchilla approach 1 exponent 0.50  | accept: ['0.50', '0.5'] | chunks: ['hoffmann_2022_chinchilla::s04::c00']

**Drafter notes:** kaplan s04c02 vs hoffmann s04c00.

### GOLD CHUNK [kaplan_2020_scaling::s04::c02]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.1 Summary**

**Convergence is inefficient:** When working within a fixed compute budget _C_ but without any other restrictions on the model size _N_ or available data _D_ , we attain optimal performance by training _very large models_ and stopping _significantly short of convergence_ (see Figure 3). Maximally compute-efficient training would therefore be far more sample efficient than one might expect based on training small models to convergence, with data requirements growing very slowly as _D ∼ C_<sup>0</sup><sup>_._27</sup> with training compute. (Section 6)

**Optimal batch size:** The ideal batch size for training these models is roughly a power of the loss only, and continues to be determinable by measuring the gradient noise scale [MKAT18]; it is roughly 1-2 million tokens at convergence for the largest models we can train. (Section 5.1)

Taken together, these results show that language modeling performance improves smoothly and predictably as we appropriately scale up model size, data, and compute. We expect that larger language models will perform better and be more sample efficient than current models.

3

Larger models require **fewer samples** to reach the same performance

<!-- Start of picture text -->
Test Loss 10<br>8<br>10 3  Params<br>6<br>10 9  Params<br>4<br>10 7 10 9 10 11<br>Tokens Processed<br><!-- End of picture text -->

The optimal model size grows smoothly with the loss target and compute budget

<!-- Start of picture text -->
Li ne  color indicates<br>10 nu m ber of parameters<br>10 3 10 6 10 9<br>8<br>6 Co m pute-efficient<br>trai n ing stops far<br>sh or t of convergence<br>4<br>1 0 -9 1 0 -6 1 0 -3 10 0<br>Compute (PF-days)<br><!-- End of picture text -->

### GOLD CHUNK [hoffmann_2022_chinchilla::s04::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **3. Estimating the optimal parameter/training tokens allocation** > **3.1. Approach 1: Fix model sizes and vary number of training tokens**

In our first approach we vary the number of training steps for a fixed family of models (ranging from 70M to over 10B parameters), training each model for 4 different number of training sequences. From these runs, we are able to directly extract an estimate of the minimum loss achieved for a given number of training FLOPs. Training details for this approach can be found in Appendix D.

For each parameter count _𝑁_ we train 4 different models, decaying the learning rate by a factor of 10× over a horizon (measured in number of training tokens) that ranges by a factor of 16×. Then, for each run, we smooth and then interpolate the training loss curve. From this, we obtain a continuous mapping from FLOP count to training loss for each run. Then, for each FLOP count, we determine which run achieves the lowest loss. Using these interpolants, we obtain a mapping from any FLOP count _𝐶_ , to the most efficient choice of model size _𝑁_ and number of training tokens _𝐷_ such that FLOPs( _𝑁, 𝐷_ ) = _𝐶_ .<sup>4</sup> At 1500 logarithmically spaced FLOP values, we find which model size achieves the lowest loss of all models along with the required number of training tokens. Finally, we fit power laws to estimate the optimal model size and number of training tokens for any given amount of compute (see the center and right panels of Figure 2), obtaining a relationship _𝑁𝑜𝑝𝑡_ ∝ _𝐶_<sup>_𝑎_</sup> and _𝐷𝑜𝑝𝑡_ ∝ _𝐶_<sup>_𝑏_</sup> . We find that _𝑎_ = 0 _._ 50 and _𝑏_ = 0 _._ 50—as summarized in Table 2. In Section D.4, we show a head-to-head comparison at 10<sup>21</sup> FLOPs, using the model size recommended by our analysis and by the analysis of Kaplan et al. (2020)—using the model size we predict has a clear advantage.

---
## QUESTION arch-016  [A / hidden_target]
**Q:** Which expert architecture, with fine-grained segmentation and shared experts, does DeepSeek-V2 use for its FFNs, and what activation does DeepSeek-V4 apply to compute affinity scores in place of Sigmoid?

**Reference answer:** DeepSeek-V2 uses DeepSeekMoE. DeepSeek-V4 changes the affinity activation to Sqrt(Softplus(.)).

**Required facts (accepted phrases):**
- fact 0: architecture is DeepSeekMoE  | accept: ['deepseekmoe', 'deepseek moe'] | chunks: ['deepseek_2024_v2::s03::c01']
- fact 1: V4 uses Sqrt(Softplus)  | accept: ['sqrt softplus', 'softplus', 'square root of softplus'] | chunks: ['deepseek_2026_v4::s06::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2024_v2::s03::c01]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

We optimize the attention modules and Feed-Forward Networks (FFNs) within the Transformer framework (Vaswani et al., 2017) with our proposed **Multi-head Latent Attention (MLA)** and **DeepSeekMoE** . (1) In the context of attention mechanisms, the Key-Value (KV) cache of the Multi-Head Attention (MHA) (Vaswani et al., 2017) poses a significant obstacle to the inference efficiency of LLMs. Various approaches have been explored to address this issue, including Grouped-Query Attention (GQA) (Ainslie et al., 2023) and Multi-Query Attention (MQA) (Shazeer, 2019). However, these methods often compromise performance in their attempt to reduce the KV cache. In order to achieve the best of both worlds, we introduce MLA, an attention mechanism equipped with low-rank key-value joint compression. Empirically, MLA achieves superior performance compared with MHA, and meanwhile significantly reduces the KV cache during inference, thus boosting the inference efficiency. (2) For Feed-Forward Networks (FFNs), we follow the DeepSeekMoE architecture (Dai et al., 2024), which adopts fine-grained expert segmentation and shared expert isolation for higher potential in expert specialization. The DeepSeekMoE architecture demonstrates great advantages compared with conventional MoE architectures like GShard (Lepikhin et al., 2021), enabling us to train strong models at an economical cost. As we employ expert parallelism during training, we also devise supplementary mechanisms to control communication overheads and ensure load balance. By combining these two techniques, DeepSeek-V2 features strong performance (Figure 1(a)), economical training costs, and efficient inference throughput (Figure 1(b)), simultaneously.

### GOLD CHUNK [deepseek_2026_v4::s06::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **2. Architecture** > **2.1. Designs Inherited from DeepSeek-V3**

**Mixture-of-Experts.** As previous DeepSeek-series models (DeepSeek-AI, 2024; DeepSeek-AI, 2024), DeepSeek-V4 series also adopt the DeepSeekMoE paradigm (Dai et al., 2024) for FeedForward Networks (FFNs), which sets fine-grained routed experts and shared experts. Different from DeepSeek-V3, we change the activation function that computes the affinity scores from Sigmoid(·) into Sqrt(Softplus(·)). For load balancing, we also employ the auxiliary-loss-free strategy (DeepSeek-AI, 2024; Wang et al., 2024a), augmented by a slight sequence-wise balance loss that prevents extreme imbalance within individual sequences. For DeepSeek-V4, we remove the constraint on the number of routing target nodes, and carefully redesign the parallelism strategy to maintain training efficiency. Furthermore, compared with DeepSeek-V3, we replace the dense FFN layers in the initial several Transformer blocks with MoE layers that employ Hash routing (Roller et al., 2021). The Hash routing strategy determines the target experts of each token according to a predefined hash function with regard to the input token ID.

**Multi-Token Prediction.** As DeepSeek-V3, DeepSeek-V4 series also set MTP modules and objectives. Given that the MTP strategy has been validated in DeepSeek-V3, we adopt the same strategy for DeepSeek-V4 series without modification.

---
## QUESTION post-037  [A / named_chain]
**Q:** How is the advantage computed within a group in the GRPO used for DeepSeek-R1, and how does GSPO change the importance ratio?

**Reference answer:** GRPO normalizes each reward by subtracting the group mean and dividing by the group standard deviation. GSPO defines the importance ratio from sequence likelihood instead of per-token ratios.

**Required facts (accepted phrases):**
- fact 0: Group reward normalized by standard deviation  | accept: ['standard deviation', 'std', 'z-score'] | chunks: ['deepseek_2025_r1::s04::c00']
- fact 1: GSPO uses sequence likelihood ratio  | accept: ['sequence likelihood', 'sequence-level', 'sequence level'] | chunks: ['qwen_2025_gspo::s06::c00']

**Drafter notes:** Different papers.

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

### GOLD CHUNK [qwen_2025_gspo::s06::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **4 Algorithm** > **4.1 GSPO: Group Sequence Policy Optimization**

_πθ_ <u>(</u> _<u>yi</u>_ <u>,</u> _<u>t|x</u>_ , _<u>yi</u>_ <u>,</u> _<u><t</u>_ <u>)</u> While the token-level importance weight _πθ_ old ( _yi_ , _t|x_ , _yi_ , _<t_ )<sup>isproblematicinGRPO,weobservethatin</sup> _πθ_ <u>(</u> _<u>y|x</u>_ <u>)</u> the context of language generation, the _sequence-level_ importance weight _πθ_ old ( _y|x_ )<sup>has a clear theoretical</sup> meaning: it reflects how far the response _y_ sampled from _πθ_ old ( _·|x_ ) deviates from _πθ_ ( _·|x_ ), which naturally aligns with the sequence-level reward and can also serve as a meaningful indicator of the clipping mechanism.

Based on this straightforward observation, we propose the **Group Sequence Policy Optimization (GSPO)** algorithm. GSPO employs the following sequence-level optimization objective:

<!-- Start of picture text -->
1 G<br>J GSPO( θ ) =  E x∼D ,  {yi}iG =1 ∼πθ old ( ·|x ) G ∑ min � si ( θ ) A � i , clip ( si ( θ ), 1  − ε , 1 +  ε ) A � i , (5)<br>� i =1 � �<br><!-- End of picture text -->

where we adopt the group-based advantage estimation:

<!-- Start of picture text -->
� {r ( x , yi ) }iG =1�<br>A � i = r ( x , yi )  − mean , (6)<br>std � {r ( x ,  yi ) }iG =1�<br><!-- End of picture text -->

and define the importance ratio _si_ ( _θ_ ) based on sequence likelihood (Zheng et al., 2023):

<!-- Start of picture text -->
|yi|<br>|yi | 1<br>si ( θ ) = = exp ∑ log πθ ( yi , t|x , yi , <t ) . (7)<br>� ππθ old θ ( y ( yi|ix|x )) � 1 � |yi| t =1 πθ old ( yi , t|x ,  yi , <t ) �<br><!-- End of picture text -->

---
## QUESTION post-009  [A / hidden_target]
**Q:** How many preference pairs did DeepSeek curate to train its helpfulness reward model for R1, and which 2023 method argues that an explicit reward model is unnecessary because the policy and reference log-ratio already defines an implicit reward?

**Reference answer:** DeepSeek curated 66,000 preference pairs. The 2023 method is DPO (Direct Preference Optimization).

**Required facts (accepted phrases):**
- fact 0: 66,000 pairs  | accept: ['66,000', '66000', '66k'] | chunks: ['deepseek_2025_r1::s09::c01']
- fact 1: Method is DPO  | accept: ['dpo', 'direct preference optimization'] | chunks: ['rafailov_2023_dpo::s05::c00']

**Drafter notes:** Number and method name come from different papers.

### GOLD CHUNK [deepseek_2025_r1::s09::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1** > **3.1. Model-based Rewards**

**Helpful Reward Model** Regarding helpful reward model training, we first generate preference pairs by prompting DeepSeek-V3 using the arena-hard prompt format, listed in Supplementary B.2, where each pair consists of a user query along with two candidate responses. For each preference pair, we query DeepSeek-V3 four times, randomly assigning the responses as either Response A or Response B to mitigate positional bias. The final preference score is determined by averaging the four independent judgments, retaining only those pairs where the score difference (Δ) exceeds 1 to ensure meaningful distinctions. Additionally, to minimize length-related biases, we ensure that the chosen and rejected responses of the whole dataset have comparable lengths. In total, we curated 66,000 data pairs for training the reward model. The prompts used in this dataset are all non-reasoning questions and are sourced either from publicly available open-source datasets or from users who have explicitly consented to share their data for the purpose of model improvement. The architecture of our reward model is consistent with that of DeepSeek-R1, with the addition of a reward head designed to predict scalar preference scores.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑ℎ𝑒𝑙𝑝𝑓𝑢𝑙 =  𝑅𝑀ℎ𝑒𝑙𝑝𝑓𝑢𝑙 ( 𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐴 ,  𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐵 ) (5)<br><!-- End of picture text -->

The helpful reward models were trained with a batch size of 256, a learning rate of 6e-6, and for a single epoch over the training dataset. The maximum sequence length during training is set to 8192 tokens, whereas no explicit limit is imposed during reward model inference.

### GOLD CHUNK [rafailov_2023_dpo::s05::c00]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **4 Direct Preference Optimization**

Motivated by the challenges of applying reinforcement learning algorithms on large-scale problems such as fine-tuning language models, our goal is to derive a simple approach for policy optimization using preferences directly. Unlike prior RLHF methods, which learn a reward and then optimize it via RL, our approach leverages a particular choice of reward model parameterization that enables extraction of its optimal policy in closed form, without an RL training loop. As we will describe next in detail, our key insight is to leverage an analytical mapping from reward functions to optimal policies, which enables us to transform a loss function over reward functions into a loss function over policies. This change-of-variables approach avoids fitting an explicit, standalone reward model, while still optimizing under existing models of human preferences, such as the Bradley-Terry model. In essence, the policy network represents both the language model and the (implicit) reward.

**Deriving the DPO objective.** We start with the same RL objective as prior work, Eq. 3, under a general reward function _r_ . Following prior work [31, 30, 19, 15], it is straightforward to show that the optimal solution to the KL-constrained reward maximization objective in Eq. 3 takes the form:

<!-- Start of picture text -->
1<br>πr ( y | x ) = Z ( x ) π ref( y | x ) exp � β 1 r ( x, y ) � , (4)<br><!-- End of picture text -->

---
## QUESTION neg-003  [C / false_premise]
**Q:** DAPO reportedly reaches 50 points on AIME 2024 when applied to a Qwen2.5-72B base model. Which four techniques make up that recipe?

**Reference answer:** DAPO's 50 AIME 2024 result is on the Qwen2.5-32B base model, not a 72B model. It outperforms DeepSeek-R1-Zero-Qwen-32B using half the training steps.

**Required facts (accepted phrases):**
- fact 0: The base model is Qwen2.5-32B  | accept: ['qwen2.5-32b', '32b', '32 billion'] | chunks: ['yu_2025_dapo::s01::c00']

**Drafter notes:** wrong model size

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
## QUESTION arch-040  [A / distant_connection]
**Q:** Why is autoregressive decoding limited by loading keys and values at every step, and what does DeepSeek-V2's compression scheme do with its up-projection matrices so keys and values need not even be materialized?

**Reference answer:** Decoding is limited by memory bandwidth, because keys and values must be reloaded each step. In MLA the key up-projection is absorbed into the query projection and the value up-projection into the output projection.

**Required facts (accepted phrases):**
- fact 0: decoding is memory-bandwidth bound  | accept: ['memory bandwidth', 'memory-bandwidth'] | chunks: ['ainslie_2023_gqa::s02::c00']
- fact 1: up-projections absorbed into W_Q and W_O  | accept: ['absorbed', 'absorb', 'absorbed into'] | chunks: ['deepseek_2024_v2::s07::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [ainslie_2023_gqa::s02::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **1 Introduction**

Autoregressive decoder inference is a severe bottleneck for Transformer models due to the memory bandwidth overhead from loading decoder weights and all attention keys and values at every decoding step (Shazeer, 2019; Pope et al., 2022; de Jong et al., 2022). The memory bandwidth from loading keys and values can be sharply reduced through _multi-query attention_ (Shazeer, 2019), which uses multiple query heads but single key and value heads.

However, multi-query attention (MQA) can lead to quality degradation and training instability, and it may not be feasible to train separate models optimized for quality and inference. Moreover, while some language models already use multiquery attention, such as PaLM (Chowdhery et al., 2022), many do not, including publicly available language models such as T5 (Raffel et al., 2020) and LLaMA (Touvron et al., 2023).

This work contains two contributions for faster inference with large language models. First, we

> _∗_ Equal contribution.

> _†_ University of Southern California. Work done at Google Research.

show that language model checkpoints with multihead attention (MHA) can be _uptrained_ (Komatsuzaki et al., 2022) to use MQA with a small fraction of original training compute. This presents a cost-effective method to obtain fast multi-query as well as high-quality MHA checkpoints.

Second, we propose grouped-query attention (GQA), an interpolation between multi-head and multi-query attention with single key and value heads _per subgroup of query heads_ . We show that uptrained GQA achieves quality close to multihead attention while being almost as fast as multiquery attention.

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
## QUESTION arch-085  [B / single_fact]
**Q:** Which non-negative function did Katharopoulos et al. propose for linear attention, as cited by RoFormer?

**Reference answer:** They proposed phi(x) = elu(x) + 1.

**Required facts (accepted phrases):**
- fact 0: elu(x)+1  | accept: ['elu', 'elu(x)+1', 'elu x 1'] | chunks: ['su_2021_rope::s10::c01']

**Drafter notes:** Single chunk.

### GOLD CHUNK [su_2021_rope::s10::c01]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **3 Proposed approach** > **3.3 Properties of RoPE**

where _ϕ_ ( _·_ ) _, φ_ ( _·_ ) are usually non-negative functions. The authors of Katharopoulos et al. [2020] have proposed _ϕ_ ( _x_ ) = _φ_ ( _x_ ) = elu( _x_ )+1 and first computed the multiplication between keys and values using the associative property of matrix multiplication. A softmax function is used in Shen et al. [2021] to normalize queries and keys separately before the inner product, which is equivalent to _ϕ_ ( **_q_** _i_ ) = softmax( **_q_** _i_ ) and _ϕ_ ( **_k_** _j_ ) = exp( **_k_** _j_ ). For more details about linear attention, we encourage readers to refer to original papers. In this section, we focus on discussing incorporating RoPE with Equation (18). Since RoPE injects position information by rotation, which keeps the norm of hidden representations unchanged, we can combine RoPE with linear attention by multiplying the rotation matrix with the outputs of the non-negative functions.

<!-- Start of picture text -->
� Nn =1 � R d Θ ,m ϕ ( q m ) �⊺� R d Θ ,n φ ( k n ) � v n<br>Attention( Q ,  K ,  V ) m = . (19)<br>� Nn =1 ϕ ( q m )⊺ φ ( k n )<br><!-- End of picture text -->

It is noteworthy that we keep the denominator unchanged to avoid the risk of dividing zero, and the summation in the numerator could contain negative terms. Although the weights for each value **_v_** _i_ in Equation (19) are not strictly probabilistic normalized, we kindly argue that the computation can still model the importance of values.

---
## QUESTION neg-023  [C / missing_fact]
**Q:** What value of beta2 does the original Transformer use with the Adam optimizer?

**Reference answer:** The indexed text covers Transformer but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for 0.98, Adam optimizer section, Loshchilov: no hits. Optimizer section not indexed.

---
## QUESTION cross-036  [A / named_chain]
**Q:** What maximum context length does ProLong reach, and what context length do Gemma 3 models (except the 1B) support?

**Reference answer:** ProLong reaches 512K tokens; Gemma 3 models support 128K tokens (the 1B model 32K).

**Required facts (accepted phrases):**
- fact 0: ProLong reaches 512K  | accept: ['512k', '512,000', '512k tokens'] | chunks: ['gao_2024_prolong::s04::c02', 'gao_2024_prolong::s02::c00']
- fact 1: Gemma 3 supports 128K  | accept: ['128k', '128,000', '128k tokens'] | chunks: ['gemma_2025_gemma3::s03::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [gao_2024_prolong::s04::c02]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **1 Introduction**

Our final model, **ProLong** , achieves the best performance at a 128K context length among 10B-parameter models, while taking only 5% of the data budget compared to Llama-3.1’s long-context training (Dubey et al., 2024). ProLong has a maximum context length of 512K tokens, making it one of the longest-context LMs available.<sup>2</sup>

### GOLD CHUNK [gao_2024_prolong::s02::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **Abstract**

We study continued training and supervised fine-tuning (SFT) of a language model (LM) to make effective use of long-context information. We first establish a reliable evaluation protocol to guide model development— instead of perplexity or simple needle-in-a-haystack (NIAH) tests, we use a broad set of long-context downstream tasks, and we evaluate models after SFT as this better reveals long-context abilities. Supported by our robust evaluations, we run thorough experiments to decide the data mix for continued pre-training, the instruction tuning dataset, and many other design choices such as position extrapolation. We find that (1) code repositories and books are excellent sources of long data, but it is crucial to combine them with high-quality short-context data; (2) training with a sequence length beyond the evaluation length boosts long-context performance; (3) for SFT, using only short instruction datasets yields strong performance on long-context tasks. Our final model, **ProLong-8B** , which is initialized from Llama-3 and trained on 40B tokens, demonstrates state-of-the-art longcontext performance among similarly sized models at a length of 128K. ProLong outperforms Llama-3.1-8B-Instruct on the majority of long-context tasks despite using only 5% as many tokens during long-context training. Additionally, ProLong can effectively process up to 512K tokens, one of the longest context windows of publicly available LMs.<sup>1</sup>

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
## QUESTION neg-032  [C / missing_fact]
**Q:** How many rollout steps does DAPO use for its linear learning-rate warm-up?

**Reference answer:** The indexed text covers DAPO but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for AdamW, learning rate, warm-up over 20: no hits for DAPO.

---
## QUESTION post-048  [A / named_chain]
**Q:** Roughly what percent of activated experts in Qwen3-30B-A3B-Base change after one RL gradient update, and what does DAPO's Dynamic Sampling filter out of each batch?

**Reference answer:** About 10% of the experts change. Dynamic Sampling filters out prompts whose sampled outputs all have accuracy 1 or accuracy 0.

**Required facts (accepted phrases):**
- fact 0: About 10% of experts change  | accept: ['10%', '10 percent', 'ten percent'] | chunks: ['qwen_2025_gspo::s11::c00']
- fact 1: Prompts with accuracy 0 or 1 are filtered  | accept: ['accuracy equal to 1', 'accuracy of 1', 'accuracy 1', 'all correct', 'accuracy equal to 0', 'accuracy of 0'] | chunks: ['yu_2025_dapo::s09::c00']

**Drafter notes:** Different papers.

### GOLD CHUNK [qwen_2025_gspo::s11::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.3 Benefit of GSPO for MoE Training**

**Background** Compared to the RL training of dense models, the sparse activation nature of MoE models introduces unique stability challenges. In particular, we found that when adopting the GRPO algorithm, the _expert-activation volatility_ of MoE models can prevent RL training from converging properly. To be specific, after one or more gradient updates, the experts activated for the same response can change significantly. For example, with the 48-layer Qwen3-30B-A3B-Base model, after each RL gradient update and for the same rollout sample, there are roughly 10% of the experts activated under the new policy _πθ_ that are different from those under the old policy _πθ_ old. This phenomenon, which becomes more _πθ_ <u>(</u> _<u>yi</u>_ <u>,</u> _<u>t|x</u>_ , _<u>yi</u>_ <u>,</u> _<u><t</u>_ <u>)</u> prominent in deeper MoE models, makes the token-level importance ratios _wi_ , _t_ ( _θ_ ) = _πθ_ old ( _yi_ , _t|x_ , _yi_ , _<t_ ) fluctuate drastically and further invalidates them, as discussed in § 3 and 4.2, consequently hindering the normal convergence of RL training.

### GOLD CHUNK [yu_2025_dapo::s09::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.2 The More the Merrier: Dynamic Sampling**

Existing RL algorithm suffers from the gradient-decreasing problem when some prompts have accuracy equal to 1. For example for GRPO, if all outputs _{oi}_<sup>_G_</sup> _i_ =1<sup>ofaparticularpromptarecorrectandreceivethesame</sup> reward, the resulting advantage for this group is _zero_ . A zero advantage results in zero policy gradients, shrinking the magnitude and increasing the noise sensitivity of the batch gradient, thereby degrading sample efficiency. Empirically, the number of samples with accuracy equal to 1 continues to increase, as shown in Figure 3b. This means that the effective number of prompts in each batch keeps decreasing, which can lead to larger variance in gradient and dampens the gradient signals for model training.

To this end, we propose to **over-sample and filter out prompts with the accuracy equal to 1 and 0** as illustrated in Equation 11, leaving all prompts in the batch with effective gradients and keeping a consistent number of prompts. The sampling cost for each batch is dynamic. Before training, we keep sampling until the batch is fully filled with samples whose accuracy is neither 0 nor 1.

<!-- Start of picture text -->
J DAPO( θ ) = E( q,a ) ∼D,{oi}Gi =1 ∼πθ old ( ·|q )<br>G |oi|<br>1<br>� � min � ri,t ( θ )  A ˆ i,t, clip� ri,t ( θ ) ,  1  − ε low ,  1 +  ε high� A ˆ i,t (11)<br>� � Gi =1 |oi| i =1 t =1 � �<br>s.t. 0  <<br>��� {oi |  is_equivalent ( a, oi ) } ��� < G.<br><!-- End of picture text -->

5

---
## QUESTION arch-053  [A / named_chain]
**Q:** Engram applies RMSNorm to which two projections before computing its scalar gate, and what fraction p of inputs does pRMSNorm use to estimate RMS in practice?

**Reference answer:** Engram normalizes the Query and the Key. pRMSNorm works in practice with a partial ratio of 6.25%.

**Required facts (accepted phrases):**
- fact 0: RMSNorm on Query and Key  | accept: ['query and key', 'key and query', 'queries and keys'] | chunks: ['deepseek_2026_engram::s05::c00']
- fact 1: pRMSNorm uses 6.25%  | accept: ['6.25%', '6.25 percent'] | chunks: ['zhang_2019_rmsnorm::s08::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2026_engram::s05::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.3. Context-aware Gating**

The retrieved embeddings **e** _𝑡_ serve as context-independent priors. Being static, however, they inherently lack contextual adaptability and may suffer from noise due to hash collisions or polysemy (Haber and Poesio, 2024). To enhance expressivity and resolve this ambiguity, we employ a context-aware gating mechanism inspired by Attention (Bahdanau et al., 2015; Vaswani et al., 2017). Specifically, we utilize the current hidden state **h** _𝑡_ —which has aggregated global context via preceding attention layers—as a dynamic Query, while the retrieved memory **e** _𝑡_ serves as the source for both Key and Value projections:

<!-- Start of picture text -->
k 𝑡 =  W 𝐾 e 𝑡 , v 𝑡 =  W 𝑉 e 𝑡 (3)<br><!-- End of picture text -->

where **W** _𝐾_ , **W** _𝑉_ are learnable projection matrices. To ensure gradient stability (Dehghani et al., 2023), we apply RMSNorm (Zhang and Sennrich, 2019) to the Query and Key before computing the scalar gate _𝛼𝑡_ ∈(0, 1):

<!-- Start of picture text -->
𝛼𝑡 =  𝜎 . (4)<br>� RMSNorm( h 𝑡 ) √ ⊤ 𝑑 RMSNorm( k 𝑡 ) �<br><!-- End of picture text -->

The gated output is defined as **v** ˜ _𝑡_ = _𝛼𝑡_ · **v** _𝑡_ . This design enforces semantic alignment: if the retrieved memory **e** _𝑡_ contradicts the current context **h** _𝑡_ , the gate _𝛼𝑡_ tends toward zero, effectively suppressing the noise.

Finally, to expand the receptive field and enhance the model’s non-linearity, we introduce a short, depthwise causal convolution (Gu et al., 2022; Peng et al., 2023). Let **V**<sup>˜</sup> ∈ **R**<sup>_𝑇_×</sup><sup>_𝑑_</sup> denote the sequence of gated values. Using a kernel size _𝑤_ (set to 4), dilation _𝛿_ (set to the max _𝑁_ -gram order) and SiLU activation (Elfwing et al., 2018), the final output **Y** is computed as:

### GOLD CHUNK [zhang_2019_rmsnorm::s08::c00]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **5** _p_ **RMSNorm**

The re-scaling invariance property of RMSNorm ascribes to the linearity property of RMS. Considering that neurons in one layer often have independent identically distributed structure, we argue that the RMS can be estimated on a subset of these neurons rather than all of them. We propose partial RMSNorm ( _p_ RMSNorm). Given the unnormalized input **a** , _p_ RMSNorm infers the RMS statistic

from first- _p_ % elements of **a** : RMS( **a** ) = ~~�~~ _k_ <u>1 �</u> _ki_ =1<sup>_a_</sup> _i_<sup>2</sup><sup>_,_where</sup><sup>_k_=</sup><sup>_⌈n · p⌉_denotes the number of</sup> elements used for RMS estimation. The linearity property still holds for RMS as in Eq. (6), which indicates _p_ RMSNorm shares the same invariance properties as RMSNorm as shown in Table 1.

RMS is a biased estimation of the RMS which is often inaccurate. Though theoretically _p_ RMSNorm approximates to RMSNorm, we observe gradient instability where the gradient tends to explode with small _m_ . In practice, however, models with _p_ RMSNorm can succeed in satisfactory convergence with a partial ratio of 6.25%.

---
## QUESTION post-010  [A / hidden_target]
**Q:** After step 8.2k, what maximum generation length did R1-Zero's RL use, and what name does DAPO give to its mechanism that adds a length-dependent penalty inside a penalty interval for truncated responses?

**Reference answer:** R1-Zero used a maximum length of 65,536 tokens after step 8.2k. DAPO calls its mechanism Soft Overlong Punishment.

**Required facts (accepted phrases):**
- fact 0: Max length 65,536 tokens  | accept: ['65,536', '65536', '65k'] | chunks: ['deepseek_2025_r1::s04::c01']
- fact 1: Mechanism is Soft Overlong Punishment  | accept: ['soft overlong punishment', 'overlong punishment', 'overlong reward shaping'] | chunks: ['yu_2025_dapo::s11::c01']

**Drafter notes:** One fact per paper.

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

### GOLD CHUNK [yu_2025_dapo::s11::c01]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.4 Hide and Seek: Overlong Reward Shaping**

- **Algorithm 1 DAPO** : **D** ecoupled Clip and **D** ynamic s **A** mpling **P** olicy **O** ptimization **Input** initial policy model _πθ_ ; reawrd model _R_ ; task prompts _D_ ; hyperparameters _ε_ `low` _, ε_ `high` 1: **for** step = 1,...,M **do** 2: Sample a batch _Db_ from _D_ 3: Update the old policy model _πθold ← πθ_ 4: Sample _G_ outputs _{oi}_<sup>_G_</sup> _i_ =1<sup>_∼πθ_</sup> old<sup>(</sup><sup>_·|q_)foreachquestion</sup><sup>_q∈Db_</sup> 5: Compute rewards _{ri}_<sup>_G_</sup> _i_ =1<sup>foreachsampledoutput</sup><sup>_oi_byrunning</sup><sup>_R_</sup> 6: Filter out _oi_ and add the remaining to the dynamic sampling buffer ( **Dynamic Sampling** Equation (11)) 7: **if** buffer size _nb < N_ : 8: **continue** 9: For each _oi_ in the buffer, compute _A_<sup>ˆ</sup> _i,t_ for the _t_ -th token of _oi_ (Equation (9)) 10: **for** iteration = 1, ..., _µ_ **do** 11: Update the policy model _πθ_ by maximizing the DAPO objective (Equation (8))

- **Output** _πθ_

Furthermore, we propose **Soft Overlong Punishment** (Equation 13), a length-aware penalty mechanism designed to shape the reward for truncated samples. Specifically, when the response length exceeds the predefined maximum value, we define a punishment interval. Within this interval, the longer the response, the greater the punishment it receives. This penalty is added to the original rule-based correctness reward, thereby signaling to the model to avoid excessively long responses.

<!-- Start of picture text -->
0 , |y| ≤ L max  − L cache<br>( L max −L cache) −|y|<br>R length( y ) =  − 1 , L cache , LL maxmax  −< |Ly cache | < |y| ≤ L max (13)<br><!-- End of picture text -->

7

---
## QUESTION arch-024  [A / hidden_target]
**Q:** Gemma 3 normalizes both before and after its sublayers. Which layer-norm placement analyzed by Xiong et al. corresponds to the 'before' variant, and at what rate does Kimi's paper say hidden-state magnitude grows with depth under it?

**Reference answer:** The placement is Pre-LN (PreNorm). Under it, hidden-state magnitude grows as O(L) with depth.

**Required facts (accepted phrases):**
- fact 0: placement is Pre-LN  | accept: ['pre-ln', 'pre-layer normalization', 'pre-layer norm', 'prenorm'] | chunks: ['xiong_2020_preln::s01::c03']
- fact 1: hidden magnitude grows O(L)  | accept: ['o(l)', 'linearly', 'linear in depth'] | chunks: ['kimi_2026_attnres::s03::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [xiong_2020_preln::s01::c03]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **1. Introduction**

are large. Therefore, without the warm-up stage, directly using a large learning rate to those parameters can make the optimization process unstable. Using a warm-up stage and training the model with small learning rates practically avoid this problem. Extensive experiments are provided to support our theoretical findings.

Our theory also shows that the layer normalization plays a crucial role in controlling the gradient scales. This motivates us to investigate whether there are some other ways of positioning the layer normalization that lead to well-behaved gradients. In particular, we study another variant, the Transformer with Pre-Layer Normalization (Pre-LN) (Baevski & Auli, 2018; Child et al., 2019; Wang et al., 2019). The Pre-LN Transformer puts the layer normalization inside the residual connection and equips with an additional _final-layer normalization_ before prediction (Please see Figure 1 for the differences between the two variants of the Transformer architectures). We show that at initialization, the gradients are well-behaved without any exploding or vanishing for the Pre-LN Transformer both theoretically and empirically.

### GOLD CHUNK [kimi_2026_attnres::s03::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **1 Introduction**

Standard residual connections [12] are the _de facto_ building block of modern LLMs [35, 51, 9]. The update **_h_** _l_ = **_h_** _l−_ 1 + _fl−_ 1( **_h_** _l−_ 1) is widely understood as a _gradient highway_ that lets gradients bypass transformations via identity mappings, enabling stable training at depth. Yet residuals also play a second role that has received less attention. Unrolling the recurrence shows that every layer receives the same uniformly-weighted sum of all prior layer outputs; residuals define how information aggregates across depth. Unlike sequence mixing and expert routing, which now employ learnable input-dependent weighting [53, 20, 9], this depth-wise aggregation remains governed by fixed unit weights, with no mechanism to selectively emphasize or suppress individual layer contributions.

In practice, PreNorm [60] has become the dominant paradigm, yet its unweighted accumulation causes hidden-state magnitudes to grow as _O_ ( _L_ ) with depth, progressively diluting each layer’s relative contribution [27]. Early-layer information is buried and cannot be selectively retrieved; empirically, a significant fraction of layers can be pruned with minimal loss [11]. Recent efforts such as scaled residual paths [54] and multi-stream recurrences [72] remain bound to the additive recurrence, while methods that do introduce cross-layer access [36, 56] are difficult to scale. The situation parallels the challenges that recurrent neural networks (RNNs) faced over the sequence dimension before attention mechanism provided an alternative.

---
## QUESTION arch-032  [A / distant_connection]
**Q:** Besides instability, what hardware-efficiency issue of widened unconstrained residual streams did the mHC paper flag, and which two techniques does DeepSeek-V4 use to make its mHC implementation cost-effective?

**Reference answer:** The widened stream incurs memory access overhead. DeepSeek-V4 makes mHC cost-effective with recomputation and fused kernels.

**Required facts (accepted phrases):**
- fact 0: memory access overhead  | accept: ['memory access', 'memory-access'] | chunks: ['deepseek_2025_mhc::s03::c03']
- fact 1: recomputation and fused kernels  | accept: ['recomputation', 'fused kernels', 'kernel fusion'] | chunks: ['deepseek_2026_v4::s03::c03']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_mhc::s03::c03]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

where _𝐿_ and _𝑙_ represent a deeper layer and a shallower layer, respectively. In contrast to Eq. (2), the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>in HC fails to preserve the global mean of the features.This</sup> discrepancy leads to unbounded signal amplification or attenuation, resulting in instability during large-scale training. A further consideration is that, while HC preserves computational efficiency in terms of FLOPs, the hardware efficiency concerning memory access costs for the widened residual stream remains unaddressed in the original design. These factors collectively restrict the practical scalability of HC and hinder its application in large-scale training. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), as shown in Fig. 1(c), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Specifically, _m_ HC utilizes the Sinkhorn-Knopp algorithm (Sinkhorn and Knopp, 1967) to entropically project H _𝑙_<sup>res</sup> onto the Birkhoff polytope. This operation effectively constrains the residual connection matrices within the manifold that is constituted by doubly stochastic matrices. Since the row and column sums of these matrices equal to 1, the operation H _𝑙_<sup>res</sup> **x** _𝑙_ functions as a convex combination of the input features. This characteristic facilitates a well-conditioned signal propagation where the feature mean is conserved, and the signal norm is strictly regularized, effectively mitigating the risk of vanishing or exploding signals. Furthermore, due to the closure of matrix multiplication for doubly stochastic matrices, the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>retains this conservation property.</sup> Consequently, _m_ HC effectively maintains the stability of identity mappings between arbitrary depths. To ensure efficiency, we employ kernel fusion and develop mixed precision kernels utilizing TileLang (Wang et al., 2025). Furthermore, we mitigate the memory footprint through selective recomputing and carefully overlap communication within the DualPipe schedule (Liu et al., 2024b).

### GOLD CHUNK [deepseek_2026_v4::s03::c03]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

To enable efficient training and inference for DeepSeek-V4 series as well as productive development, we introduce several infrastructure optimizations. First, we design and implement a single fused kernel for MoE modules that fully overlaps computation, communication, and memory access. Second, we employ TileLang (Wang et al., 2026), a Domain-Specific Language (DSL) to balance development productivity and runtime efficiency. Third, we provide efficient batch-invariant and deterministic kernel libraries to ensure bitwise reproducibility across training and inference. Fourth, for the training framework, we extend the autograd framework with tensor-level checkpointing for fine-grained recomputation control; and we enhance training efficiency with a hybrid ZeRO strategy for the Muon optimizer, cost-effective _m_ HC implementations via recomputation and fused kernels, and two-stage contextual parallelism to manage compressed attention. Fifth, for the inference framework, we design a heterogeneous KV cache structure with on-disk storage strategies to enable efficient shared-prefix reuse. In addition, during the post-training stage, we incorporate FP4 quantization-aware training for MoE expert weights and the indexer QK path to reduce memory and computation.

4

---
## QUESTION neg-011  [C / false_premise]
**Q:** Gemma 3 cuts KV-cache memory by interleaving one global attention layer for every three local layers, with local layers spanning 4096 tokens. How does this reduce memory at long context?

**Reference answer:** Gemma 3 uses one global layer per five local layers, and the local span is only 1024 tokens. Only the global layers attend to the long context, so the KV cache is much smaller.

**Required facts (accepted phrases):**
- fact 0: Ratio is 1 global to 5 local layers  | accept: ['5 local', 'five local', '5:1', 'five to one', 'five local layers'] | chunks: ['gemma_2025_gemma3::s02::c00']
- fact 1: Local span is 1024 tokens  | accept: ['1024', '1,024'] | chunks: ['gemma_2025_gemma3::s02::c00']

**Drafter notes:** wrong ratio and span

### GOLD CHUNK [gemma_2025_gemma3::s02::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **1. Introduction**

We present the newest version of Gemma open language models (Gemma Team, 2024a), codesigned with the family of Gemini frontier models (Gemini Team, 2023). This new version comes in sizes comparable to Gemma 2 (Gemma Team, 2024b), with the addition of a 1B model. These models are designed to run on standard consumer-grade hardware such as phones, laptops, and high-end GPUs. This version comes with several new abilities to the Gemma family; namely, multimodality, long context, and multilinguality, while preserving or surpassing the performance of prior versions.

In terms of multimodality, most Gemma 3 models are compatible with a tailored version of the SigLIP vision encoder (Zhai et al., 2023). The language models treat images as a sequence of soft tokens encoded by SigLIP. We reduce the inference cost of image processing by condensing the vision embeddings into a fixed size of 256 vectors. The encoder works at a fixed resolution and we take inspiration from LLaVA (Liu et al., 2024) to enable flexible resolutions with a Pan and Scan (P&S) method.

The second main architectural improvement is an increase in context size to 128K tokens, without reducing performance. A challenge with long context is the memory explosion of the KV cache during inference. To reduce this issue, we interleave multiple local layers between each global

layer, and assign a smaller span of only 1024 tokens to the local layers. Therefore, only the global layers attend to long context, and we have 1 global for every 5 local layers.

---
## QUESTION neg-016  [C / false_premise]
**Q:** The Let's Verify Step by Step paper released a dataset of about 80,000 step-level human feedback labels. What was the dataset used for?

**Reference answer:** The released PRM800K dataset has 800,000 step-level labels, not 80,000. It was used to train their best process reward model.

**Required facts (accepted phrases):**
- fact 0: Dataset has 800,000 labels  | accept: ['800,000', '800k', 'prm800k'] | chunks: ['lightman_2023_prm::s01::c00']

**Drafter notes:** wrong number

### GOLD CHUNK [lightman_2023_prm::s01::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **Abstract**

In recent years, large language models have greatly improved in their ability to perform complex multi-step reasoning. However, even stateof-the-art models still regularly produce logical mistakes. To train more reliable models, we can turn either to outcome supervision, which provides feedback for a final result, or process supervision, which provides feedback for each intermediate reasoning step. Given the importance of training reliable models, and given the high cost of human feedback, it is important to carefully compare the both methods. Recent work has already begun this comparison, but many questions still remain. We conduct our own investigation, finding that process supervision significantly outperforms outcome supervision for training models to solve problems from the challenging MATH dataset. Our process-supervised model solves 78% of problems from a representative subset of the MATH test set. Additionally, we show that active learning significantly improves the efficacy of process supervision. To support related research, we also release PRM800K, the complete dataset of 800,000 step-level human feedback labels used to train our best reward model.

---
## QUESTION post-032  [A / distant_connection]
**Q:** DPO initializes its reference policy as the SFT model when one exists. What does it do when no SFT model is available, and from which kind of policies does most of InstructGPT's comparison data come?

**Reference answer:** Without an SFT model, DPO initializes the reference by maximizing the likelihood of preferred completions. Most of InstructGPT's comparison data comes from its supervised (SFT) policies.

**Required facts (accepted phrases):**
- fact 0: Maximize likelihood of preferred completions  | accept: ['maximizing likelihood', 'maximum likelihood', 'likelihood of preferred', 'likelihood of the preferred'] | chunks: ['rafailov_2023_dpo::s05::c04']
- fact 1: InstructGPT comparisons come from supervised policies  | accept: ['supervised policies', 'sft policies', 'supervised policy'] | chunks: ['ouyang_2022_instructgpt::s04::c00']

**Drafter notes:** Both papers tie preference data to the SFT policy; facts split.

### GOLD CHUNK [rafailov_2023_dpo::s05::c04]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **4 Direct Preference Optimization**

**DPO outline.** The general DPO pipeline is as follows: 1) Sample completions _y_ 1 _, y_ 2 _∼ π_ ref( _· | x_ ) for every prompt _x_ , label with human preferences to construct the offline dataset of preferences _D_ = _{x_<sup>(</sup><sup>_i_)</sup> _, yw_<sup>(</sup><sup>_i_)</sup><sup>_, y_</sup> _l_<sup>)(</sup><sup>_i_)</sup><sup>_}N_</sup> _i_ =1<sup>and 2) optimize the language model</sup><sup>_πθ_to minimize</sup><sup>_L_DPOfor the given</sup> _π_ ref and _D_ and desired _β_ . In practice, one would like to reuse preference datasets publicly available, rather than generating samples and gathering human preferences. Since the preference datasets are sampled using _π_<sup>SFT</sup> , we initialize _π_ ref = _π_<sup>SFT</sup> whenever available. However, when _π_<sup>SFT</sup> is not available, we initialize _π_ ref by maximizing likelihood of preferred completions ( _x, yw_ ), that is, _π_ ref = arg max _π_ E _x,yw∼D_ [log _π_ ( _yw | x_ )]. This procedure helps mitigate the distribution shift between the true reference distribution which is unavailable, and _π_ ref used by DPO. Further details related to the implementation and hyperparameters can be found in Appendix B.

### GOLD CHUNK [ouyang_2022_instructgpt::s04::c00]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **3 Methods and experimental details** > **3.1 High-level methodology**

Our methodology follows that of Ziegler et al. (2019) and Stiennon et al. (2020), who applied it in the stylistic continuation and summarization domains. We start with a pretrained language model (Radford et al., 2019; Brown et al., 2020; Fedus et al., 2021; Rae et al., 2021; Thoppilan et al., 2022), a distribution of prompts on which we want our model to produce aligned outputs, and a team of trained human labelers (see Sections 3.4 for details). We then apply the following three steps (Figure 2).

**Step 1: Collect demonstration data, and train a supervised policy.** Our labelers provide demonstrations of the desired behavior on the input prompt distribution (see Section 3.2 for details on this distribution). We then fine-tune a pretrained GPT-3 model on this data using supervised learning.

**Step 2: Collect comparison data, and train a reward model.** We collect a dataset of comparisons between model outputs, where labelers indicate which output they prefer for a given input. We then train a reward model to predict the human-preferred output.

**Step 3: Optimize a policy against the reward model using PPO.** We use the output of the RM as a scalar reward. We fine-tune the supervised policy to optimize this reward using the PPO algorithm (Schulman et al., 2017).

Steps 2 and 3 can be iterated continuously; more comparison data is collected on the current best policy, which is used to train a new RM and then a new policy. In practice, most of our comparison data comes from our supervised policies, with some coming from our PPO policies.

---
## QUESTION post-067  [B / single_fact]
**Q:** What type of objective does DPO use to optimize the policy directly on preference data?

**Reference answer:** A simple binary cross-entropy objective.

**Required facts (accepted phrases):**
- fact 0: Binary cross-entropy  | accept: ['binary cross-entropy', 'binary cross entropy', 'cross-entropy', 'cross entropy'] | chunks: ['rafailov_2023_dpo::s02::c01']

**Drafter notes:** Single chunk.

### GOLD CHUNK [rafailov_2023_dpo::s02::c01]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **1 Introduction**

we will show that the RL-based objective used by existing methods can be optimized exactly with a simple binary cross-entropy objective, greatly simplifying the preference learning pipeline.

At a high level, existing methods instill the desired behaviors into a language model using curated sets of human preferences representing the types of behaviors that humans find safe and helpful. This preference learning stage occurs after an initial stage of large-scale unsupervised pre-training on a large text dataset. While the most straightforward approach to preference learning is supervised fine-tuning on human demonstrations of high quality responses, the most successful class of methods is reinforcement learning from human (or AI) feedback (RLHF/RLAIF; [12, 2]). RLHF methods fit a reward model to a dataset of human preferences and then use RL to optimize a language model policy to produce responses assigned high reward without drifting excessively far from the original model. While RLHF produces models with impressive conversational and coding abilities, the RLHF pipeline is considerably more complex than supervised learning, involving training multiple LMs and sampling from the LM policy in the loop of training, incurring significant computational costs.
