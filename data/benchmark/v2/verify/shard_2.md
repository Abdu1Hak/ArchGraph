# Verification shard 2 of 6 (56 questions)

---
## QUESTION arch-059  [A / named_chain]
**Q:** To what hidden width did the GLU-variant study reduce d_ff for its three-matrix FFNs, and what model dimension did the original Transformer use for all sublayer outputs?

**Reference answer:** The GLU variants used d_ff = 2048. The original Transformer used d_model = 512.

**Required facts (accepted phrases):**
- fact 0: GLU d_ff reduced to 2048  | accept: ['2048', '2,048'] | chunks: ['shazeer_2020_glu::s05::c00']
- fact 1: original d_model 512  | accept: ['512', '512-dimensional'] | chunks: ['vaswani_2017_transformer::s06::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [shazeer_2020_glu::s05::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **3 Experiments on Text-to-Text Transfer Transformer (T5)** > **3.1 Model Architecture**

We use the same code base, model architecture, and training task as the base model from [Raffel et al., 2019]. The encoder and decoder each consist of 12 layers, with _dmodel_ = 768. For the attention layers, _h_ = 12 and _dk_ = _dv_ = 64. The FFN layers have hidden size _dff_ = 3072. As we describe above, for the GLU-variant-based FFN layers, which have thee weight matrices instead of two, we reduce the hidden layer to _dff_ = 2048, so as to maintain the same parameter and operation counts as the base model.

Table 1: Heldout-set log-perplexity for Transformer models on the segment-filling task from [Raffel et al., 2019]. All models are matched for parameters and computation.

|Training Steps|65,536|524,288|
|---|---|---|
|FFNReLU(_baseline_)|1.997 (0.005)|1.677|
|FFNGELU|1.983 (0.005)|1.679|
|FFNSwish|1.994 (0.003)|1.683|
|FFNGLU|1.982 (0.006)|1.663|
|FFNBilinear|1.960 (0.005)|1.648|
|FFNGEGLU|**1.942** (0.004)|**1.633**|
|FFNSwiGLU|**1.944** (0.010)|**1.636**|
|FFNReGLU|1.953 (0.003)|1.645|

2

### GOLD CHUNK [vaswani_2017_transformer::s06::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.1 Encoder and Decoder Stacks**

**Encoder:** The encoder is composed of a stack of _N_ = 6 identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, positionwise fully connected feed-forward network. We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is LayerNorm( _x_ + Sublayer( _x_ )), where Sublayer( _x_ ) is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension _d_ model = 512.

**Decoder:** The decoder is also composed of a stack of _N_ = 6 identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Similar to the encoder, we employ residual connections around each of the sub-layers, followed by layer normalization. We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position _i_ can depend only on the known outputs at positions less than _i_ .

---
## QUESTION infra-053  [B / single_fact]
**Q:** In the architecture-scaling paper's example of fixed parameter and token budgets, how many training tokens does the 7B model use?

**Reference answer:** 14T tokens.

**Required facts (accepted phrases):**
- fact 0: 14T tokens  | accept: ['14t', '14 trillion', '14t tokens'] | chunks: ['bian_2025_arch_scaling::s04::c01']

**Drafter notes:** single chunk

### GOLD CHUNK [bian_2025_arch_scaling::s04::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 2 BACKGROUND

In this paper, we do not address how to optimally allocate compute between model size and training data under a fixed compute budget. Instead, our focus is on identifying model architectures that optimize inference efficiency and accuracy under fixed parameter and token budgets. For example, given a model with 7B parameters trained on 14T tokens, we study how to design an architecture that satisfies both efficiency and accuracy requirements.

---
## QUESTION arch-051  [A / named_chain]
**Q:** At a one-million-token context, what fraction of DeepSeek-V3.2's single-token FLOPs does V4-Pro need, and what complexity does DSA give the main attention of V3.2?

**Reference answer:** V4-Pro needs only 27% of V3.2's single-token FLOPs. DSA reduces core attention complexity from O(L^2) to O(Lk).

**Required facts (accepted phrases):**
- fact 0: V4-Pro uses 27% of FLOPs  | accept: ['27%', '27 percent'] | chunks: ['deepseek_2026_v4::s03::c04']
- fact 1: DSA gives O(Lk) complexity  | accept: ['o(lk)', 'o lk', 'o(l k)', 'lk'] | chunks: ['deepseek_2025_v32_dsa::s06::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2026_v4::s03::c04]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

By employing hybrid CSA and HCA, along with precision optimizations on computation and storage, DeepSeek-V4 series achieve significantly lower inference FLOPs and a substantially reduced KV cache size compared with DeepSeek-V3.2, especially in long-context settings. The right part of Figure 1 demonstrates the estimated single-token inference FLOPs and accumulated KV cache size of DeepSeek-V3.2 and DeepSeek-V4 series. In the scenario of 1M-token context, even DeepSeek-V4-Pro, which has a larger number of activated parameters, attains only 27% of the single-token FLOPs (measured in equivalent FP8 FLOPs) and 10% of the KV cache size relative to DeepSeek-V3.2. Furthermore, DeepSeek-V4-Flash, with its smaller number of activated parameters, pushes efficiency even further: in the 1M-token context setting, it achieves only 10% of the single-token FLOPs and 7% of the KV cache size compared with DeepSeek-V3.2. Additionally, for DeepSeek-V4 series, the routed expert parameters utilize FP4 precision. While the peak FLOPs for FP4 × FP8 operations are currently the same as FP8 × FP8 on existing hardware, they can theoretically be implemented to be 1/3 more efficient on future hardware, which will further enhance the efficiency of DeepSeek-V4 series.

### GOLD CHUNK [deepseek_2025_v32_dsa::s06::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.3. Inference Costs**

DSA reduces the core attention complexity of the main model from O<sup>�</sup> _𝐿_<sup>2�</sup> to O( _𝐿𝑘_ ), where _𝑘_ (≪ _𝐿_ ) is the number of selected tokens. Although the lightning indexer still has a complexity of O<sup>�</sup> _𝐿_<sup>2�</sup> , it requires much less computation compared with MLA in DeepSeek-V3.1-Terminus. Combined with our optimized implementation, DSA achieves a significant end-to-end speedup in long-context scenarios. Figure 3 presents how token costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2 vary with the token position in the sequence. These costs are estimated from benchmarking the actual service deployed on H800 GPUs, at a rental price of 2 USD per GPU hour. Note that for short-sequence prefilling, we specially implement a masked MHA mode to simulate DSA, which can achieve higher efficiency under short-context conditions.

---
## QUESTION post-013  [A / hidden_target]
**Q:** ProLong's SFT stage relies on a short instruction dataset. Which dataset is it, and how many training prompts were in InstructGPT's SFT dataset?

**Reference answer:** ProLong fine-tunes on UltraChat. InstructGPT's SFT dataset has about 13k training prompts.

**Required facts (accepted phrases):**
- fact 0: Dataset is UltraChat  | accept: ['ultrachat', 'ultra chat'] | chunks: ['gao_2024_prolong::s07::c01']
- fact 1: InstructGPT SFT has about 13k prompts  | accept: ['13k', '13,000', '13 thousand'] | chunks: ['ouyang_2022_instructgpt::s05::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [gao_2024_prolong::s07::c01]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations** > **2.2 Evaluating after supervised fine-tuning**

Figure 2: Some long-context improvements are only observed when evaluating after SFT. We report the mean and std over two training runs.

We dive deeper into supervised fine-tuning in §5 and explore different training datasets, as well as the use of synthetic long instruction data. However, we find that simply fine-tuning on UltraChat remains a surprisingly competitive choice.

### GOLD CHUNK [ouyang_2022_instructgpt::s05::c01]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **3 Methods and experimental details** > **3.2 Dataset**

- **User-based:** We had a number of use-cases stated in waitlist applications to the OpenAI API. We asked labelers to come up with prompts corresponding to these use cases.

From these prompts, we produce three different datasets used in our fine-tuning procedure: (1) our SFT dataset, with labeler demonstrations used to train our SFT models, (2) our RM dataset, with labeler rankings of model outputs used to train our RMs, and (3) our PPO dataset, without any human labels, which are used as inputs for RLHF fine-tuning. The SFT dataset contains about 13k training prompts (from the API and labeler-written), the RM dataset has 33k training prompts (from the API and labeler-written), and the PPO dataset has 31k training prompts (only from the API). More details on dataset sizes are provided in Table 6.

To give a sense of the composition of our dataset, in Table 1 we show the distribution of use-case categories for our API prompts (specifically the RM dataset) as labeled by our contractors. Most of the use-cases have are generative, rather than classification or QA. We also show some illustrative prompts (written by researchers to mimic the kinds of prompts submitted to InstructGPT models) in Table 2; more prompts submitted to InstructGPT models are shown in Appendix A.2.1, and prompts submitted to GPT-3 models are shown in Appendix A.2.2. We provide more details about our dataset in Appendix A.

---
## QUESTION neg-027  [C / missing_fact]
**Q:** How many epochs of finetuning were used to train the SL-CAI models in Constitutional AI?

**Reference answer:** The indexed text covers CAI but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for one epoch, epoch, 1024 sequences in the CAI paper: no hits.

---
## QUESTION arch-086  [B / single_fact]
**Q:** Up to what multiple of 2*pi do the wavelengths of the original Transformer's sinusoidal positional encoding extend?

**Reference answer:** The wavelengths form a geometric progression from 2*pi to 10000 * 2*pi.

**Required facts (accepted phrases):**
- fact 0: 10000 * 2pi  | accept: ['10000', '10,000'] | chunks: ['vaswani_2017_transformer::s14::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [vaswani_2017_transformer::s14::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.5 Positional Encoding**

Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence. To this end, we add "positional encodings" to the input embeddings at the bottoms of the encoder and decoder stacks. The positional encodings have the same dimension _d_ model as the embeddings, so that the two can be summed. There are many choices of positional encodings, learned and fixed [9].

In this work, we use sine and cosine functions of different frequencies:

<!-- Start of picture text -->
PE ( pos, 2 i ) =  sin ( pos/ 10000 2 i/d model )<br>PE ( pos, 2 i +1) =  cos ( pos/ 10000 2 i/d model )<br><!-- End of picture text -->

where _pos_ is the position and _i_ is the dimension. That is, each dimension of the positional encoding corresponds to a sinusoid. The wavelengths form a geometric progression from 2 _π_ to 10000 _·_ 2 _π_ . We chose this function because we hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset _k_ , _PEpos_ + _k_ can be represented as a linear function of _PEpos_ .

We also experimented with using learned positional embeddings [9] instead, and found that the two versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version because it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training.

---
## QUESTION arch-028  [A / distant_connection]
**Q:** Why does unconstrained mixing in a widened residual stream break the identity-mapping property across layers, and which classic gated residual variant, cited by Kimi's Attention Residuals paper, interpolates between the transformation and the identity path with a learned gate?

**Reference answer:** The composite of the unconstrained residual matrices fails to preserve the global mean of the features, causing unbounded amplification or attenuation. The gated variant is Highway networks.

**Required facts (accepted phrases):**
- fact 0: composite mapping loses global mean, signals explode or vanish  | accept: ['global mean', 'unbounded', 'amplification', 'explode'] | chunks: ['deepseek_2025_mhc::s03::c03']
- fact 1: gated variant is Highway networks  | accept: ['highway', 'highway networks'] | chunks: ['kimi_2026_attnres::s06::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_mhc::s03::c03]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

where _𝐿_ and _𝑙_ represent a deeper layer and a shallower layer, respectively. In contrast to Eq. (2), the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>in HC fails to preserve the global mean of the features.This</sup> discrepancy leads to unbounded signal amplification or attenuation, resulting in instability during large-scale training. A further consideration is that, while HC preserves computational efficiency in terms of FLOPs, the hardware efficiency concerning memory access costs for the widened residual stream remains unaddressed in the original design. These factors collectively restrict the practical scalability of HC and hinder its application in large-scale training. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), as shown in Fig. 1(c), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Specifically, _m_ HC utilizes the Sinkhorn-Knopp algorithm (Sinkhorn and Knopp, 1967) to entropically project H _𝑙_<sup>res</sup> onto the Birkhoff polytope. This operation effectively constrains the residual connection matrices within the manifold that is constituted by doubly stochastic matrices. Since the row and column sums of these matrices equal to 1, the operation H _𝑙_<sup>res</sup> **x** _𝑙_ functions as a convex combination of the input features. This characteristic facilitates a well-conditioned signal propagation where the feature mean is conserved, and the signal norm is strictly regularized, effectively mitigating the risk of vanishing or exploding signals. Furthermore, due to the closure of matrix multiplication for doubly stochastic matrices, the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>retains this conservation property.</sup> Consequently, _m_ HC effectively maintains the stability of identity mappings between arbitrary depths. To ensure efficiency, we employ kernel fusion and develop mixed precision kernels utilizing TileLang (Wang et al., 2025). Furthermore, we mitigate the memory footprint through selective recomputing and carefully overlap communication within the DualPipe schedule (Liu et al., 2024b).

### GOLD CHUNK [kimi_2026_attnres::s06::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **2 Motivation** > **2.1 Training Deep Networks via Residuals**

**Residual Learning.** Residual learning [12] proves to be a critical technique in training deep networks as it allows gradients to bypass transformations. Specifically, each layer updates the hidden state as:

<!-- Start of picture text -->
h l =  h l− 1 +  fl− 1( h l− 1)<br><!-- End of picture text -->

Expanding this recurrence, the hidden state at layer _l_ is the sum of the embedding and all preceding layer outputs: **_h_** _l_ = **_h_** 1 +<sup>�</sup><sup>_l_</sup> _i_<sup>_−_</sup> =1<sup>1</sup><sup>_fi_(</sup><sup>**_h_**</sup><sup>_i_).The key insight behind residual connections is</sup><sup>_identity mapping_:each layer preserves a direct</sup> path for both information and gradients to flow unchanged. During back-propagation, the gradient with respect to an intermediate hidden state is:

<!-- Start of picture text -->
L− 1<br>∂L<br>= ∂L · I  + ∂fj<br>�<br>∂ h l ∂ h L � ∂ h j �<br>j = l<br><!-- End of picture text -->

Expanding this product yields **I** plus higher-order terms involving the layer Jacobians _∂fj/∂_ **_h_** _j_ . The identity term is always preserved, providing a direct gradient path from the loss to any layer regardless of depth.

**Generalizing Residuals.** While effective, the fixed unit coefficients in the residual update treat every layer’s contribution uniformly, offering no mechanism to adapt the mixing across depth. Highway networks [45] relax this by introducing learned element-wise gates:

<!-- Start of picture text -->
h l = (1  − g l )  ⊙ h l− 1 +  g l ⊙ fl− 1( h l− 1)<br><!-- End of picture text -->

---
## QUESTION arch-084  [B / single_fact]
**Q:** For how many steps did the GLU-variants study pre-train on the C4 span-filling objective?

**Reference answer:** It pre-trained for 524,288 steps.

**Required facts (accepted phrases):**
- fact 0: 524,288 steps  | accept: ['524288', '524,288'] | chunks: ['shazeer_2020_glu::s06::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [shazeer_2020_glu::s06::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **3 Experiments on Text-to-Text Transfer Transformer (T5)** > **3.2 Pre-Training and Perplexity Results**

Identically to [Raffel et al., 2019], we pre-train for 524,288 steps on the span-filling objective on the C4 dataset. Each training batch consists of 128 examples, each of which has an input of 512 tokens and an output of 114 tokens, the output containing multiple spans of tokens which were deleted from the input<sup>2</sup> . Similarly to [Raffel et al., 2019], we use the Adafactor optimizer [Shazeer and Stern, 2018] and an inversesquare-root learning-rate schedule. We also decay the learning rate linearly for the final 10 percent of the training steps. Our main departure from [Raffel et al., 2019] is that we use no dropout during pre-training. We find this to produce superior results. We compute the log-perplexity on the training objective on a heldout shard of C4, which we believe to be a good indicator of model quality. For each model architecture, we also trained four models for a shorter period (65,536 steps) to measure inter-run variability. The results are listed in table 1. The GEGLU and SwiGLU variants produce the best perplexities.

---
## QUESTION infra-052  [A / named_chain]
**Q:** On Blackwell, shared memory traffic and exponentials exceed MMA compute by what range, per the FlashAttention-4 paper, and what share of the matmul cycle can the exponential take on H100 in FlashAttention-3's example?

**Reference answer:** On Blackwell they exceed MMA time by 25-60%. In FlashAttention-3's H100 example the exponential can take about 50% of the matmul cycle.

**Required facts (accepted phrases):**
- fact 0: Exceeds MMA by 25-60%  | accept: ['25-60%', '25 to 60', '25-60 percent'] | chunks: ['shah_2026_flashattention4::s02::c02']
- fact 1: About 50% of the matmul cycle  | accept: ['50%', '50 percent'] | chunks: ['shah_2024_flashattention3::s07::c02']

**Drafter notes:** fa4 s02c02 vs fa3 s07c02.

### GOLD CHUNK [shah_2026_flashattention4::s02::c02]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **1 Introduction**

A critical trend in accelerator evolution is the asymmetric scaling of hardware units. Although Blackwell B200 doubles the tensor core throughput compared to Hopper H100 (2.25 PFLOPS vs. 1 PFLOPS for FP16/BF16), other functional units (shared memory bandwidth, exponential units, and integer/floating point ALUs) scale more slowly or remain unchanged. As a result, non-MMA resources emerge as bottlenecks. Our roofline analysis (Sections 3.1 and 3.2) reveals that for typical attention workloads on Blackwell, surprisingly, shared memory traffic and exponential operations now dominate execution time, exceeding MMA compute by 25-60%. Additionally, Blackwell introduces new architectural features: 256 KB of tensor memory (TMEM) per SM for storing intermediate tensor core results, 128 _×_ 128 MMA tiles (double the area of Hopper’s 64 _×_ 128), and fully asynchronous tensor core operations that write directly to TMEM. Simply porting existing attention algorithms to this new hardware either leaves significant performance on the table or is impossible due to lack of forward compatibility for Hopper MMA instructions.

To this end, we propose FlashAttention-4, which co-designs the algorithm and kernel implementation to address the shifting bottlenecks in modern GPU architectures. Rather than treating hardware as a uniform compute resource, we explicitly identify and mitigate bottlenecks in non-matmul units through algorithmic innovations:

1. **Redesigned pipeline for maximum overlap:** We develop new software pipelines for both forward and backward passes that exploit Blackwell’s fully asynchronous MMA operations and larger tile sizes to maximize overlap between tensor cores, softmax computation, and memory operations.

### GOLD CHUNK [shah_2024_flashattention3::s07::c02]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

For our implementation of Algorithm 1 on Hopper, we use `setmaxnreg` for (de)allocations, TMA for loads of **Q** _𝑖_ and { **K** _𝑗 ,_ **V** _𝑗_ }0≤ _𝑗<𝑇𝑐_ , and WGMMA to execute the GEMMs in the consumer mainloop, with the SS or RS prefix indicating whether the first operand is sourced from shared memory or register file. For interpreting the execution flow of Algorithm 1, note that issuing TMA loads does not stall on the completion of other loads due to asynchrony. Moreover, in the producer mainloop, no waits will be issued for the first _𝑠_ iterations as the buffer gets filled.

**Pingpong scheduling** The asynchronous nature of WGMMA and TMA, along with warp-specialization, opens up the opportunity to overlap the softmax computation of one warpgroup with the GEMM of another warpgroup. To motivate this, notice that non-matmul operations have much lower throughput than matmul operations on modern hardware accelerators. As an example, the H100 SXM5 GPU has 989 TFLOPS of FP16 matmul but only 3.9 TFLOPS of special functions such as exponential<sup>5</sup> (necessary for softmax). For the attention forward pass in FP16 with head dimension 128, there are 512x more matmul FLOPS compared to exponential operations, but the exponential has 256x lower throughput, so exponential can take 50% of the cycle compared to matmul. The situation is even worse with FP8, where the matmul throughput doubles but the exponential throughput stays the same.

---
## QUESTION arch-013  [A / hidden_target]
**Q:** Which attention variant removes only the heads dimension from keys and values while keeping it in queries, and how many parallel heads did the original base Transformer use?

**Reference answer:** Multi-query attention (MQA). The original Transformer used h = 8 parallel attention heads.

**Required facts (accepted phrases):**
- fact 0: variant is multi-query attention  | accept: ['multi-query attention', 'mqa', 'multi-query', 'multiquery'] | chunks: ['shazeer_2019_mqa::s09::c00', 'shazeer_2019_mqa::s10::c00']
- fact 1: original Transformer used 8 heads  | accept: ['8', 'eight'] | chunks: ['vaswani_2017_transformer::s10::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [shazeer_2019_mqa::s09::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **2 Background: Neural Attention** > **2.4 Multihead Attention (Incremental)** > **2.4.1 Performance Analysis**

We make the same simplifying assumptions as in section 2.3.1.

Across _n_ calls, the total number of arithmetic operations is again Θ( _bnd_<sup>2</sup> ).

Across _n_ calls, the total amount of memory access is Θ( _bn_<sup>2</sup> _d_ + _nd_<sup>2</sup> ), the first term due to _K_ and _V_ and the second term due to _Pq_ , _Pk_ , _Pv_ and _Po_ .

Dividing the memory by the computations, we find that the ratio of memory access to arithmetic operations is Θ(<sup>_n_</sup> _d_<sup>+1</sup> _b_<sup>).When</sup><sup>_n_≈</sup><sup>_d_or</sup><sup>_b_≈1,theratioiscloseto1,causingmemorybandwidthtobeamajor</sup> performance bottleneck on modern computing hardware. In order to make incremental generation efficient, we must reduce both of these terms to be ≪ 1. The<sup>1</sup> _b_<sup>term istheeasier one-wecan justusealarger batch</sup> size, memory size permitting.

Reducing the<sup>_n_</sup> _d_<sup>term is harder.This term is related to the expense of reloading at each step the</sup><sup>_K_and</sup><sup>_V_</sup> tensors representing the memory which have size _bhmk_ = _bn_<sup>2</sup> . One solution is to limit the sequence length _n_ . Another is to reduce the number of positions being attended-to, either by attending to a local neighborhood, or by otherwise compressing the number of memory positions, as in [Liu et al., 2018], [Zhang et al., 2018], [Povey et al., 2018]. In this paper we present an orthogonal approach to reducing the size of the _K_ and _V_ tensors - namely removing their "heads" dimension, while maintaining the "heads" dimension in the queries.

4

### GOLD CHUNK [shazeer_2019_mqa::s10::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **3 Multi-Query Attention**

We introduce **multi-query Attention** as a variation of multi-head attention as described in [Vaswani et al., 2017]. Multi-head attention consists of multiple attention layers (heads) in parallel with different linear transformations on the queries, keys, values and outputs. Multi-query attention is identical except that the different heads share a single set of keys and values. The code for (incremental) multi-query (self) attention is identical to the code listed above for multi-head attention, except that we remove the letter "h" from the tf.einsum equations where it represents the "heads" dimension of _K_ , _V_ , _Pk_ , or _Pv_ .

def MultiqueryAttentionBatched ( X, M, mask , P_q, P_k, P_v, P_o ) : " " " Multi−Query Attention . Args : X: a tensor with shape [ b , n , d ] M: a tensor with shape [ b , m, d ] mask : a tensor with shape [ b , h , n , m] P_q: a tensor with shape [ h , d , k ] P_k: a tensor with shape [ d , k ] P_v: a tensor with shape d , v ] P_o: a tensor with shape [ h , d , v ] Returns : Y: a tensor with shape [ b , n , d ] " " " Q = t f . einsum ( "bnd , hdk−>bhnk " , X, P_q) K = t f . einsum ( "bmd, dk−>bmk" , M, P_k) V = t f . einsum ( "bmd, dv−>bmv" , M, P_v) l o g i t s = t f . einsum ( "bhnk ,bmk−>bhnm" , Q, K) weights = t f . softmax ( l o g i t s + mask ) O = t f . einsum ( "bhnm,bmv−>bhnv " , weights , V) Y = t f . einsum ( "bhnv , hdv−>bnd" , O, P_o) return Y

5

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

---
## QUESTION neg-031  [C / missing_fact]
**Q:** For how many epochs were the large-scale process reward models trained on the MathMix data?

**Reference answer:** The indexed text covers PRM but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for epochs, 2 epochs, MathMix tokens: no hits.

---
## QUESTION post-064  [B / single_fact]
**Q:** How many independent rollouts per prompt did OAPL sample to compute Pass@k in its code generation experiments?

**Reference answer:** 20.

**Required facts (accepted phrases):**
- fact 0: 20 rollouts  | accept: ['20', 'twenty'] | chunks: ['oapl_2026_offpolicy_rlvr::s03::c00']

**Drafter notes:** Single chunk (footnote).

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s03::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **2 Background**

In modern RL post-training, there are generally two types of policies: the trainer _π_ and the inference engine _π_ vllm<sup>2</sup> . The trainer _π_ is used to compute gradient updates given generated sequences, while the inference engine _π_ vllm is used for fast generation. However, even when _π_ and _π_ vllm share the same weights, they can output different log-probabilities given the same sequence of tokens. This inherent difference in the log-probabilities from _π_ and _π_ vllm breaks the on-policy assumption of policy gradient-based methods. For example, Liu et al. (2025b) measure the KL divergence between the

> 1To compute these metrics, we sample 10 independent rollouts per prompt. Pass@k is then computed using the unbiased estimator from (Chen et al., 2021). For our code generation experiments, we sample 20 independent rollouts per prompt and use the same estimator.

> 2We use vLLM as our example inference engine throughout the text

2

LLMs Can Learn to Reason Via Off-Policy RL

inference engine and trainer, and found that sudden increases in that divergence contributed to training instability and policy collapse in GRPO. The gap between the inference engine and trainer can be further enlarged in an asynchronous RL training framework (e.g., _π_ vllm could be multiple gradient steps behind the trainer _π_ ).

---
## QUESTION neg-035  [C / missing_fact]
**Q:** How many A100 GPU-hours did it take to train the 64k-context Llama 2 7B YaRN model?

**Reference answer:** The indexed text covers YaRN but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for GPU-Hours, GPU-hours: no hits.

---
## QUESTION post-066  [B / single_fact]
**Q:** What per-user cap on prompts did InstructGPT's dataset construction apply?

**Reference answer:** 200 prompts per user ID.

**Required facts (accepted phrases):**
- fact 0: 200 per user ID  | accept: ['200', '200 prompts'] | chunks: ['ouyang_2022_instructgpt::s05::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [ouyang_2022_instructgpt::s05::c00]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **3 Methods and experimental details** > **3.2 Dataset**

Our prompt dataset consists primarily of text prompts submitted to the OpenAI API, specifically those using an earlier version of the InstructGPT models (trained via supervised learning on a subset of our demonstration data) on the Playground interface.<sup>4</sup> Customers using the Playground were informed that their data could be used to train further models via a recurring notification any time InstructGPT models were used. In this paper we do not use data from customers using the API in production. We heuristically deduplicate prompts by checking for prompts that share a long common prefix, and we limit the number of prompts to 200 per user ID. We also create our train, validation, and test splits based on user ID, so that the validation and test sets contain no data from users whose data is in the training set. To avoid the models learning potentially sensitive customer details, we filter all prompts in the training split for personally identifiable information (PII).

> 4This is an interface hosted by OpenAI to interact directly with models on our API; see `https://beta. openai.com/playground` .

6

To train the very first InstructGPT models, we asked labelers to write prompts themselves. This is because we needed an initial source of instruction-like prompts to bootstrap the process, and these kinds of prompts weren’t often submitted to the regular GPT-3 models on the API. We asked labelers to write three kinds of prompts:

- **Plain:** We simply ask the labelers to come up with an arbitrary task, while ensuring the tasks had sufficient diversity.

- **Few-shot:** We ask the labelers to come up with an instruction, and multiple query/response pairs for that instruction.

---
## QUESTION infra-014  [A / hidden_target]
**Q:** Which attention design does DeepSeek-V3 inherit from V2 for efficient inference, and which two effects make larger hidden sizes and higher mlp-to-attention ratios raise throughput in the architecture-scaling study?

**Reference answer:** Multi-head Latent Attention (MLA). Those choices reduce total FLOPs and shrink the KV cache, which lowers I/O cost.

**Required facts (accepted phrases):**
- fact 0: Attention design is MLA  | accept: ['multi-head latent attention', 'mla', 'latent attention'] | chunks: ['deepseek_2024_v3::s03::c01']
- fact 1: Reduces total FLOPs  | accept: ['total flops', 'fewer flops', 'lower flops', 'reduce flops', 'flops'] | chunks: ['bian_2025_arch_scaling::s06::c01']
- fact 2: Shrinks the KV cache  | accept: ['kv cache', 'kv-cache', 'key-value cache', 'key value cache'] | chunks: ['bian_2025_arch_scaling::s06::c01']

**Drafter notes:** MLA only in deepseek chunk; throughput reasons only in bian s06c01.

### GOLD CHUNK [deepseek_2024_v3::s03::c01]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

With a forward-looking perspective, we consistently strive for strong model performance and economical costs. Therefore, in terms of architecture, DeepSeek-V3 still adopts Multi-head Latent Attention (MLA) (DeepSeek-AI, 2024c) for efficient inference and DeepSeekMoE (Dai et al., 2024) for cost-effective training. These two architectures have been validated in DeepSeekV2 (DeepSeek-AI, 2024c), demonstrating their capability to maintain robust model performance while achieving efficient training and inference. Beyond the basic architecture, we implement two additional strategies to further enhance the model capabilities. Firstly, DeepSeek-V3 pioneers an auxiliary-loss-free strategy (Wang et al., 2024a) for load balancing, with the aim of minimizing the adverse impact on model performance that arises from the effort to encourage load balancing. Secondly, DeepSeek-V3 employs a multi-token prediction training objective, which we have observed to enhance the overall performance on evaluation benchmarks.

### GOLD CHUNK [bian_2025_arch_scaling::s06::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.2 INFERENCE EFFICIENCY

Figure 3 shows the ablation of varying hidden sizes _d_ model and mlp-to-attention _r_ mlp _/_ attn on the LLaMA-3.1-8B model variants. We observe that larger hidden size (or fewer attention heads) and higher mlp-to-attention ratios improve inference throughput. Similar trends are observed in the LLaMA-3.2-1B and 3B model variants (Appendix F). These gains arise in part because larger _d_ model and higher _r_ mlp _/_ attn reduce the total FLOPs, as detailed in the inference FLOPs analysis (Appendix K). In addition, these architectural choices shrink the KV cache, lowering I/O cost during inference and further improving throughput Adnan et al. (2024). Figure 11 in Appendix F presents the GQA ablation, confirming prior observations Ainslie et al. (2023) that increasing GQA consistently improves inference throughput. A comparable set of ablation experiments on Qwen3 models, also reported in Appendix F, further corroborates these findings.

---
## QUESTION infra-029  [A / distant_connection]
**Q:** In the paging paper's 13B-parameter example on a 40GB A100, roughly what share of memory goes to model weights, and by what factor does the TinyChat 4-bit quantization framework say it reduces the weight memory footprint?

**Reference answer:** About 65% of memory holds the weights. 4-bit AWQ with TinyChat gives roughly 4x lower memory footprint.

**Required facts (accepted phrases):**
- fact 0: About 65% for weights  | accept: ['65%', '65 percent'] | chunks: ['kwon_2023_pagedattention::s02::c01']
- fact 1: About 4x lower footprint  | accept: ['4x', '4 times', 'four times'] | chunks: ['lin_2023_awq::s02::c03']

**Drafter notes:** kwon s02c01 vs awq s02c03.

### GOLD CHUNK [kwon_2023_pagedattention::s02::c01]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

**Figure 1.** _Left:_ Memory layout when serving an LLM with 13B parameters on NVIDIA A100. The parameters (gray) persist in GPU memory throughout serving. The memory for the KV cache (red) is (de)allocated per serving request. A small amount of memory (yellow) is used ephemerally for activation. _Right:_ vLLM smooths out the rapid growth curve of KV cache memory seen in existing systems [31, 60], leading to a notable boost in serving throughput.

the cost per request—of _LLM serving_ systems is becoming more important.

At the core of LLMs lies an autoregressive Transformer model [53]. This model generates words (tokens), _one at a time_ , based on the input (prompt) and the previous sequence of the output’s tokens it has generated so far. For each request, this expensive process is repeated until the model outputs a termination token. This sequential generation process makes the workload _memory-bound_ , underutilizing the computation power of GPUs and limiting the serving throughput.

Improving the throughput is possible by batching multiple requests together. However, to process many requests in a batch, the memory space for each request should be efficiently managed. For example, Fig. 1 (left) illustrates the memory distribution for a 13B-parameter LLM on an NVIDIA A100 GPU with 40GB RAM. Approximately 65% of the memory is allocated for the model weights, which remain static during serving. Close to 30% of the memory is used to store the dynamic states of the requests. For Transformers, these states consist of the key and value tensors associated with the attention mechanism, commonly referred to as _KV cache_ [41], which represent the context from earlier tokens to generate new output tokens in sequence. The remaining small

> ∗Equal contribution.

1

### GOLD CHUNK [lin_2023_awq::s02::c03]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **1 INTRODUCTION**

To implement AWQ, we designed TinyChat, an efficient inference framework to convert theoretical memory savings from 4-bit LLM to measured speedup. Our framework significantly speeds up linear layers through on-the-fly dequantization. We also take advantage of efficient 4-bit weight packing and kernel fusion to minimize the inference overhead ( _e.g_ ., intermediate DRAM access and kernel launch overhead), such that we can better realize the speed up from quantizing the weights to 4-bit, despite the computer is byte-aligned.

Experiments show that AWQ outperforms existing work on various tasks for different model families ( _e.g_ ., LLaMA (Touvron et al., 2023a), OPT (Zhang et al., 2022)) and model sizes. Thanks to better generalization, it also achieves good quantization performance for _instructiontuned_ LMs ( _e.g_ ., Vicuna) and, for the first time, _multi-modal_ LMs (OpenFlamingo (Awadalla et al., 2023)). TinyChat further translates the _∼_ 4 _×_ lower memory footprint to mea-

sured speedup. On desktop, laptop and mobile GPUs, we consistently observe a **3.2-3.3** _×_ average speedup compared to the FP16 implementation by Huggingface across a diverse spectrum of LLMs. Furthermore, it facilitates effortless deployment of the Llama-2-70B model on a single NVIDIA Jetson Orin with 64GB of memory. It also democratizes 13 billion parameter LLM at an interactive pace of 30 tokens/second on a laptop RTX 4070 GPU with only 8GB of memory. AWQ has been widely adopted by industry and open-source community: HuggingFace Transformers, NVIDIA TensorRT-LLM, Microsfot DirectML, Google Vertex AI, Intel Neural Compressor, Amazon Sagemaker, AMD, FastChat, vLLM, LMDeploy, and enables Falcon180B deployable on a single H200 GPU.

---
## QUESTION cross-016  [A / distant_connection]
**Q:** The reasoning model trained with GRPO starts from a base whose attention design was first validated in an earlier DeepSeek model. Which attention design is that, and how much did that earlier model cut the KV cache relative to its dense 67B predecessor?

**Reference answer:** DeepSeek-R1 starts from DeepSeek-V3-Base, which adopts Multi-head Latent Attention validated in DeepSeek-V2; V2 reduced KV cache by 93.3% versus DeepSeek 67B.

**Required facts (accepted phrases):**
- fact 0: Design is multi-head latent attention  | accept: ['multi-head latent attention', 'mla', 'latent attention'] | chunks: ['deepseek_2024_v3::s01::c00', 'deepseek_2025_r1::s02::c01']
- fact 1: 93.3% KV cache reduction  | accept: ['93.3%', '93.3 percent', '93.3'] | chunks: ['deepseek_2024_v2::s01::c00']

**Drafter notes:** Chain: R1 base is V3-Base (post_training), V3 adopts MLA from V2 (pre_training), V2 reports the reduction (architecture).

### GOLD CHUNK [deepseek_2025_r1::s02::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

To tackle these issues, we aim to explore the potential of LLMs for developing reasoning abilities through self-evolution in an RL framework, with minimal reliance on human labeling efforts. Specifically, we build upon DeepSeek-V3-Base (DeepSeek-AI, 2024b) and employ Group Relative Policy Optimization (GRPO) (Shao et al., 2024) as our RL framework. The reward signal is solely based on the correctness of final predictions against ground-truth answers, without imposing constraints on the reasoning process itself. Notably, we bypass the conventional supervised fine-tuning (SFT) phase before RL training. This design choice stems from our hypothesis that human-defined reasoning patterns may limit model exploration, whereas unrestricted RL training can better incentivize the emergence of novel reasoning capabilities in LLMs. Through this process, detailed in Section 2, our model (referred to as DeepSeek-R1Zero) naturally developed diverse and sophisticated reasoning behaviors. In solving reasoning problems, the model exhibits a tendency to generate longer responses, incorporating verification, reflection, and the exploration of alternative approaches within each response. Although we do not explicitly teach the model how to reason, it successfully learns improved reasoning strategies through reinforcement learning.

### GOLD CHUNK [deepseek_2024_v3::s01::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2. Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance. We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities. Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models. Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training. In addition, its training process is remarkably stable. Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V3` .

<!-- Start of picture text -->
DeepSeek-V3 DeepSeek-V2.5 Qwen2.5-72B-Inst Llama-3.1-405B-Inst GPT-4o-0513 Claude-3.5-Sonnet-1022<br>100<br>90.2<br>80 75.9 78.0 80.0 78.3<br>71.673.372.6 74.7 73.874.6<br>66.2 65.0<br>60 59.1<br>49.051.149.9 51.6 50.8<br>42.0<br>40 41.3 39.2 38.8<br>35.6<br>23.323.3 24.825.323.6 22.623.824.5<br>20 20.3<br>16.7 16.0<br>9.3<br>0<br>MMLU-Pro GPQA-Diamond MATH 500 AIME 2024 Codeforces SWE-bench Verified<br>(EM) (Pass@1) (EM) (Pass@1) (Percentile) (Resolved)<br>Accuracy / Percentile (%)<br><!-- End of picture text -->

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION neg-024  [C / missing_fact]
**Q:** What dropout rate P_drop is used for the base Transformer model?

**Reference answer:** The indexed text covers Transformer but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for Pdrop, P_drop, dropout rate, residual dropout: no hits.

---
## QUESTION cross-041  [A / distant_connection]
**Q:** ProLong keeps short-context ability by mixing short data into long-context continued training, settling on a particular long/short split. What split is that, and what did InstructGPT's PPO-ptx variant mix into RL fine-tuning to limit regressions?

**Reference answer:** ProLong's best average performance came with 60% long and 40% short data. InstructGPT's PPO-ptx mixes in pretraining data during RL fine-tuning.

**Required facts (accepted phrases):**
- fact 0: 60% long / 40% short  | accept: ['60%', '60/40', '60 percent'] | chunks: ['gao_2024_prolong::s11::c00']
- fact 1: PPO-ptx mixes in pretraining data  | accept: ['pretraining', 'pre-training', 'pretraining mix', 'pretraining data', 'pretraining gradients'] | chunks: ['ouyang_2022_instructgpt::s02::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [gao_2024_prolong::s11::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **3 Long-Context Data Curation** > **3.2 Training only on long data hurts long-context performance**

The ratio between short/long data is another crucial factor for downstream performance. Prior work either trains only on long data (Peng et al., 2024) or adds some short training data (Yen et al., 2024; Fu et al., 2024). However, we are the first to systematically study the impact of short/long ratio.

Figure 3 shows that short task performance monotonically decreases as the long data increases. The trends for long-context vary by tasks and are further complicated by SFT: On tasks like recall and RAG, the performance before SFT prefers high proportions of long data, while the performance after SFT drastically deteriorates with more long data. We hypothesize that specializing the model only on long data makes it a poor initialization for generic SFT—highlighting the importance of evaluating checkpoints after SFT (§2.2). While some long-context tasks benefit from more long data consistently (ICL) or show no clear pattern (re-ranking), the best average performance is achieved at 60% long data and 40% short data, which we adopt for our final ProLong model.

5

How to Train Long-Context Language Models (Effectively)

<!-- Start of picture text -->
Before SFT After SFT<br>Recall RAG Re-rank ICL Long Task Avg. Short Task Avg.<br>100 57 32 84 56 68<br>Llama-3-8B<br>80 42 20 69 48 62<br>20 40 60 80 100 20 40 60 80 100 20 40 60 80 100 20 40 60 80 100 20 40 60 80 100 20 40 60 80 100<br>Long-Context Data (%)<br>Scores (%)<br><!-- End of picture text -->

Figure 3: Impact of short/long data ratio. All models are trained on books/repos long data and our ShortMix for 5B tokens. More long data initially improves long-context performance, but then becomes impairing. More long data also consistently degrades the short-context performance.

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c00]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

Large language models (LMs) can be “prompted” to perform a range of natural language processing (NLP) tasks, given some examples of the task as input. However, these models often express unintended behaviors such as making up facts, generating biased or toxic text, or simply not following user instructions (Bender et al., 2021; Bommasani et al., 2021; Kenton et al., 2021; Weidinger et al., 2021; Tamkin et al., 2021; Gehman et al., 2020). This is because the language modeling objective

> _∗_ Primary authors. This was a joint project of the OpenAI Alignment team. RL and JL are the team leads. Corresponding author: `lowe@openai.com` .

> _†_ Work done while at OpenAI. Current affiliations: AA: Anthropic; PC: Alignment Research Center.

<!-- Start of picture text -->
0.6<br>Model<br>PPO-ptx<br>PPO<br>0.4<br>SFT<br>GPT (prompted)<br>GPT<br>0.2<br>1.3B 6B 175B<br>Model size<br>Win rate against SFT 175B<br><!-- End of picture text -->

Figure 1: Human evaluations of various models on our API prompt distribution, evaluated by how often outputs from each model were preferred to those from the 175B SFT model. Our InstructGPT models (PPO-ptx) as well as its variant trained without pretraining mix (PPO) significantly outperform the GPT-3 baselines (GPT, GPT prompted); outputs from our 1.3B PPO-ptx model are preferred to those from the 175B GPT-3. Error bars throughout the paper are 95% confidence intervals.

---
## QUESTION cross-007  [A / distant_connection]
**Q:** Off-policy lag in distributed RL for LLMs is partly caused by separate inference engines. One speculative-decoding method reported a 40% throughput gain at batch size 64 inside a production serving framework. Which serving framework is that, and how many gradient steps of lag between training and inference policies can the OAPL algorithm tolerate?

**Reference answer:** EAGLE-3 reported a 40% throughput improvement at batch size 64 in SGLang. OAPL works with lags of more than 400 gradient steps between the training and inference policies.

**Required facts (accepted phrases):**
- fact 0: Framework is SGLang  | accept: ['sglang', 'sg lang'] | chunks: ['li_2025_eagle3::s02::c07']
- fact 1: OAPL tolerates lags of over 400 gradient steps  | accept: ['400', '400 gradient steps', 'more than 400'] | chunks: ['oapl_2026_offpolicy_rlvr::s00::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [li_2025_eagle3::s02::c07]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

- **Discovery of a scaling law for inference acceleration in large language models:** With the new architecture, we observe that increasing the amount of training data for the draft model leads to a proportional increase in the speedup ratio of EAGLE-3. This scaling behavior was not observed in the original EAGLE architecture, as shown in Figure 1 1

- **Improved inference acceleration:** EAGLE3, trained with approximately 8x more data than EAGLE, achieves a 1.4x latency speedup over EAGLE-2 at batch size 1. Speculative sampling is often thought to reduce throughput at large batch sizes. However, in SGLang (Zheng et al., 2024), a production-grade framework, EAGLE-3 improves throughput by 40% at a batch size of 64. We expect larger data size would lead to further improved speedup ratio.

Figure 3: Illustration of **training-time test** (the bottom part) and its comparison with other draft methods (the upper and middle parts). _f_ denotes the feature, _t_ denotes the token, and _a_ represents the unconstrained vectors. We use the hat to denote the predictions from models. All the methods shown in the figure use the token sequence from the previous time step, but for simplicity, this is not depicted in the figure. The input to EAGLE-3 is not actually _f_ , but it is not shown in this figure. We will provide a detailed explanation in the following section.

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s00::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL**

**Daniel Ritter**<sup>1</sup> , **Owen Oertell**<sup>1</sup><sup>_,_2</sup> , **Bradley Guo**<sup>1</sup> , **Jonathan D. Chang**<sup>2</sup> , **Kianté Brantley**<sup>3</sup> , **Wen Sun**<sup>2</sup>

1Cornell University, 2Databricks, 3Harvard University

Reinforcement learning (RL) approaches for Large Language Models (LLMs) frequently use on-policy algorithms, such as PPO or GRPO. However, policy lag from distributed training architectures and differences between the training and inference policies break this assumption, making the data off-policy by design. To rectify this, prior work has focused on making this off-policy data appear more on-policy, either via importance sampling (IS), or by more closely aligning the training and inference policies by explicitly modifying the inference engine. In this work, we embrace off-policyness and propose a novel off-policy RL algorithm that does not require these modifications: _<u>Optimal Advantage-based Policy Optimization with Lagged Inference policy</u>_ (OAPL). We show that OAPL outperforms GRPO with importance sampling on competition math benchmarks, and can match the performance of a publicly available coding model, DeepCoder, on LiveCodeBench, while using 3x fewer generations during training. We further empirically demonstrate that models trained via OAPL have improved test time scaling under the Pass@k metric. OAPL allows for efficient, effective post-training even with lags of more than 400 gradient steps between the training and inference policies, 100x more off-policy than prior approaches.

**Date:** March 3, 2026 **Correspondence:** daniel_ritter@seas.harvard.edu **Code:** https://github.com/danieldritter/OAPL

---
## QUESTION arch-062  [A / named_chain]
**Q:** How many tokens did AttnRes pre-train its Kimi Linear model on, and how many tokens did DSA's sparse training stage use?

**Reference answer:** AttnRes pre-trained Kimi Linear on 1.4T tokens. DSA's sparse training stage used 943.7B tokens.

**Required facts (accepted phrases):**
- fact 0: AttnRes 1.4T tokens  | accept: ['1.4t', '1.4 trillion'] | chunks: ['kimi_2026_attnres::s02::c00']
- fact 1: DSA sparse stage 943.7B tokens  | accept: ['943.7b', '943.7 billion'] | chunks: ['deepseek_2025_v32_dsa::s04::c02']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [kimi_2026_attnres::s02::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **ABSTRACT**

Residual connections [12] with PreNorm [60] are standard in modern LLMs, yet they accumulate all layer outputs with fixed unit weights. This uniform aggregation causes uncontrolled hidden-state growth with depth, progressively diluting each layer’s contribution [27]. We propose _Attention Residuals (AttnRes)_ , which replaces this fixed accumulation with softmax attention over preceding layer outputs, allowing each layer to selectively aggregate earlier representations with learned, inputdependent weights. To address the memory and communication overhead of attending over all preceding layer outputs for large-scale model training, we introduce _Block AttnRes_ , which partitions layers into blocks and attends over block-level representations, reducing the memory footprint while preserving most of the gains of full AttnRes. Combined with cache-based pipeline communication and a two-phase computation strategy, Block AttnRes becomes a practical drop-in replacement for standard residual connections with minimal overhead.

Scaling law experiments confirm that the improvement is consistent across model sizes, and ablations validate the benefit of content-dependent depth-wise selection. We further integrate AttnRes into the Kimi Linear architecture [69] (48B total / 3B activated parameters) and pre-train on 1.4T tokens, where AttnRes mitigates PreNorm dilution, yielding more uniform output magnitudes and gradient distribution across depth, and improves downstream performance across all evaluated tasks.

### GOLD CHUNK [deepseek_2025_v32_dsa::s04::c02]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **_2.1.1. Continued Pre-Training_**

It is worth noting that we detach the indexer input from the computational graph for separate optimization. The training signal of the indexer is from only L<sup>_𝐼_</sup> , while the optimization of the main model is according to only the language modeling loss. In this sparse training stage, we use a learning rate of 7.3 × 10<sup>−6</sup> , and select 2048 key-value tokens for each query token. We train both the main model and the indexer for 15000 steps, with each step consisting of 480 sequences of 128K tokens, resulting in a total of 943.7B tokens.

4

---
## QUESTION neg-029  [C / missing_fact]
**Q:** Which optimizer did Chinchilla use instead of Adam, and why?

**Reference answer:** The indexed text covers Chinchilla but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for AdamW, Loshchilov, MassiveText: no hits in Chinchilla paper chunks. Detail in appendix.

---
## QUESTION neg-020  [C / false_premise]
**Q:** For DeepSeek-R1-Zero's RL run, the KL coefficient was set to 0.1 with a learning rate of 3e-6. Why such a strong KL term?

**Reference answer:** The KL coefficient was 0.001, a weak penalty, not 0.1.

**Required facts (accepted phrases):**
- fact 0: KL coefficient is 0.001  | accept: ['0.001', '1e-3'] | chunks: ['deepseek_2025_r1::s04::c01']

**Drafter notes:** wrong hyperparameter

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

---
## QUESTION infra-041  [A / named_chain]
**Q:** What is the maximum speedup ratio EAGLE-3 reports for draft-based decoding, and what maximum throughput gain does SGLang report over state-of-the-art inference systems?

**Reference answer:** EAGLE-3 reports up to 6.5x speedup; SGLang reports up to 6.4x higher throughput.

**Required facts (accepted phrases):**
- fact 0: EAGLE-3 up to 6.5x  | accept: ['6.5x', '6.5 times', '6.5'] | chunks: ['li_2025_eagle3::s01::c00']
- fact 1: SGLang up to 6.4x  | accept: ['6.4x', '6.4 times', '6.4'] | chunks: ['zheng_2023_sglang::s01::c00']

**Drafter notes:** Two abstracts.

### GOLD CHUNK [li_2025_eagle3::s01::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **Abstract**

The sequential nature of modern LLMs makes them expensive and slow, and speculative sampling has proven to be an effective solution to this problem. Methods like EAGLE perform autoregression at the feature level, reusing toplayer features from the target model to achieve better results than vanilla speculative sampling. A growing trend in the LLM community is scaling up training data to improve model intelligence without increasing inference costs. However, we observe that scaling up data provides limited improvements for EAGLE. We identify that this limitation arises from EAGLE’s feature prediction constraints. In this paper, we introduce EAGLE-3, which abandons feature prediction in favor of direct token prediction and replaces reliance on top-layer features with multi-layer feature fusion via a technique named training-time test. These improvements significantly enhance performance and enable the draft model to fully benefit from scaling up training data. Our experiments include both chat models and reasoning models, evaluated on five tasks. The results show that EAGLE-3 achieves a speedup ratio up to 6.5x, with about 1.4x improvement over EAGLE-2. In the SGLang framework, EAGLE3 achieves a 1.38x throughput improvement at a batch size of 64. The code is available at https://github.com/SafeAILab/EAGLE.

### GOLD CHUNK [zheng_2023_sglang::s01::c00]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **Abstract**

Large language models (LLMs) are increasingly used for complex tasks that require multiple generation calls, advanced prompting techniques, control flow, and structured inputs/outputs. However, efficient systems are lacking for programming and executing these applications. We introduce SGLang, a system for efficient execution of complex language model programs. SGLang consists of a frontend language and a runtime. The frontend simplifies programming with primitives for generation and parallelism control. The runtime accelerates execution with novel optimizations like RadixAttention for KV cache reuse and compressed finite state machines for faster structured output decoding. Experiments show that SGLang achieves up to 6 _._ 4 _×_ higher throughput compared to state-of-the-art inference systems on various large language and multi-modal models on tasks including agent control, logical reasoning, few-shot learning benchmarks, JSON decoding, retrieval-augmented generation pipelines, and multi-turn chat. The code is publicly available at `https://github.com/sgl-project/sglang` .

---
## QUESTION post-050  [A / named_chain]
**Q:** What extra component does DeepSeek-R1's helpfulness reward model add to predict scalar preference scores, and where does the DPO paper say the standard RLHF reward network adds a linear layer?

**Reference answer:** R1's reward model adds a reward head. DPO says the reward network adds a linear layer on top of the final transformer layer.

**Required facts (accepted phrases):**
- fact 0: Reward head  | accept: ['reward head', 'scalar head'] | chunks: ['deepseek_2025_r1::s09::c01']
- fact 1: Linear layer on top of final transformer layer  | accept: ['final transformer layer', 'top of the final', 'last transformer layer', 'final layer'] | chunks: ['rafailov_2023_dpo::s04::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [deepseek_2025_r1::s09::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1** > **3.1. Model-based Rewards**

**Helpful Reward Model** Regarding helpful reward model training, we first generate preference pairs by prompting DeepSeek-V3 using the arena-hard prompt format, listed in Supplementary B.2, where each pair consists of a user query along with two candidate responses. For each preference pair, we query DeepSeek-V3 four times, randomly assigning the responses as either Response A or Response B to mitigate positional bias. The final preference score is determined by averaging the four independent judgments, retaining only those pairs where the score difference (Δ) exceeds 1 to ensure meaningful distinctions. Additionally, to minimize length-related biases, we ensure that the chosen and rejected responses of the whole dataset have comparable lengths. In total, we curated 66,000 data pairs for training the reward model. The prompts used in this dataset are all non-reasoning questions and are sourced either from publicly available open-source datasets or from users who have explicitly consented to share their data for the purpose of model improvement. The architecture of our reward model is consistent with that of DeepSeek-R1, with the addition of a reward head designed to predict scalar preference scores.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑ℎ𝑒𝑙𝑝𝑓𝑢𝑙 =  𝑅𝑀ℎ𝑒𝑙𝑝𝑓𝑢𝑙 ( 𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐴 ,  𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐵 ) (5)<br><!-- End of picture text -->

The helpful reward models were trained with a batch size of 256, a learning rate of 6e-6, and for a single epoch over the training dataset. The maximum sequence length during training is set to 8192 tokens, whereas no explicit limit is imposed during reward model inference.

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
## QUESTION infra-015  [A / hidden_target]
**Q:** Which serving engine claimed a 2-4x throughput gain over FasterTransformer and Orca, and what maximum throughput multiple does the radix-tree KV-reuse runtime report over state-of-the-art inference systems?

**Reference answer:** vLLM claimed 2-4x. The SGLang runtime reports up to 6.4x higher throughput.

**Required facts (accepted phrases):**
- fact 0: Engine is vLLM  | accept: ['vllm', 'vllm engine', 'vllm system'] | chunks: ['kwon_2023_pagedattention::s01::c00']
- fact 1: Up to 6.4x higher throughput  | accept: ['6.4x', '6.4 times', '6.4'] | chunks: ['zheng_2023_sglang::s01::c00']

**Drafter notes:** Two different abstracts.

### GOLD CHUNK [kwon_2023_pagedattention::s01::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **Abstract**

High throughput serving of large language models (LLMs) requires batching sufficiently many requests at a time. However, existing systems struggle because the key-value cache (KV cache) memory for each request is huge and grows and shrinks dynamically. When managed inefficiently, this memory can be significantly wasted by fragmentation and redundant duplication, limiting the batch size. To address this problem, we propose PagedAttention, an attention algorithm inspired by the classical virtual memory and paging techniques in operating systems. On top of it, we build vLLM, an LLM serving system that achieves (1) near-zero waste in KV cache memory and (2) flexible sharing of KV cache within and across requests to further reduce memory usage. Our evaluations show that vLLM improves the throughput of popular LLMs by 2-4× with the same level of latency compared to the state-of-the-art systems, such as FasterTransformer and Orca. The improvement is more pronounced with longer sequences, larger models, and more complex decoding algorithms. vLLM’s source code is publicly available at https://github.com/vllm-project/vllm.

### GOLD CHUNK [zheng_2023_sglang::s01::c00]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **Abstract**

Large language models (LLMs) are increasingly used for complex tasks that require multiple generation calls, advanced prompting techniques, control flow, and structured inputs/outputs. However, efficient systems are lacking for programming and executing these applications. We introduce SGLang, a system for efficient execution of complex language model programs. SGLang consists of a frontend language and a runtime. The frontend simplifies programming with primitives for generation and parallelism control. The runtime accelerates execution with novel optimizations like RadixAttention for KV cache reuse and compressed finite state machines for faster structured output decoding. Experiments show that SGLang achieves up to 6 _._ 4 _×_ higher throughput compared to state-of-the-art inference systems on various large language and multi-modal models on tasks including agent control, logical reasoning, few-shot learning benchmarks, JSON decoding, retrieval-augmented generation pipelines, and multi-turn chat. The code is publicly available at `https://github.com/sgl-project/sglang` .

---
## QUESTION neg-045  [C / out_of_corpus]
**Q:** How does Longformer combine sliding-window attention with global tokens on selected positions?

**Reference answer:** Longformer is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: Longformer; zero hits.

---
## QUESTION post-027  [A / distant_connection]
**Q:** OAPL claims its policy entropy does not collapse during training. Which feature of its update schedule does it credit for that, and which DAPO technique targets the same problem through the clipping rule?

**Reference answer:** OAPL credits infrequent synchronization of the inference policy (together with KL regularization to it). DAPO addresses entropy collapse with Clip-Higher.

**Required facts (accepted phrases):**
- fact 0: Infrequent updates of the inference policy  | accept: ['infrequent', 'infrequently', 'rarely synced', 'few synchronizations'] | chunks: ['oapl_2026_offpolicy_rlvr::s06::c01']
- fact 1: DAPO's Clip-Higher  | accept: ['clip-higher', 'clip higher'] | chunks: ['yu_2025_dapo::s08::c00']

**Drafter notes:** Same problem, two different remedies in two papers.

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s06::c01]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.2 OAPL: The Off-policy RL Algorithm**

_π_ <u>(</u> _<u>y|x</u>_ <u>)</u> **Comparison to GRPO** Following PPO’s original design, GRPO uses a clipping operator on _π_ old( _y|x_ )<sup>to prevent</sup><sup>_π_from</sup> deviating too far from _π_ old – the trainer from the previous iteration. This is motivated by conservative policy iteration (Kakade and Langford, 2002). However, clipping is not always effective at preventing _π_ from deviating from _π_ old. When beginning with _π_ = _π_ old, the computation of the first gradient update using the GRPO loss does not cause any clipping. Thus if the first gradient is large, one step of gradient descent could already take _π_ far away from _π_ old, and the clipping operator cannot pull _π_ back to _π_ old. This is a known problem of PPO/GRPO’s loss functions (Hsu et al., 2020). In contrast, OAPL incorporates KL regularization to _π_ vllm into the optimization objective, completely abandons the concept of _π_ old, and directly uses the log-probabilities from the sampling distribution _π_ vllm. Thus, in each iteration, OAPL directly encourages the trainer _π_ to stay close to _π_ vllm while optimizing the reward. As we will show in the experiments, this design, together with the infrequent updates of _π_ vllm, can keep the entropy of the policy from collapsing during training, leading to better test time scaling than GRPO.

### GOLD CHUNK [yu_2025_dapo::s08::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.1 Raise the Ceiling: Clip-Higher**

In our initial experiments using naive PPO [21] or GRPO [38], we observed the entropy collapse phenomenon: the entropy of the policy decreases quickly as training progresses (Figure 2b). The sampled responses of certain groups tend to be nearly identical. This indicates limited exploration and early deterministic policy, which can hinder the scaling process.

We propose the **Clip-Higher** strategy to address this issue. Clipping over the importance sampling ratio is introduced in Clipped Proximal Policy Optimization (PPO-Clip) [21] to restrict the trust region and enhance the stability of RL. We identify that the upper clip can restrict the exploration of the policy, where making an ‘exploitation’ token more probable is much easier yet the probability of an unlikely ‘exploration’ token is too tightly bounded to be uplifted.

---
## QUESTION cross-019  [A / hidden_target]
**Q:** Which positional scheme encodes absolute position with a rotation matrix whose angles use a base of 10000, and which method extends it using an attention-logit temperature, needing 10x fewer tokens than prior extensions? Name both.

**Reference answer:** The scheme is RoPE (rotary position embedding); the extension method is YaRN.

**Required facts (accepted phrases):**
- fact 0: Scheme is RoPE  | accept: ['rope', 'rotary position embedding', 'rotary position embeddings', 'rotary embedding'] | chunks: ['su_2021_rope::s01::c00', 'su_2021_rope::s09::c00']
- fact 1: Extension method is YaRN  | accept: ['yarn', 'yet another rope extension'] | chunks: ['peng_2023_yarn::s00::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [su_2021_rope::s01::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **ABSTRACT**

Position encoding recently has shown effective in the transformer architecture. It enables valuable supervision for dependency modeling between elements at different positions of the sequence. In this paper, we first investigate various methods to integrate positional information into the learning process of transformer-based language models. Then, we propose a novel method named Rotary Position Embedding(RoPE) to effectively leverage the positional information. Specifically, the proposed RoPE encodes the absolute position with a rotation matrix and meanwhile incorporates the explicit relative position dependency in self-attention formulation. Notably, RoPE enables valuable properties, including the flexibility of sequence length, decaying inter-token dependency with increasing relative distances, and the capability of equipping the linear self-attention with relative position encoding. Finally, we evaluate the enhanced transformer with rotary position embedding, also called RoFormer, on various long text classification benchmark datasets. Our experiments show that it consistently overcomes its alternatives. Furthermore, we provide a theoretical analysis to explain some experimental results. RoFormer is already integrated into Huggingface: `https://huggingface.co/docs/transformers/model_doc/roformer` .

**_Keywords_** Pre-trained Language Models _·_ Position Information Encoding _·_ Pre-training _·_ Natural Language Processing.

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

### GOLD CHUNK [peng_2023_yarn::s00::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS

**Bowen Peng**<sup>**†**1</sup> **Jeffrey Quesnelle**<sup>**†**1</sup> **Honglu Fan**<sup>23</sup> **Enrico Shippole** 1Nous Research 2EleutherAI 3University of Geneva

ABSTRACT

Rotary Position Embeddings (RoPE) have been shown to effectively encode positional information in transformer-based language models. However, these models fail to generalize past the sequence length they were trained on. We present YaRN (Yet another RoPE extensioN method), a compute-efficient method to extend the context window of such models, requiring 10x less tokens and 2.5x less training steps than previous methods. Using YaRN, we show that LLaMA models can effectively utilize and extrapolate to context lengths much longer than their original pre-training would allow, while also surpassing previous the state-of-the-art at context window extension. In addition, we demonstrate that YaRN exhibits the capability to extrapolate beyond the limited context of a fine-tuning dataset. Code is available at https://github.com/jquesnelle/yarn.

---
## QUESTION infra-010  [A / hidden_target]
**Q:** Which Hopper-era attention kernel reached 75% utilization of the H100 with FP16, and what peak BF16 TFLOPS does its Blackwell successor report on the B200?

**Reference answer:** FlashAttention-3 reached 75% (740 TFLOPs/s) on H100. FlashAttention-4 reaches about 1600 TFLOPS (1613 in the abstract) on B200.

**Required facts (accepted phrases):**
- fact 0: Kernel is FlashAttention-3  | accept: ['flashattention-3', 'flashattention 3', 'fa3', 'fa-3'] | chunks: ['shah_2024_flashattention3::s01::c00']
- fact 1: Successor peaks near 1600 TFLOPS  | accept: ['1600', '1613', '1,613'] | chunks: ['shah_2026_flashattention4::s02::c04']

**Drafter notes:** FA3 abstract gives 75%; FA4 s02c04 gives ~1600 TFLOPS.

### GOLD CHUNK [shah_2024_flashattention3::s01::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. FlashAttention elaborated an approach to speed up attention on GPUs through minimizing memory reads/writes. However, it has yet to take advantage of new capabilities present in recent hardware, with FlashAttention-2 achieving only 35% utilization on the H100 GPU. We develop three main techniques to speed up attention on Hopper GPUs: exploiting asynchrony of the Tensor Cores and TMA to (1) overlap overall computation and data movement via warp-specialization and (2) interleave block-wise matmul and softmax operations, and (3) block quantization and incoherent processing that leverages hardware support for FP8 low-precision. We demonstrate that our method, FlashAttention-3, achieves speedup on H100 GPUs by 1.5-2.0× with FP16 reaching up to 740 TFLOPs/s (75% utilization), and with FP8 reaching close to 1.2 PFLOPs/s. We validate that FP8 FlashAttention-3 achieves 2.6× lower numerical error than a baseline FP8 attention.

### GOLD CHUNK [shah_2026_flashattention4::s02::c04]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **1 Introduction**

To empirically validate our method, we benchmark FlashAttention-4 on the B200 GPU and show that (1) BF16 achieves up to 1.3 _×_ speedup over cuDNN and 2.7 _×_ over the Triton implementation, (2) we achieve near-peak utilization on the shifted bottleneck resources, reaching up to _∼_ 1600 TFLOPS (71% theoretical max), and (3) for large sequence lengths, FlashAttention-4 outperforms alternative attention implementations.

We open source FlashAttention-4 with a permissive license and are working to integrate it with popular libraries to benefit the largest number of researchers and developers. The code is available at `https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute`

---
## QUESTION infra-044  [A / named_chain]
**Q:** What was DeepSeek-V3's total training cost in USD at $2 per H800 GPU hour, and how many floating point operations make up one PF-day in Kaplan et al.?

**Reference answer:** The total was $5.576M. One PF-day is 8.64 x 10^19 floating point operations.

**Required facts (accepted phrases):**
- fact 0: Total cost $5.576M  | accept: ['5.576', '5.576 million', '$5.576m'] | chunks: ['deepseek_2024_v3::s03::c04']
- fact 1: PF-day is 8.64 x 10^19  | accept: ['8.64', '8.64e19', '8.64 x 10^19'] | chunks: ['kaplan_2020_scaling::s06::c00']

**Drafter notes:** v3 s03c04 vs kaplan s06c00.

### GOLD CHUNK [deepseek_2024_v3::s03::c04]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

Lastly, we emphasize again the economical training costs of DeepSeek-V3, summarized in Table 1, achieved through our optimized co-design of algorithms, frameworks, and hardware. During the pre-training stage, training DeepSeek-V3 on each trillion tokens requires only 180K H800 GPU hours, i.e., 3.7 days on our cluster with 2048 H800 GPUs. Consequently, our pretraining stage is completed in less than two months and costs 2664K GPU hours. Combined with 119K GPU hours for the context length extension and 5K GPU hours for post-training, DeepSeek-V3 costs only 2.788M GPU hours for its full training. Assuming the rental price of the H800 GPU is $2 per GPU hour, our total training costs amount to only $5.576M. Note that the aforementioned costs include only the official training of DeepSeek-V3, excluding the costs associated with prior research and ablation experiments on architectures, algorithms, or data.

Our main contribution includes:

### GOLD CHUNK [kaplan_2020_scaling::s06::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.3 Notation**

We use the following notation:

- _L_ – the cross entropy loss in nats. Typically it will be averaged over the tokens in a context, but in some cases we report the loss for specific tokens within the context.

- _N_ – the number of model parameters, _excluding all vocabulary and positional embeddings_

- _C ≈_ 6 _NBS_ – an estimate of the total non-embedding training compute, where _B_ is the batch size, and _S_ is the number of training steps (ie parameter updates). We quote numerical values in PF-days, where one PF-day = 10<sup>15</sup> _×_ 24 _×_ 3600 = 8 _._ 64 _×_ 10<sup>19</sup> floating point operations.

- _D_ – the dataset size in tokens

- _B_ crit – the critical batch size [MKAT18], defined and discussed in Section 5.1. Training at the critical batch size provides a roughly optimal compromise between time and compute efficiency.

- _C_ min – an estimate of the minimum amount of non-embedding compute to reach a given value of the loss. This is the training compute that would be used if the model were trained at a batch size much less than the critical batch size.

- _S_ min – an estimate of the minimal number of training steps needed to reach a given value of the loss. This is also the number of training steps that would be used if the model were trained at a batch size much greater than the critical batch size.

- _αX_ – power-law exponents for the scaling of the loss as _L_ ( _X_ ) _∝_ 1 _/X_<sup>_αX_</sup> where _X_ can be any of _N, D, C, S, B, C_<sup>min</sup> .

---
## QUESTION neg-019  [C / false_premise]
**Q:** The conditional scaling law paper claims optimized architectures reach up to 2.1% higher accuracy and 12% greater inference throughput than LLaMA-3.2 under the same training budget. What knobs are tuned?

**Reference answer:** The throughput gain is up to 42%, not 12%. The tuned factors are hidden size, mlp-to-attention ratio and GQA.

**Required facts (accepted phrases):**
- fact 0: Throughput gain is 42%  | accept: ['42%', '42 percent'] | chunks: ['bian_2025_arch_scaling::s02::c00']

**Drafter notes:** wrong number

### GOLD CHUNK [bian_2025_arch_scaling::s02::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > ABSTRACT

Scaling the number of parameters and the size of training data has proven to be an effective strategy for improving large language model (LLM) performance. Yet, as these models grow increasingly powerful and widely deployed, the cost of inference has become a pressing concern. Despite its importance, the tradeoff between model accuracy and inference efficiency remains underexplored. In this work, we examine how key architectural factors, hidden size, the allocation of parameters between MLP and attention (mlp-to-attention ratio), and groupedquery attention (GQA), influence both inference cost and accuracy. We introduce a conditional scaling law that augments the Chinchilla framework with architectural information, along with a search framework for identifying architectures that are simultaneously inference-efficient and accurate. To validate our approach, we train more than 200 models spanning 80M to 3B parameters and 8B to 100B training tokens, and fit the proposed conditional scaling law. Our results show that the conditional scaling law reliably predicts optimal architectural choices and that the resulting models outperform existing open-source baselines. Under the same training budget, optimized architectures achieve up to 2.1% higher accuracy and 42% greater inference throughput compared to LLaMA-3.2.

---
## QUESTION cross-022  [A / distant_connection]
**Q:** What functional form do Kaplan et al. find for loss as a function of model size, dataset size and compute, and how does EAGLE-3's speedup ratio change as the draft model's training data grows?

**Reference answer:** Kaplan et al. found loss follows a power law in model size, dataset size and compute. EAGLE-3's speedup ratio increases proportionally with the amount of draft-model training data.

**Required facts (accepted phrases):**
- fact 0: Power law  | accept: ['power-law', 'power law', 'power laws'] | chunks: ['kaplan_2020_scaling::s01::c00']
- fact 1: Speedup grows proportionally with draft training data  | accept: ['proportional', 'proportionally', 'scaling law'] | chunks: ['li_2025_eagle3::s02::c07']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [kaplan_2020_scaling::s01::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **Abstract**

We study empirical scaling laws for language model performance on the cross-entropy loss. The loss scales as a power-law with model size, dataset size, and the amount of compute used for training, with some trends spanning more than seven orders of magnitude. Other architectural details such as network width or depth have minimal effects within a wide range. Simple equations govern the dependence of overfitting on model/dataset size and the dependence of training speed on model size. These relationships allow us to determine the optimal allocation of a fixed compute budget. Larger models are significantly more sampleefficient, such that optimally compute-efficient training involves training very large models on a relatively modest amount of data and stopping significantly before convergence.

> _∗_ Equal contribution.

Contributions: Jared Kaplan and Sam McCandlish led the research. Tom Henighan contributed the LSTM experiments. Tom Brown, Rewon Child, and Scott Gray, and Alec Radford developed the optimized Transformer implementation. Jeff Wu, Benjamin Chess, and Alec Radford developed the text datasets. Dario Amodei provided guidance throughout the project.

### GOLD CHUNK [li_2025_eagle3::s02::c07]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

- **Discovery of a scaling law for inference acceleration in large language models:** With the new architecture, we observe that increasing the amount of training data for the draft model leads to a proportional increase in the speedup ratio of EAGLE-3. This scaling behavior was not observed in the original EAGLE architecture, as shown in Figure 1 1

- **Improved inference acceleration:** EAGLE3, trained with approximately 8x more data than EAGLE, achieves a 1.4x latency speedup over EAGLE-2 at batch size 1. Speculative sampling is often thought to reduce throughput at large batch sizes. However, in SGLang (Zheng et al., 2024), a production-grade framework, EAGLE-3 improves throughput by 40% at a batch size of 64. We expect larger data size would lead to further improved speedup ratio.

Figure 3: Illustration of **training-time test** (the bottom part) and its comparison with other draft methods (the upper and middle parts). _f_ denotes the feature, _t_ denotes the token, and _a_ represents the unconstrained vectors. We use the hat to denote the predictions from models. All the methods shown in the figure use the token sequence from the previous time step, but for simplicity, this is not depicted in the figure. The input to EAGLE-3 is not actually _f_ , but it is not shown in this figure. We will provide a detailed explanation in the following section.

---
## QUESTION arch-043  [A / distant_connection]
**Q:** In the original Transformer, how is each sublayer's residual connection combined with normalization, and what property does the mHC paper say residual connections provide that keeps large-scale training stable?

**Reference answer:** Each sublayer output is LayerNorm(x + Sublayer(x)). The identity mapping property of residual connections maintains stability and efficiency in large-scale training.

**Required facts (accepted phrases):**
- fact 0: LayerNorm(x + Sublayer(x))  | accept: ['layernorm(x + sublayer', 'layer normalization after', 'layernorm x sublayer x'] | chunks: ['vaswani_2017_transformer::s06::c00']
- fact 1: identity mapping property  | accept: ['identity mapping', 'identity'] | chunks: ['deepseek_2025_mhc::s03::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [vaswani_2017_transformer::s06::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.1 Encoder and Decoder Stacks**

**Encoder:** The encoder is composed of a stack of _N_ = 6 identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, positionwise fully connected feed-forward network. We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is LayerNorm( _x_ + Sublayer( _x_ )), where Sublayer( _x_ ) is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension _d_ model = 512.

**Decoder:** The decoder is also composed of a stack of _N_ = 6 identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Similar to the encoder, we employ residual connections around each of the sub-layers, followed by layer normalization. We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position _i_ can depend only on the known outputs at positions less than _i_ .

### GOLD CHUNK [deepseek_2025_mhc::s03::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

Deep neural network architectures have undergone rapid evolution since the introduction of ResNets (He et al., 2016a). As illustrated in Fig. 1(a), the structure of a single-layer can be formulated as follows:

<!-- Start of picture text -->
x 𝑙 +1 =  x 𝑙 + F ( x 𝑙 , W 𝑙 ), (1)<br><!-- End of picture text -->

where **x** _𝑙_ and **x** _𝑙_ +1 denote the _𝐶_ -dimensional input and output of the _𝑙_ -th layer, respectively, and F represents the residual function. Although the residual function F has evolved over the past decade to include various operations such as convolution, attention mechanisms, and feed forward networks, the paradigm of the residual connection has maintained its original form. Accompanying the progression of Transformer (Vaswani et al., 2017) architecture, this paradigm has currently established itself as a fundamental design element in large language models (LLMs) (Brown et al., 2020; Liu et al., 2024b; Touvron et al., 2023).

This success is primarily attributed to the concise form of the residual connection. More importantly, early research (He et al., 2016b) revealed that the identity mapping property of the residual connection maintains stability and efficiency during large-scale training. By recursively extending the residual connection across multiple layers, Eq. (1) yields:

<!-- Start of picture text -->
𝐿 −1<br>x 𝐿 =  x 𝑙 + F ( x 𝑖 , W 𝑖 ), (2)<br>∑︁<br>𝑖 = 𝑙<br><!-- End of picture text -->

where _𝐿_ and _𝑙_ correspond to deeper and shallower layers, respectively. The term identity mapping refers to the component **x** _𝑙_ itself, which emphasizes the property that the signal from the shallower layer maps directly to the deeper layer without any modification.

---
## QUESTION infra-049  [A / named_chain]
**Q:** How many tokens was Chinchilla trained on, and how many tokens did DeepSeek-V3 use for pre-training?

**Reference answer:** Chinchilla used 1.4 trillion tokens; DeepSeek-V3 was pre-trained on 14.8T tokens.

**Required facts (accepted phrases):**
- fact 0: Chinchilla 1.4 trillion tokens  | accept: ['1.4 trillion', '1.4t'] | chunks: ['hoffmann_2022_chinchilla::s01::c03']
- fact 1: DeepSeek-V3 14.8T tokens  | accept: ['14.8t', '14.8 trillion', '14.8'] | chunks: ['deepseek_2024_v3::s03::c03']

**Drafter notes:** hoffmann s01c03 vs v3 s03c03.

### GOLD CHUNK [hoffmann_2022_chinchilla::s01::c03]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Based on our estimated compute-optimal frontier, we predict that for the compute budget used to train _Gopher_ , an optimal model should be 4 times smaller, while being training on 4 times more tokens. We verify this by training a more _compute-optimal_ 70B model, called _Chinchilla_ , on 1.4 trillion tokens. Not only does _Chinchilla_ outperform its much larger counterpart, _Gopher_ , but its reduced model size reduces inference cost considerably and greatly facilitates downstream uses on smaller hardware. The energy cost of a large language model is amortized through its usage for inference an fine-tuning. The benefits of a more optimally trained smaller model, therefore, extend beyond the immediate benefits of its improved performance.

> 1For example, knowing the number of accelerators and a target training duration.

> 2For simplicity, we perform our analysis on the smoothed training loss which is an unbiased estimate of the test loss, as we are in the infinite data regime (the number of training tokens is less than the number of tokens in the entire corpus).

2

Table 1 | **Current LLMs** . We show five of the current largest dense transformer models, their size, and the number of training tokens. Other than LaMDA (Thoppilan et al., 2022), most models are trained for approximately 300 billion tokens. We introduce _Chinchilla_ , a substantially smaller model, trained for much longer than 300B tokens.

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
## QUESTION cross-038  [A / named_chain]
**Q:** Which three architectural factors does the conditional scaling law of Bian et al. study, besides the layer count, and how does grouped-query attention organise query heads?

**Reference answer:** The factors are hidden size, the MLP-to-attention ratio and GQA. GQA divides query heads into G groups, each sharing one key head and one value head.

**Required facts (accepted phrases):**
- fact 0: Hidden size is a studied factor  | accept: ['hidden size', 'd_model', 'model dimension'] | chunks: ['bian_2025_arch_scaling::s02::c00']
- fact 1: GQA groups query heads sharing one KV head  | accept: ['groups', 'group', 'shares', 'sharing'] | chunks: ['ainslie_2023_gqa::s04::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [bian_2025_arch_scaling::s02::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > ABSTRACT

Scaling the number of parameters and the size of training data has proven to be an effective strategy for improving large language model (LLM) performance. Yet, as these models grow increasingly powerful and widely deployed, the cost of inference has become a pressing concern. Despite its importance, the tradeoff between model accuracy and inference efficiency remains underexplored. In this work, we examine how key architectural factors, hidden size, the allocation of parameters between MLP and attention (mlp-to-attention ratio), and groupedquery attention (GQA), influence both inference cost and accuracy. We introduce a conditional scaling law that augments the Chinchilla framework with architectural information, along with a search framework for identifying architectures that are simultaneously inference-efficient and accurate. To validate our approach, we train more than 200 models spanning 80M to 3B parameters and 8B to 100B training tokens, and fit the proposed conditional scaling law. Our results show that the conditional scaling law reliably predicts optimal architectural choices and that the resulting models outperform existing open-source baselines. Under the same training budget, optimized architectures achieve up to 2.1% higher accuracy and 42% greater inference throughput compared to LLaMA-3.2.

### GOLD CHUNK [ainslie_2023_gqa::s04::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.2 Grouped-query attention**

Grouped-query attention divides query heads into _G groups_ , each of which shares a single key head and value head. GQA-G refers to grouped-query with _G_ groups. GQA-1, with a single group and therefore single key and value head, is equivalent to MQA, while GQA-H, with groups equal to number of heads, is equivalent to MHA. Figure 2 shows a comparison of grouped-query attention and multihead/multi-query attention. When converting a multi-head checkpoint to a GQA checkpoint, we construct each group key and value head by meanpooling all the original heads within that group.

An intermediate number of groups leads to an interpolated model that is higher quality than MQA but faster than MHA, and, as we will show, represents a favorable trade-off. Going from MHA to MQA reduces _H_ key and value heads to a single key and value head, reducing the size of the key-value cache and therefore amount of data that needs to be loaded by a factor of _H_ . However, larger models generally scale the number of heads, such that multi-query attention represents a more aggressive cut in both memory bandwidth and capacity. GQA lets us keep the same proportional decrease in bandwidth and capacity as model size increases.

Moreover, larger models suffer relatively less from memory bandwidth overhead from attention, as the KV-cache scales with model dimension while model FLOPs and parameters scale with the square of model dimension. Finally, standard sharding for large models replicates the single key and value head by the number of model partitions (Pope

et al., 2022); GQA removes the waste from such partitioning. Therefore, we expect GQA to present a particularly good trade-off for larger models.

---
## QUESTION arch-006  [A / hidden_target]
**Q:** DeepSeek-V2 says a position encoding that multiplies queries and keys by position-dependent matrices cannot be used directly with its low-rank KV compression. Name the encoding, and which property of its matrix, stated in the original paper, ensures stable position encoding?

**Reference answer:** The encoding is RoPE (rotary position embedding). Its rotation matrix is orthogonal, which keeps the encoding stable.

**Required facts (accepted phrases):**
- fact 0: encoding is RoPE  | accept: ['rope', 'rotary position embedding', 'rotary'] | chunks: ['deepseek_2024_v2::s08::c00']
- fact 1: rotation matrix is orthogonal  | accept: ['orthogonal', 'orthogonal matrix'] | chunks: ['su_2021_rope::s09::c00']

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
## QUESTION post-045  [A / named_chain]
**Q:** In DPO's KL-constrained objective, what does beta regulate, and what role does beta play in OAPL's value estimator?

**Reference answer:** In DPO, beta controls the deviation from the base reference policy. In OAPL, beta acts as smoothing between the max reward (beta to 0) and the mean reward (beta to infinity).

**Required facts (accepted phrases):**
- fact 0: DPO beta controls deviation from reference policy  | accept: ['reference policy', 'deviation from', 'divergence from', 'kl constraint'] | chunks: ['rafailov_2023_dpo::s04::c02']
- fact 1: OAPL beta is smoothing  | accept: ['smoothing', 'smooth', 'smoothes'] | chunks: ['oapl_2026_offpolicy_rlvr::s05::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [rafailov_2023_dpo::s04::c02]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **3 Preliminaries**

where _β_ is a parameter controlling the deviation from the base reference policy _π_ ref, namely the initial SFT model _π_<sup>SFT</sup> . In practice, the language model policy _πθ_ is also initialized to _π_<sup>SFT</sup> . The added constraint is important, as it prevents the model from deviating too far from the distribution on which the reward model is accurate, as well as maintaining the generation diversity and preventing mode-collapse to single high-reward answers. Due to the discrete nature of language generation, this objective is not differentiable and is typically optimized with reinforcement learning. The standard approach [51, 40, 1, 28] has been to construct the reward function _r_ ( _x, y_ ) = _rϕ_ ( _x, y_ ) _− β_ (log _πθ_ ( _y | x_ ) _−_ log _π_ ref( _y | x_ )), and maximize using PPO [39].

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
## QUESTION infra-039  [A / named_chain]
**Q:** In SGLang's RadixAttention, how many tokens fit in each page of the paged KV layout, and what maximum sequence length did the PagedAttention paper's example give for pre-allocation in earlier systems?

**Reference answer:** Each page holds one token. Earlier systems pre-allocated up to the request's maximum length, e.g. 2048 tokens.

**Required facts (accepted phrases):**
- fact 0: Page size is one token  | accept: ['one token', '1 token', 'single token'] | chunks: ['zheng_2023_sglang::s04::c01']
- fact 1: Pre-allocation example 2048 tokens  | accept: ['2048', '2,048'] | chunks: ['kwon_2023_pagedattention::s02::c03']

**Drafter notes:** sglang s04c01 vs kwon s02c03.

### GOLD CHUNK [zheng_2023_sglang::s04::c01]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **3 Efficient KV Cache Reuse with RadixAttention**

This section introduces RadixAttention, a novel technique for automatic and systematic KV cache reuse during runtime. Unlike existing systems that discard the KV cache after a generation request finishes, our system retains the cache for prompts and generation results in a radix tree, enabling efficient prefix search, reuse, insertion, and eviction. We implement an LRU eviction policy and a cache-aware scheduling policy to enhance the cache hit rate. RadixAttention is compatible with techniques like continuous batching [60], paged attention [23], and tensor parallelism [44]. In addition, it introduces only negligible memory and time overhead when there is no cache hit.

**RadixAttention.** A radix tree is a data structure that serves as a space-efficient alternative to a classical trie (prefix tree). Unlike typical trees, the edges of a radix tree can be labeled not just with single elements but also with sequences of elements of varying lengths, significantly enhancing efficiency. In our system, we utilize a radix tree to manage a mapping between sequences of tokens, and their corresponding KV cache tensors. These KV cache tensors are stored in a non-contiguous, paged layout, where the size of each page is equivalent to one token. Because GPU memory is quickly filled by the KV cahce, we introduce a simple LRU eviction policy that evicts the least recently used leaf first. By evicting leaves first, we enable the re-use of their common ancestors until those ancestors become leaves and are also evicted.

### GOLD CHUNK [kwon_2023_pagedattention::s02::c03]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

First, the existing systems [31, 60] suffer from internal and external memory fragmentation. To store the KV cache of a request in contiguous space, they _pre-allocate_ a contiguous chunk of memory with the request’s maximum length (e.g., 2048 tokens). This can result in severe internal fragmentation, since the request’s actual length can be much shorter than its maximum length (e.g., Fig. 11). Moreover, even if the actual length is known a priori, the pre-allocation is still inefficient: As the entire chunk is reserved during the request’s lifetime, other shorter requests cannot utilize any part of the chunk that is currently unused. Besides, external memory fragmentation can also be significant, since the preallocated size can be different for each request. Indeed, our profiling results in Fig. 2 show that only 20.4% - 38.2% of the KV cache memory is used to store the actual token states in the existing systems.

Second, the existing systems cannot exploit the opportunities for memory sharing. LLM services often use advanced

decoding algorithms, such as parallel sampling and beam search, that generate multiple outputs per request. In these scenarios, the request consists of multiple sequences that can partially share their KV cache. However, memory sharing is not possible in the existing systems because the KV cache of the sequences is stored in separate contiguous spaces.

---
## QUESTION cross-033  [A / named_chain]
**Q:** How was DeepSeek-R1 related to DeepSeek-V3, and what did DeepSeek-V3 take from the R1 series during its post-training?

**Reference answer:** DeepSeek-R1-Zero/R1 were trained with GRPO starting from DeepSeek-V3-Base; DeepSeek-V3 later distilled long chain-of-thought reasoning capability from an R1-series model into itself.

**Required facts (accepted phrases):**
- fact 0: R1 was built on DeepSeek-V3-Base  | accept: ['v3-base', 'deepseek-v3-base', 'v3 base'] | chunks: ['deepseek_2025_r1::s02::c01']
- fact 1: V3 distilled reasoning from R1  | accept: ['distill', 'distilled', 'distillation', 'distilling'] | chunks: ['deepseek_2024_v3::s06::c00', 'deepseek_2024_v3::s03::c03']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2025_r1::s02::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

To tackle these issues, we aim to explore the potential of LLMs for developing reasoning abilities through self-evolution in an RL framework, with minimal reliance on human labeling efforts. Specifically, we build upon DeepSeek-V3-Base (DeepSeek-AI, 2024b) and employ Group Relative Policy Optimization (GRPO) (Shao et al., 2024) as our RL framework. The reward signal is solely based on the correctness of final predictions against ground-truth answers, without imposing constraints on the reasoning process itself. Notably, we bypass the conventional supervised fine-tuning (SFT) phase before RL training. This design choice stems from our hypothesis that human-defined reasoning patterns may limit model exploration, whereas unrestricted RL training can better incentivize the emergence of novel reasoning capabilities in LLMs. Through this process, detailed in Section 2, our model (referred to as DeepSeek-R1Zero) naturally developed diverse and sophisticated reasoning behaviors. In solving reasoning problems, the model exhibits a tendency to generate longer responses, incorporating verification, reflection, and the exploration of alternative approaches within each response. Although we do not explicitly teach the model how to reason, it successfully learns improved reasoning strategies through reinforcement learning.

### GOLD CHUNK [deepseek_2024_v3::s06::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Post-Training: Knowledge Distillation from DeepSeek-R1**

- We introduce an innovative methodology to distill reasoning capabilities from the longChain-of-Thought (CoT) model, specifically from one of the DeepSeek R1 series models, into standard LLMs, particularly DeepSeek-V3. Our pipeline elegantly incorporates the

5

verification and reflection patterns of R1 into DeepSeek-V3 and notably improves its reasoning performance. Meanwhile, we also maintain control over the output style and length of DeepSeek-V3.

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
## QUESTION infra-064  [B / single_fact]
**Q:** An equivalent program written with an OpenAI API-like interface needs how many times as many lines of code as the SGLang version of the essay-judge example?

**Reference answer:** 2.1x as many.

**Required facts (accepted phrases):**
- fact 0: 2.1x  | accept: ['2.1x', '2.1 times', '2.1'] | chunks: ['zheng_2023_sglang::s03::c00']

**Drafter notes:** single chunk

### GOLD CHUNK [zheng_2023_sglang::s03::c00]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **2 Programming Model**

This section introduces the SGLang programming model with a running example, describes its language primitives and execution modes, and outlines runtime optimization opportunities. This programming model can simplify tedious operations in multi-call workflows (e.g., string manipulation, API calling, constraint specification, parallelism) by providing flexible and composable primitives.

**A running example.** The language is a domain-specific language embedded in Python. Fig. 2 shows a program that evaluates an essay about an image using the branch-solve-merge prompting method [40]. The function `multi_dimensional_judge` takes three arguments: `s` , `path` , and `essay` . `s` manages the prompt state, `path` is the image file path, and `essay` is the essay text. New strings and SGLang primitives can be appended to the state `s` for execution using the `+=` operator. First, the function adds the image and essay to the prompt. It then checks if the essay is related to the image using `select` , storing the result in `s["related"]` . If related, the prompt is forked into three copies for parallel evaluation from different dimensions, using `gen` to store results in `f["judgment"]` . Next, it merges the judgments, generates a summary, and assigns a letter grade. Finally, it returns the results in JSON format, following a schema defined by a regular expression constraint `regex` . SGLang greatly simplifies this program, as an equivalent program using an OpenAI API-like interface would take 2 _._ 1 _×_ as many lines of code due to manual string manipulation and parallelism control.

---
## QUESTION arch-088  [B / single_fact]
**Q:** What fraction of inputs does RMSNorm's partial variant use in practice to estimate the RMS?

**Reference answer:** In practice pRMSNorm succeeds with a partial ratio of 6.25%.

**Required facts (accepted phrases):**
- fact 0: 6.25%  | accept: ['6.25%', '6.25 percent'] | chunks: ['zhang_2019_rmsnorm::s08::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [zhang_2019_rmsnorm::s08::c00]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **5** _p_ **RMSNorm**

The re-scaling invariance property of RMSNorm ascribes to the linearity property of RMS. Considering that neurons in one layer often have independent identically distributed structure, we argue that the RMS can be estimated on a subset of these neurons rather than all of them. We propose partial RMSNorm ( _p_ RMSNorm). Given the unnormalized input **a** , _p_ RMSNorm infers the RMS statistic

from first- _p_ % elements of **a** : RMS( **a** ) = ~~�~~ _k_ <u>1 �</u> _ki_ =1<sup>_a_</sup> _i_<sup>2</sup><sup>_,_where</sup><sup>_k_=</sup><sup>_⌈n · p⌉_denotes the number of</sup> elements used for RMS estimation. The linearity property still holds for RMS as in Eq. (6), which indicates _p_ RMSNorm shares the same invariance properties as RMSNorm as shown in Table 1.

RMS is a biased estimation of the RMS which is often inaccurate. Though theoretically _p_ RMSNorm approximates to RMSNorm, we observe gradient instability where the gradient tends to explode with small _m_ . In practice, however, models with _p_ RMSNorm can succeed in satisfactory convergence with a partial ratio of 6.25%.

---
## QUESTION infra-002  [A / hidden_target]
**Q:** Which DeepSeek-V3 pre-training objective was itself inspired by the original EAGLE draft method, per the EAGLE-3 authors? And roughly how much more training data did EAGLE-3 use than EAGLE?

**Reference answer:** Multi-token prediction (MTP). EAGLE-3 was trained with about 8x more data than EAGLE.

**Required facts (accepted phrases):**
- fact 0: Objective is multi-token prediction  | accept: ['multi-token prediction', 'multi token prediction', 'mtp'] | chunks: ['li_2025_eagle3::s04::c00', 'deepseek_2024_v3::s04::c00']
- fact 1: EAGLE-3 used about 8x more training data  | accept: ['8x', '8 times', 'eight times', '8×'] | chunks: ['li_2025_eagle3::s02::c07']

**Drafter notes:** MTP named in eagle s04c00 / v3 s04c00; the 8x data fact appears only in eagle s02c07.

### GOLD CHUNK [li_2025_eagle3::s04::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **2 Preliminaries** > **2.2 EAGLE and EAGLE-2**

The draft model with limited capacity struggles to precisely approximate the large-scale target model. EAGLE leverages the top-layer features of the target model as additional information and performs autoregression at the feature level, simplifying the drafting process. EAGLE performs autoregression at the feature level and then uses the LM head of the target model to obtain the draft token. Due to the sampling results at the token layer being hidden, feature-level autoregression introduces uncertainty. EAGLE addresses this issue by feeding the token sequence from the previous time step, i.e., the sampling results, into the draft model. Unlike the chain-like drafts of Vanilla speculative sampling, EAGLE generates multiple draft tokens at the same position, resulting in a tree-like draft. In the verification stage, EAGLE uses tree attention to parallelize the verification of the draft tree. Interestingly, EAGLE inspired the _multi-token prediction_ technique used in the pre-training of DeepSeekv3 (Liu et al., 2024a), which in turn inspired new architectural designs in EAGLE-3.

EAGLE (Li et al., 2024c) and Medusa (Cai et al., 2024), among others, use tree-shaped drafts, where the structure of the draft tree is predefined, static, and context-independent. The difficulty of drafting is closely related to the context, and a static draft tree can lead to resource wastage. EAGLE2 (Li et al., 2024b) approximates the acceptance rate using the confidence of the draft model and dynamically generates the draft tree based on this, performing pruning of the draft tree at the end of the drafting stage. EAGLE-3 also adopts the contextaware dynamic draft tree proposed in EAGLE-2.

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

### GOLD CHUNK [li_2025_eagle3::s02::c07]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

- **Discovery of a scaling law for inference acceleration in large language models:** With the new architecture, we observe that increasing the amount of training data for the draft model leads to a proportional increase in the speedup ratio of EAGLE-3. This scaling behavior was not observed in the original EAGLE architecture, as shown in Figure 1 1

- **Improved inference acceleration:** EAGLE3, trained with approximately 8x more data than EAGLE, achieves a 1.4x latency speedup over EAGLE-2 at batch size 1. Speculative sampling is often thought to reduce throughput at large batch sizes. However, in SGLang (Zheng et al., 2024), a production-grade framework, EAGLE-3 improves throughput by 40% at a batch size of 64. We expect larger data size would lead to further improved speedup ratio.

Figure 3: Illustration of **training-time test** (the bottom part) and its comparison with other draft methods (the upper and middle parts). _f_ denotes the feature, _t_ denotes the token, and _a_ represents the unconstrained vectors. We use the hat to denote the predictions from models. All the methods shown in the figure use the token sequence from the previous time step, but for simplicity, this is not depicted in the figure. The input to EAGLE-3 is not actually _f_ , but it is not shown in this figure. We will provide a detailed explanation in the following section.

---
## QUESTION post-069  [B / single_fact]
**Q:** How many long tokens (documents of at least 64K) does ProLong's analysis count from code repositories built from the Stack?

**Reference answer:** 98.8B tokens.

**Required facts (accepted phrases):**
- fact 0: 98.8B  | accept: ['98.8b', '98.8 billion'] | chunks: ['gao_2024_prolong::s10::c00']

**Drafter notes:** Single chunk (Table 3).

### GOLD CHUNK [gao_2024_prolong::s10::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **3 Long-Context Data Curation** > **3.1 Code repositories and books are good sources of long-context data**

**SlimPajama.** We analyze the quantity of long data in SlimPajama (SP; Soboleva et al., 2023). Table 3 shows that books account for the majority of long-context tokens. When inspecting the long data in CommonCrawl (CC), we observe that though varied in quality, it also contains some book-like content, which future work could identify via data selection methods.

**Code repositories.** While only few files from GitHub reach a very long length (which also tend to be lower quality as suggested by Singh et al., 2024), we construct an abundant source of long-context data from the Stack (Kocetkov et al., 2023) by concatenating all files from a repository to form a single document. Unlike Guo et al. (2024), we do not order the files based on dependencies, which should increase the distance between dependent files and reduce recency bias.

Table 3: Long text documents ( _≥_ 64K tokens) by data sources.

|Data|#Long<br>tokens|
|---|---|
|**Code Repos**<br>|**98.8B**|
|**SP/Books**|**33.2B**|
|SP/CC|15.3B|
|SP/Arxiv|5.2B|
|SP/GitHub|2.8B|
|SP/Wiki|0.1B|
|SP/StackEx|_<_0.1B|
|SP/C4|_<_0.1B|

**Data mixture.** We train models with 60% of long-context data and 40% of our ShortMix (§3.3). Table 4 shows that using code repositories alone performs the best on stress-test recall tasks. Meanwhile, books are more broadly beneficial for in-context learning, summarization and re-ranking. An equal mix of books and code repositories achieves the best overall performance. Note that short-context task performance remains consistent due to our high-quality short data mix.

Table 4: Impact of different long data sources. Long-context performance is averaged over 32K and 64K lengths.

---
## QUESTION post-065  [B / single_fact]
**Q:** Which use-case category was largest in InstructGPT's API prompt distribution, and what share did it have?

**Reference answer:** Generation, at 45.6%.

**Required facts (accepted phrases):**
- fact 0: Generation is largest  | accept: ['generation', 'generation prompts'] | chunks: ['ouyang_2022_instructgpt::s03::c04']
- fact 1: 45.6%  | accept: ['45.6', '45.6%'] | chunks: ['ouyang_2022_instructgpt::s03::c04']

**Drafter notes:** Single chunk (Table 1).

### GOLD CHUNK [ouyang_2022_instructgpt::s03::c04]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **2 Related work**

Table 2: Illustrative prompts from our API prompt dataset. These are fictional examples inspired by real usage—see more examples in Appendix A.2.1.

|**Use-case**|**(%)**|**Use-case**|**Prompt**|
|---|---|---|---|
|Generation|45.6%|Brainstorming|List five ideas for how to regain enthusiasm for my|
|Open QA<br>|12.4%<br>||career|
|Brainstorming<br>Chat<br>Rewrite|11.2%<br>8.4%<br>6.6%|Generation|Write a short story where a bear goes to the beach,<br>makes friends with a seal, and then returns home.|
|Summarization|4.2%|Rewrite|This is the summary of a Broadway play:|
|Classification|3.5%||"""|
|Other|3.5%||{summary}|
|Closed QA|2.6%||"""|
|Extract|1.9%||This is the outline of the commercial for that play:<br>"""|

---
## QUESTION post-031  [A / distant_connection]
**Q:** DAPO drops the KL term to the frozen reference policy. OAPL keeps a KL term but regularizes toward a different policy. Which policy does OAPL regularize toward, and why did DAPO consider the reference restriction unnecessary?

**Reference answer:** OAPL regularizes toward the current (lagged) inference policy. DAPO argued a long-CoT model's distribution diverges significantly from the initial model, so the restriction is unnecessary.

**Required facts (accepted phrases):**
- fact 0: OAPL regularizes toward the inference policy  | accept: ['inference policy', 'lagged inference policy', 'pi vllm', 'vllm policy', 'sampling policy'] | chunks: ['oapl_2026_offpolicy_rlvr::s05::c00']
- fact 1: Long-CoT model diverges from initial model  | accept: ['diverge', 'diverges', 'diverge significantly', 'drift'] | chunks: ['yu_2025_dapo::s05::c00']

**Drafter notes:** Different KL treatments in two papers.

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s05::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.1 Off-policy Loss Function**

We first introduce our off-policy policy optimization objective, motivated by the KL-regularized RL formulation. Consider the following objective:

<!-- Start of picture text -->
max π E x,y∼π ( ·|x ) r ( x, y )  − β KL( π||π vllm) (1)<br><!-- End of picture text -->

The goal of this objective is to maximize the reward _r_ while at the same time minimizing the KL to the inference policy _π_ vllm.<sup>3</sup> It is well known that the optimal policy _π_<sup>_⋆_</sup> and the optimal value function _V_<sup>_⋆_</sup> of the above KL-regularized RL formulation have the following closed-form expressions:

<!-- Start of picture text -->
π ⋆ ( y|x )  ∝ π vllm( y|x ) exp( r ( x, y ) /β ) ,<br>V ⋆ ( x ) =  β  ln E y∼π vllm( ·|x ) exp( r ( x, y ) /β ) .<br><!-- End of picture text -->

> 3Note _π_ vllm is not necessarily the reference policy. We use _π_ vllm to denote the current inference policy which could share the weights from the trainer. We emphaize that this is not the usual KL regularization to _π_ ref. In fact we do not consider KL regularization to the reference policy in this work.

3

LLMs Can Learn to Reason Via Off-Policy RL

**Algorithm 1** Optimal Advantage-Based Policy Optimization with Lagged Inference Policy (OAPL)

**Input:** Policy model _π_ , Inference engine _π_ vllm, Data buffer _D_ , Policy lag _L_ Synchronize _π_ and _π_ vllm **for** _t_ = 1 _→ T_ **do** Sample a batch _{x, {yi}_<sup>_G_</sup> _i_ =1<sup>_}_from</sup><sup>_π_vllmand store it in</sup><sup>_D_;</sup> _▷_ # Data generation (can be async) Optimize policy _π_ using data from _D_ via gradient descent on Eq. 3; _▷_ # Off-policy update (can be async) **if** _t_ mod _L_ = 0 **then** Synchronize _π_ vllm with _π_ and clear _D_ ; _▷_ # Update inference engine

### GOLD CHUNK [yu_2025_dapo::s05::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **2 Preliminary** > **2.3 Removing KL Divergence**

The KL penalty term is used to regulate the divergence between the online policy and the frozen reference policy. In the RLHF scenario [23], the goal of RL is to align the model behavior without diverging too far from the initial model. However, during training the long-CoT reasoning model, the model distribution can diverge significantly from the initial model, thus this restriction is not necessary. Therefore, we will exclude the KL term from our proposed algorithm.

3

---
## QUESTION infra-045  [A / named_chain]
**Q:** By what factor does FlashAttention-4 beat the Triton implementation on B200 with BF16, and what forward-pass speedup range over FlashAttention-2 does FlashAttention-3 claim on H100 with FP16?

**Reference answer:** FlashAttention-4 is up to 2.7x faster than Triton. FlashAttention-3 gives 1.5-2.0x over FlashAttention-2 in the FP16 forward pass.

**Required facts (accepted phrases):**
- fact 0: 2.7x over Triton  | accept: ['2.7x', '2.7 times', '2.7'] | chunks: ['shah_2026_flashattention4::s01::c00']
- fact 1: 1.5-2.0x over FlashAttention-2  | accept: ['1.5-2.0x', '1.5-2x', '1.5 to 2'] | chunks: ['shah_2024_flashattention3::s01::c00']

**Drafter notes:** fa4 vs fa3.

### GOLD CHUNK [shah_2026_flashattention4::s01::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. While FlashAttention-3 optimized attention for Hopper GPUs through asynchronous execution and warp specialization, it primarily targets the H100 architecture. The AI industry has rapidly transitioned to deploying Blackwellbased systems such as the B200 and GB200, which exhibit fundamentally different performance characteristics due to asymmetric hardware scaling: tensor core throughput doubles while other functional units (shared memory bandwidth, exponential units) scale more slowly or remain unchanged. We develop several techniques to address these shifting bottlenecks on Blackwell GPUs: (1) redesigned pipelines that exploit fully asynchronous MMA operations and larger tile sizes, (2) software-emulated exponential and conditional softmax rescaling that reduces non-matmul operations, and (3) leveraging tensor memory and the 2-CTA MMA mode to reduce shared memory traffic and atomic adds in the backward pass. We demonstrate that our method, FlashAttention-4, achieves up to 1.3 _×_ speedup over cuDNN 9.13 and 2.7 _×_ over Triton on B200 GPUs with BF16, reaching up to 1613 TFLOPs/s (71% utilization). Beyond algorithmic innovations, we implement FlashAttention-4 entirely in CuTe-DSL embedded in Python, achieving 20-30 _×_ faster compile times compared to traditional C++ template-based approaches while maintaining full expressivity.

### GOLD CHUNK [shah_2024_flashattention3::s01::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. FlashAttention elaborated an approach to speed up attention on GPUs through minimizing memory reads/writes. However, it has yet to take advantage of new capabilities present in recent hardware, with FlashAttention-2 achieving only 35% utilization on the H100 GPU. We develop three main techniques to speed up attention on Hopper GPUs: exploiting asynchrony of the Tensor Cores and TMA to (1) overlap overall computation and data movement via warp-specialization and (2) interleave block-wise matmul and softmax operations, and (3) block quantization and incoherent processing that leverages hardware support for FP8 low-precision. We demonstrate that our method, FlashAttention-3, achieves speedup on H100 GPUs by 1.5-2.0× with FP16 reaching up to 740 TFLOPs/s (75% utilization), and with FP8 reaching close to 1.2 PFLOPs/s. We validate that FP8 FlashAttention-3 achieves 2.6× lower numerical error than a baseline FP8 attention.

---
## QUESTION neg-048  [C / out_of_corpus]
**Q:** How does DistServe disaggregate prefill and decoding onto separate GPUs to improve goodput?

**Reference answer:** DistServe is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: DistServe, disaggregat; zero hits.

---
## QUESTION infra-050  [A / named_chain]
**Q:** In the PagedAttention paper's 13B-parameter example, close to what share of A100 memory holds the KV cache, and what is the global-memory bandwidth of the H100 SXM5 in the FlashAttention-3 paper?

**Reference answer:** Close to 30% of memory stores the KV cache. The H100 SXM5 has 3.35 TB/s of HBM bandwidth.

**Required facts (accepted phrases):**
- fact 0: About 30% for KV cache  | accept: ['30%', '30 percent'] | chunks: ['kwon_2023_pagedattention::s02::c01']
- fact 1: 3.35 TB/s  | accept: ['3.35 tb/s', '3.35 tb', '3.35tb/s'] | chunks: ['shah_2024_flashattention3::s04::c00']

**Drafter notes:** kwon s02c01 vs fa3 s04c00.

### GOLD CHUNK [kwon_2023_pagedattention::s02::c01]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

**Figure 1.** _Left:_ Memory layout when serving an LLM with 13B parameters on NVIDIA A100. The parameters (gray) persist in GPU memory throughout serving. The memory for the KV cache (red) is (de)allocated per serving request. A small amount of memory (yellow) is used ephemerally for activation. _Right:_ vLLM smooths out the rapid growth curve of KV cache memory seen in existing systems [31, 60], leading to a notable boost in serving throughput.

the cost per request—of _LLM serving_ systems is becoming more important.

At the core of LLMs lies an autoregressive Transformer model [53]. This model generates words (tokens), _one at a time_ , based on the input (prompt) and the previous sequence of the output’s tokens it has generated so far. For each request, this expensive process is repeated until the model outputs a termination token. This sequential generation process makes the workload _memory-bound_ , underutilizing the computation power of GPUs and limiting the serving throughput.

Improving the throughput is possible by batching multiple requests together. However, to process many requests in a batch, the memory space for each request should be efficiently managed. For example, Fig. 1 (left) illustrates the memory distribution for a 13B-parameter LLM on an NVIDIA A100 GPU with 40GB RAM. Approximately 65% of the memory is allocated for the model weights, which remain static during serving. Close to 30% of the memory is used to store the dynamic states of the requests. For Transformers, these states consist of the key and value tensors associated with the attention mechanism, commonly referred to as _KV cache_ [41], which represent the context from earlier tokens to generate new output tokens in sequence. The remaining small

> ∗Equal contribution.

1

### GOLD CHUNK [shah_2024_flashattention3::s04::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **2 Background: Multi-Head Attention and GPU Characteristics** > **2.2 GPU hardware characteristics and execution model**

We describe the aspects of the GPU’s execution model relevant for FlashAttention-3, with a focus on the NVIDIA Hopper architecture as a concrete instantiation of this model.

**Memory hierarchy:** The GPU’s memories are organized as a hierarchy of data locales, with capacity inversely related to bandwidth (Table 1)<sup>4</sup> . Global memory (GMEM), also known as HBM, is the off-chip DRAM accessible to all streaming multiprocessors (SMs). Data from GMEM gets transparently cached into an on-chip L2 cache. Next, each SM contains a small on-chip, programmer-managed highly banked cache called shared memory (SMEM). Lastly, there is the register file within each SM.

**Thread hierarchy:** The GPU’s programming model is organized around logical groupings of execution units called threads. From the finest to coarsest level, the thread hierarchy is comprised of threads, warps (32 threads), warpgroups (4 contiguous warps), threadblocks (i.e., cooperative thread arrays or CTAs), threadblock clusters (in Hopper), and grids.

These two hierarchies are closely interlinked. Threads in the same CTA are co-scheduled on the same SM, and CTAs in the same cluster are co-scheduled on the same GPC. SMEM is directly addressable by all threads within a CTA, whereas each thread has at most 256 registers (RMEM) private to itself.

Table 1: Thread-Memory hierarchy for the NVIDIA Hopper H100 SXM5 GPU.

|**Hardware Level**|**Parallel Agent**|**Data Locale**|**Capacity @ Bandwidth**|
|---|---|---|---|
|Chip|Grid|GMEM|80 GiB @ 3.35 TB/s|
|GPC|Threadblock Clusters|L2|50 MiB @ 12 TB/s|
|SM|Threadblock (CTA)|SMEM|228 KiB per SM, 31TB/s per GPU|
|Thread|Thread|RMEM|256 KiB per SM|

---
## QUESTION post-026  [A / distant_connection]
**Q:** Both InstructGPT's PPO-ptx variant and ProLong's data recipe protect existing abilities by blending in a second data source. What does PPO-ptx blend into its RL updates, and what share of ProLong's final training mix is long-context data?

**Reference answer:** PPO-ptx mixes in updates that increase the log likelihood of the pretraining distribution. ProLong's best mix is 60% long data and 40% short data.

**Required facts (accepted phrases):**
- fact 0: PPO-ptx mixes pretraining-distribution likelihood updates  | accept: ['pretraining distribution', 'pretraining data', 'pretraining', 'pre-training'] | chunks: ['ouyang_2022_instructgpt::s02::c05']
- fact 1: ProLong uses 60% long data  | accept: ['60%', '60 percent', '60:40', '60/40'] | chunks: ['gao_2024_prolong::s11::c00']

**Drafter notes:** Analogous mixing strategies from two papers.

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c05]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

lower performance on certain tasks that we may care about. We can greatly reduce the performance regressions on these datasets by mixing PPO updates with updates that increase the log likelihood of the pretraining distribution (PPO-ptx), without compromising labeler preference scores.

**Our models generalize to the preferences of “held-out” labelers that did not produce any training data.** To test the generalization of our models, we conduct a preliminary experiment with held-out labelers, and find that they prefer InstructGPT outputs to outputs from GPT-3 at about the same rate as our training labelers. However, more work is needed to study how these models perform on broader groups of users, and how they perform on inputs where humans disagree about the desired behavior.

**Public NLP datasets are not reflective of how our language models are used.** We compare GPT-3 fine-tuned on our human preference data (i.e. InstructGPT) to GPT-3 fine-tuned on two different compilations of public NLP tasks: the FLAN (Wei et al., 2021) and T0 (Sanh et al., 2021) (in particular, the T0++ variant). These datasets consist of a variety of NLP tasks, combined with natural language instructions for each task. On our API prompt distribution, our FLAN and T0 models perform slightly worse than our SFT baseline, and labelers significantly prefer InstructGPT to these models (InstructGPT has a 73.4 _±_ 2% winrate vs. our baseline, compared to 26.8 _±_ 2% and 29.8 _±_ 2% for our version of T0 and FLAN, respectively).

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
## QUESTION arch-069  [A / named_chain]
**Q:** What constant learning rate did GQA use when fine-tuning, and how many fine-tuning steps did the GLU-variants study run?

**Reference answer:** GQA fine-tuned with a constant learning rate of 0.001. The GLU study fine-tuned for 131072 steps.

**Required facts (accepted phrases):**
- fact 0: GQA lr 0.001  | accept: ['0.001', '1e-3'] | chunks: ['ainslie_2023_gqa::s05::c01']
- fact 1: GLU 131072 steps  | accept: ['131072', '131,072'] | chunks: ['shazeer_2020_glu::s07::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [ainslie_2023_gqa::s05::c01]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **3 Experiments** > **3.1 Experimental setup**

Table 1: Inference time and average dev set performance comparison of T5 Large and XXL models with multi-head attention, and 5% uptrained T5-XXL models with multi-query and grouped-query attention on summarization datasets CNN/Daily Mail, arXiv, PubMed, MediaSum, and MultiNews, translation dataset WMT, and questionanswering dataset TriviaQA.

translation dataset WMT 2014 English-to-German; and question answering dataset TriviaQA (Joshi et al., 2017). We do not evaluate on popular classification benchmarks such as GLUE (Wang et al., 2019) as autoregressive inference is less applicable for those tasks.

**Fine-tuning** For fine-tuning, we use a constant learning rate of 0.001, batch size 128, and dropout rate 0.1 for all tasks. CNN/Daily Mail and WMT use input length of 512 and output length 256. Other summarization datasets use input length 2048 and output length 512. Finally, TriviaQA uses input length 2048 and output length 32. We train until convergence and select the checkpoint with the highest dev performance. We use greedy decoding for inference.

**Timing** We report time per sample per TPUv4 chip, as measured by xprof (Google, 2020). For timing experiments we use 8 TPUs with the largest batch size that fits up to 32 per TPU, and parallelization optimized separately for each model.

<!-- Start of picture text -->
MHA-XXL<br>GQA-XXL<br>47<br>46 . 5<br>MQA-XXL<br>46<br>MHA-Large<br>0 0 . 5 1 1 . 5<br>Time per sample (ms)<br>Performance<br><!-- End of picture text -->

### GOLD CHUNK [shazeer_2020_glu::s07::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **3 Experiments on Text-to-Text Transfer Transformer (T5)** > **3.3 Fine-Tuning**

We then fine-tune each fully-trained model once on an examples-proportional mixture of the Stanford Question-Answering Dataset (SQuAD) [Rajpurkar et al., 2016] and all the language understanding tasks in the GLUE [Wang et al., 2018] and SuperGlue [Wang et al., 2019] benchmarks.<sup>3</sup> Fine-tuning consists of 131072 steps with a learning rate of 10<sup>−3</sup> . As in training, the input sequences for each step have a combined length of approximately 65,536 tokens. Following [Raffel et al., 2019], we use a dropout rate of 0 _._ 1 on the layer outputs, feed-forward hidden-layers and attention weights. The embedding matrices are fixed during fine-tuning.

Tables 2, 3 and 4 show results on the development sets. For each task, we report the best score of any of the checkpoints recorded during fine-tuning. While the results are noisy, the new GLU-variants perform best on most of the tasks. For comparison, at the bottom of each of the tables we list the reuslts from [Raffel et al., 2019]. The model is identical to our FFNReLU model. Their results are notably worse, which we believe was caused by their use of dropout during pre-training. Also listed are the inter-run standard deviations measured by [Raffel et al., 2019].

Table 2: GLUE Language-Understanding Benchmark [Wang et al., 2018] (dev).

---
## QUESTION post-033  [A / distant_connection]
**Q:** What does Constitutional AI's supervised stage accomplish for the subsequent RL phase, and which two problems with R1-Zero did DeepSeek's cold-start data aim to address?

**Reference answer:** CAI's supervised stage gets the model on-distribution, reducing the exploration needed in RL. DeepSeek's cold-start data targeted R1-Zero's poor readability and language mixing.

**Required facts (accepted phrases):**
- fact 0: SL stage puts model on-distribution, reducing exploration  | accept: ['on-distribution', 'on distribution', 'reduce exploration', 'less exploration', 'need for exploration'] | chunks: ['bai_2022_constitutional_ai::s06::c00']
- fact 1: Cold start fixes readability / language mixing  | accept: ['readability', 'language mixing', 'readable'] | chunks: ['deepseek_2025_r1::s08::c00']

**Drafter notes:** Both papers use an initial SFT stage before RL; purposes differ.

### GOLD CHUNK [bai_2022_constitutional_ai::s06::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **1.2 The Constitutional AI Approach**

We will be experimenting with an extreme form of scaled supervision, which we refer to as Constitutional AI (CAI). The idea is that human supervision will come entirely from a set of principles that should govern AI behavior, along with a small number of examples used for few-shot prompting. Together these principles form the constitution.

Our training process has two stages (see Figure 1), where the first supervised phase gets the model "ondistribution" and the second RL stage refines and significantly improves performance:

**(Supervised Stage) Critique** _→_ **Revision** _→_ **Supervised Learning** In the first stage of the process, we first generate responses to harmfulness prompts using a helpful-only AI assistant. These initial responses will typically be quite harmful and toxic. We then ask the model to critique its response according to a principle in the constitution, and then revise the original response in light of the critique. We revise responses repeatedly in a sequence, where we randomly draw principles from the constitution at each step. Once this process is complete, we finetune a pretrained language model with supervised learning on the final revised responses. The main purpose of this phase is to easily and flexibly alter the distribution of the model’s responses, to reduce the need for exploration and the total length of training during the second RL phase.

### GOLD CHUNK [deepseek_2025_r1::s08::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1**

Although DeepSeek-R1-Zero exhibits strong reasoning capabilities, it faces several issues. DeepSeek-R1-Zero struggles with challenges like poor readability, and language mixing, as DeepSeek-V3-Base is trained on multiple languages, especially English and Chinese. To address these issues, we develop DeepSeek-R1, whose pipeline is illustrated in Figure 2.

In the initial stage, we collect thousands of cold-start data that exhibits a conversational, human-aligned thinking process. RL training is then applied to improve the model performance with the conversational thinking process and language consistency. Subsequently, we apply rejection sampling and SFT once more. This stage incorporates both reasoning and nonreasoning datasets into the SFT process, enabling the model to not only excel in reasoning tasks but also demonstrate advanced writing capabilities. To further align the model with human preferences, we implement a secondary RL stage designed to enhance the model’s helpfulness and harmlessness while simultaneously refining its reasoning capabilities.

The remainder of this section details the key components of this pipeline: Section 3.1 introduces the Reward Model utilized in our RL stages, and Section 3.2 elaborates on the specific training methodologies and implementation details. Data we used in this stage is detailed in Supplementary B.3.

---
## QUESTION post-023  [A / distant_connection]
**Q:** OAPL argues that PPO/GRPO-style clipping cannot always keep the policy near the old one, while DAPO modifies the upper clip bound. At which point of an update cycle does OAPL say clipping has no effect, and which tokens is DAPO's modification meant to help?

**Reference answer:** OAPL notes that the first gradient update starts at pi = pi_old so nothing is clipped, and a large step can already drift far. DAPO's higher upper bound helps low-probability exploration tokens gain probability.

**Required facts (accepted phrases):**
- fact 0: Clipping does not act on the first gradient update  | accept: ['first gradient', 'first update', 'first step', 'first gradient update'] | chunks: ['oapl_2026_offpolicy_rlvr::s06::c01']
- fact 1: DAPO helps low-probability exploration tokens  | accept: ['low-probability', 'low probability', 'exploration tokens', 'unlikely tokens'] | chunks: ['yu_2025_dapo::s08::c01']

**Drafter notes:** Links two critiques of clipping in different papers.

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s06::c01]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.2 OAPL: The Off-policy RL Algorithm**

_π_ <u>(</u> _<u>y|x</u>_ <u>)</u> **Comparison to GRPO** Following PPO’s original design, GRPO uses a clipping operator on _π_ old( _y|x_ )<sup>to prevent</sup><sup>_π_from</sup> deviating too far from _π_ old – the trainer from the previous iteration. This is motivated by conservative policy iteration (Kakade and Langford, 2002). However, clipping is not always effective at preventing _π_ from deviating from _π_ old. When beginning with _π_ = _π_ old, the computation of the first gradient update using the GRPO loss does not cause any clipping. Thus if the first gradient is large, one step of gradient descent could already take _π_ far away from _π_ old, and the clipping operator cannot pull _π_ back to _π_ old. This is a known problem of PPO/GRPO’s loss functions (Hsu et al., 2020). In contrast, OAPL incorporates KL regularization to _π_ vllm into the optimization objective, completely abandons the concept of _π_ old, and directly uses the log-probabilities from the sampling distribution _π_ vllm. Thus, in each iteration, OAPL directly encourages the trainer _π_ to stay close to _π_ vllm while optimizing the reward. As we will show in the experiments, this design, together with the infrequent updates of _π_ vllm, can keep the entropy of the policy from collapsing during training, leading to better test time scaling than GRPO.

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
## QUESTION arch-036  [A / distant_connection]
**Q:** Which initialization method for converting multi-head key/value heads worked best compared with picking one head or random init, and what did Shazeer's original experiments find about the quality of single-KV-head models relative to the baseline?

**Reference answer:** Mean pooling worked best. Shazeer found multi-query models were only slightly worse than the multi-head baseline.

**Required facts (accepted phrases):**
- fact 0: mean pooling works best  | accept: ['mean pooling', 'mean-pooling', 'mean pooled', 'mean pool'] | chunks: ['ainslie_2023_gqa::s07::c00', 'ainslie_2023_gqa::s03::c00']
- fact 1: MQA only slightly worse than baseline  | accept: ['slightly worse', 'minor quality degradation', 'minor degradation', 'slight degradation'] | chunks: ['shazeer_2019_mqa::s13::c00', 'shazeer_2019_mqa::s01::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [ainslie_2023_gqa::s07::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **3 Experiments** > **3.3 Ablations**

This section presents experiments to investigate the effect of different modeling choices. We eval-

uate performance on a representive subsample of tasks: CNN/Daily Mail, (short-form summarization), MultiNews (long-form summarization), and TriviaQA (question-answering).

**Checkpoint conversion** Figure 4 compares the performance of different methods for checkpoint conversion. Mean pooling appears to work best, followed by selecting a single head and then random initialization. Intuitively, results are ordered by the degree to which information is preserved from the pre-trained model.

**Uptraining steps** Figure 5 shows how performance varies with uptraining proportion for T5 XXL with MQA and GQA. First, we note that GQA already achieves reasonable performance after conversion while MQA requires uptraining to

<!-- Start of picture text -->
Mean<br>First<br>Random<br>54 . 4 54 . 6 54 . 8 55 55 . 2 55 . 4 55 . 6<br><!-- End of picture text -->

Figure 4: Performance comparison of different checkpoint conversion methods for T5-Large uptrained to MQA with proportion _α_ = 0 _._ 05. ‘Mean’ mean-pools key and value heads, ‘First’ selects the first head and ‘Random’ initializes heads from scratch.

<!-- Start of picture text -->
2<br>MHA<br>GQA<br>MQA<br>1<br>1 4 8 16 32 64<br>GQA groups<br>Time per sample (s)<br><!-- End of picture text -->

Figure 6: Time per sample for GQA-XXL as a function of the number of GQA groups with input length 2048 and output length 512. Going from 1 (MQA) to 8 groups adds modest inference overhead, with increasing cost to adding more groups.

be useful. Both MQA and GQA gain from 5% uptraining with diminishing returns from 10%.

### GOLD CHUNK [ainslie_2023_gqa::s03::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.1 Uptraining**

Generating a multi-query model from a multi-head model takes place in two steps: first, converting the checkpoint, and second, additional pre-training to allow the model to adapt to its new structure. Figure 1 shows the process for converting a multi-head checkpoint into a multi-query checkpoint. The projection matrices for key and value heads are mean pooled into single projection matrices, which we find works better than selecting a single key and value head or randomly initializing new key and value heads from scratch.

Figure 1: Overview of conversion from multi-head to multi-query attention. Key and value projection matrices from all heads are mean pooled into a single head.

The converted checkpoint is then pre-trained for

Figure 2: Overview of grouped-query method. Multi-head attention has H query, key, and value heads. Multi-query attention shares single key and value heads across all query heads. Grouped-query attention instead shares single key and value heads for each _group_ of query heads, interpolating between multi-head and multi-query attention.

a small proportion _α_ of its original training steps on the same pre-training recipe.

### GOLD CHUNK [shazeer_2019_mqa::s13::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.2 Model Quality**

Table 1 shows results for the machine-translation experiments. We decoded the dev set using greedy maximum-likelihood decoding and computed BLEU score with sacrebleu "sacrebleu -t wmt13 -l en-de -tok intl". We also list per-subword-token perplexity on the dev set. According to both of these metrics, the multi-query attention model seems to be slightly worse than the baseline, but much closer than any of the alternatives involving decreasing _h_ , _dk_ and _dv_ .

We validated the results by decoding the test set using both greedy decoding and beam search (beam 4, _α_ = 0 _._ 6), and evaluated with sacrebleu "sacrebleu -t wmt14 -l en-de -tok intl". Again, the multiquery model performed similarly to the baseline, and actually had the highest BLEU score (28.5) with beam-4 decoding.

Table 3 shows results for the billion-word language modeling benchmark. Models were evaluated by perword (not per-subword-token) perplexity on the dev set. The results paint a similar picture to the translation results. The multi-query attention model was slightly worse than the baseline, but significantly better than any of the alternatives involving decreasing _h_ , _dk_ and _dv_ .

### GOLD CHUNK [shazeer_2019_mqa::s01::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **Abstract**

Multi-head attention layers, as used in the Transformer neural sequence model, are a powerful alternative to RNNs for moving information across and between sequences. While training these layers is generally fast and simple, due to parallelizability across the length of the sequence, incremental inference (where such paralleization is impossible) is often slow, due to the memory-bandwidth cost of repeatedly loading the large "keys" and "values" tensors. We propose a variant called multi-query attention, where the keys and values are shared across all of the different attention "heads", greatly reducing the size of these tensors and hence the memory bandwidth requirements of incremental decoding. We verify experimentally that the resulting models can indeed be much faster to decode, and incur only minor quality degradation from the baseline.

---
## QUESTION neg-053  [C / out_of_corpus]
**Q:** How does the strided factorized attention pattern in the OpenAI Sparse Transformer reduce attention cost?

**Reference answer:** Sparse Transformer is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: Sparse Transformer, strided; zero hits.

---
## QUESTION arch-038  [A / distant_connection]
**Q:** NSA objects that discrete selection steps block gradient flow. How does V3.2 train its token selector to match the main attention, and how does it keep the main model's loss separate from the selector's?

**Reference answer:** The selector (indexer) is trained with a KL-divergence loss against the main attention distribution. Its input is detached from the computational graph so the main model is optimized only by the language modeling loss.

**Required facts (accepted phrases):**
- fact 0: indexer trained with KL divergence to main attention  | accept: ['kl', 'kl-divergence', 'kl divergence'] | chunks: ['deepseek_2025_v32_dsa::s04::c01', 'deepseek_2025_nsa::s05::c00']
- fact 1: indexer input detached from the graph  | accept: ['detach', 'detached', 'detaches'] | chunks: ['deepseek_2025_v32_dsa::s04::c02']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_v32_dsa::s04::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **_2.1.1. Continued Pre-Training_**

**Dense Warm-up Stage.** We first use a short warm-up stage to initialize the lightning indexer. In this stage, we keep dense attention and freeze all model parameters except for the lightning indexer. To align the indexer outputs with the main attention distribution, for the _𝑡_ -th query token, we first aggregate the main attention scores by summing across all attention heads. This sum is then L1-normalized along the sequence dimension to produce a target distribution _𝑝𝑡_ ,: ∈ **R**<sup>_𝑡_</sup> . Based on _𝑝𝑡_ ,:, we set a KL-divergence loss as the training objective of the indexer:

<!-- Start of picture text -->
L 𝐼 = ∑︁ D KL � 𝑝𝑡 ,: �� Softmax� 𝐼𝑡 ,:��. (3)<br>𝑡<br><!-- End of picture text -->

For warm-up, we use a learning rate of 10<sup>−3</sup> . We train the indexer for only 1000 steps, with each step consisting of 16 sequences of 128K tokens, resulting in a total of 2.1B tokens.

**Sparse Training Stage.** Following indexer warm-up, we introduce the fine-grained token selection mechanism and optimize all model parameters to adapt the model to the sparse pattern of DSA. In this stage, we also keep aligning the indexer outputs to the main attention distribution, but considering only the selected token set S _𝑡_ = � _𝑠_ �� _𝐼𝑡_ , _𝑠_ ∈ Top-k� _𝐼𝑡_ ,:��:

<!-- Start of picture text -->
L 𝐼 = ∑︁ D KL � 𝑝𝑡 ,S 𝑡 �� Softmax� 𝐼𝑡 ,S 𝑡 ��. (4)<br>𝑡<br><!-- End of picture text -->

### GOLD CHUNK [deepseek_2025_nsa::s05::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **2. Rethinking Sparse Attention Methods** > **2.2. The Myth of Trainable Sparsity**

Our pursuit of native trainable sparse attention is motivated by two key insights from analyzing inference-only approaches: (1) **_Performance Degradation_** : Applying sparsity post-hoc forces models to deviate from their pretrained optimization trajectory. As demonstrated by Chen et al. (2024b), top 20% attention can only cover 70% of the total attention scores, rendering structures like retrieval heads in pretrained models vulnerable to pruning during inference. (2) **_Training Efficiency Demands_** : Efficient handling of long-sequence training is crucial for modern LLM development. This includes both pretraining on longer documents to enhance model capacity, and subsequent adaptation phases such as long-context fine-tuning and reinforcement learning. However, existing sparse attention methods primarily target inference, leaving the computational challenges in training largely unaddressed. This limitation hinders the development of more capable long-context models through efficient training. Additionally, efforts to adapt existing sparse attention for training also expose challenges:

**Non-Trainable Components.** Discrete operations in methods like ClusterKV (Liu et al., 2024) (includes k-means clustering) and MagicPIG (Chen et al., 2024b) (includes SimHash-based selecting) create discontinuities in the computational graph. These non-trainable components prevent gradient flow through the token selection process, limiting the model’s ability to learn optimal sparse patterns.

**Inefficient Back-propagation.** Some theoretically trainable sparse attention methods suffer

4

### GOLD CHUNK [deepseek_2025_v32_dsa::s04::c02]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **_2.1.1. Continued Pre-Training_**

It is worth noting that we detach the indexer input from the computational graph for separate optimization. The training signal of the indexer is from only L<sup>_𝐼_</sup> , while the optimization of the main model is according to only the language modeling loss. In this sparse training stage, we use a learning rate of 7.3 × 10<sup>−6</sup> , and select 2048 key-value tokens for each query token. We train both the main model and the indexer for 15000 steps, with each step consisting of 480 sequences of 128K tokens, resulting in a total of 943.7B tokens.

4
