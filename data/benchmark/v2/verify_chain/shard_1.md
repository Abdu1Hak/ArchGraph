# Chain verification shard 1 of 2 (32 questions)

---
## QUESTION chainB-006  [A / strong_chain]
**Q:** Gemma 3 uses a key-value sharing scheme that interpolates between full multi-head attention and a single shared key-value head. Its original paper converts existing checkpoints using what fraction of the original pre-training compute?

**Reference answer:** The scheme is grouped-query attention (GQA). Its paper uptrains multi-head checkpoints with about 5% of the original pre-training compute.

**Bridge entity (unnamed in the question):** GQA  aliases: ['grouped-query attention']

**Required facts (accepted phrases):**
- fact 0: bridge identity: GQA | accept: ['gqa', 'grouped-query attention', 'grouped query attention'] | chunks: ['gemma_2025_gemma3::s03::c00']
- fact 1: 5% of pre-training compute | accept: ['5%', '5 percent'] | chunks: ['ainslie_2023_gqa::s01::c00']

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

### GOLD CHUNK [ainslie_2023_gqa::s01::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **Abstract**

Multi-query attention (MQA), which only uses a single key-value head, drastically speeds up decoder inference. However, MQA can lead to quality degradation, and moreover it may not be desirable to train a separate model just for faster inference. We (1) propose a recipe for uptraining existing multi-head language model checkpoints into models with MQA using 5% of original pre-training compute, and (2) introduce grouped-query attention (GQA), a generalization of multi-query attention which uses an intermediate (more than one, less than number of query heads) number of key-value heads. We show that uptrained GQA achieves quality close to multi-head attention with comparable speed to MQA.

---
## QUESTION chainB-005  [A / strong_chain]
**Q:** A 2026 technical report argues that the dominant layer-norm placement in modern LLMs makes hidden-state magnitudes grow linearly with depth, diluting each layer's contribution. Which statistical-physics-inspired framework did the earlier analysis of that placement rely on in its proofs?

**Reference answer:** The placement is Pre-LN (PreNorm). The earlier study used mean field theory to analyze initialization.

**Bridge entity (unnamed in the question):** Pre-LN  aliases: ['PreNorm', 'Pre-Norm']

**Required facts (accepted phrases):**
- fact 0: bridge identity: Pre-LN / PreNorm | accept: ['pre-ln', 'prenorm', 'pre-norm'] | chunks: ['kimi_2026_attnres::s03::c00']
- fact 1: mean field theory | accept: ['mean field', 'mean-field'] | chunks: ['xiong_2020_preln::s01::c00']

### GOLD CHUNK [kimi_2026_attnres::s03::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **1 Introduction**

Standard residual connections [12] are the _de facto_ building block of modern LLMs [35, 51, 9]. The update **_h_** _l_ = **_h_** _l−_ 1 + _fl−_ 1( **_h_** _l−_ 1) is widely understood as a _gradient highway_ that lets gradients bypass transformations via identity mappings, enabling stable training at depth. Yet residuals also play a second role that has received less attention. Unrolling the recurrence shows that every layer receives the same uniformly-weighted sum of all prior layer outputs; residuals define how information aggregates across depth. Unlike sequence mixing and expert routing, which now employ learnable input-dependent weighting [53, 20, 9], this depth-wise aggregation remains governed by fixed unit weights, with no mechanism to selectively emphasize or suppress individual layer contributions.

In practice, PreNorm [60] has become the dominant paradigm, yet its unweighted accumulation causes hidden-state magnitudes to grow as _O_ ( _L_ ) with depth, progressively diluting each layer’s relative contribution [27]. Early-layer information is buried and cannot be selectively retrieved; empirically, a significant fraction of layers can be pruned with minimal loss [11]. Recent efforts such as scaled residual paths [54] and multi-stream recurrences [72] remain bound to the additive recurrence, while methods that do introduce cross-layer access [36, 56] are difficult to scale. The situation parallels the challenges that recurrent neural networks (RNNs) faced over the sequence dimension before attention mechanism provided an alternative.

### GOLD CHUNK [xiong_2020_preln::s01::c00]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **1. Introduction**

The Transformer is widely used in natural language processing tasks. To train a Transformer however, one usually needs a carefully designed learning rate warm-up stage, which is shown to be crucial to the final performance but will slow down the optimization and bring more hyperparameter tunings. In this paper, we first study theoretically why the learning rate warm-up stage is essential and show that the location of layer normalization matters. Specifically, we prove with mean field theory that at initialization, for the original-designed Post-LN Transformer, which places the layer normalization between the residual blocks, the expected gradients of the parameters near the output layer are large. Therefore, using a large learning rate on those gradients makes the training unstable. The warm-up stage is practically helpful for avoiding this problem. On the other hand, our theory also shows that if the layer normalization is put inside the residual blocks (recently proposed as Pre-LN Transformer), the gradients are well-behaved at initialization. This motivates us to remove the warm-up stage for the training of Pre-LN Transformers. We show in our experiments that Pre-LN Transformers without the warm-up stage can reach comparable results with baselines while requiring significantly less training time and hyper-parameter tuning on a wide range of applications.

---
## QUESTION chainA-009  [A / strong_chain]
**Q:** The ProLong authors note that earlier work trained only on long data. If that earlier work is a RoPE-based method, by what factors did it cut the compute needed relative to previous approaches?

**Reference answer:** The earlier work is YaRN. It needs 10x fewer tokens and 2.5x fewer training steps than previous methods.

**Bridge entity (unnamed in the question):** YaRN  aliases: ['Peng et al.']

**Required facts (accepted phrases):**
- fact 0: bridge is YaRN | accept: ['yarn', 'peng et al'] | chunks: ['gao_2024_prolong::s11::c00']
- fact 1: 10x fewer tokens | accept: ['10x', '10 times', 'ten times'] | chunks: ['peng_2023_yarn::s00::c00']
- fact 2: 2.5x fewer steps | accept: ['2.5x', '2.5 times'] | chunks: ['peng_2023_yarn::s00::c00']

### GOLD CHUNK [gao_2024_prolong::s11::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **3 Long-Context Data Curation** > **3.2 Training only on long data hurts long-context performance**

The ratio between short/long data is another crucial factor for downstream performance. Prior work either trains only on long data (Peng et al., 2024) or adds some short training data (Yen et al., 2024; Fu et al., 2024). However, we are the first to systematically study the impact of short/long ratio.

Figure 3 shows that short task performance monotonically decreases as the long data increases. The trends for long-context vary by tasks and are further complicated by SFT: On tasks like recall and RAG, the performance before SFT prefers high proportions of long data, while the performance after SFT drastically deteriorates with more long data. We hypothesize that specializing the model only on long data makes it a poor initialization for generic SFT—highlighting the importance of evaluating checkpoints after SFT (§2.2). While some long-context tasks benefit from more long data consistently (ICL) or show no clear pattern (re-ranking), the best average performance is achieved at 60% long data and 40% short data, which we adopt for our final ProLong model.

5

How to Train Long-Context Language Models (Effectively)

<!-- Start of picture text -->
Before SFT After SFT<br>Recall RAG Re-rank ICL Long Task Avg. Short Task Avg.<br>100 57 32 84 56 68<br>Llama-3-8B<br>80 42 20 69 48 62<br>20 40 60 80 100 20 40 60 80 100 20 40 60 80 100 20 40 60 80 100 20 40 60 80 100 20 40 60 80 100<br>Long-Context Data (%)<br>Scores (%)<br><!-- End of picture text -->

Figure 3: Impact of short/long data ratio. All models are trained on books/repos long data and our ShortMix for 5B tokens. More long data initially improves long-context performance, but then becomes impairing. More long data also consistently degrades the short-context performance.

### GOLD CHUNK [peng_2023_yarn::s00::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS

**Bowen Peng**<sup>**†**1</sup> **Jeffrey Quesnelle**<sup>**†**1</sup> **Honglu Fan**<sup>23</sup> **Enrico Shippole** 1Nous Research 2EleutherAI 3University of Geneva

ABSTRACT

Rotary Position Embeddings (RoPE) have been shown to effectively encode positional information in transformer-based language models. However, these models fail to generalize past the sequence length they were trained on. We present YaRN (Yet another RoPE extensioN method), a compute-efficient method to extend the context window of such models, requiring 10x less tokens and 2.5x less training steps than previous methods. Using YaRN, we show that LLaMA models can effectively utilize and extrapolate to context lengths much longer than their original pre-training would allow, while also surpassing previous the state-of-the-art at context window extension. In addition, we demonstrate that YaRN exhibits the capability to extrapolate beyond the limited context of a fine-tuning dataset. Code is available at https://github.com/jquesnelle/yarn.

---
## QUESTION chainC-012  [A / strong_chain]
**Q:** AWQ dismisses the quantization family that relies on backpropagation. In which two places did a 2026 million-token DeepSeek model apply a 4-bit version of it?

**Reference answer:** DeepSeek-V4 applies FP4 quantization-aware training to the MoE expert weights and the indexer QK path.

**Bridge entity (unnamed in the question):** quantization-aware training  aliases: ['QAT', 'Quantization Aware Training']

**Required facts (accepted phrases):**
- fact 0: approach is QAT | accept: ['quantization aware training', 'quantization-aware training', 'qat'] | chunks: ['lin_2023_awq::s03::c00']
- fact 1: MoE expert weights | accept: ['expert weights', 'moe expert', 'routed expert'] | chunks: ['deepseek_2026_v4::s03::c03']
- fact 2: indexer QK path | accept: ['indexer qk', 'qk path', 'indexer'] | chunks: ['deepseek_2026_v4::s03::c03']

### GOLD CHUNK [lin_2023_awq::s03::c00]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **2 RELATED WORK**

**Model quantization methods.** Quantization reduces the bit-precision of deep learning models (Han et al., 2016; Jacob et al., 2018; Nagel et al., 2019; Wang et al., 2019; Nagel et al., 2020; Lin et al., 2020), which helps to reduce the model size and accelerate inference. Quantization techniques generally fall into two categories: quantization-aware training (QAT, which relies on backpropagation to update the quantized weights) (Bengio et al., 2013; Gholami et al., 2021; Nagel et al., 2021; Choi et al., 2018) and post-training quantization (Jacob et al., 2018; Nagel et al., 2019; 2020) (PTQ, usually training-free). The QAT methods cannot easily scale up to large models like LLMs. Therefore, people usually use PTQ methods to quantize LLMs.

### GOLD CHUNK [deepseek_2026_v4::s03::c03]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

To enable efficient training and inference for DeepSeek-V4 series as well as productive development, we introduce several infrastructure optimizations. First, we design and implement a single fused kernel for MoE modules that fully overlaps computation, communication, and memory access. Second, we employ TileLang (Wang et al., 2026), a Domain-Specific Language (DSL) to balance development productivity and runtime efficiency. Third, we provide efficient batch-invariant and deterministic kernel libraries to ensure bitwise reproducibility across training and inference. Fourth, for the training framework, we extend the autograd framework with tensor-level checkpointing for fine-grained recomputation control; and we enhance training efficiency with a hybrid ZeRO strategy for the Muon optimizer, cost-effective _m_ HC implementations via recomputation and fused kernels, and two-stage contextual parallelism to manage compressed attention. Fifth, for the inference framework, we design a heterogeneous KV cache structure with on-disk storage strategies to enable efficient shared-prefix reuse. In addition, during the post-training stage, we incorporate FP4 quantization-aware training for MoE expert weights and the indexer QK path to reduce memory and computation.

4

---
## QUESTION chainB-011  [A / strong_chain]
**Q:** The paper on interpolating between multi-head and single-KV attention notes that one group equals a scheme with a single shared key-value head. In the original paper of that single-KV scheme, how many parameters did the language-modeling baseline have?

**Reference answer:** The scheme is multi-query attention. In its original paper the language-modeling baseline and all its variants had 192 million parameters.

**Bridge entity (unnamed in the question):** multi-query attention  aliases: ['MQA']

**Required facts (accepted phrases):**
- fact 0: bridge identity: multi-query attention | accept: ['multi-query attention', 'mqa', 'multi query attention'] | chunks: ['ainslie_2023_gqa::s04::c00']
- fact 1: 192 million parameters | accept: ['192 million', '192m'] | chunks: ['shazeer_2019_mqa::s12::c01']

### GOLD CHUNK [ainslie_2023_gqa::s04::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.2 Grouped-query attention**

Grouped-query attention divides query heads into _G groups_ , each of which shares a single key head and value head. GQA-G refers to grouped-query with _G_ groups. GQA-1, with a single group and therefore single key and value head, is equivalent to MQA, while GQA-H, with groups equal to number of heads, is equivalent to MHA. Figure 2 shows a comparison of grouped-query attention and multihead/multi-query attention. When converting a multi-head checkpoint to a GQA checkpoint, we construct each group key and value head by meanpooling all the original heads within that group.

An intermediate number of groups leads to an interpolated model that is higher quality than MQA but faster than MHA, and, as we will show, represents a favorable trade-off. Going from MHA to MQA reduces _H_ key and value heads to a single key and value head, reducing the size of the key-value cache and therefore amount of data that needs to be loaded by a factor of _H_ . However, larger models generally scale the number of heads, such that multi-query attention represents a more aggressive cut in both memory bandwidth and capacity. GQA lets us keep the same proportional decrease in bandwidth and capacity as model size increases.

Moreover, larger models suffer relatively less from memory bandwidth overhead from attention, as the KV-cache scales with model dimension while model FLOPs and parameters scale with the square of model dimension. Finally, standard sharding for large models replicates the single key and value head by the number of model partitions (Pope

et al., 2022); GQA removes the waste from such partitioning. Therefore, we expect GQA to present a particularly good trade-off for larger models.

### GOLD CHUNK [shazeer_2019_mqa::s12::c01]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.1 Experimental Setup**

A simpler alternative way to reduce the sizes of _K_ and _V_ is to reduce the number of heads _h_ and/or to reduce the dimensionalities _k_ and _v_ of the keys and values. We trained several such models for comparison, again widening the feed-forward hidden layers to make the total parameter-count equal to that of the baseline.

We preformed a similar set of experiments using "transformer-decoder" language models on the BillionWord Language Modeling Benchmark [Chelba et al., 2013]. For the baseline, we use a model with 6 layers, _dmodel_ = 1024 _dff_ = 8192, _h_ = 8, _dk_ = _dv_ = 128. The total parameter count is 192 million for the baseline and for all variations. We trained for 136K steps (10 epochs) at a batch size of 64K tokens. Again, we used a 32-core TPUv3 cluster for approximately 3 hours to train each model.

---
## QUESTION chainA-014  [A / strong_chain]
**Q:** For a given parameter and token count, an architecture-scaling paper takes its reference optimal loss from a particular scaling law. The model that law's authors trained shared its compute budget with which earlier 280B-parameter model?

**Reference answer:** The scaling law is Chinchilla. The Chinchilla model used the same compute budget as Gopher (280B).

**Bridge entity (unnamed in the question):** Chinchilla  aliases: []

**Required facts (accepted phrases):**
- fact 0: bridge is Chinchilla | accept: ['chinchilla', 'chinchilla scaling law'] | chunks: ['bian_2025_arch_scaling::s07::c03']
- fact 1: Gopher | accept: ['gopher', 'gopher 280b'] | chunks: ['hoffmann_2022_chinchilla::s00::c00']

### GOLD CHUNK [bian_2025_arch_scaling::s07::c03]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.3 A CONDITIONAL SCALING LAW

As shown in Figures 4 and 5, both hidden size and the MLP-to-attention ratio exhibit U-shaped relationships with training loss. To capture these trends, we fit the function _c_ 0 + _c_ 1 log _x_ + _c_ 2 _/x_ separately for _x_ = _r_ mlp/attn and _d_ model _/_<sup>_~~√~~_</sup> _N_ non-embed. This formulation effectively models the U- shaped behavior while ensuring sublinear growth as _x_ increases. However, incorporating _r_ mlp _/_ attn,

5

Published as a conference paper at ICLR 2026

_d_ model, _N_ , and _D_ into a unified, architecture-aware scaling law remains challenging. Since fitting a single all-purpose scaling law _L_ ( _d/_ _~~√~~ N, r, N, D_ ) is unrealistic across all possible configurations, we instead propose a two-step conditional approach:

1. For given _N_ and _D_ , obtain the optimal loss _L_ opt( _N, D_ ) = min _L_ ( _N, D_ ) = min � _E_ + _NA_<sup>_α_+</sup> _DB_<sup>_β_</sup> � from the Chinchilla scaling law (Eq. 1) as a reference point.

2. Calibrate the loss of architectural variants _L_ ( _d/_ _~~√~~ N, r | N, D_ ) relative to this reference.

We focus on two simple and transparent calibration schemes:

- (multiplicative)

<!-- Start of picture text -->
√ N<br>L ( d/ √ N, r | N, D ) = ( a 0 +  a 1 log( d ) +  a 2 (3)<br>√ N d )  ·  ( b 0 +  b 1 log  r  + b r 2 )  · L opt<br><!-- End of picture text -->

• (additive) _L_ ( _d/_ _~~√~~ N, r | N, D_ ) = ( _a_ 0 + _a_ 1 log( _~~√~~_ _<u>dN</u>_<sup>) +</sup><sup>_a_2</sup> _~~<u>√</u>~~ dN_<sup>) + (</sup><sup>_b_1 log</sup><sup>_r_+</sup><sup>_<u>b</u>_</sup> _r_<sup><u>2</u>) +</sup><sup>_L_opt</sup>

Here, _ai_ and _bi_ are learnable parameters that are shared across all _N, D_ . Note that both functional forms assume the effects of _r_ mlp _/_ attn and _d_ model on loss are separable.

### GOLD CHUNK [hoffmann_2022_chinchilla::s00::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models**

**Jordan Hoffmann**<sup>_★_</sup> **, Sebastian Borgeaud**<sup>_★_</sup> **, Arthur Mensch**<sup>_★_</sup> **, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals and Laurent Sifre**<sup>_★_</sup>

> _★_ Equal contributions

**We investigate the optimal model size and number of tokens for training a transformer language model under a given compute budget. We find that current large language models are significantly undertrained, a consequence of the recent focus on scaling language models whilst keeping the amount of training data constant. By training over 400 language models ranging from 70 million to over 16 billion parameters on 5 to 500 billion tokens, we find that for compute-optimal training, the model size and the number of training tokens should be scaled equally: for every doubling of model size the number of training tokens should also be doubled. We test this hypothesis by training a predicted computeoptimal model,** **_Chinchilla_ , that uses the same compute budget as** **_Gopher_ but with 70B parameters and 4** × **more more data.** **_Chinchilla_ uniformly and significantly outperforms** **_Gopher_ (280B), GPT-3 (175B), Jurassic-1 (178B), and Megatron-Turing NLG (530B) on a large range of downstream evaluation tasks. This also means that** **_Chinchilla_ uses substantially less compute for fine-tuning and inference, greatly facilitating downstream usage. As a highlight,** **_Chinchilla_ reaches a state-of-the-art average accuracy of 67.5% on the MMLU benchmark, greater than a 7% improvement over** **_Gopher_ .**

---
## QUESTION chainD-010  [A / strong_chain]
**Q:** Gemma 3 extends the span of its global attention layers with a process similar to an earlier rescaling method. What was the largest scale reached before outputs degraded in prior work using it?

**Reference answer:** The method is Position Interpolation. Earlier fine-tunes only reached a scale factor of about 8 before degradation.

**Bridge entity (unnamed in the question):** Position Interpolation  aliases: ['Positional Interpolation', 'PI']

**Required facts (accepted phrases):**
- fact 0: Bridge is Position Interpolation | accept: ['position interpolation', 'positional interpolation', 'pi'] | chunks: ['gemma_2025_gemma3::s03::c00']
- fact 1: Scale factor about 8 | accept: ['s = 8', 'factor of 8', 'scale factor of 8', '8x'] | chunks: ['peng_2023_yarn::s06::c00']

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

### GOLD CHUNK [peng_2023_yarn::s06::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.1 LOSS OF HIGH FREQUENCY INFORMATION - "NTK-AWARE" INTERPOLATION

If we look at rotary position embeddings (RoPE) only from an information encoding perspective, it was shown in (Tancik et al., 2020), using Neural Tangent Kernel (NTK) theory, that deep neural networks have trouble learning high frequency information if the input dimension is low and the corresponding embeddings lack high frequency components. Here we can see the similarities: a token’s positional information is one-dimensional, and RoPE expands it to an n-dimensional complex vector embedding. RoPE closely resembles Fourier Features (Tancik et al., 2020) in many aspects, as it is possible to define RoPE as a special 1D case of a Fourier Feature.

In the case of Positional Interpolation (PI), as we strech all dimensions equally by a factor _s_ , it removes the high frequency components of RoPE. This degradation is worsened as the scaling factor _s_ grows, and at some point, the network will not be able to recover. Previous fine-tunes (kaiokendev, 2023) (Chen et al., 2023) (Together.ai, 2023) (Quesnelle et al., 2023) using PI were only able to achieve a scaling factor of roughly _s_ = 8 before the LLM’s outputs starts to degrade, even after fine-tuning.

In order to alleviate this issue, the "NTK-aware" interpolation was developed in (bloc97, 2023a). Instead of scaling every dimension of RoPE equally by a factor _s_ , we spread out the interpolation pressure across multiple dimensions by scaling high frequencies less and low frequencies more. One can obtain such a transformation in many ways, but the simplest would be to perform a base change on the value of _θ_ . The details are described in the Appendix A.2 and the method has seen some open-source adoptions<sup>*</sup> .

---
## QUESTION chainC-025  [A / strong_chain]
**Q:** A draft-and-verify method lifted SGLang throughput by 40% at batch size 64. Which 671B open model's pre-training objective can serve that approach?

**Reference answer:** DeepSeek-V3's multi-token prediction objective can be used for speculative decoding.

**Bridge entity (unnamed in the question):** speculative decoding  aliases: ['speculative sampling']

**Required facts (accepted phrases):**
- fact 0: approach is speculative sampling | accept: ['speculative sampling', 'speculative decoding'] | chunks: ['li_2025_eagle3::s02::c07']
- fact 1: objective is MTP | accept: ['multi-token prediction', 'mtp', 'multi token prediction'] | chunks: ['deepseek_2024_v3::s04::c00']

### GOLD CHUNK [li_2025_eagle3::s02::c07]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

- **Discovery of a scaling law for inference acceleration in large language models:** With the new architecture, we observe that increasing the amount of training data for the draft model leads to a proportional increase in the speedup ratio of EAGLE-3. This scaling behavior was not observed in the original EAGLE architecture, as shown in Figure 1 1

- **Improved inference acceleration:** EAGLE3, trained with approximately 8x more data than EAGLE, achieves a 1.4x latency speedup over EAGLE-2 at batch size 1. Speculative sampling is often thought to reduce throughput at large batch sizes. However, in SGLang (Zheng et al., 2024), a production-grade framework, EAGLE-3 improves throughput by 40% at a batch size of 64. We expect larger data size would lead to further improved speedup ratio.

Figure 3: Illustration of **training-time test** (the bottom part) and its comparison with other draft methods (the upper and middle parts). _f_ denotes the feature, _t_ denotes the token, and _a_ represents the unconstrained vectors. We use the hat to denote the predictions from models. All the methods shown in the figure use the token sequence from the previous time step, but for simplicity, this is not depicted in the figure. The input to EAGLE-3 is not actually _f_ , but it is not shown in this figure. We will provide a detailed explanation in the following section.

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

---
## QUESTION chainC-013  [A / strong_chain]
**Q:** FlashAttention-3 re-indexes K and V for two head-sharing variants. For the later, intermediate one, what share of the original budget did its authors spend on adaptation?

**Reference answer:** Grouped-query attention models were obtained by uptraining multi-head checkpoints with about 5% of the original pre-training compute.

**Bridge entity (unnamed in the question):** grouped-query attention  aliases: ['GQA', 'grouped query attention']

**Required facts (accepted phrases):**
- fact 0: variant is GQA | accept: ['grouped-query attention', 'grouped query attention', 'gqa'] | chunks: ['shah_2024_flashattention3::s07::c03']
- fact 1: 5% compute | accept: ['5%', '5 percent'] | chunks: ['ainslie_2023_gqa::s01::c00']

### GOLD CHUNK [shah_2024_flashattention3::s07::c03]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

Since the exponential is performed by a separate hardware unit (the multi-function unit), ideally we’d want the exponential calculation to be scheduled when the Tensor Cores are performing the matmul. To do so, we use synchronization barriers ( `bar.sync` instructions) to force the GEMMs (GEMM1 – **PV** of one iteration, and GEMM0 – **QK**<sup>⊤</sup> of the next iteration) of warpgroup 1 to be scheduled before the GEMMs of warpgroup 2. As a result, the softmax of warpgroup 1 will be scheduled while warpgroup 2 is performing its GEMMs. Then the roles swap, with warpgroup 2 doing softmax while warpgroup 1 doing GEMMs (hence, “pingpong” scheduling). This is illustrated

> 5The CUDA programming guide specifies that 16 operations of special functions can be performed per streaming multiprocessor (SM) per clock cycle. We multiply 16 by 132 SMs and 1830 MHz clock speed to get 3.9 TFLOPS of special functions.

5

in Fig. 1. Though in practice the pingpong scheduling is not as clean as depicted in the figure, we generally find this to improve performance (e.g., from 570 TFLOPS to 620-640 TFLOPS for FP16 forward with head dimension 128 and sequence length 8192).

Figure 1: Pingpong scheduling for 2 warpgroups to overlap softmax and GEMMs: the softmax of one warpgroup should be scheduled when the GEMMs of another warpgroup are running. The same color denotes the same iteration.

**Attention variants** For multi-query attention [51] and grouped query attention [3], we follow the approach in FlashAttention-2 and adjust the tensor indexing to avoid duplicating **K** and **V** in HBM.

### GOLD CHUNK [ainslie_2023_gqa::s01::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **Abstract**

Multi-query attention (MQA), which only uses a single key-value head, drastically speeds up decoder inference. However, MQA can lead to quality degradation, and moreover it may not be desirable to train a separate model just for faster inference. We (1) propose a recipe for uptraining existing multi-head language model checkpoints into models with MQA using 5% of original pre-training compute, and (2) introduce grouped-query attention (GQA), a generalization of multi-query attention which uses an intermediate (more than one, less than number of query heads) number of key-value heads. We show that uptrained GQA achieves quality close to multi-head attention with comparable speed to MQA.

---
## QUESTION chainB-001  [A / strong_chain]
**Q:** DeepSeek's sparse-attention continued-training model is implemented in a mode of latent attention where one latent vector is shared across all query heads of a token. In the 2019 paper that first proposed that sharing scheme, which generation of Google chips powered the runs?

**Reference answer:** The scheme is multi-query attention (Shazeer 2019). The models were trained on a 32-core TPUv3 cluster.

**Bridge entity (unnamed in the question):** multi-query attention  aliases: ['MQA', 'multi-query']

**Required facts (accepted phrases):**
- fact 0: bridge identity: multi-query attention | accept: ['multi-query attention', 'multi query attention', 'mqa'] | chunks: ['deepseek_2025_v32_dsa::s03::c01']
- fact 1: TPUv3 hardware | accept: ['tpuv3', 'tpu v3', 'tpu-v3'] | chunks: ['shazeer_2019_mqa::s12::c00']

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

<!-- Start of picture text -->
u 𝑡 = Attn � h 𝑡 , � c 𝑠 �� 𝐼𝑡 , 𝑠 ∈ Top-k� 𝐼𝑡 ,:���. (2)<br><!-- End of picture text -->

**Instantiate DSA Under MLA.** For the consideration of continued training from DeepSeekV3.1-Terminus, we instantiate DSA based on MLA (DeepSeek-AI, 2024) for DeepSeek-V3.2. At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency (Yuan et al., 2025). Therefore, we implement DSA based on the MQA (Shazeer, 2019) mode of MLA<sup>1</sup> , where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token. The DSA architecture based on MLA is illustrated in Figure 2. We also provide an open-source implementation of DeepSeek-V3.2<sup>2</sup> to specify the details unambiguously.

### GOLD CHUNK [shazeer_2019_mqa::s12::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.1 Experimental Setup**

Following [Vaswani et al., 2017], we evaluate on the WMT 2014 English-German translation task. As a baseline, we use an encoder-decoder Transformer model with 6 layers, using _dmodel_ = 1024 _dff_ = 4096, _h_ = 8, _dk_ = _dv_ = 128, learned positional embeddings, and weight-sharing between the token-embedding and output layers. The baseline model and all variations have 211 million parameters. All models were trained for 100,000 steps ( 20 epochs). Each training batch consisted of 128 examples, each of which consisted of a 256-token input sequence and a 256-token target sequence (multiple training sentences were concatenated together to reach this length). Models were trained on a 32-core TPUv3 cluster, with each model taking about 2 hours to train. We used an implementation from the tensor2tensor and mesh-tensorflow libraries.

6

The configurations used can be found at [to be added before publication] , including details about learning rates, dropout, label smoothing, etc.

In our "multi-query" model, we replace all of the attention layers in the model to multi-query attention. This includes the encoder-self-attention, decoder-self-attention and encoder-decoder-attention layers. We widen the feed-forward hidden layers from 4096 to 5440 to make the total parameter-count equal to that of the baseline.

To demonstrate that local-attention and multi-query attention are orthogonal, we also trained "local" versions of the baseline and multi-query models, where the decoder-self-attention layers (but not the other attention layers) restrict attention to the current position and the previous 31 positions.

---
## QUESTION chainB-003  [A / strong_chain]
**Q:** Gemma 3 pairs its grouped key-value attention with a normalization applied both before and after sublayers, citing a 2019 paper. Which property of the older standard normalization did that paper hypothesize to be unnecessary?

**Reference answer:** The normalization is RMSNorm. The paper hypothesizes that re-centering invariance is dispensable.

**Bridge entity (unnamed in the question):** RMSNorm  aliases: ['root mean square layer normalization']

**Required facts (accepted phrases):**
- fact 0: bridge identity: RMSNorm | accept: ['rmsnorm', 'root mean square'] | chunks: ['gemma_2025_gemma3::s03::c00']
- fact 1: re-centering invariance dispensable | accept: ['re-centering', 'recentering'] | chunks: ['zhang_2019_rmsnorm::s01::c00']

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
## QUESTION chainD-009  [A / strong_chain]
**Q:** A long-context training study argues that a simple needle-retrieval test is not robust for guiding development. In a conditional-memory architecture paper, which multi-query variant of that test improved, and from what baseline score to what score?

**Reference answer:** The test is needle-in-a-haystack (NIAH). The Engram paper reports Multi-Query NIAH rising from 84.2 to 97.0.

**Bridge entity (unnamed in the question):** NIAH  aliases: ['needle-in-a-haystack', 'needle in a haystack']

**Required facts (accepted phrases):**
- fact 0: Bridge is NIAH | accept: ['niah', 'needle-in-a-haystack', 'needle in a haystack'] | chunks: ['gao_2024_prolong::s04::c01']
- fact 1: Baseline 84.2 | accept: ['84.2', '84.2 points'] | chunks: ['deepseek_2026_engram::s01::c00']
- fact 2: Engram 97.0 | accept: ['97.0', '97', '97.0 points'] | chunks: ['deepseek_2026_engram::s01::c00']

### GOLD CHUNK [gao_2024_prolong::s04::c01]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **1 Introduction**

We first establish a reliable evaluation protocol to provide a meaningful signal for model development. Most existing works rely on either perplexity or NIAH for ablating training recipes. We demonstrate that neither is robust for guiding the development and opt for a broad range of downstream applications, such as retrieval-augmented generation (RAG), long-document summarization, and many-shot in-context learning (ICL). Importantly, we also conduct our evaluations after performing SFT, even for all our ablation runs on continued pre-training. We observe that, on some long-context tasks, performance gains only emerge after SFT, which means that best design choices can differ before and after SFT. We also check if the base model’s short-context performance is preserved.

Guided by our evaluation protocol, we run comprehensive experiments with Llama-38B (8K original context window; Dubey et al., 2024) to study each component of long-context continued training, including data mixture, data and length scaling, supervised fine-tuning, and many other design choices such as cross-document attention masking and position extrapolation. Many of our findings are surprising or contradictory to existing claims, for example, (1) training only on long data hurts long-context performance, (2) training on longer sequences than the evaluation length helps, and (3) SFT on only short instruction data is sufficient for good long-context performance. We outline our main takeaways and the structure of the paper in the takeaway box at the beginning of this section.

### GOLD CHUNK [deepseek_2026_engram::s01::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract**

While Mixture-of-Experts (MoE) scales capacity via conditional computation, Transformers lack a native primitive for knowledge lookup, forcing them to inefficiently simulate retrieval through computation. To address this, we introduce conditional memory as a complementary sparsity axis, instantiated via **Engram** , a module that modernizes classic _𝑁_ -gram embedding for O(1) lookup. By formulating the _Sparsity Allocation_ problem, we uncover a U-shaped scaling law that optimizes the trade-off between neural computation (MoE) and static memory (Engram). Guided by this law, we scale Engram to 27B parameters, achieving superior performance over a strictly iso-parameter and iso-FLOPs MoE baseline. Most notably, while the memory module is expected to aid knowledge retrieval (e.g., MMLU +3.4; CMMLU +4.0), we observe even larger gains in general reasoning (e.g., BBH +5.0; ARC-Challenge +3.7) and code/math domains (HumanEval +3.0; MATH +2.4). Mechanistic analyses reveal that Engram relieves the backbone’s early layers from static reconstruction, effectively deepening the network for complex reasoning. Furthermore, by delegating local dependencies to lookups, it frees up attention capacity for global context, substantially boosting long-context retrieval (e.g., MultiQuery NIAH: 84.2 → 97.0). Finally, Engram establishes infrastructure-aware efficiency: its deterministic addressing enables runtime prefetching from host memory, incurring negligible overhead. We envision conditional memory as an indispensable modeling primitive for nextgeneration sparse models. Code available at: `https://github.com/deepseek-ai/Engram` .

---
## QUESTION chainB-009  [A / strong_chain]
**Q:** A 2026 report changes expert-affinity scoring from Sigmoid to Sqrt(Softplus) and puts Hash routing in its first layers, while keeping a sparse-FFN framework from earlier releases. Which earlier system did the 2024 model that adopted this framework say it outperforms?

**Reference answer:** The framework is DeepSeekMoE. DeepSeek-V2 contrasts it with conventional MoE architectures like GShard.

**Bridge entity (unnamed in the question):** DeepSeekMoE  aliases: []

**Required facts (accepted phrases):**
- fact 0: bridge identity: DeepSeekMoE | accept: ['deepseekmoe', 'deepseek moe'] | chunks: ['deepseek_2026_v4::s06::c00']
- fact 1: compared against GShard | accept: ['gshard', 'g shard'] | chunks: ['deepseek_2024_v2::s03::c01']

### GOLD CHUNK [deepseek_2026_v4::s06::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **2. Architecture** > **2.1. Designs Inherited from DeepSeek-V3**

**Mixture-of-Experts.** As previous DeepSeek-series models (DeepSeek-AI, 2024; DeepSeek-AI, 2024), DeepSeek-V4 series also adopt the DeepSeekMoE paradigm (Dai et al., 2024) for FeedForward Networks (FFNs), which sets fine-grained routed experts and shared experts. Different from DeepSeek-V3, we change the activation function that computes the affinity scores from Sigmoid(·) into Sqrt(Softplus(·)). For load balancing, we also employ the auxiliary-loss-free strategy (DeepSeek-AI, 2024; Wang et al., 2024a), augmented by a slight sequence-wise balance loss that prevents extreme imbalance within individual sequences. For DeepSeek-V4, we remove the constraint on the number of routing target nodes, and carefully redesign the parallelism strategy to maintain training efficiency. Furthermore, compared with DeepSeek-V3, we replace the dense FFN layers in the initial several Transformer blocks with MoE layers that employ Hash routing (Roller et al., 2021). The Hash routing strategy determines the target experts of each token according to a predefined hash function with regard to the input token ID.

**Multi-Token Prediction.** As DeepSeek-V3, DeepSeek-V4 series also set MTP modules and objectives. Given that the MTP strategy has been validated in DeepSeek-V3, we adopt the same strategy for DeepSeek-V4 series without modification.

### GOLD CHUNK [deepseek_2024_v2::s03::c01]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

We optimize the attention modules and Feed-Forward Networks (FFNs) within the Transformer framework (Vaswani et al., 2017) with our proposed **Multi-head Latent Attention (MLA)** and **DeepSeekMoE** . (1) In the context of attention mechanisms, the Key-Value (KV) cache of the Multi-Head Attention (MHA) (Vaswani et al., 2017) poses a significant obstacle to the inference efficiency of LLMs. Various approaches have been explored to address this issue, including Grouped-Query Attention (GQA) (Ainslie et al., 2023) and Multi-Query Attention (MQA) (Shazeer, 2019). However, these methods often compromise performance in their attempt to reduce the KV cache. In order to achieve the best of both worlds, we introduce MLA, an attention mechanism equipped with low-rank key-value joint compression. Empirically, MLA achieves superior performance compared with MHA, and meanwhile significantly reduces the KV cache during inference, thus boosting the inference efficiency. (2) For Feed-Forward Networks (FFNs), we follow the DeepSeekMoE architecture (Dai et al., 2024), which adopts fine-grained expert segmentation and shared expert isolation for higher potential in expert specialization. The DeepSeekMoE architecture demonstrates great advantages compared with conventional MoE architectures like GShard (Lepikhin et al., 2021), enabling us to train strong models at an economical cost. As we employ expert parallelism during training, we also devise supplementary mechanisms to control communication overheads and ensure load balance. By combining these two techniques, DeepSeek-V2 features strong performance (Figure 1(a)), economical training costs, and efficient inference throughput (Figure 1(b)), simultaneously.

---
## QUESTION chainC-014  [A / strong_chain]
**Q:** Which 2026 report pairs its cache layout with a persistent medium, toward the aim that RadixAttention serves?

**Reference answer:** DeepSeek-V4 designs a heterogeneous KV cache structure with on-disk storage strategies to enable efficient shared-prefix reuse.

**Bridge entity (unnamed in the question):** prefix  aliases: ['prefix reuse', 'shared-prefix']

**Required facts (accepted phrases):**
- fact 0: storage is on-disk | accept: ['on-disk', 'on disk', 'disk storage'] | chunks: ['deepseek_2026_v4::s03::c03']
- fact 1: heterogeneous KV cache | accept: ['heterogeneous kv cache', 'heterogeneous'] | chunks: ['deepseek_2026_v4::s03::c03']

### GOLD CHUNK [zheng_2023_sglang::s04::c01]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **3 Efficient KV Cache Reuse with RadixAttention**

This section introduces RadixAttention, a novel technique for automatic and systematic KV cache reuse during runtime. Unlike existing systems that discard the KV cache after a generation request finishes, our system retains the cache for prompts and generation results in a radix tree, enabling efficient prefix search, reuse, insertion, and eviction. We implement an LRU eviction policy and a cache-aware scheduling policy to enhance the cache hit rate. RadixAttention is compatible with techniques like continuous batching [60], paged attention [23], and tensor parallelism [44]. In addition, it introduces only negligible memory and time overhead when there is no cache hit.

**RadixAttention.** A radix tree is a data structure that serves as a space-efficient alternative to a classical trie (prefix tree). Unlike typical trees, the edges of a radix tree can be labeled not just with single elements but also with sequences of elements of varying lengths, significantly enhancing efficiency. In our system, we utilize a radix tree to manage a mapping between sequences of tokens, and their corresponding KV cache tensors. These KV cache tensors are stored in a non-contiguous, paged layout, where the size of each page is equivalent to one token. Because GPU memory is quickly filled by the KV cahce, we introduce a simple LRU eviction policy that evicts the least recently used leaf first. By evicting leaves first, we enable the re-use of their common ancestors until those ancestors become leaves and are also evicted.

### GOLD CHUNK [deepseek_2026_v4::s03::c03]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

To enable efficient training and inference for DeepSeek-V4 series as well as productive development, we introduce several infrastructure optimizations. First, we design and implement a single fused kernel for MoE modules that fully overlaps computation, communication, and memory access. Second, we employ TileLang (Wang et al., 2026), a Domain-Specific Language (DSL) to balance development productivity and runtime efficiency. Third, we provide efficient batch-invariant and deterministic kernel libraries to ensure bitwise reproducibility across training and inference. Fourth, for the training framework, we extend the autograd framework with tensor-level checkpointing for fine-grained recomputation control; and we enhance training efficiency with a hybrid ZeRO strategy for the Muon optimizer, cost-effective _m_ HC implementations via recomputation and fused kernels, and two-stage contextual parallelism to manage compressed attention. Fifth, for the inference framework, we design a heterogeneous KV cache structure with on-disk storage strategies to enable efficient shared-prefix reuse. In addition, during the post-training stage, we incorporate FP4 quantization-aware training for MoE expert weights and the indexer QK path to reduce memory and computation.

4

---
## QUESTION chainC-006  [A / strong_chain]
**Q:** EAGLE-3 says its predecessor inspired a training objective of a recent 671B open model. In that model's list of contributions, which technique is named right next to it?

**Reference answer:** The objective is multi-token prediction, and the same list of contributions pioneers an auxiliary-loss-free strategy for load balancing.

**Bridge entity (unnamed in the question):** multi-token prediction  aliases: ['MTP', 'multi-token prediction (MTP)']

**Required facts (accepted phrases):**
- fact 0: objective is MTP | accept: ['multi-token prediction', 'mtp', 'multi token prediction'] | chunks: ['li_2025_eagle3::s04::c00']
- fact 1: aux-loss-free load balancing | accept: ['auxiliary-loss-free', 'auxiliary loss free', 'aux-loss-free'] | chunks: ['deepseek_2024_v3::s04::c00']

### GOLD CHUNK [li_2025_eagle3::s04::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **2 Preliminaries** > **2.2 EAGLE and EAGLE-2**

The draft model with limited capacity struggles to precisely approximate the large-scale target model. EAGLE leverages the top-layer features of the target model as additional information and performs autoregression at the feature level, simplifying the drafting process. EAGLE performs autoregression at the feature level and then uses the LM head of the target model to obtain the draft token. Due to the sampling results at the token layer being hidden, feature-level autoregression introduces uncertainty. EAGLE addresses this issue by feeding the token sequence from the previous time step, i.e., the sampling results, into the draft model. Unlike the chain-like drafts of Vanilla speculative sampling, EAGLE generates multiple draft tokens at the same position, resulting in a tree-like draft. In the verification stage, EAGLE uses tree attention to parallelize the verification of the draft tree. Interestingly, EAGLE inspired the _multi-token prediction_ technique used in the pre-training of DeepSeekv3 (Liu et al., 2024a), which in turn inspired new architectural designs in EAGLE-3.

EAGLE (Li et al., 2024c) and Medusa (Cai et al., 2024), among others, use tree-shaped drafts, where the structure of the draft tree is predefined, static, and context-independent. The difficulty of drafting is closely related to the context, and a static draft tree can lead to resource wastage. EAGLE2 (Li et al., 2024b) approximates the acceptance rate using the confidence of the draft model and dynamically generates the draft tree based on this, performing pruning of the draft tree at the end of the drafting stage. EAGLE-3 also adopts the contextaware dynamic draft tree proposed in EAGLE-2.

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

---
## QUESTION chainA-002  [A / strong_chain]
**Q:** An inference-aware architecture study fits its loss law by training models with a fixed parameter count while varying tokens, and also under fixed compute budgets, following an earlier work. What average MMLU accuracy did the model trained by that earlier work reach?

**Reference answer:** The earlier work is Chinchilla (Hoffmann et al. 2022). Its model reached 67.5% average accuracy on MMLU.

**Bridge entity (unnamed in the question):** Chinchilla  aliases: []

**Required facts (accepted phrases):**
- fact 0: bridge is Chinchilla | accept: ['chinchilla', 'chinchilla scaling law'] | chunks: ['bian_2025_arch_scaling::s04::c00']
- fact 1: 67.5% MMLU | accept: ['67.5%', '67.5 percent', '67.5'] | chunks: ['hoffmann_2022_chinchilla::s00::c00']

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

### GOLD CHUNK [hoffmann_2022_chinchilla::s00::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models**

**Jordan Hoffmann**<sup>_★_</sup> **, Sebastian Borgeaud**<sup>_★_</sup> **, Arthur Mensch**<sup>_★_</sup> **, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals and Laurent Sifre**<sup>_★_</sup>

> _★_ Equal contributions

**We investigate the optimal model size and number of tokens for training a transformer language model under a given compute budget. We find that current large language models are significantly undertrained, a consequence of the recent focus on scaling language models whilst keeping the amount of training data constant. By training over 400 language models ranging from 70 million to over 16 billion parameters on 5 to 500 billion tokens, we find that for compute-optimal training, the model size and the number of training tokens should be scaled equally: for every doubling of model size the number of training tokens should also be doubled. We test this hypothesis by training a predicted computeoptimal model,** **_Chinchilla_ , that uses the same compute budget as** **_Gopher_ but with 70B parameters and 4** × **more more data.** **_Chinchilla_ uniformly and significantly outperforms** **_Gopher_ (280B), GPT-3 (175B), Jurassic-1 (178B), and Megatron-Turing NLG (530B) on a large range of downstream evaluation tasks. This also means that** **_Chinchilla_ uses substantially less compute for fine-tuning and inference, greatly facilitating downstream usage. As a highlight,** **_Chinchilla_ reaches a state-of-the-art average accuracy of 67.5% on the MMLU benchmark, greater than a 7% improvement over** **_Gopher_ .**

---
## QUESTION chainA-005  [A / strong_chain]
**Q:** Which RL algorithm was introduced to cut the training cost of PPO and was used to train the reasoning model built on a DeepSeek-V3 base? According to a Qwen paper, what is fundamentally wrong with that algorithm's objective?

**Reference answer:** The algorithm is GRPO. The Qwen GSPO paper argues its objective is ill-posed because it misapplies importance sampling weights at the token level.

**Bridge entity (unnamed in the question):** GRPO  aliases: ['Group Relative Policy Optimization']

**Required facts (accepted phrases):**
- fact 0: bridge is GRPO | accept: ['grpo', 'group relative policy optimization'] | chunks: ['deepseek_2025_r1::s04::c00']
- fact 1: ill-posed objective | accept: ['ill-posed', 'ill posed', 'misapplication of importance sampling', 'misapplied importance'] | chunks: ['qwen_2025_gspo::s05::c00']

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

### GOLD CHUNK [qwen_2025_gspo::s05::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **3 Motivation**

The growth in model size, sparsity (e.g., in Mixture-of-Experts models), and response length necessitates a large rollout batch size to maximize hardware utilization during RL. To improve sample efficiency, it is standard practice to partition a large batch of rollout data into multiple mini-batches for gradient updates. This procedure inevitably introduces an off-policy learning setting, where responses _y_ are sampled from an old policy _πθ_ old rather than the current policy _πθ_ being optimized. This also explains the necessity of the clipping mechanism in PPO and GRPO, which prevents overly “off-policy” samples from being involved in gradient estimation.

While mechanisms like clipping aim to manage this off-policy discrepancy, we identify a more fundamental issue in GRPO: _its objective is ill-posed_ . This problem becomes particularly acute when training large models on long-response tasks, leading to catastrophic model collapse. The ill-posed nature of the GRPO objective stems from a misapplication of importance sampling weights. The principle of importance sampling is to estimate the expectation of a function _f_ under a target distribution _π_ tar by re-weighting samples drawn from a behavior distribution _π_ beh:

<!-- Start of picture text -->
E z∼π tar [  f  ( z )] =  E z∼π beh � ππ behtar(( zz )) f  ( z ) � . (4)<br><!-- End of picture text -->

Crucially, this relies on averaging over multiple samples ( _N ≫_ 1) from the behavior distribution _π_ beh for the importance weight<sup>_π_</sup><sup><u>tar(</u></sup><sup>_z_</sup><sup><u>)</u></sup> _π_ beh( _z_ )<sup>to effectively correct for the distributional mismatch.</sup>

---
## QUESTION chainA-001  [A / strong_chain]
**Q:** A 2025 study adds architectural variables such as the MLP-to-attention ratio and grouped-query attention to an earlier compute-optimal scaling-law framework. How many parameters and how many training tokens did the model have that was trained to validate that earlier framework?

**Reference answer:** The earlier framework is the Chinchilla scaling law. Its validation model, Chinchilla, has 70B parameters and was trained on 1.4 trillion tokens.

**Bridge entity (unnamed in the question):** Chinchilla  aliases: []

**Required facts (accepted phrases):**
- fact 0: bridge is Chinchilla | accept: ['chinchilla', 'chinchilla scaling law'] | chunks: ['bian_2025_arch_scaling::s02::c00']
- fact 1: 70B parameters | accept: ['70b', '70 billion'] | chunks: ['hoffmann_2022_chinchilla::s01::c03']
- fact 2: 1.4 trillion tokens | accept: ['1.4 trillion', '1.4t', '1.4 tn'] | chunks: ['hoffmann_2022_chinchilla::s01::c03']

### GOLD CHUNK [bian_2025_arch_scaling::s02::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > ABSTRACT

Scaling the number of parameters and the size of training data has proven to be an effective strategy for improving large language model (LLM) performance. Yet, as these models grow increasingly powerful and widely deployed, the cost of inference has become a pressing concern. Despite its importance, the tradeoff between model accuracy and inference efficiency remains underexplored. In this work, we examine how key architectural factors, hidden size, the allocation of parameters between MLP and attention (mlp-to-attention ratio), and groupedquery attention (GQA), influence both inference cost and accuracy. We introduce a conditional scaling law that augments the Chinchilla framework with architectural information, along with a search framework for identifying architectures that are simultaneously inference-efficient and accurate. To validate our approach, we train more than 200 models spanning 80M to 3B parameters and 8B to 100B training tokens, and fit the proposed conditional scaling law. Our results show that the conditional scaling law reliably predicts optimal architectural choices and that the resulting models outperform existing open-source baselines. Under the same training budget, optimized architectures achieve up to 2.1% higher accuracy and 42% greater inference throughput compared to LLaMA-3.2.

### GOLD CHUNK [hoffmann_2022_chinchilla::s01::c03]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Based on our estimated compute-optimal frontier, we predict that for the compute budget used to train _Gopher_ , an optimal model should be 4 times smaller, while being training on 4 times more tokens. We verify this by training a more _compute-optimal_ 70B model, called _Chinchilla_ , on 1.4 trillion tokens. Not only does _Chinchilla_ outperform its much larger counterpart, _Gopher_ , but its reduced model size reduces inference cost considerably and greatly facilitates downstream uses on smaller hardware. The energy cost of a large language model is amortized through its usage for inference an fine-tuning. The benefits of a more optimally trained smaller model, therefore, extend beyond the immediate benefits of its improved performance.

> 1For example, knowing the number of accelerators and a target training duration.

> 2For simplicity, we perform our analysis on the smoothed training loss which is an unbiased estimate of the test loss, as we are in the infinite data regime (the number of training tokens is less than the number of tokens in the entire corpus).

2

Table 1 | **Current LLMs** . We show five of the current largest dense transformer models, their size, and the number of training tokens. Other than LaMDA (Thoppilan et al., 2022), most models are trained for approximately 300 billion tokens. We introduce _Chinchilla_ , a substantially smaller model, trained for much longer than 300B tokens.

---
## QUESTION chainC-015  [A / strong_chain]
**Q:** About 30% of a 13B model's A100 memory is dynamic request state. By what percent did a 2024 open MoE shrink it versus its predecessor?

**Reference answer:** DeepSeek-V2 reduced the KV cache by 93.3% compared with DeepSeek 67B.

**Bridge entity (unnamed in the question):** KV cache  aliases: ['key-value cache']

**Required facts (accepted phrases):**
- fact 0: state is the KV cache | accept: ['kv cache', 'key-value cache', 'key value cache'] | chunks: ['kwon_2023_pagedattention::s02::c01']
- fact 1: 93.3% reduction | accept: ['93.3%', '93.3 percent'] | chunks: ['deepseek_2024_v2::s01::c00']

### GOLD CHUNK [kwon_2023_pagedattention::s02::c01]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

**Figure 1.** _Left:_ Memory layout when serving an LLM with 13B parameters on NVIDIA A100. The parameters (gray) persist in GPU memory throughout serving. The memory for the KV cache (red) is (de)allocated per serving request. A small amount of memory (yellow) is used ephemerally for activation. _Right:_ vLLM smooths out the rapid growth curve of KV cache memory seen in existing systems [31, 60], leading to a notable boost in serving throughput.

the cost per request—of _LLM serving_ systems is becoming more important.

At the core of LLMs lies an autoregressive Transformer model [53]. This model generates words (tokens), _one at a time_ , based on the input (prompt) and the previous sequence of the output’s tokens it has generated so far. For each request, this expensive process is repeated until the model outputs a termination token. This sequential generation process makes the workload _memory-bound_ , underutilizing the computation power of GPUs and limiting the serving throughput.

Improving the throughput is possible by batching multiple requests together. However, to process many requests in a batch, the memory space for each request should be efficiently managed. For example, Fig. 1 (left) illustrates the memory distribution for a 13B-parameter LLM on an NVIDIA A100 GPU with 40GB RAM. Approximately 65% of the memory is allocated for the model weights, which remain static during serving. Close to 30% of the memory is used to store the dynamic states of the requests. For Transformers, these states consist of the key and value tensors associated with the attention mechanism, commonly referred to as _KV cache_ [41], which represent the context from earlier tokens to generate new output tokens in sequence. The remaining small

> ∗Equal contribution.

1

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION chainC-009  [A / strong_chain]
**Q:** Which model does AWQ cite to show that FP16 weights alone, at 350GB, overflow even the newest B200 GPU, and how many training tokens does a compute-optimal-training paper list for it in its table of large models?

**Reference answer:** GPT-3 (175B parameters) is the example in AWQ; the Chinchilla paper tabulates it as trained on 300 billion tokens.

**Bridge entity (unnamed in the question):** GPT-3  aliases: ['GPT-3 (175B)']

**Required facts (accepted phrases):**
- fact 0: model is GPT-3 | accept: ['gpt-3', 'gpt3'] | chunks: ['lin_2023_awq::s02::c01']
- fact 1: 300 billion tokens | accept: ['300 billion', '300b'] | chunks: ['hoffmann_2022_chinchilla::s01::c04']

### GOLD CHUNK [lin_2023_awq::s02::c01]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **1 INTRODUCTION**

**Figure 1.** We introduce **AWQ** , a versatile weight quantization method for LLM. To implement AWQ, we developed **TinyChat** to deploy 4-bit quantized LLMs into various edge platforms, achieving a **3-4** _×_ performance boost compared to FP16. Notably, we’ve also manufactured a **TinyChat computer** , powered by TinyChat, which contains an NVIDIA Jetson Orin Nano with only 8GB of memory and 15W power consumption. Demo: https://youtu.be/z91a8DrfgEw.

et al., 2023a; Scao et al., 2022). However, the large model size leads to the high serving costs. For example, GPT-3 has 175B parameters, which is 350GB in FP16, while the latest B200 GPU only has 192GB memory, let alone edge devices.

**AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration**

Low-bit weight quantization for LLMs can significantly reduce the memory footprint of on-device LLM inference but is hard. Quantization-aware training (QAT) is not efficient due to the high training cost, while post-training quantization (PTQ) suffers from large accuracy degradation under a low-bit setting. The closest work is GPTQ (Frantar et al., 2022), which uses second-order information to perform error compensation. However, it may overfit the calibration set during reconstruction, distorting the learned features on out-of-distribution domains (Figure 8), which is problematic since LLMs are _generalist_ models.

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

---
## QUESTION chainC-004  [A / strong_chain]
**Q:** Which method that fine-tunes a smaller network on outputs of a larger one is listed beside the tiled fused-kernel predecessor of the Hopper asynchrony paper, in a paper on converting checkpoints to shared key-value heads?

**Reference answer:** Model distillation (Hinton et al., 2015; Gou et al., 2021) uses data generated from the larger model to fine-tune a smaller one. It is listed next to FlashAttention in the GQA related work.

**Bridge entity (unnamed in the question):** FlashAttention  aliases: ['Flash attention']

**Required facts (accepted phrases):**
- fact 0: identifies FlashAttention | accept: ['flashattention', 'flash attention'] | chunks: ['shah_2024_flashattention3::s02::c01']
- fact 1: model distillation | accept: ['distillation', 'model distillation'] | chunks: ['ainslie_2023_gqa::s08::c00']

### GOLD CHUNK [shah_2024_flashattention3::s02::c01]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **1 Introduction**

In this work, we build on the work of Dao et al. [17] on developing exact-attention algorithms that integrate knowledge of the GPU’s execution model and hardware characteristics into their high-level design. In [17], Dao et al. introduced FlashAttention, a novel tiling strategy for parallelizing attention that eliminates intermediate reads/writes to slow global memory through fusing all of the attention operations into a single GPU kernel. Dao [15] restructured the algorithm as FlashAttention-2 to also parallelize over the sequence length dimension and perform the inner loop of the forward pass over blocks of the key and value matrices, thus improving the occupancy and distribution of work on the GPU. However, we observe that FlashAttention-2 nonetheless achieves poor utilization on newer GPUs relative to optimized matrix-multiplication (GEMM) kernels, such as 35% vs. 80-90% on the Hopper H100 GPU. Partially, this may be attributed to implementation-level differences, such as not using Hopper-specific instructions in place of Ampere ones when targeting the Tensor Cores. Several work such as ThunkerKitten [52] and cuDNN 9 [39] has shown that with Hopper-specific instructions and tile-based abstractions, one can speedup attention computation and simplify the implementation.

> ∗Equal contribution

1

### GOLD CHUNK [ainslie_2023_gqa::s08::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **4 Related Work**

This work is focused on achieving a better tradeoff between decoder quality and inference time through reducing the memory bandwidth overhead (Williams et al., 2009) from loading keys and values. Shazeer (2019) first proposed reducing this overhead through multi-query attention. Follow-up work showed that multi-query attention

is especially helpful for long inputs (Pope et al., 2022; de Jong et al., 2022). Rabe (2023) independently developed GQA with public implementation. Other works have explored grouping attention heads for computational efficiency (Park et al., 2020; Luo et al., 2022; Ni et al., 2023) without focusing specifically on key-value heads, which determine memory bandwidth overhead.

A number of other methods have been proposed to reduce memory bandwidth overhead from keys and values, as well as parameters. Flash attention (Dao et al., 2022) structures the attention computation to avoid materializing the quadratic attention scores, reducing memory and speeding up training. Quantization (Dettmers et al., 2022; Frantar et al., 2022) reduces the size of weights and activations, including keys and values, by lowering precision. Model distillation (Hinton et al., 2015; Gou et al., 2021) instead reduces model size at a given precision, using data generated from the larger model to finetune the smaller model. Layersparse cross-attention (de Jong et al., 2022) eliminates most cross-attention layers which make up the primary expense for longer inputs. Speculative sampling (Chen et al., 2023; Leviathan et al., 2022) ameliorates the memory bandwidth bottleneck by proposing multiple tokens with a smaller model which are then scored in parallel by a larger model.

---
## QUESTION chainA-010  [A / strong_chain]
**Q:** Which base model did the first reasoning model trained purely with RL (no SFT) build upon? How large is it in total parameters and per-token active parameters?

**Reference answer:** The base is DeepSeek-V3-Base, an MoE model with 671B total parameters and 37B activated per token.

**Bridge entity (unnamed in the question):** DeepSeek-V3  aliases: ['DeepSeek-V3-Base']

**Required facts (accepted phrases):**
- fact 0: bridge is DeepSeek-V3 | accept: ['deepseek-v3', 'deepseek v3', 'v3-base'] | chunks: ['deepseek_2025_r1::s02::c01']
- fact 1: 671B total | accept: ['671b', '671 billion'] | chunks: ['deepseek_2024_v3::s01::c00']
- fact 2: 37B active | accept: ['37b', '37 billion'] | chunks: ['deepseek_2024_v3::s01::c00']

### GOLD CHUNK [deepseek_2025_r1::s02::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

To tackle these issues, we aim to explore the potential of LLMs for developing reasoning abilities through self-evolution in an RL framework, with minimal reliance on human labeling efforts. Specifically, we build upon DeepSeek-V3-Base (DeepSeek-AI, 2024b) and employ Group Relative Policy Optimization (GRPO) (Shao et al., 2024) as our RL framework. The reward signal is solely based on the correctness of final predictions against ground-truth answers, without imposing constraints on the reasoning process itself. Notably, we bypass the conventional supervised fine-tuning (SFT) phase before RL training. This design choice stems from our hypothesis that human-defined reasoning patterns may limit model exploration, whereas unrestricted RL training can better incentivize the emergence of novel reasoning capabilities in LLMs. Through this process, detailed in Section 2, our model (referred to as DeepSeek-R1Zero) naturally developed diverse and sophisticated reasoning behaviors. In solving reasoning problems, the model exhibits a tendency to generate longer responses, incorporating verification, reflection, and the exploration of alternative approaches within each response. Although we do not explicitly teach the model how to reason, it successfully learns improved reasoning strategies through reinforcement learning.

### GOLD CHUNK [deepseek_2024_v3::s01::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2. Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance. We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities. Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models. Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training. In addition, its training process is remarkably stable. Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V3` .

<!-- Start of picture text -->
DeepSeek-V3 DeepSeek-V2.5 Qwen2.5-72B-Inst Llama-3.1-405B-Inst GPT-4o-0513 Claude-3.5-Sonnet-1022<br>100<br>90.2<br>80 75.9 78.0 80.0 78.3<br>71.673.372.6 74.7 73.874.6<br>66.2 65.0<br>60 59.1<br>49.051.149.9 51.6 50.8<br>42.0<br>40 41.3 39.2 38.8<br>35.6<br>23.323.3 24.825.323.6 22.623.824.5<br>20 20.3<br>16.7 16.0<br>9.3<br>0<br>MMLU-Pro GPQA-Diamond MATH 500 AIME 2024 Codeforces SWE-bench Verified<br>(EM) (Pass@1) (EM) (Pass@1) (Percentile) (Resolved)<br>Accuracy / Percentile (%)<br><!-- End of picture text -->

---
## QUESTION chainD-005  [A / strong_chain]
**Q:** DeepSeek-V4 keeps, without modification, an extra-prediction training objective validated in its predecessor. What further use did the predecessor's authors say it enables?

**Reference answer:** The objective is multi-token prediction (MTP); DeepSeek-V3's authors note it can be used for speculative decoding to accelerate inference.

**Bridge entity (unnamed in the question):** Multi-Token Prediction  aliases: ['MTP']

**Required facts (accepted phrases):**
- fact 0: Bridge is MTP | accept: ['multi-token prediction', 'mtp'] | chunks: ['deepseek_2026_v4::s06::c00']
- fact 1: Speculative decoding | accept: ['speculative decoding', 'speculative sampling'] | chunks: ['deepseek_2024_v3::s04::c00']

### GOLD CHUNK [deepseek_2026_v4::s06::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **2. Architecture** > **2.1. Designs Inherited from DeepSeek-V3**

**Mixture-of-Experts.** As previous DeepSeek-series models (DeepSeek-AI, 2024; DeepSeek-AI, 2024), DeepSeek-V4 series also adopt the DeepSeekMoE paradigm (Dai et al., 2024) for FeedForward Networks (FFNs), which sets fine-grained routed experts and shared experts. Different from DeepSeek-V3, we change the activation function that computes the affinity scores from Sigmoid(·) into Sqrt(Softplus(·)). For load balancing, we also employ the auxiliary-loss-free strategy (DeepSeek-AI, 2024; Wang et al., 2024a), augmented by a slight sequence-wise balance loss that prevents extreme imbalance within individual sequences. For DeepSeek-V4, we remove the constraint on the number of routing target nodes, and carefully redesign the parallelism strategy to maintain training efficiency. Furthermore, compared with DeepSeek-V3, we replace the dense FFN layers in the initial several Transformer blocks with MoE layers that employ Hash routing (Roller et al., 2021). The Hash routing strategy determines the target experts of each token according to a predefined hash function with regard to the input token ID.

**Multi-Token Prediction.** As DeepSeek-V3, DeepSeek-V4 series also set MTP modules and objectives. Given that the MTP strategy has been validated in DeepSeek-V3, we adopt the same strategy for DeepSeek-V4 series without modification.

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

---
## QUESTION chainC-022  [A / strong_chain]
**Q:** Key and value tensors take about 30% of a 13B model's A100 memory. Which 2025 model counters that growth, and at what local-to-global ratio?

**Reference answer:** Gemma 3 uses a 5:1 interleaving, with 5 local sliding-window layers for every global layer.

**Bridge entity (unnamed in the question):** KV cache  aliases: ['KV-cache', 'key-value cache']

**Required facts (accepted phrases):**
- fact 0: state is the KV cache | accept: ['kv cache', 'key-value cache'] | chunks: ['kwon_2023_pagedattention::s02::c01']
- fact 1: 5 local per global | accept: ['5:1', 'five local', '5 local layers'] | chunks: ['gemma_2025_gemma3::s03::c00']

### GOLD CHUNK [kwon_2023_pagedattention::s02::c01]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

**Figure 1.** _Left:_ Memory layout when serving an LLM with 13B parameters on NVIDIA A100. The parameters (gray) persist in GPU memory throughout serving. The memory for the KV cache (red) is (de)allocated per serving request. A small amount of memory (yellow) is used ephemerally for activation. _Right:_ vLLM smooths out the rapid growth curve of KV cache memory seen in existing systems [31, 60], leading to a notable boost in serving throughput.

the cost per request—of _LLM serving_ systems is becoming more important.

At the core of LLMs lies an autoregressive Transformer model [53]. This model generates words (tokens), _one at a time_ , based on the input (prompt) and the previous sequence of the output’s tokens it has generated so far. For each request, this expensive process is repeated until the model outputs a termination token. This sequential generation process makes the workload _memory-bound_ , underutilizing the computation power of GPUs and limiting the serving throughput.

Improving the throughput is possible by batching multiple requests together. However, to process many requests in a batch, the memory space for each request should be efficiently managed. For example, Fig. 1 (left) illustrates the memory distribution for a 13B-parameter LLM on an NVIDIA A100 GPU with 40GB RAM. Approximately 65% of the memory is allocated for the model weights, which remain static during serving. Close to 30% of the memory is used to store the dynamic states of the requests. For Transformers, these states consist of the key and value tensors associated with the attention mechanism, commonly referred to as _KV cache_ [41], which represent the context from earlier tokens to generate new output tokens in sequence. The remaining small

> ∗Equal contribution.

1

### GOLD CHUNK [gemma_2025_gemma3::s02::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **1. Introduction**

We present the newest version of Gemma open language models (Gemma Team, 2024a), codesigned with the family of Gemini frontier models (Gemini Team, 2023). This new version comes in sizes comparable to Gemma 2 (Gemma Team, 2024b), with the addition of a 1B model. These models are designed to run on standard consumer-grade hardware such as phones, laptops, and high-end GPUs. This version comes with several new abilities to the Gemma family; namely, multimodality, long context, and multilinguality, while preserving or surpassing the performance of prior versions.

In terms of multimodality, most Gemma 3 models are compatible with a tailored version of the SigLIP vision encoder (Zhai et al., 2023). The language models treat images as a sequence of soft tokens encoded by SigLIP. We reduce the inference cost of image processing by condensing the vision embeddings into a fixed size of 256 vectors. The encoder works at a fixed resolution and we take inspiration from LLaVA (Liu et al., 2024) to enable flexible resolutions with a Pan and Scan (P&S) method.

The second main architectural improvement is an increase in context size to 128K tokens, without reducing performance. A challenge with long context is the memory explosion of the KV cache during inference. To reduce this issue, we interleave multiple local layers between each global

layer, and assign a smaller span of only 1024 tokens to the local layers. Therefore, only the global layers attend to long context, and we have 1 global for every 5 local layers.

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
## QUESTION chainC-011  [A / strong_chain]
**Q:** A 2023 on-device compression paper dismisses the approach that relies on backpropagation as too costly. Which 2025 model family ships its smaller variants anyway, and after how many optimizer steps?

**Reference answer:** Gemma 3 provides quantized checkpoints via quantization-aware training, fine-tuning each model for about 5,000 steps.

**Bridge entity (unnamed in the question):** quantization-aware training  aliases: ['QAT', 'Quantization Aware Training']

**Required facts (accepted phrases):**
- fact 0: approach is QAT | accept: ['quantization aware training', 'quantization-aware training', 'qat'] | chunks: ['lin_2023_awq::s03::c00']
- fact 1: 5,000 steps | accept: ['5,000', '5000'] | chunks: ['gemma_2025_gemma3::s06::c00']

### GOLD CHUNK [lin_2023_awq::s03::c00]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **2 RELATED WORK**

**Model quantization methods.** Quantization reduces the bit-precision of deep learning models (Han et al., 2016; Jacob et al., 2018; Nagel et al., 2019; Wang et al., 2019; Nagel et al., 2020; Lin et al., 2020), which helps to reduce the model size and accelerate inference. Quantization techniques generally fall into two categories: quantization-aware training (QAT, which relies on backpropagation to update the quantized weights) (Bengio et al., 2013; Gholami et al., 2021; Nagel et al., 2021; Choi et al., 2018) and post-training quantization (Jacob et al., 2018; Nagel et al., 2019; 2020) (PTQ, usually training-free). The QAT methods cannot easily scale up to large models like LLMs. Therefore, people usually use PTQ methods to quantize LLMs.

### GOLD CHUNK [gemma_2025_gemma3::s06::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **2. Model Architecture** > **2.3. Quantization Aware Training**

Along with the raw checkpoints, we also provide quantized versions of our models in different standard formats. These versions are obtained by finetuning each model for a small number of steps, typically 5,000, using Quantization Aware Training (QAT) (Jacob et al., 2018). We use probabilities from the non-quantized checkpoint as targets, and adapt the data to match the pretraining and post-training distributions. Based on the most popular open source quantization inference engines (e.g. llama.cpp), we focus on three weight representations: per-channel int4, per-block int4, and switched fp8. In Table 3, we report the memory filled by raw and quantized models for each weight representation with and without a KV-cache for a sequence of 32k tokens.

---
## QUESTION chainD-019  [A / strong_chain]
**Q:** DeepSeek-R1's helpful reward model builds on the preference-pair pipeline of an earlier model. What MMLU score did that earlier model reach?

**Reference answer:** The earlier model is DeepSeek-V3, which scored 88.5 on MMLU.

**Bridge entity (unnamed in the question):** DeepSeek-V3  aliases: ['DeepSeek-V3']

**Required facts (accepted phrases):**
- fact 0: Bridge is DeepSeek-V3 | accept: ['deepseek-v3', 'deepseek v3', 'v3'] | chunks: ['deepseek_2025_r1::s09::c00']
- fact 1: MMLU 88.5 | accept: ['88.5', '88.5%', '88.5 percent'] | chunks: ['deepseek_2024_v3::s07::c00']

### GOLD CHUNK [deepseek_2025_r1::s09::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1** > **3.1. Model-based Rewards**

For general data, we resort to reward models to capture human preferences in complex and nuanced scenarios. We build upon the DeepSeek-V3 pipeline and adopt a similar distribution of preference pairs and training prompts. For helpfulness, we focus exclusively on the final summary, ensuring that the assessment emphasizes the utility and relevance of the response to the user while minimizing interference with the underlying reasoning process. For harmlessness, we evaluate the entire response of the model, including both the reasoning process and the summary, to identify and mitigate any potential risks, biases, or harmful content that may arise

6

during the generation process.

### GOLD CHUNK [deepseek_2024_v3::s07::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Summary of Core Evaluation Results**

- **Knowledge** : (1) On educational benchmarks such as MMLU, MMLU-Pro, and GPQA, DeepSeek-V3 outperforms all other open-source models, achieving 88.5 on MMLU, 75.9 on MMLU-Pro, and 59.1 on GPQA. Its performance is comparable to leading closed-source models like GPT-4o and Claude-Sonnet-3.5, narrowing the gap between open-source and closed-source models in this domain. (2) For factuality benchmarks, DeepSeek-V3 demonstrates superior performance among open-source models on both SimpleQA and Chinese SimpleQA. While it trails behind GPT-4o and Claude-Sonnet-3.5 in English factual knowledge (SimpleQA), it surpasses these models in Chinese factual knowledge (Chinese SimpleQA), highlighting its strength in Chinese factual knowledge.

- **Code, Math, and Reasoning** : (1) DeepSeek-V3 achieves state-of-the-art performance on math-related benchmarks among all non-long-CoT open-source and closed-source models. Notably, it even outperforms o1-preview on specific benchmarks, such as MATH-500, demonstrating its robust mathematical reasoning capabilities. (2) On coding-related tasks, DeepSeek-V3 emerges as the top-performing model for coding competition benchmarks, such as LiveCodeBench, solidifying its position as the leading model in this domain. For engineering-related tasks, while DeepSeek-V3 performs slightly below Claude-Sonnet-3.5, it still outpaces all other models by a significant margin, demonstrating its competitiveness across diverse technical benchmarks.

---
## QUESTION chainA-013  [A / strong_chain]
**Q:** Which model's pipeline did the helpfulness preference data in the first pure-RL reasoning model's general-data stage build upon? How many trillion tokens was it pre-trained on?

**Reference answer:** The model is DeepSeek-V3, pre-trained on 14.8T tokens.

**Bridge entity (unnamed in the question):** DeepSeek-V3  aliases: ['DeepSeek-V3-Base']

**Required facts (accepted phrases):**
- fact 0: bridge is DeepSeek-V3 | accept: ['deepseek-v3', 'deepseek v3'] | chunks: ['deepseek_2025_r1::s09::c00']
- fact 1: 14.8T tokens | accept: ['14.8t', '14.8 trillion', '14.8'] | chunks: ['deepseek_2024_v3::s03::c03']

### GOLD CHUNK [deepseek_2025_r1::s09::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1** > **3.1. Model-based Rewards**

For general data, we resort to reward models to capture human preferences in complex and nuanced scenarios. We build upon the DeepSeek-V3 pipeline and adopt a similar distribution of preference pairs and training prompts. For helpfulness, we focus exclusively on the final summary, ensuring that the assessment emphasizes the utility and relevance of the response to the user while minimizing interference with the underlying reasoning process. For harmlessness, we evaluate the entire response of the model, including both the reasoning process and the summary, to identify and mitigate any potential risks, biases, or harmful content that may arise

6

during the generation process.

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
## QUESTION chainD-008  [A / strong_chain]
**Q:** R1-Zero's base model was trained by the same lab. How many H800 GPU hours did the full training of that base model cost?

**Reference answer:** The base is DeepSeek-V3, whose full training cost 2.788M H800 GPU hours.

**Bridge entity (unnamed in the question):** DeepSeek-V3  aliases: ['DeepSeek-V3-Base', 'DeepSeek-V3 Base']

**Required facts (accepted phrases):**
- fact 0: Bridge is DeepSeek-V3 | accept: ['deepseek-v3', 'deepseek v3', 'v3'] | chunks: ['deepseek_2025_r1::s02::c01']
- fact 1: 2.788M GPU hours | accept: ['2.788m', '2.788 million', '2,788k'] | chunks: ['deepseek_2024_v3::s03::c04']

### GOLD CHUNK [deepseek_2025_r1::s02::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

To tackle these issues, we aim to explore the potential of LLMs for developing reasoning abilities through self-evolution in an RL framework, with minimal reliance on human labeling efforts. Specifically, we build upon DeepSeek-V3-Base (DeepSeek-AI, 2024b) and employ Group Relative Policy Optimization (GRPO) (Shao et al., 2024) as our RL framework. The reward signal is solely based on the correctness of final predictions against ground-truth answers, without imposing constraints on the reasoning process itself. Notably, we bypass the conventional supervised fine-tuning (SFT) phase before RL training. This design choice stems from our hypothesis that human-defined reasoning patterns may limit model exploration, whereas unrestricted RL training can better incentivize the emergence of novel reasoning capabilities in LLMs. Through this process, detailed in Section 2, our model (referred to as DeepSeek-R1Zero) naturally developed diverse and sophisticated reasoning behaviors. In solving reasoning problems, the model exhibits a tendency to generate longer responses, incorporating verification, reflection, and the exploration of alternative approaches within each response. Although we do not explicitly teach the model how to reason, it successfully learns improved reasoning strategies through reinforcement learning.

### GOLD CHUNK [deepseek_2024_v3::s03::c04]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

Lastly, we emphasize again the economical training costs of DeepSeek-V3, summarized in Table 1, achieved through our optimized co-design of algorithms, frameworks, and hardware. During the pre-training stage, training DeepSeek-V3 on each trillion tokens requires only 180K H800 GPU hours, i.e., 3.7 days on our cluster with 2048 H800 GPUs. Consequently, our pretraining stage is completed in less than two months and costs 2664K GPU hours. Combined with 119K GPU hours for the context length extension and 5K GPU hours for post-training, DeepSeek-V3 costs only 2.788M GPU hours for its full training. Assuming the rental price of the H800 GPU is $2 per GPU hour, our total training costs amount to only $5.576M. Note that the aforementioned costs include only the official training of DeepSeek-V3, excluding the costs associated with prior research and ablation experiments on architectures, algorithms, or data.

Our main contribution includes:

---
## QUESTION chainD-012  [A / strong_chain]
**Q:** DeepSeek-V2 Chat's final RL alignment stage used an algorithm borrowed from DeepSeekMath. In the first reasoning model trained with that algorithm alone, what learning rate was used for training?

**Reference answer:** The algorithm is GRPO; R1-Zero used a learning rate of 3e-6.

**Bridge entity (unnamed in the question):** GRPO  aliases: ['Group Relative Policy Optimization']

**Required facts (accepted phrases):**
- fact 0: Bridge is GRPO | accept: ['grpo', 'group relative policy optimization'] | chunks: ['deepseek_2024_v2::s03::c02']
- fact 1: Learning rate 3e-6 | accept: ['3e-6', '3e-06', '3 x 10-6'] | chunks: ['deepseek_2025_r1::s04::c01']

### GOLD CHUNK [deepseek_2024_v2::s03::c02]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

We construct a high-quality and multi-source pre-training corpus consisting of 8.1T tokens. Compared with the corpus used in DeepSeek 67B (our previous release) (DeepSeek-AI, 2024), this corpus features an extended amount of data, especially Chinese data, and higher data quality. We first pretrain DeepSeek-V2 on the full pre-training corpus. Then, we collect 1.5M conversational sessions, which encompass various domains such as math, code, writing, reasoning, safety, and more, to perform Supervised Fine-Tuning (SFT) for DeepSeek-V2 Chat (SFT). Finally, we follow DeepSeekMath (Shao et al., 2024) to employ Group Relative Policy Optimization (GRPO) to further align the model with human preference and produce DeepSeek-V2 Chat (RL).

We evaluate DeepSeek-V2 on a wide range of benchmarks in English and Chinese, and compare it with representative open-source models. Evaluation results show that even with only 21B activated parameters, DeepSeek-V2 still achieves top-tier performance among open-source models and becomes the strongest open-source MoE language model. Figure 1(a) highlights that, on MMLU, DeepSeek-V2 achieves top-ranking performance with only a small number of activated parameters. In addition, as shown in Figure 1(b), compared with DeepSeek 67B, DeepSeek-V2 saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We also evaluate DeepSeek-V2 Chat (SFT) and

4

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

---
## QUESTION chainC-020  [A / strong_chain]
**Q:** Which model stores routed experts in the 4-bit float that FlashAttention-3 says Blackwell brings, and what edge could it gain later?

**Reference answer:** DeepSeek-V4 uses FP4 for routed expert parameters; peak FLOPs match FP8 on current hardware but FP4 x FP8 could be 1/3 more efficient on future hardware.

**Bridge entity (unnamed in the question):** FP4  aliases: ['FP4 precision']

**Required facts (accepted phrases):**
- fact 0: format is FP4 | accept: ['fp4', '4-bit floating point'] | chunks: ['shah_2024_flashattention3::s02::c02']
- fact 1: one third more efficient | accept: ['1/3', 'one third', 'one-third', '33%'] | chunks: ['deepseek_2026_v4::s03::c04']

### GOLD CHUNK [shah_2024_flashattention3::s02::c02]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **1 Introduction**

More fundamentally, FlashAttention-2’s algorithm adheres to a simplified synchronous model and makes no explicit use of asynchrony and low-precision in its design. Asynchrony is a result of hardware specialization to accelerate the most important operations in a ML workload: specific hardware units performing matrix multiplication (Tensor Cores) or memory loading (Tensor Memory Accelerator – TMA), separate from the rest of the CUDA cores performing logic, integer, and floating point computation. Low precision such as FP8 in Hopper and FP4 in Blackwell, continuing the trend of FP16 (Pascal in 2017) and BF16 (Ampere in 2020), is a proven technique to get double or quadruple throughput for the same power and chip area. We review the capabilities afforded by Hopper in these directions in §2.2. The technical challenge is to redesign FlashAttention-2 to make use of these hardware features: asynchrony requires overlapping computation between matmul and softmax even though one depends on the output of the other, and low-precision requires care to minimize quantization error, especially in the case of outlier features in LLMs [20, 54].

To this end, we propose FlashAttention-3, which contributes and synthesizes three new ideas to further improve performance on newer GPU architectures:<sup>1</sup>

1. **Producer-Consumer asynchrony:** We define a warp-specialized software pipelining scheme that exploits the asynchronous execution of data movement and Tensor Cores by splitting producers and consumers of data into separate warps, thereby extending the algorithm’s ability to hide memory and instruction issue latencies.

### GOLD CHUNK [deepseek_2026_v4::s03::c04]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

By employing hybrid CSA and HCA, along with precision optimizations on computation and storage, DeepSeek-V4 series achieve significantly lower inference FLOPs and a substantially reduced KV cache size compared with DeepSeek-V3.2, especially in long-context settings. The right part of Figure 1 demonstrates the estimated single-token inference FLOPs and accumulated KV cache size of DeepSeek-V3.2 and DeepSeek-V4 series. In the scenario of 1M-token context, even DeepSeek-V4-Pro, which has a larger number of activated parameters, attains only 27% of the single-token FLOPs (measured in equivalent FP8 FLOPs) and 10% of the KV cache size relative to DeepSeek-V3.2. Furthermore, DeepSeek-V4-Flash, with its smaller number of activated parameters, pushes efficiency even further: in the 1M-token context setting, it achieves only 10% of the single-token FLOPs and 7% of the KV cache size compared with DeepSeek-V3.2. Additionally, for DeepSeek-V4 series, the routed expert parameters utilize FP4 precision. While the peak FLOPs for FP4 × FP8 operations are currently the same as FP8 × FP8 on existing hardware, they can theoretically be implemented to be 1/3 more efficient on future hardware, which will further enhance the efficiency of DeepSeek-V4 series.

---
## QUESTION chainC-005  [A / strong_chain]
**Q:** Which two techniques are said to be unusable with the kernel that reaches 35% utilization on H100?

**Reference answer:** The predecessor is FlashAttention-2. YaRN says ReRoPE and LM-Infinite modify the attention mechanism, so they are not embedding-interpolation methods and are not compatible with Flash Attention 2; ReRoPE is therefore excluded from comparison.

**Bridge entity (unnamed in the question):** FlashAttention-2  aliases: ['Flash Attention 2', 'FlashAttention 2']

**Required facts (accepted phrases):**
- fact 0: incompatible method ReRoPE | accept: ['rerope', 're-rope'] | chunks: ['peng_2023_yarn::s04::c00']
- fact 1: incompatible method LM-Infinite | accept: ['lm-infinite', 'lm infinite', 'laminfinite'] | chunks: ['peng_2023_yarn::s04::c00']
- fact 2: predecessor is FlashAttention-2 | accept: ['flashattention-2', 'flash attention 2', 'flashattention 2'] | chunks: ['shah_2024_flashattention3::s02::c01']

### GOLD CHUNK [shah_2024_flashattention3::s02::c01]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **1 Introduction**

In this work, we build on the work of Dao et al. [17] on developing exact-attention algorithms that integrate knowledge of the GPU’s execution model and hardware characteristics into their high-level design. In [17], Dao et al. introduced FlashAttention, a novel tiling strategy for parallelizing attention that eliminates intermediate reads/writes to slow global memory through fusing all of the attention operations into a single GPU kernel. Dao [15] restructured the algorithm as FlashAttention-2 to also parallelize over the sequence length dimension and perform the inner loop of the forward pass over blocks of the key and value matrices, thus improving the occupancy and distribution of work on the GPU. However, we observe that FlashAttention-2 nonetheless achieves poor utilization on newer GPUs relative to optimized matrix-multiplication (GEMM) kernels, such as 35% vs. 80-90% on the Hopper H100 GPU. Partially, this may be attributed to implementation-level differences, such as not using Hopper-specific instructions in place of Ampere ones when targeting the Tensor Cores. Several work such as ThunkerKitten [52] and cuDNN 9 [39] has shown that with Hopper-specific instructions and tile-based abstractions, one can speedup attention computation and simplify the implementation.

> ∗Equal contribution

1

### GOLD CHUNK [peng_2023_yarn::s04::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 2 BACKGROUND AND RELATED WORK > 2.3 RELATED WORK

Position Interpolation (PI) is one of the earlier works extending context lengths of RoPE proposed by Chen et al. (2023), and concurrently kaiokendev (2023). Under the notation of Eq. 7, it is setting

<!-- Start of picture text -->
g ( m ) =  s · m, h ( θ ) =  θ , (9)<br><!-- End of picture text -->

where _s_ is the scale factor<sup>_<u>L</u>_</sup> _L_<sup>_′_.We include some details in Appendix A.1.</sup>

ReRoPE (Su, 2023) also aims to extend the context size of existing models pre-trained with RoPE, and claims "infinite" context length without needing any fine-tuning. This claim is backed by a monotonically decreasing loss with increasing context length up to 16k on the Llama 2 13B model. It achieves context extension by modifying the attention mechanism and thus is not purely an embedding interpolation method. Since it is currently not compatible with Flash Attention 2 (Dao, 2023) and requires two attention passes during inference, we do not consider it for comparison.

Concurrently with our work, LM-Infinite (Han et al., 2023) proposes similar ideas to YaRN, but focuses on "on-the-fly" length generalization for non-fine-tuned models. Since they also modify the attention mechanism of the models, it is not an embedding interpolation method and is not immediately compatible with Flash Attention 2.

3

---
## QUESTION chainB-017  [A / strong_chain]
**Q:** NSA's authors say that some sparse methods fail on decoding architectures that share keys and values across multiple query heads, citing a 2023 work by Ainslie et al. Which question answering dataset was used in that 2023 work's evaluation?

**Reference answer:** The cited work is grouped-query attention (GQA). Its evaluation includes the TriviaQA question answering dataset.

**Bridge entity (unnamed in the question):** GQA  aliases: ['Grouped-Query Attention']

**Required facts (accepted phrases):**
- fact 0: bridge identity: GQA | accept: ['gqa', 'grouped-query attention', 'grouped query attention'] | chunks: ['deepseek_2025_nsa::s04::c01']
- fact 1: TriviaQA dataset | accept: ['triviaqa', 'trivia qa'] | chunks: ['ainslie_2023_gqa::s05::c01']

### GOLD CHUNK [deepseek_2025_nsa::s04::c01]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **2. Rethinking Sparse Attention Methods** > **2.1. The Illusion of Efficient Inference**

**Incompatibility with Advanced Attention Architecture.** Some sparse attention methods fail to adapt to modern decoding efficient architectures like Mulitiple-Query Attention (MQA) (Shazeer, 2019) and Grouped-Query Attention (GQA) (Ainslie et al., 2023), which significantly reduced the memory access bottleneck during decoding by sharing KV across multiple query heads. For instance, in approaches like Quest (Tang et al., 2024), each attention head independently selects its KV-cache subset. Although it demonstrates consistent computation sparsity and memory access sparsity in Multi-Head Attention (MHA) models, it presents a different scenario in models based on architectures like GQA, where the memory access volume of KV-cache corresponds to the union of selections from all query heads within the same GQA group. This architectural characteristic means that while these methods can reduce computation operations, the required KV-cache memory access remains relatively high. This limitation forces a critical choice: while some sparse attention methods reduce computation, their scattered memory access pattern conflicts with efficient memory access design from advanced architectures.

These limitations arise because many existing sparse attention methods focus on KV-cache reduction or theoretical computation reduction, but struggle to achieve significant latency reduction in advanced frameworks or backends. This motivates us to develop algorithms that combine both advanced architectural and hardware-efficient implementation to fully leverage sparsity for improving model efficiency.

### GOLD CHUNK [ainslie_2023_gqa::s05::c01]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **3 Experiments** > **3.1 Experimental setup**

Table 1: Inference time and average dev set performance comparison of T5 Large and XXL models with multi-head attention, and 5% uptrained T5-XXL models with multi-query and grouped-query attention on summarization datasets CNN/Daily Mail, arXiv, PubMed, MediaSum, and MultiNews, translation dataset WMT, and questionanswering dataset TriviaQA.

translation dataset WMT 2014 English-to-German; and question answering dataset TriviaQA (Joshi et al., 2017). We do not evaluate on popular classification benchmarks such as GLUE (Wang et al., 2019) as autoregressive inference is less applicable for those tasks.

**Fine-tuning** For fine-tuning, we use a constant learning rate of 0.001, batch size 128, and dropout rate 0.1 for all tasks. CNN/Daily Mail and WMT use input length of 512 and output length 256. Other summarization datasets use input length 2048 and output length 512. Finally, TriviaQA uses input length 2048 and output length 32. We train until convergence and select the checkpoint with the highest dev performance. We use greedy decoding for inference.

**Timing** We report time per sample per TPUv4 chip, as measured by xprof (Google, 2020). For timing experiments we use 8 TPUs with the largest batch size that fits up to 32 per TPU, and parallelization optimized separately for each model.

<!-- Start of picture text -->
MHA-XXL<br>GQA-XXL<br>47<br>46 . 5<br>MQA-XXL<br>46<br>MHA-Large<br>0 0 . 5 1 1 . 5<br>Time per sample (ms)<br>Performance<br><!-- End of picture text -->
