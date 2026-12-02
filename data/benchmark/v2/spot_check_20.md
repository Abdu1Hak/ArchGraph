# Benchmark v2: 20-question spot-check
Reply in chat with only the numbers of bad questions and a reason, e.g. `7: gold answer wrong`, or `none bad`.

A question is **bad** if any of these hold:
1. The reference answer or a required fact contradicts the quoted passages.
2. More than one answer would be correct (the question is ambiguous).
3. (Bucket A) a single quoted passage is enough to answer the whole question.
4. A required fact is something a correct answer could reasonably leave out, or the accepted phrases miss an obvious correct wording.
5. (Bucket C) the answer to the question IS actually in the passages, or the question should not be declined.

---
## 1. `post-064`  [B / single_fact]
**Question:** How many independent rollouts per prompt did OAPL sample to compute Pass@k in its code generation experiments?

**Reference answer:** 20.

**Required facts (answer must contain ANY phrase of EACH fact):**
- 20 rollouts per prompt  ->  ['20 rollouts', '20 independent rollouts', '20 samples', 'twenty rollouts', '20 per prompt', '20 independent']

*Drafter notes:* Single chunk (footnote).

> **[oapl_2026_offpolicy_rlvr::s03::c00]**
> Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **2 Background**
> 
> In modern RL post-training, there are generally two types of policies: the trainer _π_ and the inference engine _π_ vllm<sup>2</sup> . The trainer _π_ is used to compute gradient updates given generated sequences, while the inference engine _π_ vllm is used for fast generation. However, even when _π_ and _π_ vllm share the same weights, they can output different log-probabilities given the same sequence of tokens. This inherent difference in the log-probabilities from _π_ and _π_ vllm breaks the on-policy assumption of policy gradient-based methods. For example, Liu et al. (2025b) measure the KL divergence between the
> 
> > 1To compute these metrics, we sample 10 independent rollouts per prompt. Pass@k is then computed using the unbiased estimator from (Chen et al., 2021). For our code generation experiments, we sample 20 independent rollouts per prompt and use the same estimator.
> 
> > 2We use vLLM as our example inference engine throughout the text
> 
> 2
> 
> LLMs Can Learn to Reason Via Off-Policy RL
> 
> inference engine and trainer, and found that sudden increases in that divergence contributed to training instability and policy collapse in GRPO. The gap between the inference engine and trainer can be further enlarged in an asynchronous RL training framework (e.g., _π_ vllm could be multiple gradient steps behind the trainer _π_ ).

---
## 2. `infra-004`  [A / hidden_target]
**Question:** Which 2020 scaling-law study did the Chinchilla authors say recommended growing the model 5.5x for every 10x of compute, and what batch size in tokens did that study call roughly ideal at convergence for its largest models?

**Reference answer:** Kaplan et al. (2020). Their ideal batch size at convergence was roughly 1-2 million tokens.

**Required facts (answer must contain ANY phrase of EACH fact):**
- Study is Kaplan et al.  ->  ['kaplan', 'kaplan et al']
- Ideal batch about 1-2 million tokens  ->  ['1-2 million', '1 to 2 million', '1 2 million', '1-2m', 'one to two million', '1 to 2m']

*Drafter notes:* Chinchilla s01c01 attributes the 5.5x/1.8x rule to Kaplan; batch size only in kaplan s04c02.

> **[hoffmann_2022_chinchilla::s01::c01]**
> Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**
> 
> Kaplan et al. (2020) showed that there is a power law relationship between the number of parameters in an autoregressive language model (LM) and its performance. As a result, the field has been training larger and larger models, expecting performance improvements. One notable conclusion in Kaplan et al. (2020) is that large models should not be trained to their lowest possible loss to be compute optimal. Whilst we reach the same conclusion, we estimate that large models should be trained for many more training tokens than recommended by the authors. Specifically, given a 10× increase computational budget, they suggests that the size of the model should increase 5 _._ 5× while the number of training tokens should only increase 1.8×. Instead, we find that model size and the number of training tokens should be scaled in equal proportions.
> 
> Following Kaplan et al. (2020) and the training setup of GPT-3 (Brown et al., 2020), many of the recently trained large models have been trained for approximately 300 billion tokens (Table 1), in line with the approach of predominantly increasing model size when increasing compute.
> 
> _Corresponding authors: {jordanhoffmann|sborgeaud|amensch|sifre}@deepmind.com_ © 2023 DeepMind. All rights reserved
> 
> <!-- Start of picture text -->
> 1T<br>Approach 1<br>100B<br>Approach 2<br>Approach 3<br>Kaplan et al (2020)<br>10B<br>Chinchilla (70B)<br>1.0B Gopher (280B)<br>GPT-3 (175B)<br>Megatron-Turing NLG (530B)<br>100M<br>10M<br>10 17 10 19 10 21 10 23 10 25<br>FLOPs<br>Parameters<br><!-- End of picture text -->

> **[kaplan_2020_scaling::s04::c02]**
> Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.1 Summary**
> 
> **Convergence is inefficient:** When working within a fixed compute budget _C_ but without any other restrictions on the model size _N_ or available data _D_ , we attain optimal performance by training _very large models_ and stopping _significantly short of convergence_ (see Figure 3). Maximally compute-efficient training would therefore be far more sample efficient than one might expect based on training small models to convergence, with data requirements growing very slowly as _D ∼ C_<sup>0</sup><sup>_._27</sup> with training compute. (Section 6)
> 
> **Optimal batch size:** The ideal batch size for training these models is roughly a power of the loss only, and continues to be determinable by measuring the gradient noise scale [MKAT18]; it is roughly 1-2 million tokens at convergence for the largest models we can train. (Section 5.1)
> 
> Taken together, these results show that language modeling performance improves smoothly and predictably as we appropriately scale up model size, data, and compute. We expect that larger language models will perform better and be more sample efficient than current models.
> 
> 3
> 
> Larger models require **fewer samples** to reach the same performance
> 
> <!-- Start of picture text -->
> Test Loss 10<br>8<br>10 3  Params<br>6<br>10 9  Params<br>4<br>10 7 10 9 10 11<br>Tokens Processed<br><!-- End of picture text -->
> 
> The optimal model size grows smoothly with the loss target and compute budget
> 
> <!-- Start of picture text -->
> Li ne  color indicates<br>10 nu m ber of parameters<br>10 3 10 6 10 9<br>8<br>6 Co m pute-efficient<br>trai n ing stops far<br>sh or t of convergence

---
## 3. `arch-082`  [B / single_fact]
**Question:** Roughly how many blocks does Block AttnRes need to recover most of the benefit of full AttnRes across model scales?

**Reference answer:** About N = 8 blocks recover most of the benefit.

**Required facts (answer must contain ANY phrase of EACH fact):**
- N about 8 blocks  ->  ['n = 8', 'n ≈ 8', '8 blocks', 'eight blocks', 'eight stored', 'about 8']

*Drafter notes:* Single chunk.

> **[kimi_2026_attnres::s09::c02]**
> Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **3 Attention Residuals: A Unified View of Time and Depth** > **3.2 Block Attention Residuals**
> 
> **Inter-Block Attention.** In Full AttnRes, the input to layer _l_ is computed by attending over all outputs up to _fl−_ 1( **_h_** _l−_ 1). The block-wise variant replaces these individual outputs with block representations, defining **_b_** 0 = **_h_** 1 so that the token embedding is always included as a source. For the _i_ -th layer in block _n_ , the value matrix is:
> 
> <!-- Start of picture text -->
> if  i  = 1 (first layer of block  n )<br>V  = (6)<br>�[[ bb 00 ,,  b b 11 , . . . ,, . . . ,  b b nn−− 11 , ] ⊤  b i n − 1 ] ⊤ if  i ≥ 2 (subsequent layers)<br><!-- End of picture text -->
> 
> Keys and attention weights follow Eq. 3 and Eq. 2. The input of the very first layer of the network is the token embeddings, i.e. **_b_** 0 = **_h_** 1. In each block, the first layer receives the previous block representations and the token embeddings, and the subsequent layers additionally attend to the partial sum **_b_**<sup>_i_</sup> _n_<sup>_−_1</sup> . The final output layer aggregates all _N_ block representations. Fig. 2 provides PyTorch-style pseudocode for Block AttnRes.
> 
> **Efficiency.** Since each layer now attends over _N_ block representations rather than _L_ individual outputs, memory reduces from _O_ ( _L_ ) to _O_ ( _N_ ) and computation from _O_ ( _L_<sup>2</sup> ) to _O_ ( _N_<sup>2</sup> ). The block count _N_ interpolates between two extremes: _N_ = _L_ recovers Full AttnRes, while _N_ = 1 reduces to standard residual connections with the embedding isolated as **_b_** 0. Empirically, we find that _N ≈_ 8 recovers most of the benefit across model scales, requiring only eight s

---
## 4. `infra-059`  [B / single_fact]
**Question:** In EAGLE-3's draft pipeline, what is the dimension of the concatenated low-, middle- and high-level feature vector before the FC layer, relative to the target model's hidden size k?

**Reference answer:** 3k.

**Required facts (answer must contain ANY phrase of EACH fact):**
- 3k  ->  ['3k', '3 k', '3k-dimensional', 'three times']

*Drafter notes:* single chunk

> **[li_2025_eagle3::s06::c00]**
> Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **3 EAGLE-3** > **3.1 Inference Pipeline**
> 
> Consistent with other speculative sampling methods, EAGLE-3 alternates between the drafting and verification stages. The difference between EAGLE-3 and EAGLE lies in the drafting stage, which we introduce with an example, as shown in Figure 5. Consider the prefix “How can”. During the prefill phase or the previous verification stage, the target model performs a forward pass to generate the next token, “I”. We record the low, middle, and high-level feature sequences from the target model’s forward pass, denoted as _l_ , _m_ , and _h_ , respectively. We concatenate the _k_ -dimensional vectors _l_ , _m_ , and _h_ to form a 3 _k_ -dimensional vector, then pass it through a fully connected (FC) layer to reduce it to _k_ -dimensions, obtaining a feature _g_ that integrates information from different layers. Here, _k_ refers to the hidden size of the target model.
> 
> Our goal is to generate a draft token sequence with the prefix “How can I”. By inputting only _g_ how and _g_ can, the draft model cannot access the random sampling process. Therefore, similar to EAGLE (Li et al., 2024c), we introduce the embedding _e_ I of the sampled token “I”. The concatenated vector is then passed through an FC layer to reduce its dimensionality to _k_ , and subsequently inputted into a single layer decoder, producing the output _a_ . Finally, we input _a_ I into the LM head and sample to obtain the draft token “do”.

---
## 5. `post-070`  [B / single_fact]
**Question:** By what factor does YaRN claim to cut training steps compared with previous context-extension methods?

**Reference answer:** 2.5x fewer training steps.

**Required facts (answer must contain ANY phrase of EACH fact):**
- 2.5x fewer steps  ->  ['2.5x', '2.5 times', '2.5']

*Drafter notes:* Single chunk.

> **[peng_2023_yarn::s00::c00]**
> Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS
> 
> **Bowen Peng**<sup>**†**1</sup> **Jeffrey Quesnelle**<sup>**†**1</sup> **Honglu Fan**<sup>23</sup> **Enrico Shippole** 1Nous Research 2EleutherAI 3University of Geneva
> 
> ABSTRACT
> 
> Rotary Position Embeddings (RoPE) have been shown to effectively encode positional information in transformer-based language models. However, these models fail to generalize past the sequence length they were trained on. We present YaRN (Yet another RoPE extensioN method), a compute-efficient method to extend the context window of such models, requiring 10x less tokens and 2.5x less training steps than previous methods. Using YaRN, we show that LLaMA models can effectively utilize and extrapolate to context lengths much longer than their original pre-training would allow, while also surpassing previous the state-of-the-art at context window extension. In addition, we demonstrate that YaRN exhibits the capability to extrapolate beyond the limited context of a fine-tuning dataset. Code is available at https://github.com/jquesnelle/yarn.

---
## 6. `infra-010`  [A / hidden_target]
**Question:** Which Hopper-era attention kernel reached 75% utilization of the H100 with FP16, and what peak BF16 TFLOPS does its Blackwell successor report on the B200?

**Reference answer:** FlashAttention-3 reached 75% (740 TFLOPs/s) on H100. FlashAttention-4 reaches about 1600 TFLOPS (1613 in the abstract) on B200.

**Required facts (answer must contain ANY phrase of EACH fact):**
- Kernel is FlashAttention-3  ->  ['flashattention-3', 'flashattention 3', 'fa3', 'fa-3']
- Successor peaks near 1600 TFLOPS  ->  ['1600', '1613', '1,613']

*Drafter notes:* FA3 abstract gives 75%; FA4 s02c04 gives ~1600 TFLOPS.

> **[shah_2024_flashattention3::s01::c00]**
> Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **Abstract**
> 
> Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. FlashAttention elaborated an approach to speed up attention on GPUs through minimizing memory reads/writes. However, it has yet to take advantage of new capabilities present in recent hardware, with FlashAttention-2 achieving only 35% utilization on the H100 GPU. We develop three main techniques to speed up attention on Hopper GPUs: exploiting asynchrony of the Tensor Cores and TMA to (1) overlap overall computation and data movement via warp-specialization and (2) interleave block-wise matmul and softmax operations, and (3) block quantization and incoherent processing that leverages hardware support for FP8 low-precision. We demonstrate that our method, FlashAttention-3, achieves speedup on H100 GPUs by 1.5-2.0× with FP16 reaching up to 740 TFLOPs/s (75% utilization), and with FP8 reaching close to 1.2 PFLOPs/s. We validate that FP8 FlashAttention-3 achieves 2.6× lower numerical error than a baseline FP8 attention.

> **[shah_2026_flashattention4::s02::c04]**
> Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **1 Introduction**
> 
> To empirically validate our method, we benchmark FlashAttention-4 on the B200 GPU and show that (1) BF16 achieves up to 1.3 _×_ speedup over cuDNN and 2.7 _×_ over the Triton implementation, (2) we achieve near-peak utilization on the shifted bottleneck resources, reaching up to _∼_ 1600 TFLOPS (71% theoretical max), and (3) for large sequence lengths, FlashAttention-4 outperforms alternative attention implementations.
> 
> We open source FlashAttention-4 with a permissive license and are working to integrate it with popular libraries to benefit the largest number of researchers and developers. The code is available at `https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute`

---
## 7. `post-058`  [B / single_fact]
**Question:** In DAPO's decoupled clipping, which of the two bounds is left at its original value, and why?

**Reference answer:** The lower bound (epsilon low) is kept, because raising it would suppress token probabilities to 0 and collapse the sampling space.

**Required facts (answer must contain ANY phrase of EACH fact):**
- Lower bound is kept  ->  ['lower bound', 'epsilon low', 'ε low', 'low bound', 'ε_low']
- Raising it suppresses token probability to 0 / collapses sampling space  ->  ['collapse', 'sampling space', 'suppress', 'probability to 0']

*Drafter notes:* Single chunk.

> **[yu_2025_dapo::s08::c02]**
> Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.1 Raise the Ceiling: Clip-Higher**
> 
> <!-- Start of picture text -->
> J DAPO( θ ) = E( q,a ) ∼D,{oi}Gi =1 ∼πθ old ( ·|q )<br>G |oi|<br>1<br>� � min � ri,t ( θ )  A ˆ i,t, clip� ri,t ( θ ) ,  1  − ε low ,  1 +  ε high� A ˆ i,t (10)<br>� � Gi =1 |oi| i =1 t =1 � �<br>s.t. 0  <<br>��� {oi |  is_equivalent ( a, oi ) } ��� < G.<br><!-- End of picture text -->
> 
> We increase the value of _ε_ high to leave more room for the increase of low-probability tokens. As shown in Figure 2, this adjustment effectively enhances the policy’s entropy and facilitates the generation of more diverse samples. We keep _ε_ low as it is, because increasing it will suppress the probability of these tokens to 0, resulting in the collapse of the sampling space.

---
## 8. `post-009`  [A / hidden_target]
**Question:** How many preference pairs did DeepSeek curate to train its helpfulness reward model for R1, and which 2023 method argues that an explicit reward model is unnecessary because the policy and reference log-ratio already defines an implicit reward?

**Reference answer:** DeepSeek curated 66,000 preference pairs. The 2023 method is DPO (Direct Preference Optimization).

**Required facts (answer must contain ANY phrase of EACH fact):**
- 66,000 pairs  ->  ['66,000', '66000', '66k']
- Method is DPO  ->  ['dpo', 'direct preference optimization']

*Drafter notes:* Number and method name come from different papers.

> **[deepseek_2025_r1::s09::c01]**
> Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1** > **3.1. Model-based Rewards**
> 
> **Helpful Reward Model** Regarding helpful reward model training, we first generate preference pairs by prompting DeepSeek-V3 using the arena-hard prompt format, listed in Supplementary B.2, where each pair consists of a user query along with two candidate responses. For each preference pair, we query DeepSeek-V3 four times, randomly assigning the responses as either Response A or Response B to mitigate positional bias. The final preference score is determined by averaging the four independent judgments, retaining only those pairs where the score difference (Δ) exceeds 1 to ensure meaningful distinctions. Additionally, to minimize length-related biases, we ensure that the chosen and rejected responses of the whole dataset have comparable lengths. In total, we curated 66,000 data pairs for training the reward model. The prompts used in this dataset are all non-reasoning questions and are sourced either from publicly available open-source datasets or from users who have explicitly consented to share their data for the purpose of model improvement. The architecture of our reward model is consistent with that of DeepSeek-R1, with the addition of a reward head designed to predict scalar preference scores.
> 
> <!-- Start of picture text -->
> 𝑅𝑒𝑤𝑎𝑟𝑑ℎ𝑒𝑙𝑝𝑓𝑢𝑙 =  𝑅𝑀ℎ𝑒𝑙𝑝𝑓𝑢𝑙 ( 𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐴 ,  𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐵 ) (5)<br><!-- End of picture text -->
> 
> The helpful reward models were trained with a batch size of 256, a learning rate of 6e-6, and for a single epoch over the training dataset. The maximum sequence length durin

> **[rafailov_2023_dpo::s05::c00]**
> Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **4 Direct Preference Optimization**
> 
> Motivated by the challenges of applying reinforcement learning algorithms on large-scale problems such as fine-tuning language models, our goal is to derive a simple approach for policy optimization using preferences directly. Unlike prior RLHF methods, which learn a reward and then optimize it via RL, our approach leverages a particular choice of reward model parameterization that enables extraction of its optimal policy in closed form, without an RL training loop. As we will describe next in detail, our key insight is to leverage an analytical mapping from reward functions to optimal policies, which enables us to transform a loss function over reward functions into a loss function over policies. This change-of-variables approach avoids fitting an explicit, standalone reward model, while still optimizing under existing models of human preferences, such as the Bradley-Terry model. In essence, the policy network represents both the language model and the (implicit) reward.
> 
> **Deriving the DPO objective.** We start with the same RL objective as prior work, Eq. 3, under a general reward function _r_ . Following prior work [31, 30, 19, 15], it is straightforward to show that the optimal solution to the KL-constrained reward maximization objective in Eq. 3 takes the form:
> 
> <!-- Start of picture text -->
> 1<br>πr ( y | x ) = Z ( x ) π ref( y | x ) exp � β 1 r ( x, y ) � , (4)<br><!-- End of picture text -->

---
## 9. `cross-031`  [A / named_chain]
**Question:** How did NTK-aware interpolation try to fix Position Interpolation's problem, in terms of which RoPE frequencies get scaled less, and what rotary base does Gemma 3 use on its global layers?

**Reference answer:** NTK-aware interpolation spreads the interpolation pressure by scaling high frequencies less and low frequencies more (via a change of base). Gemma 3 uses a RoPE base of 1M on global attention layers.

**Required facts (answer must contain ANY phrase of EACH fact):**
- High frequencies are scaled less  ->  ['high frequencies less', 'scaling high frequencies less', 'high frequency', 'high frequencies']
- Gemma 3 global base is 1M  ->  ['1m', '1 million', '1,000,000']

*Drafter notes:* Facts come from different chunk files; no single chunk has all.

> **[peng_2023_yarn::s06::c00]**
> Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.1 LOSS OF HIGH FREQUENCY INFORMATION - "NTK-AWARE" INTERPOLATION
> 
> If we look at rotary position embeddings (RoPE) only from an information encoding perspective, it was shown in (Tancik et al., 2020), using Neural Tangent Kernel (NTK) theory, that deep neural networks have trouble learning high frequency information if the input dimension is low and the corresponding embeddings lack high frequency components. Here we can see the similarities: a token’s positional information is one-dimensional, and RoPE expands it to an n-dimensional complex vector embedding. RoPE closely resembles Fourier Features (Tancik et al., 2020) in many aspects, as it is possible to define RoPE as a special 1D case of a Fourier Feature.
> 
> In the case of Positional Interpolation (PI), as we strech all dimensions equally by a factor _s_ , it removes the high frequency components of RoPE. This degradation is worsened as the scaling factor _s_ grows, and at some point, the network will not be able to recover. Previous fine-tunes (kaiokendev, 2023) (Chen et al., 2023) (Together.ai, 2023) (Quesnelle et al., 2023) using PI were only able to achieve a scaling factor of roughly _s_ = 8 before the LLM’s outputs starts to degrade, even after fine-tuning.
> 
> In order to alleviate this issue, the "NTK-aware" interpolation was developed in (bloc97, 2023a). Instead of scaling every dimension of RoPE equally by a factor _s_ , we spread out the interpolation pressure across multiple dimensions by scaling high frequencies less and low frequencies more. One can obtain such a transformation in many ways, but the simplest would be to 

> **[gemma_2025_gemma3::s03::c00]**
> Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **2. Model Architecture**
> 
> Gemma 3 models follow the same general decoder-only transformer architecture as previous iterations (Vaswani et al., 2017), with most architecture elements similar to the first two Gemma versions. We use a Grouped-Query Attention (GQA) (Ainslie et al., 2023) with post-norm and pre-norm with RMSNorm (Zhang and Sennrich, 2019). Inspired by Dehghani et al. (2023), Wortsman et al. (2023) and Chameleon Team (2024), we replace the soft-capping of Gemma 2 with QK-norm. In this section, we focus on some key differences from previous versions below.
> 
> **5:1 interleaving of local/global layers.** We alternate between a local sliding window selfattention (Beltagy et al., 2020) and global self-
> 
> |Model|Vision|Embedding|Non-embedding|
> |---|---|---|---|
> ||Encoder|Parameters|Parameters|
> |**1B**|0|302M|698M|
> |**4B**|417M|675M|3,209M|
> |**12B**|417M|1,012M|10,759M|
> |**27B**|417M|1,416M|25,600M|
> 
> Table 1 | Parameter counts for the Gemma 3 models. Our vocabulary has 256k entries.
> 
> attention (Luong et al., 2015), with a pattern of 5 local layers for every global layer, starting with a local layer as the first layer of the model.
> 
> **Long context.** Gemma 3 models support context length of 128K tokens, with the exception of the 1B model that has 32K. We increase RoPE base frequency from 10k to 1M on global self-attention layers, and keep the frequency of the local layers at 10k. We follow a process similar to the positional interpolation of Chen et al. (2023) to extend the span of the global self-attention layers.

---
## 10. `cross-012`  [A / hidden_target]
**Question:** Which sequence-level RL algorithm is reported to stabilise reinforcement learning for MoE models, and what is the name of the architecture whose FFNs use fine-grained expert segmentation plus shared expert isolation that DeepSeek-V2 adopted?

**Reference answer:** GSPO (Group Sequence Policy Optimization) defines importance ratios at sequence level and stabilises MoE RL training. DeepSeek-V2 follows the DeepSeekMoE architecture.

**Required facts (answer must contain ANY phrase of EACH fact):**
- Algorithm is GSPO  ->  ['gspo', 'group sequence policy optimization']
- Architecture is DeepSeekMoE  ->  ['deepseekmoe', 'deepseek-moe', 'deepseek moe']

*Drafter notes:* Facts come from different chunk files; no single chunk has all.

> **[qwen_2025_gspo::s02::c00]**
> Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **Abstract**
> 
> This paper introduces Group Sequence Policy Optimization (GSPO), our stable, efficient, and performant reinforcement learning algorithm for training large language models. Unlike previous algorithms that adopt token-level importance ratios, GSPO defines the importance ratio based on sequence likelihood and performs sequence-level clipping, rewarding, and optimization. We demonstrate that GSPO achieves superior training efficiency and performance compared to the GRPO algorithm, notably stabilizes Mixtureof-Experts (MoE) RL training, and has the potential for simplifying the design of RL infrastructure. These merits of GSPO have contributed to the remarkable improvements in the latest Qwen3 models.

> **[deepseek_2024_v2::s03::c01]**
> Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**
> 
> We optimize the attention modules and Feed-Forward Networks (FFNs) within the Transformer framework (Vaswani et al., 2017) with our proposed **Multi-head Latent Attention (MLA)** and **DeepSeekMoE** . (1) In the context of attention mechanisms, the Key-Value (KV) cache of the Multi-Head Attention (MHA) (Vaswani et al., 2017) poses a significant obstacle to the inference efficiency of LLMs. Various approaches have been explored to address this issue, including Grouped-Query Attention (GQA) (Ainslie et al., 2023) and Multi-Query Attention (MQA) (Shazeer, 2019). However, these methods often compromise performance in their attempt to reduce the KV cache. In order to achieve the best of both worlds, we introduce MLA, an attention mechanism equipped with low-rank key-value joint compression. Empirically, MLA achieves superior performance compared with MHA, and meanwhile significantly reduces the KV cache during inference, thus boosting the inference efficiency. (2) For Feed-Forward Networks (FFNs), we follow the DeepSeekMoE architecture (Dai et al., 2024), which adopts fine-grained expert segmentation and shared expert isolation for higher potential in expert specialization. The DeepSeekMoE architecture demonstrates great advantages compared with conventional MoE architectures like GShard (Lepikhin et al., 2021), enabling us to train strong models at an economical cost. As we employ expert parallelism during training, we also devise supplementary mechanisms to control communication overheads and ensure load balance. By combining these tw

---
## 11. `neg-017`  [C / false_premise]
**Question:** ProLong outperforms Llama-3.1-8B-Instruct on most long-context tasks while using only about half as many tokens in long-context training. How is its training mixture arranged?

**Reference answer:** ProLong uses only 5% as many long-context training tokens as Llama-3.1-8B-Instruct, not half.

**Required facts (answer must contain ANY phrase of EACH fact):**
- ProLong uses 5% as many tokens  ->  ['5%', '5 percent', 'five percent']

*Drafter notes:* wrong number

> **[gao_2024_prolong::s02::c00]**
> Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **Abstract**
> 
> We study continued training and supervised fine-tuning (SFT) of a language model (LM) to make effective use of long-context information. We first establish a reliable evaluation protocol to guide model development— instead of perplexity or simple needle-in-a-haystack (NIAH) tests, we use a broad set of long-context downstream tasks, and we evaluate models after SFT as this better reveals long-context abilities. Supported by our robust evaluations, we run thorough experiments to decide the data mix for continued pre-training, the instruction tuning dataset, and many other design choices such as position extrapolation. We find that (1) code repositories and books are excellent sources of long data, but it is crucial to combine them with high-quality short-context data; (2) training with a sequence length beyond the evaluation length boosts long-context performance; (3) for SFT, using only short instruction datasets yields strong performance on long-context tasks. Our final model, **ProLong-8B** , which is initialized from Llama-3 and trained on 40B tokens, demonstrates state-of-the-art longcontext performance among similarly sized models at a length of 128K. ProLong outperforms Llama-3.1-8B-Instruct on the majority of long-context tasks despite using only 5% as many tokens during long-context training. Additionally, ProLong can effectively process up to 512K tokens, one of the longest context windows of publicly available LMs.<sup>1</sup>

---
## 12. `cross-030`  [A / distant_connection]
**Question:** The original Transformer picked fixed sinusoidal position encodings over learned ones for a speculative reason about sequence length. What was that reason, and what limitation does the YaRN abstract say rotary-embedding models still have beyond their training length?

**Reference answer:** The Transformer authors expected sinusoids might let the model extrapolate to sequences longer than those seen in training. YaRN notes RoPE-based models fail to generalize past the sequence length they were trained on.

**Required facts (answer must contain ANY phrase of EACH fact):**
- Sinusoids chosen for possible extrapolation to longer sequences  ->  ['extrapolate', 'extrapolation', 'longer sequences', 'longer sequence lengths']
- RoPE models fail to generalize past trained length  ->  ['fail to generalize', 'do not generalize', 'not generalize', 'cannot generalize', 'generalize past']

*Drafter notes:* Facts come from different chunk files; no single chunk has all.

> **[peng_2023_yarn::s00::c00]**
> Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS
> 
> **Bowen Peng**<sup>**†**1</sup> **Jeffrey Quesnelle**<sup>**†**1</sup> **Honglu Fan**<sup>23</sup> **Enrico Shippole** 1Nous Research 2EleutherAI 3University of Geneva
> 
> ABSTRACT
> 
> Rotary Position Embeddings (RoPE) have been shown to effectively encode positional information in transformer-based language models. However, these models fail to generalize past the sequence length they were trained on. We present YaRN (Yet another RoPE extensioN method), a compute-efficient method to extend the context window of such models, requiring 10x less tokens and 2.5x less training steps than previous methods. Using YaRN, we show that LLaMA models can effectively utilize and extrapolate to context lengths much longer than their original pre-training would allow, while also surpassing previous the state-of-the-art at context window extension. In addition, we demonstrate that YaRN exhibits the capability to extrapolate beyond the limited context of a fine-tuning dataset. Code is available at https://github.com/jquesnelle/yarn.

> **[vaswani_2017_transformer::s14::c00]**
> Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.5 Positional Encoding**
> 
> Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence. To this end, we add "positional encodings" to the input embeddings at the bottoms of the encoder and decoder stacks. The positional encodings have the same dimension _d_ model as the embeddings, so that the two can be summed. There are many choices of positional encodings, learned and fixed [9].
> 
> In this work, we use sine and cosine functions of different frequencies:
> 
> <!-- Start of picture text -->
> PE ( pos, 2 i ) =  sin ( pos/ 10000 2 i/d model )<br>PE ( pos, 2 i +1) =  cos ( pos/ 10000 2 i/d model )<br><!-- End of picture text -->
> 
> where _pos_ is the position and _i_ is the dimension. That is, each dimension of the positional encoding corresponds to a sinusoid. The wavelengths form a geometric progression from 2 _π_ to 10000 _·_ 2 _π_ . We chose this function because we hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset _k_ , _PEpos_ + _k_ can be represented as a linear function of _PEpos_ .
> 
> We also experimented with using learned positional embeddings [9] instead, and found that the two versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version because it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training.

---
## 13. `infra-061`  [B / single_fact]
**Question:** For FP8 WGMMA on Hopper, which operand memory layout is the only one supported in shared memory?

**Reference answer:** k-major.

**Required facts (answer must contain ANY phrase of EACH fact):**
- k-major  ->  ['k-major', 'k major']

*Drafter notes:* single chunk

> **[shah_2024_flashattention3::s04::c02]**
> Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **2 Background: Multi-Head Attention and GPU Characteristics** > **2.2 GPU hardware characteristics and execution model**
> 
> However, correctly invoking FP8 WGMMA entails understanding the layout constraints on its operands. Given a GEMM call to multiply _𝐴_ × _𝐵_<sup>⊤</sup> for an _𝑀_ × _𝐾_ -matrix _𝐴_ and an _𝑁_ × _𝐾_ -matrix _𝐵_ , we say that the _𝐴_ or _𝐵_ operand is _mn-major_ if it is contiguous in the outer _𝑀_ or _𝑁_ dimension, and _k-major_ if is instead contiguous in the inner _𝐾_ -dimension. Then for FP16 WGMMA, both mn-major and k-major input operands are accepted for operands in SMEM, but for FP8 WGMMA, only the k-major format is supported. Moreover, in situations such as attention where one wants to fuse back-to-back GEMMs in a single kernel, clashing FP32 accumulator and FP8 operand layouts pose an obstacle to invoking dependent FP8 WGMMAs.
> 
> In the context of attention, these layout restrictions entail certain modifications to the design of an FP8 algorithm, which we describe in §3.3.

---
## 14. `infra-028`  [A / distant_connection]
**Question:** Chinchilla used somewhat shallower models than a depth-to-width study recommended. What reason did it give, and what does the architecture-scaling paper say happens when layers are cut?

**Reference answer:** Chinchilla chose slightly less deep models because they give better wall-clock performance on its hardware. The architecture paper says cutting layers impairs generalization after fine-tuning.

**Required facts (answer must contain ANY phrase of EACH fact):**
- Better wall-clock performance  ->  ['wall-clock', 'wall clock']
- Cutting layers impairs generalization  ->  ['generalization', 'generalisation']

*Drafter notes:* hoffmann s02c02 vs bian s03c01.

> **[hoffmann_2022_chinchilla::s02::c02]**
> Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **2. Related Work**
> 
> Recently, Clark et al. (2022) specifically looked in to the scaling properties of Mixture of Expert
> 
> 3
> 
> language models, showing that the scaling with number of experts diminishes as the model size increases—their approach models the loss as a function of two variables: the model size and the number of experts. However, the analysis is done with a fixed number of training tokens, as in Kaplan et al. (2020), potentially underestimating the improvements of branching.
> 
> **Estimating hyperparameters for large models.** The model size and the number of training tokens are not the only two parameters to chose when selecting a language model and a procedure to train it. Other important factors include learning rate, learning rate schedule, batch size, optimiser, and width-to-depth ratio. In this work, we focus on model size and the number of training steps, and we rely on existing work and provided experimental heuristics to determine the other necessary hyperparameters. Yang et al. (2021) investigates how to choose a variety of these parameters for training an autoregressive transformer, including the learning rate and batch size. McCandlish et al. (2018) finds only a weak dependence between optimal batch size and model size. Shallue et al. (2018); Zhang et al. (2019) suggest that using larger batch-sizes than those we use is possible. Levine et al. (2020) investigates the optimal depth-to-width ratio for a variety of standard model sizes. We use slightly less deep models than proposed as this translates to better wall-clock performance on our hardware.

> **[bian_2025_arch_scaling::s03::c01]**
> Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 1 INTRODUCTION
> 
> To address this question, a recent study Sardana et al. (2023) proposed scaling laws that incorporate the total FLOPs from both training and inference. However, their formulation requires estimating the total number of tokens generated over a model’s entire lifespan. Because inference is performed repeatedly during deployment, this assumption renders the proposed scaling law impractical for real-world use. Another study Bian et al. (2025) extends Chinchilla scaling laws by incorporating model architecture. However, this work has notable limitations. First, the study considers only the aspect ratio, defined as hidden size over number of layers, as the architectural factor. Yet, as shown in Figure 2, aspect ratio alone fails to capture the full range of factors that influence inference efficiency in large language models. Second, the depth of the model strongly influences accuracy: cutting layers tends to impair the model’s generalization after fine-tuning Petty et al. (2023). Finally, the study lacks a general framework for incorporating broader architectural factors, including hidden size and GQA, into scaling laws.
> 
> In this work, we fix the number of layers and study the effect of other architectural factors, including GQA, hidden size, and the mlp-to-attention ratio. This design choice is motivated by recent open-weight models such as LLaMA Touvron et al. (2023), Qwen Yang et al. (2025), Gemma Team et al. (2024a), and Phi Abdin et al. (2024), which, despite having a comparable number of parameters, adopt markedly different architectural designs.
> 
> <!-- Start of picture text -->

---
## 15. `post-065`  [B / single_fact]
**Question:** Which use-case category was largest in InstructGPT's API prompt distribution, and what share did it have?

**Reference answer:** Generation, at 45.6%.

**Required facts (answer must contain ANY phrase of EACH fact):**
- Generation is largest  ->  ['generation', 'generation prompts']
- 45.6%  ->  ['45.6', '45.6%']

*Drafter notes:* Single chunk (Table 1).

> **[ouyang_2022_instructgpt::s03::c04]**
> Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **2 Related work**
> 
> Table 2: Illustrative prompts from our API prompt dataset. These are fictional examples inspired by real usage—see more examples in Appendix A.2.1.
> 
> |**Use-case**|**(%)**|**Use-case**|**Prompt**|
> |---|---|---|---|
> |Generation|45.6%|Brainstorming|List five ideas for how to regain enthusiasm for my|
> |Open QA<br>|12.4%<br>||career|
> |Brainstorming<br>Chat<br>Rewrite|11.2%<br>8.4%<br>6.6%|Generation|Write a short story where a bear goes to the beach,<br>makes friends with a seal, and then returns home.|
> |Summarization|4.2%|Rewrite|This is the summary of a Broadway play:|
> |Classification|3.5%||"""|
> |Other|3.5%||{summary}|
> |Closed QA|2.6%||"""|
> |Extract|1.9%||This is the outline of the commercial for that play:<br>"""|

---
## 16. `post-059`  [B / single_fact]
**Question:** By roughly what order of magnitude did the fraction of clipped tokens differ between GSPO and GRPO?

**Reference answer:** About two orders of magnitude, with GSPO clipping far more tokens.

**Required facts (answer must contain ANY phrase of EACH fact):**
- Two orders of magnitude  ->  ['two orders', 'two orders of magnitude', '100x', '100 times', 'hundred']

*Drafter notes:* Single chunk.

> **[qwen_2025_gspo::s10::c00]**
> Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.2 Curious Observation on Clipping Fractions**
> 
> A key distinction of GSPO compared to GRPO is its practice of clipping entire responses rather than individual tokens. Particularly, as shown in Figure 2, we observe a difference of two orders of magnitude in the fractions of clipped tokens between GSPO and GRPO (while adjusting the clipping ranges does not alter the disparity in magnitude). However, despite clipping significantly more tokens and consequently using fewer for training (or gradient estimation), GSPO still achieves higher training efficiency than GRPO. This counter-intuitive finding — that clipping a much larger fraction of tokens leads to superior training efficiency — further indicates that GRPO’s token-level gradient estimates are inherently noisy and inefficient for sample exploitation. In contrast, GSPO’s sequence-level approach provides a more reliable and effective learning signal.
> 
> <!-- Start of picture text -->
> GSPO 0.15<br>GRPO 0.0013<br>0.00 0.02 0.04 0.06 0.08 0.10 0.12 0.14<br>Clipping Fraction<br><!-- End of picture text -->
> 
> Figure 2: Average fractions of clipped tokens over the RL training of GSPO and GRPO.
> 
> 5

---
## 17. `neg-057`  [C / out_of_corpus]
**Question:** How does Transformer-XL use segment-level recurrence and relative positional encoding?

**Reference answer:** Transformer-XL is not covered by the indexed papers, so the corpus cannot answer this.

**Correct behaviour: decline** (the information is not in the indexed passages).

*Drafter notes:* Select-String over chunks/*.md for: Transformer-XL; zero hits.

---
## 18. `arch-075`  [B / single_fact]
**Question:** Which normalization does Hyper-Connections apply to the last dimension when computing its dynamic mappings?

**Reference answer:** RMSNorm is applied to the last dimension.

**Required facts (answer must contain ANY phrase of EACH fact):**
- RMSNorm  ->  ['rmsnorm', 'rms norm']

*Drafter notes:* Single chunk.

> **[deepseek_2025_mhc::s07::c00]**
> Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **3. Preliminary**
> 
> We first establish the notation used in this work. In the HC formulation, the input to the _𝑙_ -th layer, **x** _𝑙_ ∈ **R**<sup>1×</sup><sup>_𝐶_</sup> , is expanded by a factor of _𝑛_ to construct a hidden matrix **x** _𝑙_ = ( **x**<sup>⊤</sup> _𝑙_ ,0<sup>,</sup><sup>_. . ._,</sup><sup>**x**⊤</sup> _𝑙_ , _𝑛_ −1<sup>)⊤∈</sup><sup>**R**</sup><sup>_𝑛_×</sup><sup>_𝐶_</sup> which can be viewed as _𝑛_ -stream residual. This operation effectively broadens the width of the residual stream. To govern the read-out, write-in, and updating processes of this stream, HC introduces three learnable linear mappings—H _𝑙_<sup>pre</sup> , H _𝑙_<sup>post</sup> ∈ **R**<sup>1×</sup><sup>_𝑛_</sup> , and H _𝑙_<sup>res</sup> ∈ **R**<sup>_𝑛_×</sup><sup>_𝑛_</sup> . These mappings modify the standard residual connection shown in Eq. (1), resulting in the formulation given in Eq. (3).
> 
> In the HC formulation, learnable mappings are composed of two parts of coefficients: the input-dependent one and the global one, referred to as dynamic mappings and static mappings, respectively. Formally, HC computes the coefficients as follows:
> 
> <!-- Start of picture text -->
> x ˜ 𝑙 = RMSNorm( x 𝑙 )<br>H 𝑙 pre =  𝛼 pre 𝑙 · tanh( 𝜃𝑙 pre x ˜ ⊤ 𝑙 ) +  b pre 𝑙 (5)<br>H 𝑙 post =  𝛼 post 𝑙 · tanh( 𝜃𝑙 post x ˜ ⊤ 𝑙 ) +  b post 𝑙<br>H 𝑙 res =  𝛼 res 𝑙 · tanh( 𝜃𝑙 res x ˜ ⊤ 𝑙 ) +  b res 𝑙 ,<br><!-- End of picture text -->
> 
> where RMSNorm(·) (Zhang and Sennrich, 2019) is applied to the last dimension, and the scalars _𝛼_<sup>pre</sup> _𝑙_ , _𝛼_<sup>post</sup> _𝑙_ and _𝛼_<sup>res</sup> _𝑙_ ∈ **R** are learnable gating factors initialized to sm

---
## 19. `arch-039`  [A / distant_connection]
**Question:** How does the projection used for DeepSeek's constrained residual matrices guarantee feature-mean conservation, and how does Kimi's depth attention constrain its aggregation weights?

**Reference answer:** Projecting onto doubly stochastic matrices makes each residual mix a convex combination, conserving the feature mean. Kimi's depth attention uses softmax weights that sum to one.

**Required facts (answer must contain ANY phrase of EACH fact):**
- doubly stochastic gives convex combination  ->  ['convex combination', 'doubly stochastic', 'row and column sums']
- softmax weights sum to one  ->  ['softmax', 'sum to 1', 'sum to one', 'sum to unity']

*Drafter notes:* Required facts come from different chunks; no single chunk answers the whole question.

> **[deepseek_2025_mhc::s03::c03]**
> Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**
> 
> where _𝐿_ and _𝑙_ represent a deeper layer and a shallower layer, respectively. In contrast to Eq. (2), the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>in HC fails to preserve the global mean of the features.This</sup> discrepancy leads to unbounded signal amplification or attenuation, resulting in instability during large-scale training. A further consideration is that, while HC preserves computational efficiency in terms of FLOPs, the hardware efficiency concerning memory access costs for the widened residual stream remains unaddressed in the original design. These factors collectively restrict the practical scalability of HC and hinder its application in large-scale training. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), as shown in Fig. 1(c), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Specifically, _m_ HC utilizes the Sinkhorn-Knopp algorithm (Sinkhorn and Knopp, 1967) to entropically project H _𝑙_<sup>res</sup> onto the Birkhoff polytope. This operation effectively constrains the residual connection matrices within the manifold that is constituted by doubly stochastic matrices. Since the row and column sums of these matrices equal to 1, the operation H _𝑙_<sup>res</sup> **x** _𝑙_ functions as a convex combination of the input features. This characteristic facilitates a well-conditioned signal propagation where the feature 

> **[kimi_2026_attnres::s07::c00]**
> Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **3 Attention Residuals: A Unified View of Time and Depth**
> 
> The limitations discussed above are reminiscent of similar bottlenecks in sequence modeling, suggesting that we seek similar solutions for the depth dimension.
> 
> **The Duality of Time and Depth.** Like RNNs over time, residual connections compress all prior information into a single state **_h_** _l_ over depth. For sequence modeling, the Transformer improved upon RNNs by replacing recurrence with attention [3, 52], allowing each position to selectively access all previous positions with data-dependent weights. We propose the same methodology for depth:
> 
> <!-- Start of picture text -->
> l− 1<br>h l =  α 0 →l ·  h 1 + � αi→l · fi ( h i ) (1)<br>i =1<br><!-- End of picture text -->
> 
> where _αi→l_ are layer-specific attention weights satisfying<sup>�</sup><sup>_l_</sup> _i_<sup>_−_</sup> =0<sup>1</sup><sup>_αi→l_= 1.Unlike sequence length (which can reach</sup> millions of tokens), network depth is typically modest ( _L <_ 1000), making _O_ ( _L_<sup>2</sup> ) attention over depth computationally feasible. We call this approach _Attention Residuals_ , abbreviated as _AttnRes_ .
> 
> 3
> 
> Attention Residuals
> 
> TECHNICAL REPORT

> **[kimi_2026_attnres::s08::c00]**
> Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **3 Attention Residuals: A Unified View of Time and Depth** > **3.1 Full Attention Residuals**
> 
> The attention weights can be written as _αi→l_ = _ϕ_ ( **_q_** _l,_ **_k_** _i_ ) for a kernel function _ϕ_ : R<sup>_d_</sup> _×_ R<sup>_d_</sup> _→_ R _≥_ 0, where **_q_** _l_ and **_k_** _i_ are query and key vectors [23, 70]. Different choices of _ϕ_ recover different residual variants (§6.2); we adopt _ϕ_ ( **_q_** _,_ **_k_** ) = exp � **_q_**<sup>_⊤_</sup> RMSNorm( **_k_** )� [66] with normalization, yielding softmax attention over depth:
> 
> <!-- Start of picture text -->
> ϕ ( q l,  k i )<br>αi→l = (2)<br>� lj− =01 ϕ  ( q l,  k j )<br><!-- End of picture text -->
> 
> For each layer _l_ , we define:
> 
> <!-- Start of picture text -->
> i  = 0<br>q l =  w l, k i =  v i = (3)<br>� f h i 1( h i ) 1  ≤ i ≤ l − 1<br><!-- End of picture text -->
> 
> where the query **_q_** _l_ = **_w_** _l_ is a layer-specific learnable vector in R<sup>_d_</sup> . The RMSNorm inside _ϕ_ prevents layers with large-magnitude outputs from dominating the attention weights. The input to layer _l_ is then:
> 
> <!-- Start of picture text -->
> l− 1<br>h l = � αi→l ·  v i (4)<br>i =0<br><!-- End of picture text -->
> 
> We call this form _full attention residuals_ . For each token, Full AttnRes requires _O_ ( _L_<sup>2</sup> _d_ ) arithmetic and _O_ ( _Ld_ ) memory to store layer outputs. Since depth is far smaller than sequence length, the arithmetic cost is modest.

---
## 20. `neg-053`  [C / out_of_corpus]
**Question:** How does the strided factorized attention pattern in the OpenAI Sparse Transformer reduce attention cost?

**Reference answer:** Sparse Transformer is not covered by the indexed papers, so the corpus cannot answer this.

**Correct behaviour: decline** (the information is not in the indexed passages).

*Drafter notes:* Select-String over chunks/*.md for: Sparse Transformer, strided; zero hits.
