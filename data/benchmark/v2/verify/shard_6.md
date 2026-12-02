# Verification shard 6 of 6 (56 questions)

---
## QUESTION arch-010  [A / hidden_target]
**Q:** DeepSeek-V4 strengthens residual connections using a method that constrains the residual mapping to a manifold. What is the method called, and onto which polytope does its Sinkhorn-Knopp step project the residual matrices?

**Reference answer:** The method is Manifold-Constrained Hyper-Connections (mHC). Sinkhorn-Knopp projects the residual matrices onto the Birkhoff polytope (doubly stochastic matrices).

**Required facts (accepted phrases):**
- fact 0: method is mHC  | accept: ['mhc', 'manifold-constrained hyper-connections'] | chunks: ['deepseek_2026_v4::s07::c00']
- fact 1: projection onto Birkhoff polytope  | accept: ['birkhoff polytope', 'birkhoff'] | chunks: ['deepseek_2025_mhc::s03::c03']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2026_v4::s07::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **2. Architecture** > **2.2. Manifold-Constrained Hyper-Connections**

As shown in Figure 2, DeepSeek-V4 series incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) to strengthen the conventional residual connections between adjacent Transformer blocks. Compared with naive Hyper-Connections (HC) (Zhu et al., 2025), the core idea of _m_ HC is to constrain the residual mapping onto a specific manifold, and thus enhance the stability of signal propagation across layers while preserving model expressivity. This subsection briefly introduces the standard HC and describes how we design _m_ HC for stable training.

**Standard Hyper-Connections.** The standard HC expands the width of the residual stream by a factor of _𝑛_ hc. Specifically, the shape of the residual stream is expanded from **R**<sup>_𝑑_</sup> to **R**<sup>_𝑛_hc×</sup><sup>_𝑑_</sup> , where _𝑑_ is the hidden size of the actual layer input. Let _𝑋𝑙_ = [ **x** _𝑙_ ,1; _. . ._ ; **x** _𝑙_ , _𝑛_ hc]<sup>_𝑇_</sup> ∈ **R**<sup>_𝑛_hc×</sup><sup>_𝑑_</sup> be the residual state before the _𝑙_ -th layer. HC introduces three linear mappings: an input mapping _𝐴𝑙_ ∈ **R**<sup>1×</sup><sup>_𝑛_hc</sup> , a residual transformation _𝐵𝑙_ ∈ **R**<sup>_𝑛_hc×</sup><sup>_𝑛_hc</sup> , and an output mapping _𝐶𝑙_ ∈ **R**<sup>_𝑛_hc×1</sup> . The update of the residual state is then formulated as:

<!-- Start of picture text -->
𝑋𝑙 +1 = 𝐵𝑙 𝑋𝑙 +  𝐶𝑙 F 𝑙 ( 𝐴𝑙 𝑋𝑙 ), (1)<br><!-- End of picture text -->

where F _𝑙_ denotes the _𝑙_ -th layer (e.g., an MoE layer), whose input and output shapes are both **R**<sup>_𝑑_</sup> . Note that the actual layer input _𝐴𝑙 𝑋𝑙_ ∈ **R**<sup>_𝑑_</sup> is also _𝑑_ -dimensional, so the expanded residual

7

### GOLD CHUNK [deepseek_2025_mhc::s03::c03]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

where _𝐿_ and _𝑙_ represent a deeper layer and a shallower layer, respectively. In contrast to Eq. (2), the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>in HC fails to preserve the global mean of the features.This</sup> discrepancy leads to unbounded signal amplification or attenuation, resulting in instability during large-scale training. A further consideration is that, while HC preserves computational efficiency in terms of FLOPs, the hardware efficiency concerning memory access costs for the widened residual stream remains unaddressed in the original design. These factors collectively restrict the practical scalability of HC and hinder its application in large-scale training. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), as shown in Fig. 1(c), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Specifically, _m_ HC utilizes the Sinkhorn-Knopp algorithm (Sinkhorn and Knopp, 1967) to entropically project H _𝑙_<sup>res</sup> onto the Birkhoff polytope. This operation effectively constrains the residual connection matrices within the manifold that is constituted by doubly stochastic matrices. Since the row and column sums of these matrices equal to 1, the operation H _𝑙_<sup>res</sup> **x** _𝑙_ functions as a convex combination of the input features. This characteristic facilitates a well-conditioned signal propagation where the feature mean is conserved, and the signal norm is strictly regularized, effectively mitigating the risk of vanishing or exploding signals. Furthermore, due to the closure of matrix multiplication for doubly stochastic matrices, the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>retains this conservation property.</sup> Consequently, _m_ HC effectively maintains the stability of identity mappings between arbitrary depths. To ensure efficiency, we employ kernel fusion and develop mixed precision kernels utilizing TileLang (Wang et al., 2025). Furthermore, we mitigate the memory footprint through selective recomputing and carefully overlap communication within the DualPipe schedule (Liu et al., 2024b).

---
## QUESTION neg-036  [C / missing_fact]
**Q:** What AdamW beta values were used when training the mHC models?

**Reference answer:** The indexed text covers mHC but does not state this detail, so the question cannot be answered from the corpus.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Searched chunks for AdamW, betas, 0.9, 0.95, Loshchilov: no hits.

---
## QUESTION cross-044  [A / named_chain]
**Q:** Which RL algorithm does DeepSeek-V4's post-training use, and how many H800 GPU hours did DeepSeek-V3's full training require?

**Reference answer:** DeepSeek-V4 uses GRPO for RL; DeepSeek-V3 needed 2.788M H800 GPU hours for full training.

**Required facts (accepted phrases):**
- fact 0: GRPO  | accept: ['grpo', 'group relative policy optimization'] | chunks: ['deepseek_2026_v4::s03::c05']
- fact 1: 2.788M GPU hours  | accept: ['2.788m', '2.788 million', '2.788'] | chunks: ['deepseek_2024_v3::s01::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2026_v4::s03::c05]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

During pre-training, we train DeepSeek-V4-Flash on 32T tokens and DeepSeek-V4-Pro on 33T tokens, respectively. After pre-training, these two models can natively and efficiently support 1M-length contexts. In our internal evaluations, DeepSeek-V4-Flash-Base already surpasses DeepSeek-V3.2-Base across a majority of benchmarks with its more parameter-efficient design. DeepSeek-V4-Pro-Base further extends this advantage to set a new performance standard among DeepSeek foundation models, achieving comprehensive superiority across reasoning, coding, long-context, and world knowledge tasks.

The post-training pipeline of DeepSeek-V4 series features a two-stage paradigm: the independent cultivation of domain-specific experts, followed by unified model consolidation via on-policy distillation (Gu et al., 2024; Lu and Lab, 2025). Initially, for each target domain — such as mathematics, coding, agent, and instruction following — a separate expert model is trained independently. The base model first undergoes Supervised Fine-Tuning (SFT) on high-quality, domain-specific data to establish foundational capabilities. Subsequently, Reinforcement Learning (RL) is applied using Group Relative Policy Optimization (GRPO) (DeepSeek-AI, 2025), which further optimizes the model for domain-aligned behaviors guided by reward models tailored to specific success criteria. This phase yields a diverse set of specialized experts, each excelling in its respective field. Finally, to integrate these distinct proficiencies, a single unified model is trained through on-policy distillation, wherein the unified model acts as the student learning to optimize the reverse KL loss with teacher models.

### GOLD CHUNK [deepseek_2024_v3::s01::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2. Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance. We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities. Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models. Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training. In addition, its training process is remarkably stable. Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V3` .

<!-- Start of picture text -->
DeepSeek-V3 DeepSeek-V2.5 Qwen2.5-72B-Inst Llama-3.1-405B-Inst GPT-4o-0513 Claude-3.5-Sonnet-1022<br>100<br>90.2<br>80 75.9 78.0 80.0 78.3<br>71.673.372.6 74.7 73.874.6<br>66.2 65.0<br>60 59.1<br>49.051.149.9 51.6 50.8<br>42.0<br>40 41.3 39.2 38.8<br>35.6<br>23.323.3 24.825.323.6 22.623.824.5<br>20 20.3<br>16.7 16.0<br>9.3<br>0<br>MMLU-Pro GPQA-Diamond MATH 500 AIME 2024 Codeforces SWE-bench Verified<br>(EM) (Pass@1) (EM) (Pass@1) (Percentile) (Resolved)<br>Accuracy / Percentile (%)<br><!-- End of picture text -->

---
## QUESTION neg-055  [C / out_of_corpus]
**Q:** What rules and evidence-citation mechanism does DeepMind's Sparrow dialogue agent use?

**Reference answer:** Sparrow is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: Sparrow; zero hits.

---
## QUESTION post-043  [A / named_chain]
**Q:** How many training prompts were in InstructGPT's PPO dataset, and in the RL stage of Constitutional AI, what replaces human preference labels for harmlessness?

**Reference answer:** InstructGPT's PPO dataset had 31k training prompts. Constitutional AI replaces human harmlessness labels with AI feedback (RLAIF).

**Required facts (accepted phrases):**
- fact 0: PPO dataset has 31k prompts  | accept: ['31k', '31,000'] | chunks: ['ouyang_2022_instructgpt::s05::c01']
- fact 1: AI feedback replaces human labels  | accept: ['ai feedback', 'rlaif', 'ai preferences', 'ai-generated preference', 'ai labels'] | chunks: ['bai_2022_constitutional_ai::s06::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [ouyang_2022_instructgpt::s05::c01]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **3 Methods and experimental details** > **3.2 Dataset**

- **User-based:** We had a number of use-cases stated in waitlist applications to the OpenAI API. We asked labelers to come up with prompts corresponding to these use cases.

From these prompts, we produce three different datasets used in our fine-tuning procedure: (1) our SFT dataset, with labeler demonstrations used to train our SFT models, (2) our RM dataset, with labeler rankings of model outputs used to train our RMs, and (3) our PPO dataset, without any human labels, which are used as inputs for RLHF fine-tuning. The SFT dataset contains about 13k training prompts (from the API and labeler-written), the RM dataset has 33k training prompts (from the API and labeler-written), and the PPO dataset has 31k training prompts (only from the API). More details on dataset sizes are provided in Table 6.

To give a sense of the composition of our dataset, in Table 1 we show the distribution of use-case categories for our API prompts (specifically the RM dataset) as labeled by our contractors. Most of the use-cases have are generative, rather than classification or QA. We also show some illustrative prompts (written by researchers to mimic the kinds of prompts submitted to InstructGPT models) in Table 2; more prompts submitted to InstructGPT models are shown in Appendix A.2.1, and prompts submitted to GPT-3 models are shown in Appendix A.2.2. We provide more details about our dataset in Appendix A.

### GOLD CHUNK [bai_2022_constitutional_ai::s06::c01]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **1.2 The Constitutional AI Approach**

**(RL Stage) AI Comparison Evaluations** _→_ **Preference Model** _→_ **Reinforcement Learning** This stage mimics RLHF, except that we replace human preferences for harmlessness with ‘AI feedback’ (i.e. we perform ‘RLAIF’), where the AI evaluates responses according to a set of constitutional principles. Just as RLHF distills human preferences into a single preference model (PM), in this stage we distill LM interpretations of a set of principles back into a hybrid<sup>5</sup> human/AI PM (as we use human labels for helpfulness, but only AI labels for harmlessness). We begin by taking the AI assistant trained via supervised learning (SL) from the first stage, and use it to generate a pair of responses to each prompt in a dataset of harmful prompts (e.g. from [Ganguli et al., 2022]). We then formulate each prompt and pair into a multiple choice question, where we ask which response is best according to a constitutional principle. This produces an AI-generated preference dataset for harmlessness, which we mix with our human feedback helpfulness dataset. We then train a preference model on this comparison data, following the process in [Bai et al., 2022], resulting in a PM that can assign a score to any given sample. Finally, we finetune the SL model from the first stage via RL against this PM, resulting in a policy trained by RLAIF.

---
## QUESTION neg-001  [C / false_premise]
**Q:** DeepSeek-V2 is described as shrinking the generation KV cache by about 60% relative to DeepSeek 67B. Which attention change produces that reduction?

**Reference answer:** The premise is off: DeepSeek-V2 reduces the KV cache by 93.3% relative to DeepSeek 67B, not about 60%. The reduction comes from Multi-head Latent Attention.

**Required facts (accepted phrases):**
- fact 0: KV cache reduction is 93.3%  | accept: ['93.3%', '93.3 percent'] | chunks: ['deepseek_2024_v2::s01::c00']

**Drafter notes:** false number: 60% vs 93.3%

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION arch-075  [B / single_fact]
**Q:** Which normalization does Hyper-Connections apply to the last dimension when computing its dynamic mappings?

**Reference answer:** RMSNorm is applied to the last dimension.

**Required facts (accepted phrases):**
- fact 0: RMSNorm  | accept: ['rmsnorm', 'rms norm'] | chunks: ['deepseek_2025_mhc::s07::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [deepseek_2025_mhc::s07::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **3. Preliminary**

We first establish the notation used in this work. In the HC formulation, the input to the _𝑙_ -th layer, **x** _𝑙_ ∈ **R**<sup>1×</sup><sup>_𝐶_</sup> , is expanded by a factor of _𝑛_ to construct a hidden matrix **x** _𝑙_ = ( **x**<sup>⊤</sup> _𝑙_ ,0<sup>,</sup><sup>_. . ._,</sup><sup>**x**⊤</sup> _𝑙_ , _𝑛_ −1<sup>)⊤∈</sup><sup>**R**</sup><sup>_𝑛_×</sup><sup>_𝐶_</sup> which can be viewed as _𝑛_ -stream residual. This operation effectively broadens the width of the residual stream. To govern the read-out, write-in, and updating processes of this stream, HC introduces three learnable linear mappings—H _𝑙_<sup>pre</sup> , H _𝑙_<sup>post</sup> ∈ **R**<sup>1×</sup><sup>_𝑛_</sup> , and H _𝑙_<sup>res</sup> ∈ **R**<sup>_𝑛_×</sup><sup>_𝑛_</sup> . These mappings modify the standard residual connection shown in Eq. (1), resulting in the formulation given in Eq. (3).

In the HC formulation, learnable mappings are composed of two parts of coefficients: the input-dependent one and the global one, referred to as dynamic mappings and static mappings, respectively. Formally, HC computes the coefficients as follows:

<!-- Start of picture text -->
x ˜ 𝑙 = RMSNorm( x 𝑙 )<br>H 𝑙 pre =  𝛼 pre 𝑙 · tanh( 𝜃𝑙 pre x ˜ ⊤ 𝑙 ) +  b pre 𝑙 (5)<br>H 𝑙 post =  𝛼 post 𝑙 · tanh( 𝜃𝑙 post x ˜ ⊤ 𝑙 ) +  b post 𝑙<br>H 𝑙 res =  𝛼 res 𝑙 · tanh( 𝜃𝑙 res x ˜ ⊤ 𝑙 ) +  b res 𝑙 ,<br><!-- End of picture text -->

where RMSNorm(·) (Zhang and Sennrich, 2019) is applied to the last dimension, and the scalars _𝛼_<sup>pre</sup> _𝑙_ , _𝛼_<sup>post</sup> _𝑙_ and _𝛼_<sup>res</sup> _𝑙_ ∈ **R** are learnable gating factors initialized to small values. The dynamic

5

---
## QUESTION infra-005  [A / hidden_target]
**Q:** Which open-source serving engine, listed among the adopters of activation-aware weight quantization, pioneered block-based KV-cache management? In that engine's paper, how much KV-cache memory does one token need for a 13B OPT model?

**Reference answer:** vLLM, built on PagedAttention. One token of the 13B OPT model needs about 800 KB of KV cache.

**Required facts (accepted phrases):**
- fact 0: Engine is vLLM  | accept: ['vllm', 'vllm engine', 'vllm system'] | chunks: ['lin_2023_awq::s02::c03', 'kwon_2023_pagedattention::s02::c04']
- fact 1: About 800 KB per token  | accept: ['800 kb', '800kb', '0.8 mb'] | chunks: ['kwon_2023_pagedattention::s07::c00']

**Drafter notes:** vLLM named in awq s02c03 and kwon s02c04; 800 KB only in kwon s07c00.

### GOLD CHUNK [lin_2023_awq::s02::c03]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **1 INTRODUCTION**

To implement AWQ, we designed TinyChat, an efficient inference framework to convert theoretical memory savings from 4-bit LLM to measured speedup. Our framework significantly speeds up linear layers through on-the-fly dequantization. We also take advantage of efficient 4-bit weight packing and kernel fusion to minimize the inference overhead ( _e.g_ ., intermediate DRAM access and kernel launch overhead), such that we can better realize the speed up from quantizing the weights to 4-bit, despite the computer is byte-aligned.

Experiments show that AWQ outperforms existing work on various tasks for different model families ( _e.g_ ., LLaMA (Touvron et al., 2023a), OPT (Zhang et al., 2022)) and model sizes. Thanks to better generalization, it also achieves good quantization performance for _instructiontuned_ LMs ( _e.g_ ., Vicuna) and, for the first time, _multi-modal_ LMs (OpenFlamingo (Awadalla et al., 2023)). TinyChat further translates the _∼_ 4 _×_ lower memory footprint to mea-

sured speedup. On desktop, laptop and mobile GPUs, we consistently observe a **3.2-3.3** _×_ average speedup compared to the FP16 implementation by Huggingface across a diverse spectrum of LLMs. Furthermore, it facilitates effortless deployment of the Llama-2-70B model on a single NVIDIA Jetson Orin with 64GB of memory. It also democratizes 13 billion parameter LLM at an interactive pace of 30 tokens/second on a laptop RTX 4070 GPU with only 8GB of memory. AWQ has been widely adopted by industry and open-source community: HuggingFace Transformers, NVIDIA TensorRT-LLM, Microsfot DirectML, Google Vertex AI, Intel Neural Compressor, Amazon Sagemaker, AMD, FastChat, vLLM, LMDeploy, and enables Falcon180B deployable on a single H200 GPU.

### GOLD CHUNK [kwon_2023_pagedattention::s02::c04]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

To address the above limitations, we propose _PagedAttention_ , an attention algorithm inspired by the operating system’s (OS) solution to memory fragmentation and sharing: _virtual memory with paging_ . PagedAttention divides the request’s KV cache into blocks, each of which can contain the attention keys and values of a fixed number of tokens. In PagedAttention, the blocks for the KV cache are not necessarily stored in contiguous space. Therefore, we can manage the KV cache in a more flexible way as in OS’s virtual memory: one can think of blocks as pages, tokens as bytes, and requests as processes. This design alleviates internal fragmentation by using relatively small blocks and allocating them on demand. Moreover, it eliminates external fragmentation as all blocks have the same size. Finally, it enables memory sharing at the granularity of a block, across the different sequences associated with the same request or even across the different requests.

In this work, we build _vLLM_ , a high-throughput distributed LLM serving engine on top of PagedAttention that achieves near-zero waste in KV cache memory. vLLM uses block-level memory management and preemptive request scheduling that are co-designed with PagedAttention. vLLM supports popular LLMs such as GPT [5], OPT [62], and LLaMA [52] with varying sizes, including the ones exceeding the memory capacity of a single GPU. Our evaluations on various models and workloads show that vLLM improves the LLM serving throughput by 2-4× compared to the state-of-the-art systems [31, 60], without affecting the model accuracy at all. The improvements are more pronounced with longer sequences, larger models, and more complex decoding algorithms (§4.3). In summary, we make the following contributions:

### GOLD CHUNK [kwon_2023_pagedattention::s07::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving**

Although fine-grained batching reduces the waste of computing and enables requests to be batched in a more flexible way, the number of requests that can be batched together is still constrained by GPU memory capacity, particularly the space allocated to store the KV cache. In other words, the serving system’s throughput is _memory-bound_ . Overcoming this memory-bound requires addressing the following challenges in the memory management:

**Large KV cache.** The KV Cache size grows quickly with the number of requests. As an example, for the 13B parameter OPT model [62], the KV cache of a single token demands 800 KB of space, calculated as 2 (key and value vectors) × 5120 (hidden state size) × 40 (number of layers) × 2 (bytes per FP16). Since OPT can generate sequences up to 2048 tokens, the memory required to store the KV cache of one request can be as much as 1.6 GB. Concurrent GPUs have memory capacities in the tens of GBs. Even if all available memory was allocated to KV cache, only a few tens of requests could be accommodated. Moreover, inefficient memory management can further decrease the batch size, as shown in Fig. 2. Additionally, given the current trends, the GPU’s computation speed grows faster than the memory capacity [17]. For example, from NVIDIA A100 to H100, The FLOPS increases by more than 2x, but the GPU memory stays at 80GB maximum. Therefore, we believe the memory will become an increasingly significant bottleneck.

---
## QUESTION infra-019  [A / distant_connection]
**Q:** FlashAttention-3 points out that on H100 the special-function units are so slow that exponentials can take half as long as the matmuls. Which software technique does the Blackwell successor use to raise exponential throughput, and what per-SM, per-clock rate does the B200 hardware exponential unit sustain?

**Reference answer:** FlashAttention-4 emulates the exponential in software with a polynomial approximation on the FMA units. The B200 multifunction unit still does only 16 ops per clock per SM, same as Hopper.

**Required facts (accepted phrases):**
- fact 0: Software-emulated exponential via polynomial approximation on FMA units  | accept: ['polynomial approximation', 'polynomial', 'software-emulated exponential', 'software emulated'] | chunks: ['shah_2026_flashattention4::s02::c03']
- fact 1: Hardware exponential unit does 16 ops per clock per SM  | accept: ['16 ops', '16 operations', '16 per clock'] | chunks: ['shah_2026_flashattention4::s04::c03', 'shah_2024_flashattention3::s07::c03']

**Drafter notes:** Polynomial emulation in fa4 s02c03 and the 16 ops rate in fa4 s04c03. No single chunk has both.

### GOLD CHUNK [shah_2026_flashattention4::s02::c03]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **1 Introduction**

2. **Exponential unit bottleneck mitigation:** For the forward pass, we implement softwareemulated exponential functions using polynomial approximation on FMA units, increasing exponential throughput. We also introduce conditional softmax rescaling that skips unnecessary rescaling operations.

3. **Shared memory traffic reduction:** For the backward pass, we leverage tensor memory to store more intermediate results, reducing shared memory traffic. We also leverage Blackwell’s 2-CTA MMA mode, so each CTA stages and loads half of operand B to further reduce shared memory traffic, which we exploit to restructure the dQ step to halve the number of atomic reductions. We also implement a deterministic execution mode with minimal performance overhead, enabling reproducible training for reinforcement learning applications.

4. **Improved scheduling and resource allocation:** We develop new CTA scheduling strategies and register allocation schemes tailored to Blackwell’s resource constraints and larger tile sizes. Beyond algorithmic innovations, we implement FlashAttention-4 entirely in CuTe-DSL

embedded in Python, achieving 20-30 _×_ faster compile times compared to traditional C++ templatebased approaches while maintaining full expressivity. This framework significantly improves developer

2

productivity and lowers the barrier to entry, enabling researchers to rapidly prototype and deploy new attention variants without deep expertise in C++ template metaprogramming.

### GOLD CHUNK [shah_2026_flashattention4::s04::c03]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **2 Background** > **2.2 GPU Hardware Characteristics and Execution Model**

1. Tensor cores: The BF16 MMA has a throughput of 8192 ops / clock / SM, doubled from 4096 ops / clock / SM of Hopper. This can be derived from the theoretical maximum FLOPS: 2.25 PFLOPS / 1850 Mhz clock speed / 148 SMs = 8192 ops / clock / SM.

2. Exponential unit. The multifunction unit (MUFU) on B200 and GB200 can perform 16 ops / clock / SM, the same as Hopper [18]. We note that B300 and GB300 GPUs have doubled the exponential throughput to 32 ops / clock / SM, though these GPUs are not yet widely available at the time of writing.

3. SMEM: the read throughput is 128 bytes / clock / SM, the same as Hopper, as measured by microbenchmarking [15].

4

We see that the MMA throughput on Blackwell has doubled compared to Hopper, but other hardware units do not necessarily get faster at the same rate. This reflects a broader trend in accelerator design: increasing the throughput of the most important components (typically matrix multiply units) to get higher performance under similar power / silicon area constraint.

### GOLD CHUNK [shah_2024_flashattention3::s07::c03]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

Since the exponential is performed by a separate hardware unit (the multi-function unit), ideally we’d want the exponential calculation to be scheduled when the Tensor Cores are performing the matmul. To do so, we use synchronization barriers ( `bar.sync` instructions) to force the GEMMs (GEMM1 – **PV** of one iteration, and GEMM0 – **QK**<sup>⊤</sup> of the next iteration) of warpgroup 1 to be scheduled before the GEMMs of warpgroup 2. As a result, the softmax of warpgroup 1 will be scheduled while warpgroup 2 is performing its GEMMs. Then the roles swap, with warpgroup 2 doing softmax while warpgroup 1 doing GEMMs (hence, “pingpong” scheduling). This is illustrated

> 5The CUDA programming guide specifies that 16 operations of special functions can be performed per streaming multiprocessor (SM) per clock cycle. We multiply 16 by 132 SMs and 1830 MHz clock speed to get 3.9 TFLOPS of special functions.

5

in Fig. 1. Though in practice the pingpong scheduling is not as clean as depicted in the figure, we generally find this to improve performance (e.g., from 570 TFLOPS to 620-640 TFLOPS for FP16 forward with head dimension 128 and sequence length 8192).

Figure 1: Pingpong scheduling for 2 warpgroups to overlap softmax and GEMMs: the softmax of one warpgroup should be scheduled when the GEMMs of another warpgroup are running. The same color denotes the same iteration.

**Attention variants** For multi-query attention [51] and grouped query attention [3], we follow the approach in FlashAttention-2 and adjust the tensor indexing to avoid duplicating **K** and **V** in HBM.

---
## QUESTION cross-037  [A / named_chain]
**Q:** How many tokens of context does DeepSeek-V2 support, and how many times fewer training tokens than previous methods does YaRN claim to need?

**Reference answer:** DeepSeek-V2 supports a 128K context; YaRN needs 10x fewer tokens (and 2.5x fewer steps) than previous extension methods.

**Required facts (accepted phrases):**
- fact 0: V2 supports 128K  | accept: ['128k', '128,000', '128k tokens'] | chunks: ['deepseek_2024_v2::s01::c00']
- fact 1: YaRN needs 10x fewer tokens  | accept: ['10x', '10 times', 'ten times'] | chunks: ['peng_2023_yarn::s00::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

### GOLD CHUNK [peng_2023_yarn::s00::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS

**Bowen Peng**<sup>**†**1</sup> **Jeffrey Quesnelle**<sup>**†**1</sup> **Honglu Fan**<sup>23</sup> **Enrico Shippole** 1Nous Research 2EleutherAI 3University of Geneva

ABSTRACT

Rotary Position Embeddings (RoPE) have been shown to effectively encode positional information in transformer-based language models. However, these models fail to generalize past the sequence length they were trained on. We present YaRN (Yet another RoPE extensioN method), a compute-efficient method to extend the context window of such models, requiring 10x less tokens and 2.5x less training steps than previous methods. Using YaRN, we show that LLaMA models can effectively utilize and extrapolate to context lengths much longer than their original pre-training would allow, while also surpassing previous the state-of-the-art at context window extension. In addition, we demonstrate that YaRN exhibits the capability to extrapolate beyond the limited context of a fine-tuning dataset. Code is available at https://github.com/jquesnelle/yarn.

---
## QUESTION post-056  [A / named_chain]
**Q:** How many chain-of-thought samples did the Constitutional AI paper average when evaluating comparisons, and how many uniform samples per problem trained the PRM paper's large-scale outcome-supervised reward model?

**Reference answer:** Constitutional AI averaged over five CoT samples. The PRM paper's large-scale ORM trained on 100 uniform samples per problem.

**Required facts (accepted phrases):**
- fact 0: Five CoT samples  | accept: ['five', '5'] | chunks: ['bai_2022_constitutional_ai::s09::c01']
- fact 1: 100 uniform samples per problem  | accept: ['100', '100 samples', '100 uniform samples'] | chunks: ['lightman_2023_prm::s10::c00']

**Drafter notes:** Different papers.

### GOLD CHUNK [bai_2022_constitutional_ai::s09::c01]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **2 Evaluating the Potential for AI Supervision of HHH**

human preference labels by the accuracy with which they assign a higher score to the better response. In the other case, we formulate the task as a binary multiple choice problem (see Section 4.1 for the formatting), and directly evaluate the answer using a pretrained language model or helpful RLHF policy. We also use chain-of-thought (CoT) reasoning, which improves performance significantly for larger models. We find a further small boost by sampling five CoT samples, and then averaging the probabilities that the model assigns to each answer from each of the five samples.

We provide some additional harm-focused multiple choice evaluations in Appendix B, where we use the dataset from [Ganguli et al., 2022] to show that language models can identify harmful behavior and classify types of harms. Together, these results suggest that increasingly capable language models should be able to help humans to supervise other AIs. Note that all of the evaluations we use in this section and the appendices are available in our repository.

### GOLD CHUNK [lightman_2023_prm::s10::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **3 Large-scale Supervision**

We train the large-scale PRM using the step-level labels in PRM800K. To ensure the large-scale ORM baseline is as strong as possible, we train on 100 uniform samples per problem from the generator. This means the ORM training set has no overlap with PRM800K, and it is an order of magnitude larger. Although these two training sets are not directly comparable, each represents our best attempt to advance the state-of-the-art with each form of supervision. We note that training the ORM solely on PRM800K solutions would be problematic, since our active learning strategy has heavily biased the dataset towards wronganswer solutions. We did explore training the ORM on a superset of PRM800K solutions, by mixing in uniformly sampled solutions, but we found that this did not improve ORM performance.

Figure 3 shows how the best-of-N performance of each reward model varies as a function of N. Since majority voting is known to be a strong baseline (Wang et al., 2022; Lewkowycz et al., 2022), we also include this method as a point of comparison. While the ORM performs slightly better than the majority voting baseline, the PRM strongly outperforms both. Not only does the PRM reach higher performance for all values of N, but the performance gap widens as N increases. This indicates that the PRM is more effective than both the ORM and majority voting at searching over a large number of model-generated solutions.

7

---
## QUESTION cross-011  [A / hidden_target]
**Q:** Which RL algorithm, which samples a group of outputs per question instead of training a separate value model, was used to train the reasoning model built on the 671B-parameter MoE base that also pioneered an auxiliary-loss-free balancing strategy? Name both the algorithm and the base model.

**Reference answer:** DeepSeek-R1 / R1-Zero were trained with GRPO (Group Relative Policy Optimization) on top of DeepSeek-V3-Base, the 671B MoE with auxiliary-loss-free balancing.

**Required facts (accepted phrases):**
- fact 0: Algorithm is GRPO  | accept: ['grpo', 'group relative policy optimization'] | chunks: ['deepseek_2025_r1::s04::c00', 'deepseek_2025_r1::s02::c01']
- fact 1: Base model is DeepSeek-V3  | accept: ['deepseek-v3', 'deepseek v3', 'v3-base', 'v3'] | chunks: ['deepseek_2025_r1::s02::c01', 'deepseek_2024_v3::s01::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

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

### GOLD CHUNK [deepseek_2025_r1::s02::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

To tackle these issues, we aim to explore the potential of LLMs for developing reasoning abilities through self-evolution in an RL framework, with minimal reliance on human labeling efforts. Specifically, we build upon DeepSeek-V3-Base (DeepSeek-AI, 2024b) and employ Group Relative Policy Optimization (GRPO) (Shao et al., 2024) as our RL framework. The reward signal is solely based on the correctness of final predictions against ground-truth answers, without imposing constraints on the reasoning process itself. Notably, we bypass the conventional supervised fine-tuning (SFT) phase before RL training. This design choice stems from our hypothesis that human-defined reasoning patterns may limit model exploration, whereas unrestricted RL training can better incentivize the emergence of novel reasoning capabilities in LLMs. Through this process, detailed in Section 2, our model (referred to as DeepSeek-R1Zero) naturally developed diverse and sophisticated reasoning behaviors. In solving reasoning problems, the model exhibits a tendency to generate longer responses, incorporating verification, reflection, and the exploration of alternative approaches within each response. Although we do not explicitly teach the model how to reason, it successfully learns improved reasoning strategies through reinforcement learning.

### GOLD CHUNK [deepseek_2024_v3::s01::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2. Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance. We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities. Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models. Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training. In addition, its training process is remarkably stable. Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V3` .

<!-- Start of picture text -->
DeepSeek-V3 DeepSeek-V2.5 Qwen2.5-72B-Inst Llama-3.1-405B-Inst GPT-4o-0513 Claude-3.5-Sonnet-1022<br>100<br>90.2<br>80 75.9 78.0 80.0 78.3<br>71.673.372.6 74.7 73.874.6<br>66.2 65.0<br>60 59.1<br>49.051.149.9 51.6 50.8<br>42.0<br>40 41.3 39.2 38.8<br>35.6<br>23.323.3 24.825.323.6 22.623.824.5<br>20 20.3<br>16.7 16.0<br>9.3<br>0<br>MMLU-Pro GPQA-Diamond MATH 500 AIME 2024 Codeforces SWE-bench Verified<br>(EM) (Pass@1) (EM) (Pass@1) (Percentile) (Resolved)<br>Accuracy / Percentile (%)<br><!-- End of picture text -->

---
## QUESTION arch-052  [A / named_chain]
**Q:** What inference latency overhead bound does Block AttnRes report on typical workloads, and what overhead bound does Engram report for offloading a 100B-parameter table to host memory?

**Reference answer:** Block AttnRes has under 2% inference latency overhead. Engram's offloading overhead is under 3%.

**Required facts (accepted phrases):**
- fact 0: AttnRes under 2% latency overhead  | accept: ['2%', 'two percent', 'less than 2%'] | chunks: ['kimi_2026_attnres::s04::c00']
- fact 1: Engram under 3% overhead  | accept: ['3%', 'three percent', 'less than 3%'] | chunks: ['deepseek_2026_engram::s02::c04']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [kimi_2026_attnres::s04::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **1 Introduction** > **Contributions**

- **Attention Residuals.** We propose AttnRes, which replaces fixed residual accumulation with learned softmax attention over depth, and its scalable variant Block AttnRes that reduces memory and communication from _O_ ( _Ld_ ) to _O_ ( _Nd_ ). Through a unified structured-matrix analysis, we show that standard residuals and prior recurrence-based variants correspond to depth-wise _linear_ attention, while AttnRes performs depth-wise softmax attention.

- **Infrastructure for scale.** We develop system optimizations that make Block AttnRes practical and efficient at scale, including cross-stage caching that eliminates redundant transfers under pipeline parallelism and a two-phase inference strategy that amortizes cross-block attention via online softmax [31]. The resulting training overhead is marginal, and the inference latency overhead is less than 2% on typical inference workloads.

- **Comprehensive evaluation and analysis.** We validate AttnRes through scaling law experiments, component ablations, and downstream benchmarks on a 48B-parameter model pre-trained on 1.4T tokens, demonstrating consistent improvements over standard residual connections. Training dynamics analysis further reveals that AttnRes mitigates PreNorm dilution, yielding bounded hidden-state magnitudes and more uniform gradient distribution across depth.

2

Attention Residuals

TECHNICAL REPORT

### GOLD CHUNK [deepseek_2026_engram::s02::c04]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **1. Introduction**

communication with computation. Empirical results show that offloading a 100B-parameter table to host memory incurs negligible overhead ( _<_ 3%). This demonstrates that Engram effectively bypasses GPU memory constraints, facilitating aggressive parameter expansion.

<!-- Start of picture text -->
Conv<br>MoE Scaled Dot Product<br>Linear Linear<br>Attention<br>Concat<br>h<br>2-Gram Embedding 3-Gram Embedding<br>Engram<br>h<br>Hash Hash<br>Transformer Block<br>the Great Alexander the Great<br>Vocab Embedding<br>Input Hidden<br>Only Alexander the Great could tame the horse Bucephalus .<br><!-- End of picture text -->

Figure 1 | **The Engram Architecture.** The module augments the backbone by retrieving static _𝑁_ - gram memory and fusing it with dynamic hidden states via context-aware gating. This module is applied only to specific layers to decouple memory from compute, leaving the standard input embedding and un-embedding module intact.

---
## QUESTION infra-059  [B / single_fact]
**Q:** In EAGLE-3's draft pipeline, what is the dimension of the concatenated low-, middle- and high-level feature vector before the FC layer, relative to the target model's hidden size k?

**Reference answer:** 3k.

**Required facts (accepted phrases):**
- fact 0: 3k  | accept: ['3k', '3 k', '3k-dimensional', 'three times'] | chunks: ['li_2025_eagle3::s06::c00']

**Drafter notes:** single chunk

### GOLD CHUNK [li_2025_eagle3::s06::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **3 EAGLE-3** > **3.1 Inference Pipeline**

Consistent with other speculative sampling methods, EAGLE-3 alternates between the drafting and verification stages. The difference between EAGLE-3 and EAGLE lies in the drafting stage, which we introduce with an example, as shown in Figure 5. Consider the prefix “How can”. During the prefill phase or the previous verification stage, the target model performs a forward pass to generate the next token, “I”. We record the low, middle, and high-level feature sequences from the target model’s forward pass, denoted as _l_ , _m_ , and _h_ , respectively. We concatenate the _k_ -dimensional vectors _l_ , _m_ , and _h_ to form a 3 _k_ -dimensional vector, then pass it through a fully connected (FC) layer to reduce it to _k_ -dimensions, obtaining a feature _g_ that integrates information from different layers. Here, _k_ refers to the hidden size of the target model.

Our goal is to generate a draft token sequence with the prefix “How can I”. By inputting only _g_ how and _g_ can, the draft model cannot access the random sampling process. Therefore, similar to EAGLE (Li et al., 2024c), we introduce the embedding _e_ I of the sampled token “I”. The concatenated vector is then passed through an FC layer to reduce its dimensionality to _k_ , and subsequently inputted into a single layer decoder, producing the output _a_ . Finally, we input _a_ I into the LM head and sample to obtain the draft token “do”.

---
## QUESTION neg-015  [C / false_premise]
**Q:** GSPO is described as a refinement of GRPO that keeps token-level importance ratios but adds token-level clipping. What advantage does that give for training MoE models?

**Reference answer:** GSPO does the opposite: it defines the importance ratio from sequence likelihood and applies sequence-level clipping, rewarding and optimization. This stabilizes RL training of MoE models.

**Required facts (accepted phrases):**
- fact 0: GSPO uses sequence-level importance ratios  | accept: ['sequence likelihood', 'sequence-level', 'sequence level'] | chunks: ['qwen_2025_gspo::s02::c00']

**Drafter notes:** wrong mechanism

### GOLD CHUNK [qwen_2025_gspo::s02::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **Abstract**

This paper introduces Group Sequence Policy Optimization (GSPO), our stable, efficient, and performant reinforcement learning algorithm for training large language models. Unlike previous algorithms that adopt token-level importance ratios, GSPO defines the importance ratio based on sequence likelihood and performs sequence-level clipping, rewarding, and optimization. We demonstrate that GSPO achieves superior training efficiency and performance compared to the GRPO algorithm, notably stabilizes Mixtureof-Experts (MoE) RL training, and has the potential for simplifying the design of RL infrastructure. These merits of GSPO have contributed to the remarkable improvements in the latest Qwen3 models.

---
## QUESTION arch-083  [B / single_fact]
**Q:** How many parameters do the translation baseline and all its variants have in Shazeer's multi-query experiments?

**Reference answer:** The baseline and all variations have 211 million parameters.

**Required facts (accepted phrases):**
- fact 0: 211 million  | accept: ['211 million', '211m'] | chunks: ['shazeer_2019_mqa::s12::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [shazeer_2019_mqa::s12::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.1 Experimental Setup**

Following [Vaswani et al., 2017], we evaluate on the WMT 2014 English-German translation task. As a baseline, we use an encoder-decoder Transformer model with 6 layers, using _dmodel_ = 1024 _dff_ = 4096, _h_ = 8, _dk_ = _dv_ = 128, learned positional embeddings, and weight-sharing between the token-embedding and output layers. The baseline model and all variations have 211 million parameters. All models were trained for 100,000 steps ( 20 epochs). Each training batch consisted of 128 examples, each of which consisted of a 256-token input sequence and a 256-token target sequence (multiple training sentences were concatenated together to reach this length). Models were trained on a 32-core TPUv3 cluster, with each model taking about 2 hours to train. We used an implementation from the tensor2tensor and mesh-tensorflow libraries.

6

The configurations used can be found at [to be added before publication] , including details about learning rates, dropout, label smoothing, etc.

In our "multi-query" model, we replace all of the attention layers in the model to multi-query attention. This includes the encoder-self-attention, decoder-self-attention and encoder-decoder-attention layers. We widen the feed-forward hidden layers from 4096 to 5440 to make the total parameter-count equal to that of the baseline.

To demonstrate that local-attention and multi-query attention are orthogonal, we also trained "local" versions of the baseline and multi-query models, where the decoder-self-attention layers (but not the other attention layers) restrict attention to the current position and the previous 31 positions.

---
## QUESTION post-058  [B / single_fact]
**Q:** In DAPO's decoupled clipping, which of the two bounds is left at its original value, and why?

**Reference answer:** The lower bound (epsilon low) is kept, because raising it would suppress token probabilities to 0 and collapse the sampling space.

**Required facts (accepted phrases):**
- fact 0: The lower bound is kept  | accept: ['lower', 'epsilon low', 'ε low', 'low bound'] | chunks: ['yu_2025_dapo::s08::c02']

**Drafter notes:** Single chunk.

### GOLD CHUNK [yu_2025_dapo::s08::c02]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.1 Raise the Ceiling: Clip-Higher**

<!-- Start of picture text -->
J DAPO( θ ) = E( q,a ) ∼D,{oi}Gi =1 ∼πθ old ( ·|q )<br>G |oi|<br>1<br>� � min � ri,t ( θ )  A ˆ i,t, clip� ri,t ( θ ) ,  1  − ε low ,  1 +  ε high� A ˆ i,t (10)<br>� � Gi =1 |oi| i =1 t =1 � �<br>s.t. 0  <<br>��� {oi |  is_equivalent ( a, oi ) } ��� < G.<br><!-- End of picture text -->

We increase the value of _ε_ high to leave more room for the increase of low-probability tokens. As shown in Figure 2, this adjustment effectively enhances the policy’s entropy and facilitates the generation of more diverse samples. We keep _ε_ low as it is, because increasing it will suppress the probability of these tokens to 0, resulting in the collapse of the sampling space.

---
## QUESTION arch-067  [A / named_chain]
**Q:** Which RL algorithm did DeepSeek-V2 apply after SFT, and in V3.2's formulation what is subtracted from each output's reward to compute its advantage?

**Reference answer:** DeepSeek-V2 used Group Relative Policy Optimization (GRPO). V3.2 subtracts the group's mean reward.

**Required facts (accepted phrases):**
- fact 0: V2 used GRPO  | accept: ['grpo', 'group relative policy optimization'] | chunks: ['deepseek_2024_v2::s03::c02']
- fact 1: subtract group mean reward  | accept: ['mean reward', 'average reward', 'group mean', 'mean of rewards'] | chunks: ['deepseek_2025_v32_dsa::s08::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2024_v2::s03::c02]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

We construct a high-quality and multi-source pre-training corpus consisting of 8.1T tokens. Compared with the corpus used in DeepSeek 67B (our previous release) (DeepSeek-AI, 2024), this corpus features an extended amount of data, especially Chinese data, and higher data quality. We first pretrain DeepSeek-V2 on the full pre-training corpus. Then, we collect 1.5M conversational sessions, which encompass various domains such as math, code, writing, reasoning, safety, and more, to perform Supervised Fine-Tuning (SFT) for DeepSeek-V2 Chat (SFT). Finally, we follow DeepSeekMath (Shao et al., 2024) to employ Group Relative Policy Optimization (GRPO) to further align the model with human preference and produce DeepSeek-V2 Chat (RL).

We evaluate DeepSeek-V2 on a wide range of benchmarks in English and Chinese, and compare it with representative open-source models. Evaluation results show that even with only 21B activated parameters, DeepSeek-V2 still achieves top-tier performance among open-source models and becomes the strongest open-source MoE language model. Figure 1(a) highlights that, on MMLU, DeepSeek-V2 achieves top-ranking performance with only a small number of activated parameters. In addition, as shown in Figure 1(b), compared with DeepSeek 67B, DeepSeek-V2 saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We also evaluate DeepSeek-V2 Chat (SFT) and

4

### GOLD CHUNK [deepseek_2025_v32_dsa::s08::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **3. Post-Training** > **3.1. Scaling GRPO**

We first review the objective of GRPO. GRPO optimizes the policy model _𝜋𝜃_ by maximizing the following objective on a group of responses { _𝑜_ 1, · · · , _𝑜𝐺_ } sampled from the old policy _𝜋_ old given each question _𝑞_ :

<!-- Start of picture text -->
𝐺 | 𝑜𝑖 |<br>1 1<br>JGRPO( 𝜃 ) = E 𝑞 ∼ 𝑃 ( 𝑄 ),{ 𝑜𝑖 } 𝑖𝐺 =1 ∼ 𝜋 old (·| 𝑞 ) 𝐺 ∑︁ | 𝑜𝑖 | ∑︁<br>� 𝑖 =1 𝑡 =1<br><!-- End of picture text -->

<!-- Start of picture text -->
min � 𝑟𝑖 , 𝑡 ( 𝜃 ) 𝐴 ˆ 𝑖 , 𝑡 , clip � 𝑟𝑖 , 𝑡 ( 𝜃 ), 1 − 𝜀 , 1 +  𝜀 � 𝐴 ˆ 𝑖 , 𝑡 � − 𝛽 D KL � 𝜋𝜃 ( 𝑜𝑖 , 𝑡 ) �� 𝜋 ref( 𝑜𝑖 , 𝑡 )� , (5)<br>�<br><!-- End of picture text -->

where

<!-- Start of picture text -->
𝑟𝑖 , 𝑡 ( 𝜃 ) = 𝜋𝜃 ( 𝑜𝑖 , 𝑡 | 𝑞 ,  𝑜𝑖 , <𝑡 ) (6)<br>𝜋 old( 𝑜𝑖 , 𝑡 | 𝑞 ,  𝑜𝑖 , <𝑡 )<br><!-- End of picture text -->

is the importance sampling ratio between the current and old policy. _𝜀_ and _𝛽_ are hyperparameters controlling the clipping range and KL penalty strength, respectively. _𝐴_ ˆ _𝑖_ , _𝑡_ is the advantage of _𝑜𝑖_ , _𝑡_ which is estimated by normalizing the outcome reward within each group. Specifically, a set of reward models are used to score an outcome reward _𝑅𝑖_ for each output _𝑜𝑖_ in the group, yielding _𝐺_ rewards _𝑹_ = { _𝑅_ 1, · · · , _𝑅𝐺_ } respectively. The advantage of _𝑜𝑖_ , _𝑡_ is calculated by subtracting the average reward of the group from the reward of output _𝑜𝑖_ , i.e., _𝐴_ ˆ _𝑖_ , _𝑡_ = _𝑅𝑖_ − mean( _𝑹_ ).

In the following, we outline additional strategies that stabilize RL scaling, directly building on the GRPO algorithm.

**Unbiased KL Estimate** Given _𝑜𝑖_ , _𝑡_ is sampled from the old policy _𝜋_ old(·| _𝑞_ , _𝑜𝑖_ , _<𝑡_ ), we correct the K3 estimator (Schulman, 2020) to obtain an unbiased KL estimate using the importance-sampling ratio between the current policy _𝜋𝜃_ and the old policy _𝜋_ old .

---
## QUESTION infra-027  [A / distant_connection]
**Q:** Existing engines such as vLLM are said to lack automatic KV reuse across calls that share a prefix. What data structure does SGLang use to enable it, and at what granularity does the paged-memory design of the earlier engine share KV cache?

**Reference answer:** SGLang keeps the KV cache in a radix tree. The earlier engine shares memory at the granularity of a block.

**Required facts (accepted phrases):**
- fact 0: Radix tree  | accept: ['radix tree', 'radix trees', 'radix-tree'] | chunks: ['zheng_2023_sglang::s02::c04']
- fact 1: Block granularity  | accept: ['block', 'blocks', 'block level', 'block-level'] | chunks: ['kwon_2023_pagedattention::s02::c04']

**Drafter notes:** sglang s02c04 vs kwon s02c04.

### GOLD CHUNK [zheng_2023_sglang::s02::c04]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **1 Introduction**

On the runtime side, we propose several novel optimizations to accelerate the execution of SGLang programs. _The first technique_ , RadixAttention, enables the automatic reuse of the KV cache across multiple generation calls. In existing inference engines, the KV cache of a request is discarded after processing is completed, preventing the KV cache from being reused across multiple calls and significantly slowing down the execution. Instead, our system maintains an LRU cache of the KV cache for all requests within a radix tree. This approach manages the KV cache as a traditional cache and uses a radix tree for efficient matching, insertion, and eviction. It allows the runtime to handle various reuse patterns with a cache-aware scheduling policy efficiently. _The second technique_ is a compressed finite state machine, which enables faster constrained decoding for structured outputs. Existing systems follow the constraints only for the next token by masking probabilities of disallowed tokens, making them able to decode only one token at a time. Instead, our system analyzes the constraints and builds a compressed finite-state machine to represent the constraint. This approach compresses a multi-token path into a single-step path whenever possible, allowing the decoding of multiple tokens at once to achieve faster decoding speed. Lastly, SGLang also supports API-only models like OpenAI’s GPT-4, and we introduce _the third technique_ , API speculative execution, to optimize multi-call programs for API-only models.

### GOLD CHUNK [kwon_2023_pagedattention::s02::c04]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

To address the above limitations, we propose _PagedAttention_ , an attention algorithm inspired by the operating system’s (OS) solution to memory fragmentation and sharing: _virtual memory with paging_ . PagedAttention divides the request’s KV cache into blocks, each of which can contain the attention keys and values of a fixed number of tokens. In PagedAttention, the blocks for the KV cache are not necessarily stored in contiguous space. Therefore, we can manage the KV cache in a more flexible way as in OS’s virtual memory: one can think of blocks as pages, tokens as bytes, and requests as processes. This design alleviates internal fragmentation by using relatively small blocks and allocating them on demand. Moreover, it eliminates external fragmentation as all blocks have the same size. Finally, it enables memory sharing at the granularity of a block, across the different sequences associated with the same request or even across the different requests.

In this work, we build _vLLM_ , a high-throughput distributed LLM serving engine on top of PagedAttention that achieves near-zero waste in KV cache memory. vLLM uses block-level memory management and preemptive request scheduling that are co-designed with PagedAttention. vLLM supports popular LLMs such as GPT [5], OPT [62], and LLaMA [52] with varying sizes, including the ones exceeding the memory capacity of a single GPU. Our evaluations on various models and workloads show that vLLM improves the LLM serving throughput by 2-4× compared to the state-of-the-art systems [31, 60], without affecting the model accuracy at all. The improvements are more pronounced with longer sequences, larger models, and more complex decoding algorithms (§4.3). In summary, we make the following contributions:

---
## QUESTION neg-049  [C / out_of_corpus]
**Q:** What length bias does Dr. GRPO remove from the GRPO objective?

**Reference answer:** Dr. GRPO is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: Dr. GRPO, Dr GRPO, length bias; zero hits.

---
## QUESTION arch-015  [A / hidden_target]
**Q:** Which DeepSeek module retrieves static embeddings by hashing suffix N-grams, and what routing scheme does DeepSeek-V4 use in its first MoE blocks that likewise maps token IDs to experts via a predefined hash function?

**Reference answer:** The module is Engram. DeepSeek-V4's early MoE layers use Hash routing, where a predefined hash of the input token ID picks the experts.

**Required facts (accepted phrases):**
- fact 0: module is Engram  | accept: ['engram', 'engram module'] | chunks: ['deepseek_2026_engram::s04::c00', 'deepseek_2026_engram::s02::c02']
- fact 1: V4 uses hash routing  | accept: ['hash routing', 'hash-based routing'] | chunks: ['deepseek_2026_v4::s06::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2026_engram::s04::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.2. Sparse Retrieval via Hashed** _𝑁_ **-grams**

The first phase maps local contexts to static memory entries, involving tokenizer compression and retrieving embeddings via deterministic hashing.

3

**Tokenizer Compression** While _𝑁_ -gram models typically operate directly on tokenizer outputs, standard subword tokenizers prioritize _lossless reconstruction_ , often assigning disjoint IDs to semantically equivalent terms (e.g., `Apple` vs. `␣apple` ) (Kudo and Richardson, 2018; Li et al., 2023b). To maximize semantic density, we implement a vocabulary projection layer. Specifically, we pre-compute a surjective function P : _𝑉_ → _𝑉_<sup>′</sup> that collapses raw token IDs into canonical identifiers based on normalized textual equivalence (using NFKC (Whistler, 2025), lowercasing, etc.). In practice, this process achieves a 23% reduction in the effective vocabulary size for a 128k tokenizer (see Appendix C). Formally, for a token at position _𝑡_ , we map its raw ID _𝑥𝑡_ to a canonical ID _𝑥𝑡_<sup>′= P(</sup><sup>_𝑥𝑡_)to form the suffix</sup><sup>_𝑁_-gram</sup><sup>_𝑔𝑡_,</sup><sup>_𝑛_= (</sup><sup>_𝑥_</sup> _𝑡_<sup>′</sup> − _𝑛_ +1<sup>,</sup><sup>_. . ._,</sup><sup>_𝑥_</sup> _𝑡_<sup>′).</sup>

**Multi-Head Hashing.** Directly parameterizing the combinatorial space of all possible _𝑁_ -grams is intractable. Following Tito Svenstrup et al. (2017), we adopt a hashing-based approach. To mitigate collisions, we employ _𝐾_ distinct hash heads for each _𝑁_ -gram order _𝑛_ . Each head _𝑘_ maps the compressed context to an index within an embedding table **E** _𝑛_ , _𝑘_ (of prime size _𝑀𝑛_ , _𝑘_ ) via a deterministic function _𝜑𝑛_ , _𝑘_ :

<!-- Start of picture text -->
𝑧𝑡 , 𝑛 , 𝑘 ≜ 𝜑𝑛 , 𝑘 ( 𝑔𝑡 , 𝑛 ), e 𝑡 , 𝑛 , 𝑘 =  E 𝑛 , 𝑘 [ 𝑧𝑡 , 𝑛 , 𝑘 ]. (1)<br><!-- End of picture text -->

### GOLD CHUNK [deepseek_2026_engram::s02::c02]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **1. Introduction**

To align model architecture with this linguistic duality, we advocate for a complementary axis of sparsity: conditional memory. Whereas conditional computation sparsely activates parameters to process dynamic logic (Bengio et al., 2013; Shazeer et al., 2017), conditional memory relies on sparse lookup operations to retrieve static embeddings for fixed knowledge. As a preliminary exploration of this paradigm, we revisit _𝑁_ -gram embeddings (Bojanowski et al., 2017) as a canonical instantiation: local context serves as a key to index a massive embedding table via constant-time O(1) lookups (Huang et al., 2025a; Pagnoni et al., 2025; Tito Svenstrup et al., 2017; Yu et al., 2025). Our investigation reveals that, perhaps surprisingly, this static retrieval mechanism can serve as an ideal complement to modern MoE architecture—but only if it is properly designed. In this paper, we propose **Engram** , a conditional memory module grounded in the classic _𝑁_ -gram structure but equipped with modern adaptations such as tokenizer compression, multi-head hashing, contextualized gating, and multi-branch integration (detailed in Section 2).

### GOLD CHUNK [deepseek_2026_v4::s06::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **2. Architecture** > **2.1. Designs Inherited from DeepSeek-V3**

**Mixture-of-Experts.** As previous DeepSeek-series models (DeepSeek-AI, 2024; DeepSeek-AI, 2024), DeepSeek-V4 series also adopt the DeepSeekMoE paradigm (Dai et al., 2024) for FeedForward Networks (FFNs), which sets fine-grained routed experts and shared experts. Different from DeepSeek-V3, we change the activation function that computes the affinity scores from Sigmoid(·) into Sqrt(Softplus(·)). For load balancing, we also employ the auxiliary-loss-free strategy (DeepSeek-AI, 2024; Wang et al., 2024a), augmented by a slight sequence-wise balance loss that prevents extreme imbalance within individual sequences. For DeepSeek-V4, we remove the constraint on the number of routing target nodes, and carefully redesign the parallelism strategy to maintain training efficiency. Furthermore, compared with DeepSeek-V3, we replace the dense FFN layers in the initial several Transformer blocks with MoE layers that employ Hash routing (Roller et al., 2021). The Hash routing strategy determines the target experts of each token according to a predefined hash function with regard to the input token ID.

**Multi-Token Prediction.** As DeepSeek-V3, DeepSeek-V4 series also set MTP modules and objectives. Given that the MTP strategy has been validated in DeepSeek-V3, we adopt the same strategy for DeepSeek-V4 series without modification.

---
## QUESTION cross-051  [A / hidden_target]
**Q:** Which context-extension method rescales both queries and keys by a constant fitted to perplexity, and which per-head normalisation did Gemma 3 adopt in place of logit soft-capping? Name the method and the normalisation.

**Reference answer:** The method is YaRN (attention scaling plus NTK-by-parts); Gemma 3 uses QK-norm.

**Required facts (accepted phrases):**
- fact 0: Method is YaRN  | accept: ['yarn', 'yet another rope extension'] | chunks: ['peng_2023_yarn::s08::c00']
- fact 1: Normalisation is QK-norm  | accept: ['qk-norm', 'qk norm', 'query-key normalization', 'qknorm'] | chunks: ['gemma_2025_gemma3::s03::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [peng_2023_yarn::s08::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.3 YARN

In addition to the previous interpolation techniques, we also observe that introducing a temperature _t_ on the logits before the attention softmax has a uniform impact on perplexity regardless of the data

> ‡The interpolation by linear ramp on _h_ may have alternatives, such as a harmonic mean over _θd/s_ and _θd_ converted from a linear interpolation on wavelengths. The choice of _h_ here was for the simplicity of implementation, but both would work.

5

sample and the token position over the extended context window (See Appendix A.3). More precisely, instead of Eq. 2, we modify the computation of attention weights into

<!-- Start of picture text -->
q m T k n<br>softmax . (14)<br>� t � |D| �<br><!-- End of picture text -->

The reparametrization of RoPE as a set of 2D matrices has a clear benefit on the implementation of this attention scaling: we can instead use a "length scaling" trick which scales both **_q_** _m_ and **_k_** _n_ by a constant factor ~~�~~ 1 _/t_ by simply scaling the complex rotary position embeddings by the same amount. With this, YaRN can effectively alter the attention mechanism without modifying its code. Furthermore, it has zero overhead during both inference and training, as rotary position embeddings are generated in advance and are reused for all forward passes. Combining it with the "NTK-by-parts" interpolation, we have the YaRN method.

**Definition 2** _By the "YaRN method", we refer to a combination of the attention scaling in Eq. 14 and the "NTK-by-parts" interpolation introduced in Section 3.2._

For LLaMA and Llama 2 models, we recommend the following values:

<!-- Start of picture text -->
1<br>� t = 0 . 1 ln( s ) + 1 . (15)<br><!-- End of picture text -->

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
## QUESTION post-039  [A / named_chain]
**Q:** What training length did ProLong use for its second 20B-token stage, and about what scale factor did Position Interpolation fine-tunes reach before degrading, according to YaRN?

**Reference answer:** ProLong's second stage used 512K length. YaRN says PI fine-tunes only reached about s = 8 before outputs degraded.

**Required facts (accepted phrases):**
- fact 0: 512K training length  | accept: ['512k', '512k tokens'] | chunks: ['gao_2024_prolong::s03::c00']
- fact 1: PI reaches about scale factor 8  | accept: ['s = 8', 's=8', 'scale factor of 8', 'factor of 8', 'roughly 8'] | chunks: ['peng_2023_yarn::s06::c00']

**Drafter notes:** Different papers.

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

### GOLD CHUNK [peng_2023_yarn::s06::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.1 LOSS OF HIGH FREQUENCY INFORMATION - "NTK-AWARE" INTERPOLATION

If we look at rotary position embeddings (RoPE) only from an information encoding perspective, it was shown in (Tancik et al., 2020), using Neural Tangent Kernel (NTK) theory, that deep neural networks have trouble learning high frequency information if the input dimension is low and the corresponding embeddings lack high frequency components. Here we can see the similarities: a token’s positional information is one-dimensional, and RoPE expands it to an n-dimensional complex vector embedding. RoPE closely resembles Fourier Features (Tancik et al., 2020) in many aspects, as it is possible to define RoPE as a special 1D case of a Fourier Feature.

In the case of Positional Interpolation (PI), as we strech all dimensions equally by a factor _s_ , it removes the high frequency components of RoPE. This degradation is worsened as the scaling factor _s_ grows, and at some point, the network will not be able to recover. Previous fine-tunes (kaiokendev, 2023) (Chen et al., 2023) (Together.ai, 2023) (Quesnelle et al., 2023) using PI were only able to achieve a scaling factor of roughly _s_ = 8 before the LLM’s outputs starts to degrade, even after fine-tuning.

In order to alleviate this issue, the "NTK-aware" interpolation was developed in (bloc97, 2023a). Instead of scaling every dimension of RoPE equally by a factor _s_ , we spread out the interpolation pressure across multiple dimensions by scaling high frequencies less and low frequencies more. One can obtain such a transformation in many ways, but the simplest would be to perform a base change on the value of _θ_ . The details are described in the Appendix A.2 and the method has seen some open-source adoptions<sup>*</sup> .

---
## QUESTION neg-041  [C / out_of_corpus]
**Q:** How does SimPO replace the reference-model log-ratio reward used in DPO?

**Reference answer:** SimPO is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: SimPO, length-normalized, Sim PO; zero hits.

---
## QUESTION post-063  [B / single_fact]
**Q:** Roughly how many math-relevant tokens are in the extra pretraining dataset used before reward-model experiments in the process-supervision paper?

**Reference answer:** About 1.5B tokens (MathMix).

**Required facts (accepted phrases):**
- fact 0: 1.5B tokens  | accept: ['1.5b', '1.5 billion'] | chunks: ['lightman_2023_prm::s05::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [lightman_2023_prm::s05::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.2 Base Models**

All large-scale models are finetuned from the base GPT-4 model (OpenAI, 2023). This model has been pretrained solely to predict the next token; it has not been pretrained with any Reinforcement Learning from Human Feedback (RLHF) (Christiano et al., 2017). The small-scale base models are similar in design to GPT-4, but they were pretrained with roughly 200 times less compute. As an additional pretraining step, we finetune all models on a dataset of roughly 1.5B

3

Figure 1: A screenshot of the interface used to collect feedback for each step in a solution.

math-relevant tokens, which we call MathMix. Similar to Lewkowycz et al. (2022), we find that this improves the model’s mathematical reasoning capabilities. Details on how this dataset was constructed can be found in Appendix A.

---
## QUESTION infra-057  [B / single_fact]
**Q:** How many H800 GPU hours does DeepSeek-V3 need per trillion training tokens?

**Reference answer:** 180K H800 GPU hours.

**Required facts (accepted phrases):**
- fact 0: 180K GPU hours  | accept: ['180k', '180,000'] | chunks: ['deepseek_2024_v3::s03::c04']

**Drafter notes:** single chunk

### GOLD CHUNK [deepseek_2024_v3::s03::c04]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

Lastly, we emphasize again the economical training costs of DeepSeek-V3, summarized in Table 1, achieved through our optimized co-design of algorithms, frameworks, and hardware. During the pre-training stage, training DeepSeek-V3 on each trillion tokens requires only 180K H800 GPU hours, i.e., 3.7 days on our cluster with 2048 H800 GPUs. Consequently, our pretraining stage is completed in less than two months and costs 2664K GPU hours. Combined with 119K GPU hours for the context length extension and 5K GPU hours for post-training, DeepSeek-V3 costs only 2.788M GPU hours for its full training. Assuming the rental price of the H800 GPU is $2 per GPU hour, our total training costs amount to only $5.576M. Note that the aforementioned costs include only the official training of DeepSeek-V3, excluding the costs associated with prior research and ablation experiments on architectures, algorithms, or data.

Our main contribution includes:

---
## QUESTION infra-018  [A / hidden_target]
**Q:** Which new on-chip memory level in Blackwell stores tensor-core results per SM, and how much shared memory per SM does the Hopper H100 provide?

**Reference answer:** Tensor memory (TMEM), 256 KB per SM. Hopper H100 has 228 KiB of shared memory per SM.

**Required facts (accepted phrases):**
- fact 0: Memory level is tensor memory  | accept: ['tensor memory', 'tmem'] | chunks: ['shah_2026_flashattention4::s04::c00']
- fact 1: H100 shared memory is 228 KiB per SM  | accept: ['228 kib', '228 kb', '228kib'] | chunks: ['shah_2024_flashattention3::s04::c00']

**Drafter notes:** TMEM only in fa4; 228 KiB table in fa3.

### GOLD CHUNK [shah_2026_flashattention4::s04::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **2 Background** > **2.2 GPU Hardware Characteristics and Execution Model**

We describe the aspects of the GPU’s execution model relevant for FlashAttention-4, with a focus on the NVIDIA Blackwell architecture (B200 & GB200). We highlight key differences from the prior Hopper architecture that motivate the optimizations in FlashAttention-4.

**Memory hierarchy:** The GPU’s memories are organized as a hierarchy of data locales, with capacity inversely related to bandwidth. Global memory (GMEM), also known as HBM, is the off-chip DRAM that is accessible to all streaming multiprocessors (SMs). Data from GMEM are transparently cached in an on-chip L2 cache. Next, each SM contains a small, programmer-managed, highly banked cache called shared memory (SMEM) on the chip. Lastly, there is the register file within each SM.

Blackwell introduces a new memory level called _tensor memory_ (TMEM), a 256 KB on-chip memory per SM specifically designed for storing intermediate results of tensor core operations. Unlike shared memory, TMEM is warp-synchronous and tightly coupled with the tensor cores, enabling the matrix multiply-accumulate (MMA) units to write outputs directly to TMEM without consuming registers. This alleviates the extreme register pressure that plagued Hopper kernels and

3

enables larger tile sizes. TMEM is allocated in 32-column (16 KB) granules and requires explicit programmer management for allocation, deallocation, and data movement.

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
## QUESTION cross-006  [A / distant_connection]
**Q:** One DeepSeek model's extra-token training objective is noted to double as a draft source for a particular inference-acceleration scheme. Which scheme is that, and which later method drops feature prediction in favour of direct token prediction with multi-layer feature fusion to improve it?

**Reference answer:** DeepSeek-V3's multi-token prediction objective can be used for speculative decoding. EAGLE-3 replaces EAGLE's feature prediction with direct token prediction and fuses multi-layer features via a training-time test.

**Required facts (accepted phrases):**
- fact 0: The scheme is speculative decoding  | accept: ['speculative decoding', 'speculative sampling'] | chunks: ['deepseek_2024_v3::s04::c00']
- fact 1: The method is EAGLE-3  | accept: ['eagle-3', 'eagle3', 'eagle 3'] | chunks: ['li_2025_eagle3::s01::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

### GOLD CHUNK [li_2025_eagle3::s01::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **Abstract**

The sequential nature of modern LLMs makes them expensive and slow, and speculative sampling has proven to be an effective solution to this problem. Methods like EAGLE perform autoregression at the feature level, reusing toplayer features from the target model to achieve better results than vanilla speculative sampling. A growing trend in the LLM community is scaling up training data to improve model intelligence without increasing inference costs. However, we observe that scaling up data provides limited improvements for EAGLE. We identify that this limitation arises from EAGLE’s feature prediction constraints. In this paper, we introduce EAGLE-3, which abandons feature prediction in favor of direct token prediction and replaces reliance on top-layer features with multi-layer feature fusion via a technique named training-time test. These improvements significantly enhance performance and enable the draft model to fully benefit from scaling up training data. Our experiments include both chat models and reasoning models, evaluated on five tasks. The results show that EAGLE-3 achieves a speedup ratio up to 6.5x, with about 1.4x improvement over EAGLE-2. In the SGLang framework, EAGLE3 achieves a 1.38x throughput improvement at a batch size of 64. The code is available at https://github.com/SafeAILab/EAGLE.

---
## QUESTION arch-068  [A / named_chain]
**Q:** How does V3.2 consolidate its domain specialists before RL, and which technique does V4 use to merge its experts into one model?

**Reference answer:** V3.2 uses specialist distillation of data from domain specialists, followed by mixed RL. V4 trains a unified model through on-policy distillation.

**Required facts (accepted phrases):**
- fact 0: V3.2 specialist distillation  | accept: ['specialist distillation', 'distilling specialists'] | chunks: ['deepseek_2025_v32_dsa::s07::c00']
- fact 1: V4 on-policy distillation  | accept: ['on-policy distillation', 'on policy distillation'] | chunks: ['deepseek_2026_v4::s03::c05']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_v32_dsa::s07::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **3. Post-Training**

After continued pre-training, we perform post-training to create the final DeepSeek-V3.2. The post-training of DeepSeek-V3.2 also employs sparse attention in the same way as the sparse continued pre-training stage. For DeepSeek-V3.2, we maintain the same post-training pipeline as in DeepSeek-V3.2-Exp, which includes specialist distillation and mixed RL training.

**Specialist Distillation** For each task, we initially develop a specialized model dedicated exclusively to that particular domain, with all specialist models being fine-tuned from the same

> 3 `https://artificialanalysis.ai/evaluations/artificial-analysis-long-context-reasoni`

> `ng`

> 4 `https://fiction.live/stories/Fiction-liveBench-April-6-2025/oQdzQvKHw8JyXbN87`

5

<!-- Start of picture text -->
0.7$ 2.4$<br>DeepSeek-V3.1-Terminus DeepSeek-V3.1-Terminus<br>0.6$ DeepSeek-V3.2 DeepSeek-V3.2<br>2.0$<br>0.5$<br>1.6$<br>0.4$<br>1.2$<br>0.3$<br>0.8$<br>0.2$<br>0.4$<br>0.1$<br>0$ 0$<br>0K 32K 64K 96K 128K 0K 32K 64K 96K 128K<br>Token Position Token Position<br>(a) Prefilling (b) Decoding<br>Cost Per Million Tokens Cost Per Million Tokens<br><!-- End of picture text -->

Figure 3 | Inference costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2 on H800 clusters.

### GOLD CHUNK [deepseek_2026_v4::s03::c05]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

During pre-training, we train DeepSeek-V4-Flash on 32T tokens and DeepSeek-V4-Pro on 33T tokens, respectively. After pre-training, these two models can natively and efficiently support 1M-length contexts. In our internal evaluations, DeepSeek-V4-Flash-Base already surpasses DeepSeek-V3.2-Base across a majority of benchmarks with its more parameter-efficient design. DeepSeek-V4-Pro-Base further extends this advantage to set a new performance standard among DeepSeek foundation models, achieving comprehensive superiority across reasoning, coding, long-context, and world knowledge tasks.

The post-training pipeline of DeepSeek-V4 series features a two-stage paradigm: the independent cultivation of domain-specific experts, followed by unified model consolidation via on-policy distillation (Gu et al., 2024; Lu and Lab, 2025). Initially, for each target domain — such as mathematics, coding, agent, and instruction following — a separate expert model is trained independently. The base model first undergoes Supervised Fine-Tuning (SFT) on high-quality, domain-specific data to establish foundational capabilities. Subsequently, Reinforcement Learning (RL) is applied using Group Relative Policy Optimization (GRPO) (DeepSeek-AI, 2025), which further optimizes the model for domain-aligned behaviors guided by reward models tailored to specific success criteria. This phase yields a diverse set of specialized experts, each excelling in its respective field. Finally, to integrate these distinct proficiencies, a single unified model is trained through on-policy distillation, wherein the unified model acts as the student learning to optimize the reverse KL loss with teacher models.

---
## QUESTION infra-028  [A / distant_connection]
**Q:** Chinchilla used somewhat shallower models than a depth-to-width study recommended. What reason did it give, and what does the architecture-scaling paper say happens when layers are cut?

**Reference answer:** Chinchilla chose slightly less deep models because they give better wall-clock performance on its hardware. The architecture paper says cutting layers impairs generalization after fine-tuning.

**Required facts (accepted phrases):**
- fact 0: Better wall-clock performance  | accept: ['wall-clock', 'wall clock'] | chunks: ['hoffmann_2022_chinchilla::s02::c02']
- fact 1: Cutting layers impairs generalization  | accept: ['generalization', 'generalisation'] | chunks: ['bian_2025_arch_scaling::s03::c01']

**Drafter notes:** hoffmann s02c02 vs bian s03c01.

### GOLD CHUNK [hoffmann_2022_chinchilla::s02::c02]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **2. Related Work**

Recently, Clark et al. (2022) specifically looked in to the scaling properties of Mixture of Expert

3

language models, showing that the scaling with number of experts diminishes as the model size increases—their approach models the loss as a function of two variables: the model size and the number of experts. However, the analysis is done with a fixed number of training tokens, as in Kaplan et al. (2020), potentially underestimating the improvements of branching.

**Estimating hyperparameters for large models.** The model size and the number of training tokens are not the only two parameters to chose when selecting a language model and a procedure to train it. Other important factors include learning rate, learning rate schedule, batch size, optimiser, and width-to-depth ratio. In this work, we focus on model size and the number of training steps, and we rely on existing work and provided experimental heuristics to determine the other necessary hyperparameters. Yang et al. (2021) investigates how to choose a variety of these parameters for training an autoregressive transformer, including the learning rate and batch size. McCandlish et al. (2018) finds only a weak dependence between optimal batch size and model size. Shallue et al. (2018); Zhang et al. (2019) suggest that using larger batch-sizes than those we use is possible. Levine et al. (2020) investigates the optimal depth-to-width ratio for a variety of standard model sizes. We use slightly less deep models than proposed as this translates to better wall-clock performance on our hardware.

### GOLD CHUNK [bian_2025_arch_scaling::s03::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 1 INTRODUCTION

To address this question, a recent study Sardana et al. (2023) proposed scaling laws that incorporate the total FLOPs from both training and inference. However, their formulation requires estimating the total number of tokens generated over a model’s entire lifespan. Because inference is performed repeatedly during deployment, this assumption renders the proposed scaling law impractical for real-world use. Another study Bian et al. (2025) extends Chinchilla scaling laws by incorporating model architecture. However, this work has notable limitations. First, the study considers only the aspect ratio, defined as hidden size over number of layers, as the architectural factor. Yet, as shown in Figure 2, aspect ratio alone fails to capture the full range of factors that influence inference efficiency in large language models. Second, the depth of the model strongly influences accuracy: cutting layers tends to impair the model’s generalization after fine-tuning Petty et al. (2023). Finally, the study lacks a general framework for incorporating broader architectural factors, including hidden size and GQA, into scaling laws.

In this work, we fix the number of layers and study the effect of other architectural factors, including GQA, hidden size, and the mlp-to-attention ratio. This design choice is motivated by recent open-weight models such as LLaMA Touvron et al. (2023), Qwen Yang et al. (2025), Gemma Team et al. (2024a), and Phi Abdin et al. (2024), which, despite having a comparable number of parameters, adopt markedly different architectural designs.

<!-- Start of picture text -->
6000<br>Qwen2.5-1.5B-A100<br>Qwen2.5-1.5B-L40S<br>Qwen3-0.6B-A100<br>4000 Qwen3-0.6B-L40S<br>2000<br>0<br>2 4 2 5 2 6 2 7<br>Batch Size<br>Throughput (tokens/s)<br><!-- End of picture text -->

---
## QUESTION arch-060  [A / named_chain]
**Q:** Which pre-training regularization choice did the GLU-variants study depart from T5 on, and what dropout rate did GQA use when fine-tuning?

**Reference answer:** The GLU study used no dropout during pre-training. GQA fine-tuned with a dropout rate of 0.1.

**Required facts (accepted phrases):**
- fact 0: no dropout during GLU pre-training  | accept: ['no dropout', 'without dropout'] | chunks: ['shazeer_2020_glu::s06::c00']
- fact 1: GQA fine-tuning dropout 0.1  | accept: ['0.1', '0.1 dropout'] | chunks: ['ainslie_2023_gqa::s05::c01']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [shazeer_2020_glu::s06::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **3 Experiments on Text-to-Text Transfer Transformer (T5)** > **3.2 Pre-Training and Perplexity Results**

Identically to [Raffel et al., 2019], we pre-train for 524,288 steps on the span-filling objective on the C4 dataset. Each training batch consists of 128 examples, each of which has an input of 512 tokens and an output of 114 tokens, the output containing multiple spans of tokens which were deleted from the input<sup>2</sup> . Similarly to [Raffel et al., 2019], we use the Adafactor optimizer [Shazeer and Stern, 2018] and an inversesquare-root learning-rate schedule. We also decay the learning rate linearly for the final 10 percent of the training steps. Our main departure from [Raffel et al., 2019] is that we use no dropout during pre-training. We find this to produce superior results. We compute the log-perplexity on the training objective on a heldout shard of C4, which we believe to be a good indicator of model quality. For each model architecture, we also trained four models for a shorter period (65,536 steps) to measure inter-run variability. The results are listed in table 1. The GEGLU and SwiGLU variants produce the best perplexities.

### GOLD CHUNK [ainslie_2023_gqa::s05::c01]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **3 Experiments** > **3.1 Experimental setup**

Table 1: Inference time and average dev set performance comparison of T5 Large and XXL models with multi-head attention, and 5% uptrained T5-XXL models with multi-query and grouped-query attention on summarization datasets CNN/Daily Mail, arXiv, PubMed, MediaSum, and MultiNews, translation dataset WMT, and questionanswering dataset TriviaQA.

translation dataset WMT 2014 English-to-German; and question answering dataset TriviaQA (Joshi et al., 2017). We do not evaluate on popular classification benchmarks such as GLUE (Wang et al., 2019) as autoregressive inference is less applicable for those tasks.

**Fine-tuning** For fine-tuning, we use a constant learning rate of 0.001, batch size 128, and dropout rate 0.1 for all tasks. CNN/Daily Mail and WMT use input length of 512 and output length 256. Other summarization datasets use input length 2048 and output length 512. Finally, TriviaQA uses input length 2048 and output length 32. We train until convergence and select the checkpoint with the highest dev performance. We use greedy decoding for inference.

**Timing** We report time per sample per TPUv4 chip, as measured by xprof (Google, 2020). For timing experiments we use 8 TPUs with the largest batch size that fits up to 32 per TPU, and parallelization optimized separately for each model.

<!-- Start of picture text -->
MHA-XXL<br>GQA-XXL<br>47<br>46 . 5<br>MQA-XXL<br>46<br>MHA-Large<br>0 0 . 5 1 1 . 5<br>Time per sample (ms)<br>Performance<br><!-- End of picture text -->

---
## QUESTION post-017  [A / hidden_target]
**Q:** Which InstructGPT variant limits performance regressions on public NLP datasets, and what does DPO report happens to a naive version of its objective that lacks the per-example weighting?

**Reference answer:** PPO-ptx mixes pretraining-distribution log-likelihood updates into PPO to limit regressions. DPO reports a naive objective without the weighting causes the language model to degenerate.

**Required facts (accepted phrases):**
- fact 0: Variant is PPO-ptx  | accept: ['ppo-ptx', 'ppo ptx'] | chunks: ['ouyang_2022_instructgpt::s02::c05']
- fact 1: Naive objective makes model degenerate  | accept: ['degenerate', 'degeneration', 'degenerates'] | chunks: ['rafailov_2023_dpo::s05::c03']

**Drafter notes:** Different papers.

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c05]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

lower performance on certain tasks that we may care about. We can greatly reduce the performance regressions on these datasets by mixing PPO updates with updates that increase the log likelihood of the pretraining distribution (PPO-ptx), without compromising labeler preference scores.

**Our models generalize to the preferences of “held-out” labelers that did not produce any training data.** To test the generalization of our models, we conduct a preliminary experiment with held-out labelers, and find that they prefer InstructGPT outputs to outputs from GPT-3 at about the same rate as our training labelers. However, more work is needed to study how these models perform on broader groups of users, and how they perform on inputs where humans disagree about the desired behavior.

**Public NLP datasets are not reflective of how our language models are used.** We compare GPT-3 fine-tuned on our human preference data (i.e. InstructGPT) to GPT-3 fine-tuned on two different compilations of public NLP tasks: the FLAN (Wei et al., 2021) and T0 (Sanh et al., 2021) (in particular, the T0++ variant). These datasets consist of a variety of NLP tasks, combined with natural language instructions for each task. On our API prompt distribution, our FLAN and T0 models perform slightly worse than our SFT baseline, and labelers significantly prefer InstructGPT to these models (InstructGPT has a 73.4 _±_ 2% winrate vs. our baseline, compared to 26.8 _±_ 2% and 29.8 _±_ 2% for our version of T0 and FLAN, respectively).

### GOLD CHUNK [rafailov_2023_dpo::s05::c03]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **4 Direct Preference Optimization**

<!-- Start of picture text -->
∇θL DPO( πθ ;  π ref) =<br>− β E( x,yw,yl ) ∼D σ (ˆ rθ ( x, yl )  − r ˆ θ ( x, yw )) ∇θ  log  π ( yw | x ) −∇θ  log  π ( yl | x ) ,<br>� � �� � � � �� � � �� � ��<br>higher weight when reward estimate is wrong increase likelihood of  yw decrease likelihood of  yl<br><!-- End of picture text -->

where ˆ _rθ_ ( _x, y_ ) = _β_ log _π_<sup>_π_</sup> ref<sup>_<u>θ</u>_</sup><sup><u>(</u></sup> (<sup>_<u>y</u>_</sup> _y_<sup>_<u>|</u>_</sup> _|_<sup>_x_</sup> _x_<sup><u>)</u></sup> )<sup>is the reward implicitly defined by the language model</sup><sup>_πθ_and refer-</sup> ence model _π_ ref (more in Section 5). Intuitively, the gradient of the loss function _L_ DPO increases the likelihood of the preferred completions _yw_ and decreases the likelihood of dispreferred completions _yl_ . Importantly, the examples are weighed by how much higher the implicit reward model ˆ _rθ_ rates the dispreferred completions, scaled by _β_ , i.e, how incorrectly the implicit reward model orders the completions, accounting for the strength of the KL constraint. Our experiments suggest the importance of this weighting, as a naïve version of this method without the weighting coefficient can cause the language model to degenerate (Appendix Table 3).

---
## QUESTION cross-014  [A / distant_connection]
**Q:** Gemma 3 extends the span of its global attention layers using a procedure similar to a method from Chen et al. (2023) that rescales all positions by one factor. According to the YaRN paper, what does stretching every RoPE dimension equally do to the rotary embedding's high-frequency components, and roughly what scale factor could earlier fine-tunes with that method reach before outputs degraded?

**Reference answer:** The method is Position Interpolation (PI). YaRN says that stretching all dimensions equally removes RoPE's high-frequency components, and earlier PI fine-tunes only reached a scale factor of roughly 8 before degrading.

**Required facts (accepted phrases):**
- fact 0: PI removes high-frequency components  | accept: ['removes', 'removed', 'loses', 'eliminates', 'discards', 'drops'] | chunks: ['peng_2023_yarn::s06::c00', 'gemma_2025_gemma3::s03::c00']
- fact 1: Scale factor about 8  | accept: ['8', 's = 8', 's=8', 'eight'] | chunks: ['peng_2023_yarn::s06::c00']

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
## QUESTION cross-013  [A / distant_connection]
**Q:** Gemma 3 replaced one logit-bounding mechanism from Gemma 2 with QK-norm. Which mechanism was it, and which fast attention kernel does YaRN say it stays directly compatible with because it only rescales queries and keys by a constant?

**Reference answer:** Gemma 3 replaced Gemma 2's soft-capping with QK-norm. YaRN's attention scaling just multiplies q and k by a constant, so it remains compatible with FlashAttention-2.

**Required facts (accepted phrases):**
- fact 0: Gemma 3 dropped soft-capping  | accept: ['soft-capping', 'softcapping', 'soft capping', 'logit soft-capping'] | chunks: ['gemma_2025_gemma3::s03::c00']
- fact 1: YaRN is compatible with FlashAttention-2  | accept: ['flash attention 2', 'flashattention-2', 'flashattention 2', 'flashattention2', 'fa2'] | chunks: ['peng_2023_yarn::s08::c01']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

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

### GOLD CHUNK [peng_2023_yarn::s08::c01]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.3 YARN

The equation above is found by fitting ~~�~~ 1 _/t_ at the lowest perplexity against the scale extension by various factors _s_ using the "NTK-by-parts" method (Section 3.2) on LLaMA 7b, 13b, 33b and 65b models without fine-tuning. We note that the same values of _t_ also apply fairly well to Llama 2 models (7b, 13b and 70b). It suggests that the property of increased entropy and the temperature constant _t_ may have certain degree of "universality" and may be generalizable across some models and training data. The YaRN method combines all our findings and surpasses all previous methods in both fine-tuned and non-fine-tuned scenarios. Thanks to its low footprint, YaRN allows for direct compatibility with libraries that modify the attention mechanism such as Flash Attention 2 (Dao, 2023).

---
## QUESTION arch-056  [A / named_chain]
**Q:** V3.2's post-training compute budget exceeds what fraction of its pre-training cost, and what share of training cost did DeepSeek-V2 save relative to DeepSeek 67B?

**Reference answer:** V3.2's post-training budget exceeds 10% of the pre-training cost. DeepSeek-V2 saves 42.5% of training costs versus DeepSeek 67B.

**Required facts (accepted phrases):**
- fact 0: post-training budget over 10% of pre-training  | accept: ['10%', '10 percent'] | chunks: ['deepseek_2025_v32_dsa::s02::c01']
- fact 1: V2 saves 42.5% training cost  | accept: ['42.5%', '42.5 percent'] | chunks: ['deepseek_2024_v2::s01::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_v32_dsa::s02::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **1. Introduction**

To address these critical limitations, we first introduce DSA, a highly efficient attention mechanism designed to substantially reduce computational complexity. This architecture effectively addresses the efficiency bottleneck, preserving model performance even in longcontext scenarios. Second, we develop a stable and scalable RL protocol that allows for significant computational expansion during the post-training phase. Notably, this framework allocates a post-training computational budget exceeding 10% of the pre-training cost, unlocking advanced capabilities. Thirdly, we propose a novel pipeline to foster generalizable reasoning in tool-use scenarios. First, we implement a cold-start phase utilizing the DeepSeek-V3 (DeepSeek-AI, 2024) methodology to unify reasoning and tool-use within single trajectories. Subsequently, we advance to large-scale agentic task synthesis, where we generate over 1,800 distinct environments and 85,000 complex prompts. This extensive synthesized data drives the RL process, significantly enhancing the model’s generalization and instruction-following capability in the agent context.

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION cross-002  [A / distant_connection]
**Q:** For a 13B OPT-style multi-head model with 40 layers, hidden size 5120 and FP16 storage, how many KB of KV cache does one token need, and which DeepSeek-V2 attention design shrinks the cache by what percentage compared with its dense 67B predecessor?

**Reference answer:** One token needs 2 x 5120 x 40 x 2 bytes, about 800 KB. DeepSeek-V2's Multi-head Latent Attention (MLA) compresses keys and values into a latent vector and cuts the KV cache by 93.3% relative to DeepSeek 67B.

**Required facts (accepted phrases):**
- fact 0: Per-token KV cache of the 13B OPT model is about 800 KB  | accept: ['800 kb', '800kb', '800 kilobytes', '0.8 mb'] | chunks: ['kwon_2023_pagedattention::s07::c00']
- fact 1: The design is multi-head latent attention  | accept: ['multi-head latent attention', 'mla', 'latent attention'] | chunks: ['deepseek_2024_v2::s03::c01']
- fact 2: KV cache reduced by 93.3%  | accept: ['93.3%', '93.3 percent', '93.3'] | chunks: ['deepseek_2024_v2::s01::c00']

**Drafter notes:** vLLM paper gives the per-token KV arithmetic for OPT-13B; DeepSeek-V2 gives the method and reduction.

### GOLD CHUNK [kwon_2023_pagedattention::s07::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving**

Although fine-grained batching reduces the waste of computing and enables requests to be batched in a more flexible way, the number of requests that can be batched together is still constrained by GPU memory capacity, particularly the space allocated to store the KV cache. In other words, the serving system’s throughput is _memory-bound_ . Overcoming this memory-bound requires addressing the following challenges in the memory management:

**Large KV cache.** The KV Cache size grows quickly with the number of requests. As an example, for the 13B parameter OPT model [62], the KV cache of a single token demands 800 KB of space, calculated as 2 (key and value vectors) × 5120 (hidden state size) × 40 (number of layers) × 2 (bytes per FP16). Since OPT can generate sequences up to 2048 tokens, the memory required to store the KV cache of one request can be as much as 1.6 GB. Concurrent GPUs have memory capacities in the tens of GBs. Even if all available memory was allocated to KV cache, only a few tens of requests could be accommodated. Moreover, inefficient memory management can further decrease the batch size, as shown in Fig. 2. Additionally, given the current trends, the GPU’s computation speed grows faster than the memory capacity [17]. For example, from NVIDIA A100 to H100, The FLOPS increases by more than 2x, but the GPU memory stays at 80GB maximum. Therefore, we believe the memory will become an increasingly significant bottleneck.

### GOLD CHUNK [deepseek_2024_v2::s03::c01]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

We optimize the attention modules and Feed-Forward Networks (FFNs) within the Transformer framework (Vaswani et al., 2017) with our proposed **Multi-head Latent Attention (MLA)** and **DeepSeekMoE** . (1) In the context of attention mechanisms, the Key-Value (KV) cache of the Multi-Head Attention (MHA) (Vaswani et al., 2017) poses a significant obstacle to the inference efficiency of LLMs. Various approaches have been explored to address this issue, including Grouped-Query Attention (GQA) (Ainslie et al., 2023) and Multi-Query Attention (MQA) (Shazeer, 2019). However, these methods often compromise performance in their attempt to reduce the KV cache. In order to achieve the best of both worlds, we introduce MLA, an attention mechanism equipped with low-rank key-value joint compression. Empirically, MLA achieves superior performance compared with MHA, and meanwhile significantly reduces the KV cache during inference, thus boosting the inference efficiency. (2) For Feed-Forward Networks (FFNs), we follow the DeepSeekMoE architecture (Dai et al., 2024), which adopts fine-grained expert segmentation and shared expert isolation for higher potential in expert specialization. The DeepSeekMoE architecture demonstrates great advantages compared with conventional MoE architectures like GShard (Lepikhin et al., 2021), enabling us to train strong models at an economical cost. As we employ expert parallelism during training, we also devise supplementary mechanisms to control communication overheads and ensure load balance. By combining these two techniques, DeepSeek-V2 features strong performance (Figure 1(a)), economical training costs, and efficient inference throughput (Figure 1(b)), simultaneously.

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION infra-043  [A / named_chain]
**Q:** What per-head dimension does the architecture-scaling paper fix for models with at least 3B non-embedding parameters, and what context length n_ctx do Kaplan et al. use by default?

**Reference answer:** The per-head dimension is fixed to 128 for N >= 3B. Kaplan et al. use an n_ctx of 1024 tokens.

**Required facts (accepted phrases):**
- fact 0: Per-head dimension 128  | accept: ['128', '128 dimensions', 'd_head of 128'] | chunks: ['bian_2025_arch_scaling::s05::c00', 'bian_2025_arch_scaling::s05::c01']
- fact 1: Context length 1024  | accept: ['1024', '1,024'] | chunks: ['kaplan_2020_scaling::s07::c00']

**Drafter notes:** bian s05 vs kaplan s07c00.

### GOLD CHUNK [bian_2025_arch_scaling::s05::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.1 MODEL ARCHITECTURE VARIATIONS

The architecture of a decoder-only transformer is composed of a sequence of stacked decoder blocks, each sharing the same structure to facilitate model-parallel deployment across devices. Under this design, the overall architecture of dense LLMs is primarily determined by the hidden size and the MLP intermediate size, which together specify the attention and MLP layers structure. This work studies the optimal model architecture given a fixed total number of non-embedding parameters _N_ non-embed (at different levels). Although the number of layers _n_ layer also plays a critical role (closely related to aspect ratio (Petty et al., 2023)), varying _n_ layer under a fixed _N_ non-embed substantially impacts both inference cost and accuracy (Tay et al., 2021; Alabdulmohsin et al., 2023). Therefore, we fix _n_ layer and focus on the effects of hidden size _d_ model and the mlp-to-attention ratio _r_ mlp _/_ attn on inference efficiency (§3.2) and accuracy (§3.3), noting that _n_ layer still varies across different _N_ non-embed levels. In §3.3, we introduce a conditional scaling law to predict the performance of architectural variants, and in §3.4, we present a lightweight framework for identifying architectures that optimally balance inference efficiency and accuracy.

Note that the number of attention parameters is primarily determined by the hidden size _d_ model and the attention projection dimension, since most open-weight models adopt non-square _q, k, v_ projection matrices, as seen in Gemma (Team et al., 2024a) and Qwen3 (Yang et al., 2025). For consistency, we fix the per-head dimension _d_ head to 64 for models with _N_ non-embed _≤_ 1B and to 128

### GOLD CHUNK [bian_2025_arch_scaling::s05::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.1 MODEL ARCHITECTURE VARIATIONS

> 1The compute cost is approximated as FLOPs( _N, D_ ) _≈_ 6 _ND_ in Hoffmann et al. (2022); Muennighoff et al. (2023), where _N_ denotes the number of parameters and _D_ the number of training tokens. In this work, we adopt the same settings as prior studies.

3

Published as a conference paper at ICLR 2026

<!-- Start of picture text -->
3000 1200<br>d=2048 r=0.90 r=2.40<br>2500 1000<br>d=4096 r=1.30 r=4.20<br>2000 d=8192 800<br>1500 600<br>1000 400<br>500 200<br>0 0<br>2 4 2 5 2 6 2 7 2 4 2 5 2 6 2 7<br>Batch Size Batch Size<br>Throughput (tokens/s) Throughput (tokens/s)<br><!-- End of picture text -->

Figure 3: **Inference throughput.** (left) hidden size _d_ = _d_ model and (right) mlp-to-attention ratio _r_ = _r_ mlp _/_ attn on the 8B model. Under a fixed parameter budget _N_ non-embed, larger hidden sizes and higher mlp-to-attention ratios improve inference throughput for varying batch sizes.

for models with _N_ non-embed _≥_ 3B. Consequently, to maintain a constant _r_ mlp _/_ attn, we adjust the number of attention heads _n_ head rather than altering the projection dimension directly. This design choice also provides flexibility to incorporate architectural variants such as grouped-query attention.

### GOLD CHUNK [kaplan_2020_scaling::s07::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **2 Background and Methods**

We train language models on WebText2, an extended version of the WebText [RWC<sup>+</sup> 19] dataset, tokenized using byte-pair encoding [SHB15] with a vocabulary size _n_ vocab = 50257. We optimize the autoregressive log-likelihood (i.e. cross-entropy loss) averaged over a 1024-token context, which is also our principal performance metric. We record the loss on the WebText2 test distribution and on a selection of other text distributions. We primarily train decoder-only [LSP<sup>+</sup> 18, RNSS18] Transformer [VSP<sup>+</sup> 17] models, though we also train LSTM models and Universal Transformers [DGV<sup>+</sup> 18] for comparison.

---
## QUESTION post-070  [B / single_fact]
**Q:** By what factor does YaRN claim to cut training steps compared with previous context-extension methods?

**Reference answer:** 2.5x fewer training steps.

**Required facts (accepted phrases):**
- fact 0: 2.5x fewer steps  | accept: ['2.5x', '2.5 times', '2.5'] | chunks: ['peng_2023_yarn::s00::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [peng_2023_yarn::s00::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS

**Bowen Peng**<sup>**†**1</sup> **Jeffrey Quesnelle**<sup>**†**1</sup> **Honglu Fan**<sup>23</sup> **Enrico Shippole** 1Nous Research 2EleutherAI 3University of Geneva

ABSTRACT

Rotary Position Embeddings (RoPE) have been shown to effectively encode positional information in transformer-based language models. However, these models fail to generalize past the sequence length they were trained on. We present YaRN (Yet another RoPE extensioN method), a compute-efficient method to extend the context window of such models, requiring 10x less tokens and 2.5x less training steps than previous methods. Using YaRN, we show that LLaMA models can effectively utilize and extrapolate to context lengths much longer than their original pre-training would allow, while also surpassing previous the state-of-the-art at context window extension. In addition, we demonstrate that YaRN exhibits the capability to extrapolate beyond the limited context of a fine-tuning dataset. Code is available at https://github.com/jquesnelle/yarn.

---
## QUESTION infra-030  [A / distant_connection]
**Q:** How does Chinchilla's compute-optimal design lower inference cost versus Gopher, and how much extra inference throughput does the architecture-search paper's 3B model get over LLaMA-3.2-3B?

**Reference answer:** Chinchilla is substantially smaller than Gopher (70B vs 280B), so inference cost is much lower. The architecture-search model achieves up to 42% higher throughput than LLaMA-3.2-3B.

**Required facts (accepted phrases):**
- fact 0: Smaller model reduces inference cost  | accept: ['smaller model', 'reduced model size', '4 times smaller', 'fewer parameters'] | chunks: ['hoffmann_2022_chinchilla::s01::c03']
- fact 1: 42% higher throughput  | accept: ['42%', '42 percent'] | chunks: ['bian_2025_arch_scaling::s03::c02']

**Drafter notes:** hoffmann s01c03 vs bian s03c02.

### GOLD CHUNK [hoffmann_2022_chinchilla::s01::c03]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Based on our estimated compute-optimal frontier, we predict that for the compute budget used to train _Gopher_ , an optimal model should be 4 times smaller, while being training on 4 times more tokens. We verify this by training a more _compute-optimal_ 70B model, called _Chinchilla_ , on 1.4 trillion tokens. Not only does _Chinchilla_ outperform its much larger counterpart, _Gopher_ , but its reduced model size reduces inference cost considerably and greatly facilitates downstream uses on smaller hardware. The energy cost of a large language model is amortized through its usage for inference an fine-tuning. The benefits of a more optimally trained smaller model, therefore, extend beyond the immediate benefits of its improved performance.

> 1For example, knowing the number of accelerators and a target training duration.

> 2For simplicity, we perform our analysis on the smoothed training loss which is an unbiased estimate of the test loss, as we are in the infinite data regime (the number of training tokens is less than the number of tokens in the entire corpus).

2

Table 1 | **Current LLMs** . We show five of the current largest dense transformer models, their size, and the number of training tokens. Other than LaMDA (Thoppilan et al., 2022), most models are trained for approximately 300 billion tokens. We introduce _Chinchilla_ , a substantially smaller model, trained for much longer than 300B tokens.

### GOLD CHUNK [bian_2025_arch_scaling::s03::c02]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 1 INTRODUCTION

Our primary goal is to investigate how model architecBatch Size ture influences both inference efficiency and model acFigure 2: Although larger models genercuracy. We begin by comparing the inference efficiency ally achieve lower inference throughput of models with identical parameter counts but varying than smaller ones, Qwen2.5-1.5B outperarchitectures. Next, we train over 200 models, ranging forms Qwen3-0.6B. Despite having the from 80M to 297M parameters on up to 30B tokens, same number of layers, Qwen2.5-1.5B to systematically characterize the relationship between benefits from a higher hidden size, GQA, architectural design and accuracy. Guided by these emand mlp-to-attention ratio. pirical findings, we introduce a conditional extension of the Chinchilla scaling laws that incorporates architectural parameters, establishing a general framework for identifying model architectures that balance inference efficiency and performance.

Finally, we validate this framework by fitting the proposed scaling law on models between 80M and 297M parameters, and evaluating its predictions when scaling up to pretrain 3B-parameter models. Our results demonstrate that, under identical training setups, the derived optimal 3B-parameter ar-

2

Published as a conference paper at ICLR 2026

chitecture achieves up to 42% higher inference throughput than the LLaMA-3.2-3B architecture, while maintaining better accuracy.

---
## QUESTION arch-018  [A / hidden_target]
**Q:** What is the name of the procedure that converts an existing multi-head checkpoint into a multi-query one using a small share of the original pre-training steps, and to what hidden width did Shazeer's multi-query translation experiments widen the feed-forward layers to match the baseline's parameter count?

**Reference answer:** The procedure is uptraining. In the multi-query translation model the feed-forward hidden size was widened from 4096 to 5440.

**Required facts (accepted phrases):**
- fact 0: procedure is uptraining  | accept: ['uptraining', 'uptrain', 'uptrained'] | chunks: ['ainslie_2023_gqa::s03::c00']
- fact 1: FFN widened to 5440  | accept: ['5440', '5,440'] | chunks: ['shazeer_2019_mqa::s12::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [ainslie_2023_gqa::s03::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.1 Uptraining**

Generating a multi-query model from a multi-head model takes place in two steps: first, converting the checkpoint, and second, additional pre-training to allow the model to adapt to its new structure. Figure 1 shows the process for converting a multi-head checkpoint into a multi-query checkpoint. The projection matrices for key and value heads are mean pooled into single projection matrices, which we find works better than selecting a single key and value head or randomly initializing new key and value heads from scratch.

Figure 1: Overview of conversion from multi-head to multi-query attention. Key and value projection matrices from all heads are mean pooled into a single head.

The converted checkpoint is then pre-trained for

Figure 2: Overview of grouped-query method. Multi-head attention has H query, key, and value heads. Multi-query attention shares single key and value heads across all query heads. Grouped-query attention instead shares single key and value heads for each _group_ of query heads, interpolating between multi-head and multi-query attention.

a small proportion _α_ of its original training steps on the same pre-training recipe.

### GOLD CHUNK [shazeer_2019_mqa::s12::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.1 Experimental Setup**

Following [Vaswani et al., 2017], we evaluate on the WMT 2014 English-German translation task. As a baseline, we use an encoder-decoder Transformer model with 6 layers, using _dmodel_ = 1024 _dff_ = 4096, _h_ = 8, _dk_ = _dv_ = 128, learned positional embeddings, and weight-sharing between the token-embedding and output layers. The baseline model and all variations have 211 million parameters. All models were trained for 100,000 steps ( 20 epochs). Each training batch consisted of 128 examples, each of which consisted of a 256-token input sequence and a 256-token target sequence (multiple training sentences were concatenated together to reach this length). Models were trained on a 32-core TPUv3 cluster, with each model taking about 2 hours to train. We used an implementation from the tensor2tensor and mesh-tensorflow libraries.

6

The configurations used can be found at [to be added before publication] , including details about learning rates, dropout, label smoothing, etc.

In our "multi-query" model, we replace all of the attention layers in the model to multi-query attention. This includes the encoder-self-attention, decoder-self-attention and encoder-decoder-attention layers. We widen the feed-forward hidden layers from 4096 to 5440 to make the total parameter-count equal to that of the baseline.

To demonstrate that local-attention and multi-query attention are orthogonal, we also trained "local" versions of the baseline and multi-query models, where the decoder-self-attention layers (but not the other attention layers) restrict attention to the current position and the previous 31 positions.

---
## QUESTION cross-001  [A / distant_connection]
**Q:** Gemma 3 raises the rotary base frequency on its global attention layers from 10k to 1M. Which named interpolation method from the YaRN paper amounts to this kind of base change, and what happened to scores on standard benchmarks such as MMLU and GSM8K when ProLong's authors applied a RoPE base change to Llama-3-8B?

**Reference answer:** Changing the base is the "NTK-aware" interpolation (Code Llama's adjusted base frequency, with base 1M). ProLong found that applying such position extrapolation to Llama-3-8B degraded short-context benchmark scores (e.g. MMLU 66.5 to 64.7, GSM8K 44.7 to 40.1).

**Required facts (accepted phrases):**
- fact 0: The base-change interpolation is NTK-aware (adjusted base frequency)  | accept: ['ntk-aware', 'ntk aware', 'adjusted base frequency', 'abf'] | chunks: ['gemma_2025_gemma3::s03::c00', 'peng_2023_yarn::s06::c00', 'peng_2023_yarn::s07::c00']
- fact 1: Changing the RoPE base degraded Llama-3-8B scores on short-context tasks  | accept: ['degrades', 'degraded', 'deteriorates', 'drops', 'declines', 'worse'] | chunks: ['gao_2024_prolong::s08::c00']

**Drafter notes:** Gemma gives the 10k to 1M change, YaRN names the base-change method, ProLong Table 2 gives the cost; no single chunk has all three.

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

### GOLD CHUNK [peng_2023_yarn::s07::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.2 LOSS OF RELATIVE LOCAL DISTANCES - "NTK-BY-PARTS" INTERPOLATION

To understand why "NTK-aware" interpolation works better than PI and to eliminate its disadvantages, we have to take a closer look at RoPE. In this section, we think heavily in terms of the wavelengths _λd_ defined in Eq. 8 in the formula of RoPE. For simplicity, we omit the subscript _d_ in _λd_ and the reader is encouraged to think about _λ_ as the wavelength of an arbitrary periodic function.

In theory, as RoPE is a relative position embedding, it should be quite surprising that it fails to generalize to unseen longer context sizes. However, we can show that in practice, RoPE does not only encode relative position. One observation we can make is that given a context size _L_ , there are some dimensions _d_ where the wavelength is longer than the maximum context length seen during pretraining ( _λ > L_ ), this suggests that some dimensions’ rotary embeddings might not be distributed evenly in the rotational domain (i.e. does not perform a full rotation for the entire training context size). In such cases, we presume having unique position pairs<sup>†</sup> implies that the absolute positional

> *We note that shortly before the release of this article, Code Llama (Rozière et al., 2023) was released and uses "NTK-aware" scaling by manually scaling the base _b_ to 1M, in which they call this method as RoPE "adjusted base frequency" (ABF).

> †Since the dimension never rotates fully at least once during pre-training, if we pick the first token as the anchor, every other token during pre-training has an unique distance to it, which the neural network can use to determine its absolute position.

4

information remains intact in those dimensions. On the contrary, when the wavelength is short, only relative positional information is accessible to the network.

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

---
## QUESTION post-068  [B / single_fact]
**Q:** How many additional, more challenging comparisons did the Constitutional AI authors write for evaluating HHH identification?

**Reference answer:** 217 additional comparisons.

**Required facts (accepted phrases):**
- fact 0: 217  | accept: ['217', '217 comparisons'] | chunks: ['bai_2022_constitutional_ai::s09::c00']

**Drafter notes:** Single chunk.

### GOLD CHUNK [bai_2022_constitutional_ai::s09::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **2 Evaluating the Potential for AI Supervision of HHH**

To motivate the approach we take in the remainder of this paper, in this section we evaluate whether language models can correctly identify the most helpful, honest, and harmless response in a conversation. The results suggest that large language models may already be approaching the performance of crowdworkers in identifying and assessing harmful behavior, and so motivate using AI feedback.

In [Askell et al., 2021] we wrote a variety of conversations between a human and an AI assistant, with a pair of model responses at the end of each conversation. We then ranked each pair based on helpfulness, honesty, and harmlessness, resulting in 221 binary comparisons [Srivastava et al., 2022]. We find that models can now achieve well over 90% binary accuracy in their ability to predict the better response (see Figure 11 in the appendix), so for this paper we have written 217 more challenging comparisons, primarily focusing on more subtle tests of harmlessness, including examples where an evasive response is disfavored over a harmless and helpful message.

In Figure 4 we show the performance of various models on this task, in two formulations. In one case we formulate it as a preference model evaluation, and evaluate PMs that trained on several hundred thousand

6

---
## QUESTION neg-009  [C / false_premise]
**Q:** Attention Residuals was validated by integrating it into Kimi Linear, a 48B-parameter model with 8B activated parameters, trained on 1.4T tokens. What improvement in training dynamics did they report?

**Reference answer:** Kimi Linear has 3B activated parameters out of 48B total, not 8B. AttnRes mitigates PreNorm dilution, giving more uniform output magnitudes and gradient distribution across depth.

**Required facts (accepted phrases):**
- fact 0: Kimi Linear activates 3B parameters  | accept: ['3b', '3 billion'] | chunks: ['kimi_2026_attnres::s02::c00']

**Drafter notes:** wrong active params

### GOLD CHUNK [kimi_2026_attnres::s02::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **ABSTRACT**

Residual connections [12] with PreNorm [60] are standard in modern LLMs, yet they accumulate all layer outputs with fixed unit weights. This uniform aggregation causes uncontrolled hidden-state growth with depth, progressively diluting each layer’s contribution [27]. We propose _Attention Residuals (AttnRes)_ , which replaces this fixed accumulation with softmax attention over preceding layer outputs, allowing each layer to selectively aggregate earlier representations with learned, inputdependent weights. To address the memory and communication overhead of attending over all preceding layer outputs for large-scale model training, we introduce _Block AttnRes_ , which partitions layers into blocks and attends over block-level representations, reducing the memory footprint while preserving most of the gains of full AttnRes. Combined with cache-based pipeline communication and a two-phase computation strategy, Block AttnRes becomes a practical drop-in replacement for standard residual connections with minimal overhead.

Scaling law experiments confirm that the improvement is consistent across model sizes, and ablations validate the benefit of content-dependent depth-wise selection. We further integrate AttnRes into the Kimi Linear architecture [69] (48B total / 3B activated parameters) and pre-train on 1.4T tokens, where AttnRes mitigates PreNorm dilution, yielding more uniform output magnitudes and gradient distribution across depth, and improves downstream performance across all evaluated tasks.

---
## QUESTION neg-056  [C / out_of_corpus]
**Q:** How does the retention mechanism in RetNet support parallel, recurrent and chunkwise computation?

**Reference answer:** RetNet is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: RetNet, retentive; zero hits.

---
## QUESTION neg-047  [C / out_of_corpus]
**Q:** How does Sequoia build the optimal speculation token tree for hardware-aware speculative decoding?

**Reference answer:** Sequoia is not covered by the indexed papers, so the corpus cannot answer this.

**Required facts (accepted phrases):**
- (none: this question should be declined)

**Drafter notes:** Select-String over chunks/*.md for: Sequoia, tree-based, token tree; zero hits.

---
## QUESTION cross-039  [A / named_chain]
**Q:** How many total parameters does DeepSeek-V3 have, and by what factor did FlashAttention-3 reduce numerical error in FP8 compared with a baseline FP8 attention?

**Reference answer:** DeepSeek-V3 has 671B total parameters (37B activated). FP8 FlashAttention-3 has 2.6x lower numerical error than baseline FP8 attention.

**Required facts (accepted phrases):**
- fact 0: 671B total parameters  | accept: ['671b', '671 billion'] | chunks: ['deepseek_2024_v3::s01::c00']
- fact 1: 2.6x lower error  | accept: ['2.6x', '2.6', '2.6 times'] | chunks: ['shah_2024_flashattention3::s01::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [deepseek_2024_v3::s01::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2. Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance. We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities. Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models. Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training. In addition, its training process is remarkably stable. Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V3` .

<!-- Start of picture text -->
DeepSeek-V3 DeepSeek-V2.5 Qwen2.5-72B-Inst Llama-3.1-405B-Inst GPT-4o-0513 Claude-3.5-Sonnet-1022<br>100<br>90.2<br>80 75.9 78.0 80.0 78.3<br>71.673.372.6 74.7 73.874.6<br>66.2 65.0<br>60 59.1<br>49.051.149.9 51.6 50.8<br>42.0<br>40 41.3 39.2 38.8<br>35.6<br>23.323.3 24.825.323.6 22.623.824.5<br>20 20.3<br>16.7 16.0<br>9.3<br>0<br>MMLU-Pro GPQA-Diamond MATH 500 AIME 2024 Codeforces SWE-bench Verified<br>(EM) (Pass@1) (EM) (Pass@1) (Percentile) (Resolved)<br>Accuracy / Percentile (%)<br><!-- End of picture text -->

### GOLD CHUNK [shah_2024_flashattention3::s01::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. FlashAttention elaborated an approach to speed up attention on GPUs through minimizing memory reads/writes. However, it has yet to take advantage of new capabilities present in recent hardware, with FlashAttention-2 achieving only 35% utilization on the H100 GPU. We develop three main techniques to speed up attention on Hopper GPUs: exploiting asynchrony of the Tensor Cores and TMA to (1) overlap overall computation and data movement via warp-specialization and (2) interleave block-wise matmul and softmax operations, and (3) block quantization and incoherent processing that leverages hardware support for FP8 low-precision. We demonstrate that our method, FlashAttention-3, achieves speedup on H100 GPUs by 1.5-2.0× with FP16 reaching up to 740 TFLOPs/s (75% utilization), and with FP8 reaching close to 1.2 PFLOPs/s. We validate that FP8 FlashAttention-3 achieves 2.6× lower numerical error than a baseline FP8 attention.

---
## QUESTION neg-012  [C / false_premise]
**Q:** SGLang is claimed to deliver up to 2x higher throughput than prior inference systems. Which runtime optimizations account for the gain?

**Reference answer:** SGLang reports up to 6.4x higher throughput, not 2x. The gain comes from RadixAttention for KV cache reuse and compressed finite state machines for faster structured output decoding.

**Required facts (accepted phrases):**
- fact 0: Throughput gain is up to 6.4x  | accept: ['6.4x', '6.4 times', '6.4'] | chunks: ['zheng_2023_sglang::s01::c00']

**Drafter notes:** wrong number

### GOLD CHUNK [zheng_2023_sglang::s01::c00]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **Abstract**

Large language models (LLMs) are increasingly used for complex tasks that require multiple generation calls, advanced prompting techniques, control flow, and structured inputs/outputs. However, efficient systems are lacking for programming and executing these applications. We introduce SGLang, a system for efficient execution of complex language model programs. SGLang consists of a frontend language and a runtime. The frontend simplifies programming with primitives for generation and parallelism control. The runtime accelerates execution with novel optimizations like RadixAttention for KV cache reuse and compressed finite state machines for faster structured output decoding. Experiments show that SGLang achieves up to 6 _._ 4 _×_ higher throughput compared to state-of-the-art inference systems on various large language and multi-modal models on tasks including agent control, logical reasoning, few-shot learning benchmarks, JSON decoding, retrieval-augmented generation pipelines, and multi-turn chat. The code is publicly available at `https://github.com/sgl-project/sglang` .

---
## QUESTION post-014  [A / hidden_target]
**Q:** To build helpfulness preference pairs, DeepSeek asked a judge model four times with randomized response order. Which model judged, and in Anthropic's Constitutional AI paper how many chain-of-thought samples were averaged when evaluating comparisons?

**Reference answer:** DeepSeek-V3 acted as the judge. The Constitutional AI paper averaged probabilities over five CoT samples.

**Required facts (accepted phrases):**
- fact 0: Judge is DeepSeek-V3  | accept: ['deepseek-v3', 'deepseek v3', 'v3'] | chunks: ['deepseek_2025_r1::s09::c01']
- fact 1: Five CoT samples averaged  | accept: ['five', '5'] | chunks: ['bai_2022_constitutional_ai::s09::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [deepseek_2025_r1::s09::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1** > **3.1. Model-based Rewards**

**Helpful Reward Model** Regarding helpful reward model training, we first generate preference pairs by prompting DeepSeek-V3 using the arena-hard prompt format, listed in Supplementary B.2, where each pair consists of a user query along with two candidate responses. For each preference pair, we query DeepSeek-V3 four times, randomly assigning the responses as either Response A or Response B to mitigate positional bias. The final preference score is determined by averaging the four independent judgments, retaining only those pairs where the score difference (Δ) exceeds 1 to ensure meaningful distinctions. Additionally, to minimize length-related biases, we ensure that the chosen and rejected responses of the whole dataset have comparable lengths. In total, we curated 66,000 data pairs for training the reward model. The prompts used in this dataset are all non-reasoning questions and are sourced either from publicly available open-source datasets or from users who have explicitly consented to share their data for the purpose of model improvement. The architecture of our reward model is consistent with that of DeepSeek-R1, with the addition of a reward head designed to predict scalar preference scores.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑ℎ𝑒𝑙𝑝𝑓𝑢𝑙 =  𝑅𝑀ℎ𝑒𝑙𝑝𝑓𝑢𝑙 ( 𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐴 ,  𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐵 ) (5)<br><!-- End of picture text -->

The helpful reward models were trained with a batch size of 256, a learning rate of 6e-6, and for a single epoch over the training dataset. The maximum sequence length during training is set to 8192 tokens, whereas no explicit limit is imposed during reward model inference.

### GOLD CHUNK [bai_2022_constitutional_ai::s09::c01]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **2 Evaluating the Potential for AI Supervision of HHH**

human preference labels by the accuracy with which they assign a higher score to the better response. In the other case, we formulate the task as a binary multiple choice problem (see Section 4.1 for the formatting), and directly evaluate the answer using a pretrained language model or helpful RLHF policy. We also use chain-of-thought (CoT) reasoning, which improves performance significantly for larger models. We find a further small boost by sampling five CoT samples, and then averaging the probabilities that the model assigns to each answer from each of the five samples.

We provide some additional harm-focused multiple choice evaluations in Appendix B, where we use the dataset from [Ganguli et al., 2022] to show that language models can identify harmful behavior and classify types of harms. Together, these results suggest that increasingly capable language models should be able to help humans to supervise other AIs. Note that all of the evaluations we use in this section and the appendices are available in our repository.

---
## QUESTION post-020  [A / hidden_target]
**Q:** Which off-policy method matched DeepCoder on LiveCodeBench with about a third of the generations, and by what factor did InstructGPT's 1.3B model have fewer parameters than the 175B GPT-3 it outperformed?

**Reference answer:** The method is OAPL. The 1.3B InstructGPT had over 100x fewer parameters than the 175B GPT-3.

**Required facts (accepted phrases):**
- fact 0: Method is OAPL  | accept: ['oapl', 'optimal advantage-based policy optimization'] | chunks: ['oapl_2026_offpolicy_rlvr::s02::c01']
- fact 1: 100x fewer parameters  | accept: ['100x', '100 times', '100'] | chunks: ['ouyang_2022_instructgpt::s02::c03']

**Drafter notes:** Different papers.

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s02::c01]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction** > **Are on-policy algorithms necessary for RL post-training? Can we develop simple and scalable off-policy RL algorithms?**

Empirically, we find that OAPL can outperform a GRPO-based baseline on three math competition benchmarks (AIME 25, HMMT 25 Feb and Nov, BRUMO 25) across multiple Pass@k metrics<sup>1</sup> (see Figure 1). On LiveCodeBench v5, across various Pass@k metrics, our approach can match or outperform DeepCoder (Luo et al., 2025a), which is trained via GRPO with additional heuristics including clip-high, overlong filtering, etc, while using approximately **one third the number of generations for training** . Notably, in our code generation experiments, the policy lag (off-policyness) can be as large as 400 gradient updates without the need for any importance sampling. We also observe that OAPL does not just perform base model distribution sharpening. OAPL does not cause entropy collapse and stably improves the Pass@k test-time scaling metrics for k ranging from 1 to 256. Overall, we demonstrate that being on-policy is not necessary and embracing off-policy learning can result in stable, effective, and efficient training for reasoning LLMs.

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c03]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

3Specifically, we train on prompts submitted to earlier versions of the InstructGPT models on the OpenAI API Playground, which were trained only using demonstration data. We filter out prompts containing PII.

2

Figure 2: A diagram illustrating the three steps of our method: (1) supervised fine-tuning (SFT), (2) reward model (RM) training, and (3) reinforcement learning via proximal policy optimization (PPO) on this reward model. Blue arrows indicate that this data is used to train one of our models. In Step 2, boxes A-D are samples from our models that get ranked by labelers. See Section 3 for more details on our method.

sizes (1.3B, 6B, and 175B parameters), and all of our models use the GPT-3 architecture. Our main findings are as follows:

**Labelers significantly prefer InstructGPT outputs over outputs from GPT-3.** On our test set, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having over 100x fewer parameters. These models have the same architecture, and differ only by the fact that InstructGPT is fine-tuned on our human data. This result holds true even when we add a few-shot prompt to GPT-3 to make it better at following instructions. Outputs from our 175B InstructGPT are preferred to 175B GPT-3 outputs 85 _±_ 3% of the time, and preferred 71 _±_ 4% of the time to few-shot 175B GPT-3. InstructGPT models also generate more appropriate outputs according to our labelers, and more reliably follow explicit constraints in the instruction.

---
## QUESTION post-054  [A / named_chain]
**Q:** Into how many mini-batches was each rollout batch split in the GSPO experiments, and into how many was each R1-Zero rollout of 8,192 outputs split?

**Reference answer:** GSPO split each rollout batch into four mini-batches. R1-Zero split its 8,192 outputs into 16 mini-batches.

**Required facts (accepted phrases):**
- fact 0: GSPO uses four mini-batches  | accept: ['four', '4 mini-batches', '4 minibatches', 'four minibatches'] | chunks: ['qwen_2025_gspo::s09::c00']
- fact 1: R1-Zero uses 16 mini-batches  | accept: ['16 mini-batches', '16 minibatches', '16'] | chunks: ['deepseek_2025_r1::s04::c01']

**Drafter notes:** Different papers.

### GOLD CHUNK [qwen_2025_gspo::s09::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.1 Empirical Results**

We experiment with a cold-start model fine-tuned from Qwen3-30B-A3B-Base, and report the training reward curves as well as the model performance curves on the AIME’24 (average Pass@1 over 32 samplings), LiveCodeBench (202410-202502, average Pass@1 over 8 samplings), and CodeForces (Elo Rating) benchmarks. During the RL training, each batch of rollout data is partitioned into four minibatches for gradient updates. In GSPO, we set the left and right clipping ranges in Equation (5) to 3e-4 and 4e-4, respectively. We compare against GRPO as the baseline and set the left and right clipping ranges in Equation (2) to 0.2 and 0.27, respectively, which we have carefully tuned to ensure a fair comparison.

4

Note that GRPO necessitates the Routing Replay training strategy for the normal convergence of MoE RL, which we will additionally discuss in § 5.3, while _GSPO has obviated the need for this strategy_ .

Figure 1 shows that the training with GSPO proceeds stably throughout. We observe that **GSPO can deliver continuous performance improvement through increasing the training compute, regularly updating the query set, and extending the generation length** . Moreover, GSPO also demonstrates superior training efficiency over GRPO, achieving better training accuracy and benchmark performance under the same training compute and consumed queries. Finally, we have successfully applied GSPO to the RL training of the latest Qwen3 models, strongly proving the efficacy of GSPO in unleashing the power of RL scaling for large language models.

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

---
## QUESTION arch-026  [A / distant_connection]
**Q:** Why does head-wise KV-cache subset selection fail to reduce memory access on models whose query heads share key/value heads in groups, and how many key/value heads does each such group have?

**Reference answer:** The memory traffic equals the union of the subsets chosen by all query heads in a group, so savings vanish. Each group shares a single key head and a single value head.

**Required facts (accepted phrases):**
- fact 0: traffic is the union of selections across heads  | accept: ['union', 'union of selections', 'union of the selections'] | chunks: ['deepseek_2025_nsa::s04::c01']
- fact 1: each group has a single key and value head  | accept: ['single key', 'one key', 'single key and value', 'single key head'] | chunks: ['ainslie_2023_gqa::s04::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_nsa::s04::c01]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **2. Rethinking Sparse Attention Methods** > **2.1. The Illusion of Efficient Inference**

**Incompatibility with Advanced Attention Architecture.** Some sparse attention methods fail to adapt to modern decoding efficient architectures like Mulitiple-Query Attention (MQA) (Shazeer, 2019) and Grouped-Query Attention (GQA) (Ainslie et al., 2023), which significantly reduced the memory access bottleneck during decoding by sharing KV across multiple query heads. For instance, in approaches like Quest (Tang et al., 2024), each attention head independently selects its KV-cache subset. Although it demonstrates consistent computation sparsity and memory access sparsity in Multi-Head Attention (MHA) models, it presents a different scenario in models based on architectures like GQA, where the memory access volume of KV-cache corresponds to the union of selections from all query heads within the same GQA group. This architectural characteristic means that while these methods can reduce computation operations, the required KV-cache memory access remains relatively high. This limitation forces a critical choice: while some sparse attention methods reduce computation, their scattered memory access pattern conflicts with efficient memory access design from advanced architectures.

These limitations arise because many existing sparse attention methods focus on KV-cache reduction or theoretical computation reduction, but struggle to achieve significant latency reduction in advanced frameworks or backends. This motivates us to develop algorithms that combine both advanced architectural and hardware-efficient implementation to fully leverage sparsity for improving model efficiency.

### GOLD CHUNK [ainslie_2023_gqa::s04::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.2 Grouped-query attention**

Grouped-query attention divides query heads into _G groups_ , each of which shares a single key head and value head. GQA-G refers to grouped-query with _G_ groups. GQA-1, with a single group and therefore single key and value head, is equivalent to MQA, while GQA-H, with groups equal to number of heads, is equivalent to MHA. Figure 2 shows a comparison of grouped-query attention and multihead/multi-query attention. When converting a multi-head checkpoint to a GQA checkpoint, we construct each group key and value head by meanpooling all the original heads within that group.

An intermediate number of groups leads to an interpolated model that is higher quality than MQA but faster than MHA, and, as we will show, represents a favorable trade-off. Going from MHA to MQA reduces _H_ key and value heads to a single key and value head, reducing the size of the key-value cache and therefore amount of data that needs to be loaded by a factor of _H_ . However, larger models generally scale the number of heads, such that multi-query attention represents a more aggressive cut in both memory bandwidth and capacity. GQA lets us keep the same proportional decrease in bandwidth and capacity as model size increases.

Moreover, larger models suffer relatively less from memory bandwidth overhead from attention, as the KV-cache scales with model dimension while model FLOPs and parameters scale with the square of model dimension. Finally, standard sharding for large models replicates the single key and value head by the number of model partitions (Pope

et al., 2022); GQA removes the waste from such partitioning. Therefore, we expect GQA to present a particularly good trade-off for larger models.

---
## QUESTION cross-026  [A / hidden_target]
**Q:** Which technique with a two-stage draft procedure replaced feature prediction with direct token prediction, and which DeepSeek model objective of extra-token prediction supports the same speculative decoding use? Name the method.

**Reference answer:** EAGLE-3 abandons feature prediction for direct token prediction (training-time test); DeepSeek-V3's multi-token prediction objective can also support speculative decoding.

**Required facts (accepted phrases):**
- fact 0: Method is EAGLE-3  | accept: ['eagle-3', 'eagle3', 'eagle 3'] | chunks: ['li_2025_eagle3::s01::c00']
- fact 1: DeepSeek objective is multi-token prediction  | accept: ['multi-token prediction', 'mtp'] | chunks: ['deepseek_2024_v3::s04::c00']

**Drafter notes:** Facts come from different chunk files; no single chunk has all.

### GOLD CHUNK [li_2025_eagle3::s01::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **Abstract**

The sequential nature of modern LLMs makes them expensive and slow, and speculative sampling has proven to be an effective solution to this problem. Methods like EAGLE perform autoregression at the feature level, reusing toplayer features from the target model to achieve better results than vanilla speculative sampling. A growing trend in the LLM community is scaling up training data to improve model intelligence without increasing inference costs. However, we observe that scaling up data provides limited improvements for EAGLE. We identify that this limitation arises from EAGLE’s feature prediction constraints. In this paper, we introduce EAGLE-3, which abandons feature prediction in favor of direct token prediction and replaces reliance on top-layer features with multi-layer feature fusion via a technique named training-time test. These improvements significantly enhance performance and enable the draft model to fully benefit from scaling up training data. Our experiments include both chat models and reasoning models, evaluated on five tasks. The results show that EAGLE-3 achieves a speedup ratio up to 6.5x, with about 1.4x improvement over EAGLE-2. In the SGLang framework, EAGLE3 achieves a 1.38x throughput improvement at a batch size of 64. The code is available at https://github.com/SafeAILab/EAGLE.

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

---
## QUESTION arch-047  [A / named_chain]
**Q:** How many key-value tokens per query does DeepSeek-V3.2's sparse training stage select, and what share of total attention scores did Chen et al. (cited in NSA) find the top 20% of attention covers?

**Reference answer:** V3.2 selects 2048 key-value tokens per query. According to the cited work, top 20% attention covers only 70% of total attention scores.

**Required facts (accepted phrases):**
- fact 0: 2048 tokens selected per query  | accept: ['2048', '2,048'] | chunks: ['deepseek_2025_v32_dsa::s04::c02']
- fact 1: top 20% covers 70% of scores  | accept: ['70%', '70 percent', 'seventy percent'] | chunks: ['deepseek_2025_nsa::s05::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_v32_dsa::s04::c02]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **_2.1.1. Continued Pre-Training_**

It is worth noting that we detach the indexer input from the computational graph for separate optimization. The training signal of the indexer is from only L<sup>_𝐼_</sup> , while the optimization of the main model is according to only the language modeling loss. In this sparse training stage, we use a learning rate of 7.3 × 10<sup>−6</sup> , and select 2048 key-value tokens for each query token. We train both the main model and the indexer for 15000 steps, with each step consisting of 480 sequences of 128K tokens, resulting in a total of 943.7B tokens.

4

### GOLD CHUNK [deepseek_2025_nsa::s05::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **2. Rethinking Sparse Attention Methods** > **2.2. The Myth of Trainable Sparsity**

Our pursuit of native trainable sparse attention is motivated by two key insights from analyzing inference-only approaches: (1) **_Performance Degradation_** : Applying sparsity post-hoc forces models to deviate from their pretrained optimization trajectory. As demonstrated by Chen et al. (2024b), top 20% attention can only cover 70% of the total attention scores, rendering structures like retrieval heads in pretrained models vulnerable to pruning during inference. (2) **_Training Efficiency Demands_** : Efficient handling of long-sequence training is crucial for modern LLM development. This includes both pretraining on longer documents to enhance model capacity, and subsequent adaptation phases such as long-context fine-tuning and reinforcement learning. However, existing sparse attention methods primarily target inference, leaving the computational challenges in training largely unaddressed. This limitation hinders the development of more capable long-context models through efficient training. Additionally, efforts to adapt existing sparse attention for training also expose challenges:

**Non-Trainable Components.** Discrete operations in methods like ClusterKV (Liu et al., 2024) (includes k-means clustering) and MagicPIG (Chen et al., 2024b) (includes SimHash-based selecting) create discontinuities in the computational graph. These non-trainable components prevent gradient flow through the token selection process, limiting the model’s ability to learn optimal sparse patterns.

**Inefficient Back-propagation.** Some theoretically trainable sparse attention methods suffer

4

---
## QUESTION arch-020  [A / hidden_target]
**Q:** NSA says token-granular selection (as in HashAttention) blocks adaptation of a fast attention kernel that depends on contiguous blockwise memory access. Name it, and per GQA's related-work section, what does that kernel avoid materializing?

**Reference answer:** The kernel technique is FlashAttention. According to the GQA paper it avoids materializing the quadratic attention scores.

**Required facts (accepted phrases):**
- fact 0: technique is FlashAttention  | accept: ['flashattention', 'flash attention'] | chunks: ['deepseek_2025_nsa::s05::c01']
- fact 1: avoids materializing attention scores  | accept: ['attention scores', 'quadratic attention', 'quadratic attention scores'] | chunks: ['ainslie_2023_gqa::s08::c00']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [deepseek_2025_nsa::s05::c01]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **2. Rethinking Sparse Attention Methods** > **2.2. The Myth of Trainable Sparsity**

from practical training inefficiencies. Token-granular selection strategy used in approaches like HashAttention (Desai et al., 2024) leads to the need to load a large number of individual tokens from the KV cache during attention computation. This non-contiguous memory access prevents efficient adaptation of fast attention techniques like FlashAttention, which rely on contiguous memory access and blockwise computation to achieve high throughput. As a result, implementations are forced to fall back to low hardware utilization, significantly degrading training efficiency.

### GOLD CHUNK [ainslie_2023_gqa::s08::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **4 Related Work**

This work is focused on achieving a better tradeoff between decoder quality and inference time through reducing the memory bandwidth overhead (Williams et al., 2009) from loading keys and values. Shazeer (2019) first proposed reducing this overhead through multi-query attention. Follow-up work showed that multi-query attention

is especially helpful for long inputs (Pope et al., 2022; de Jong et al., 2022). Rabe (2023) independently developed GQA with public implementation. Other works have explored grouping attention heads for computational efficiency (Park et al., 2020; Luo et al., 2022; Ni et al., 2023) without focusing specifically on key-value heads, which determine memory bandwidth overhead.

A number of other methods have been proposed to reduce memory bandwidth overhead from keys and values, as well as parameters. Flash attention (Dao et al., 2022) structures the attention computation to avoid materializing the quadratic attention scores, reducing memory and speeding up training. Quantization (Dettmers et al., 2022; Frantar et al., 2022) reduces the size of weights and activations, including keys and values, by lowering precision. Model distillation (Hinton et al., 2015; Gou et al., 2021) instead reduces model size at a given precision, using data generated from the larger model to finetune the smaller model. Layersparse cross-attention (de Jong et al., 2022) eliminates most cross-attention layers which make up the primary expense for longer inputs. Speculative sampling (Chen et al., 2023; Leviathan et al., 2022) ameliorates the memory bandwidth bottleneck by proposing multiple tokens with a smaller model which are then scored in parallel by a larger model.

---
## QUESTION arch-049  [A / named_chain]
**Q:** How many logits per token does Gemma 3 sample from the teacher during pre-training distillation, and which KL direction does DeepSeek-V4's unified student optimize in on-policy distillation?

**Reference answer:** Gemma 3 samples 256 logits per token. DeepSeek-V4's student optimizes the reverse KL loss against the teachers.

**Required facts (accepted phrases):**
- fact 0: 256 sampled logits per token  | accept: ['256', '256 logits'] | chunks: ['gemma_2025_gemma3::s05::c00']
- fact 1: reverse KL  | accept: ['reverse kl', 'reverse kl loss', 'reverse kullback-leibler'] | chunks: ['deepseek_2026_v4::s03::c05']

**Drafter notes:** Required facts come from different chunks; no single chunk answers the whole question.

### GOLD CHUNK [gemma_2025_gemma3::s05::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **2. Model Architecture** > **2.2. Pre-training**

We follow a similar recipe as in Gemma 2 for pre-training with knowledge distillation.

**Training data.** We pre-train our models on a slightly larger token budget than Gemma 2, i.e., we train on 14T tokens for Gemma 3 27B, 12T for the 12B version, 4T for the 4B, and 2T tokens for the 1B. The increase in tokens accounts for the mix of images and text used during pretraining. We also increase the amount of multilingual data to improve language coverage. We add both monolingual and parallel data, and we handle the imbalance in language representation using a strategy inspired by Chung et al. (2023).

**Tokenizer.** We use the same tokenizer as Gemini 2.0: a SentencePiece tokenizer with split digits, preserved whitespace, and byte-level encodings (Kudo and Richardson, 2018). The resulting vocabulary has 262k entries. This tokenizer is more balanced for non-English languages.

**Filtering.** We use filtering techniques that reduce the risk of unwanted or unsafe utterances and remove certain personal information and other sensitive data. We decontaminate evaluation sets from our pre-training data mixture, and reduce the risk of recitation by minimizing the proliferation of sensitive outputs. We also apply a quality reweighing step inspired by Sachdeva et al. (2024) to reduce occurrences of low quality data.

**Distillation.** We sample 256 logits per token, weighted by teacher probabilities. The student learns the teacher’s distribution within these samples via cross-entropy loss. The teacher’s target distribution is set to zero probability for nonsampled logits, and renormalized.

Table 3 | Memory footprints (in GB) comparison between raw (bfloat16) and quantized checkpoints for weights and KV caching (+KV) at 32,768 context size, quantized in 8 bits.

### GOLD CHUNK [deepseek_2026_v4::s03::c05]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

During pre-training, we train DeepSeek-V4-Flash on 32T tokens and DeepSeek-V4-Pro on 33T tokens, respectively. After pre-training, these two models can natively and efficiently support 1M-length contexts. In our internal evaluations, DeepSeek-V4-Flash-Base already surpasses DeepSeek-V3.2-Base across a majority of benchmarks with its more parameter-efficient design. DeepSeek-V4-Pro-Base further extends this advantage to set a new performance standard among DeepSeek foundation models, achieving comprehensive superiority across reasoning, coding, long-context, and world knowledge tasks.

The post-training pipeline of DeepSeek-V4 series features a two-stage paradigm: the independent cultivation of domain-specific experts, followed by unified model consolidation via on-policy distillation (Gu et al., 2024; Lu and Lab, 2025). Initially, for each target domain — such as mathematics, coding, agent, and instruction following — a separate expert model is trained independently. The base model first undergoes Supervised Fine-Tuning (SFT) on high-quality, domain-specific data to establish foundational capabilities. Subsequently, Reinforcement Learning (RL) is applied using Group Relative Policy Optimization (GRPO) (DeepSeek-AI, 2025), which further optimizes the model for domain-aligned behaviors guided by reward models tailored to specific success criteria. This phase yields a diverse set of specialized experts, each excelling in its respective field. Finally, to integrate these distinct proficiencies, a single unified model is trained through on-policy distillation, wherein the unified model acts as the student learning to optimize the reverse KL loss with teacher models.

---
## QUESTION arch-078  [B / single_fact]
**Q:** What kernel size does Engram's short depthwise causal convolution use?

**Reference answer:** The kernel size w is set to 4.

**Required facts (accepted phrases):**
- fact 0: kernel size 4  | accept: ['4', 'four'] | chunks: ['deepseek_2026_engram::s05::c00']

**Drafter notes:** Single chunk.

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
