# Chain verification shard 2 of 3 (37 questions)

---
## QUESTION chainI-007  [A / strong_chain]
**Q:** DeepSeek-V4 applies FP4 quantization-aware training to the MoE expert weights and to the QK path of one extra component that decides which context entries get picked. Which nonlinearity does that component use?

**Reference answer:** The lightning indexer uses ReLU.

**Bridge entity (unnamed in the question):** lightning indexer  aliases: ['indexer']

**Required facts (accepted phrases):**
- fact 0: The component is the lightning indexer | accept: ['lightning indexer', 'indexer'] | chunks: ['deepseek_2026_v4::s03::c03']
- fact 1: ReLU activation | accept: ['relu', 'rectified linear'] | chunks: ['deepseek_2025_v32_dsa::s03::c00']

### GOLD CHUNK [deepseek_2026_v4::s03::c03]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

To enable efficient training and inference for DeepSeek-V4 series as well as productive development, we introduce several infrastructure optimizations. First, we design and implement a single fused kernel for MoE modules that fully overlaps computation, communication, and memory access. Second, we employ TileLang (Wang et al., 2026), a Domain-Specific Language (DSL) to balance development productivity and runtime efficiency. Third, we provide efficient batch-invariant and deterministic kernel libraries to ensure bitwise reproducibility across training and inference. Fourth, for the training framework, we extend the autograd framework with tensor-level checkpointing for fine-grained recomputation control; and we enhance training efficiency with a hybrid ZeRO strategy for the Muon optimizer, cost-effective _m_ HC implementations via recomputation and fused kernels, and two-stage contextual parallelism to manage compressed attention. Fifth, for the inference framework, we design a heterogeneous KV cache structure with on-disk storage strategies to enable efficient shared-prefix reuse. In addition, during the post-training stage, we incorporate FP4 quantization-aware training for MoE expert weights and the indexer QK path to reduce memory and computation.

4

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
## QUESTION chainH-002  [A / strong_chain]
**Q:** ProLong's short-context check includes a grade-school math task where Llama-3-8B scores 44.7. A 2026 DeepSeek paper reports a gain on that same task. By how many points?

**Reference answer:** The benchmark is GSM8K. The Engram 27B model improves by 2.2 points over the MoE-27B baseline.

**Bridge entity (unnamed in the question):** GSM8K  aliases: ['gsm8k']

**Required facts (accepted phrases):**
- fact 0: Bridge is GSM8K | accept: ['gsm8k', 'gsm-8k'] | chunks: ['gao_2024_prolong::s08::c00', 'deepseek_2026_engram::s02::c03']
- fact 1: Gain of 2.2 points | accept: ['2.2', '2.2 points'] | chunks: ['deepseek_2026_engram::s02::c03']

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

### GOLD CHUNK [deepseek_2026_engram::s02::c03]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **1. Introduction**

To quantify the synergy between these two primitives, we formulate the _Sparsity Allocation_ problem: given a fixed total parameter budget, how should capacity be distributed between MoE experts and Engram memory? Our experiments uncover a distinct U-shaped scaling law, revealing that even simple lookup mechanisms, when treated as a first-class modeling primitive, act as essential complements to neural computation. Guided by this allocation law, we scale Engram to a 27B-parameter model. Compared to a strictly iso-parameter and isoFLOPs MoE-27B baseline, Engram-27B achieves superior efficiency across diverse domains. Crucially, the gains are not limited to knowledge-intensive tasks (e.g., MMLU: +3.4; CMMLU: +4.0; MMLU-Pro: +1.8), where memory capacity is intuitively beneficial; we observe even more significant improvements in general reasoning (e.g., BBH: +5.0; ARC-Challenge: +3.7; DROP: +3.3) and code/math domains (e.g., HumanEval: +3.0; MATH: +2.4; GSM8K: +2.2).

Mechanistic analysis via LogitLens (nostalgebraist, 2020) and CKA (Hendrycks et al., 2021a) reveals the source of these gains: Engram relieves the backbone from reconstructing static knowledge in early layers, thereby increasing effective depth available for complex reasoning. Furthermore, by delegating local dependencies to lookups, Engram frees up attention capacity to focus on global context, enabling exceptional performance in long-context scenarios—substantially outperforming baselines on LongPPL (Fang et al.) and RULER (Hsieh et al.) (e.g., Multi-Query NIAH: 97.0 vs. 84.2; Variable Tracking: 89.0 vs. 77.0).

Finally, we establish infrastructure-aware efficiency as a first-class principle. Unlike MoE’s dynamic routing, Engram employs deterministic IDs to enable runtime prefetching, overlapping

2

---
## QUESTION chainH-014  [A / strong_chain]
**Q:** YaRN says one open 7B model already shipped with an inference-time NTK trick. What AIME score is reported starting from a larger sibling of that family?

**Reference answer:** The family is Qwen. DAPO reaches 50 points on AIME 2024 from Qwen2.5-32B.

**Bridge entity (unnamed in the question):** Qwen  aliases: ['Qwen2.5', 'Qwen 7B']

**Required facts (accepted phrases):**
- fact 0: Bridge is Qwen | accept: ['qwen', 'qwen2.5', 'qwen 7b'] | chunks: ['peng_2023_yarn::s01::c01', 'yu_2025_dapo::s01::c00']
- fact 1: 50 points | accept: ['50', '50 points'] | chunks: ['yu_2025_dapo::s01::c00']

### GOLD CHUNK [peng_2023_yarn::s01::c01]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 1 INTRODUCTION

Some works have been done to overcome such limitation. (Chen et al., 2023) and concurrently (kaiokendev, 2023) proposed to extend the context length by slightly modifying RoPE via Position Interpolation (PI) and fine-tuning on a small amount of data. As an alternative, (bloc97, 2023a) proposed the "NTK-aware" interpolation by taking the loss of high frequency into account. Since then, two improvements of the "NTK-aware" interpolation have been proposed, with different emphasis:

- the "Dynamic NTK" interpolation method (emozilla, 2023) for pre-trained models without fine-tuning.

- the "NTK-by-parts" interpolation method (bloc97, 2023b) which performs the best when fine-tuned on a small amount of longer-context data.

> †Correspondence: {bloc,emozilla}@nousresearch.com

1

The "NTK-aware" interpolation and the "Dynamic NTK" interpolation have already seen their presence in the open-source models such as Code Llama (Rozière et al., 2023) (using "NTK-aware" interpolation) and Qwen 7B (qwe) (using "Dynamic NTK").

In this paper, in addition to making a complete account of the previous unpublished works on the "NTK-aware", the "Dynamic NTK" and the "NTK-by-parts" interpolations, we present YaRN (Yet another RoPE extensioN method), an improved method to efficiently extend the context window of models trained with Rotary Position Embeddings (RoPE) including the LLaMA (Touvron et al., 2023a), the GPT-NeoX (Black et al., 2022), and the PaLM (Chowdhery et al., 2022) families of models.

The relationship between different methods and how they evolve into YaRN can be summarized into the following diagram:

Figure 1: An outline of the relationship between different interpolation methods.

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
## QUESTION chainE-008  [A / strong_chain]
**Q:** A reasoning model's authors released smaller public models by transferring the big model's behaviour to them, rather than running RL on each. Gemma 3 uses the same family of technique in pre-training. Name the technique, and say how many entries per token Gemma 3 draws from the teacher.

**Reference answer:** The technique is (knowledge) distillation. Gemma 3 samples 256 logits per token from the teacher.

**Bridge entity (unnamed in the question):** distillation  aliases: ['knowledge distillation', 'distilled']

**Required facts (accepted phrases):**
- fact 0: Bridge: distillation | accept: ['distillation', 'distilled', 'distill'] | chunks: ['deepseek_2025_r1::s02::c02', 'gemma_2025_gemma3::s05::c00']
- fact 1: 256 entries | accept: ['256', '256 samples', '256 entries'] | chunks: ['gemma_2025_gemma3::s05::c00']

### GOLD CHUNK [deepseek_2025_r1::s02::c02]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

Although DeepSeek-R1-Zero demonstrates excellent reasoning capabilities, it faces challenges such as poor readability and language mixing, occasionally combining English and Chinese within a single chain-of-thought response. Furthermore, the rule-based RL training stage of DeepSeek-R1-Zero is narrowly focused on reasoning tasks, resulting in limited performance in broader areas such as writing and open-domain question answering. To address these challenges, we introduce DeepSeek-R1, a model trained through a multi-stage learning framework that integrates rejection sampling, reinforcement learning, and supervised finetuning, detailed in Section 3. This training pipeline enables DeepSeek-R1 to inherit the reasoning capabilities of its predecessor, DeepSeek-R1-Zero, while aligning model behavior with human preferences through additional non-reasoning data.

To enable broader access to powerful AI at a lower energy cost, we have distilled several smaller models and made them publicly available. These distilled models exhibit strong reasoning capabilities, surpassing the performance of their original instruction-tuned counterparts. We believe that these instruction-tuned versions will also significantly contribute to the research community by providing a valuable resource for understanding the mechanisms underlying long chain-of-thought (CoT) reasoning models and for fostering the development of more powerful reasoning models. We release DeepSeek-R1 series models to the public at `https://huggingface.co/deepseek-ai` .

### GOLD CHUNK [gemma_2025_gemma3::s05::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **2. Model Architecture** > **2.2. Pre-training**

We follow a similar recipe as in Gemma 2 for pre-training with knowledge distillation.

**Training data.** We pre-train our models on a slightly larger token budget than Gemma 2, i.e., we train on 14T tokens for Gemma 3 27B, 12T for the 12B version, 4T for the 4B, and 2T tokens for the 1B. The increase in tokens accounts for the mix of images and text used during pretraining. We also increase the amount of multilingual data to improve language coverage. We add both monolingual and parallel data, and we handle the imbalance in language representation using a strategy inspired by Chung et al. (2023).

**Tokenizer.** We use the same tokenizer as Gemini 2.0: a SentencePiece tokenizer with split digits, preserved whitespace, and byte-level encodings (Kudo and Richardson, 2018). The resulting vocabulary has 262k entries. This tokenizer is more balanced for non-English languages.

**Filtering.** We use filtering techniques that reduce the risk of unwanted or unsafe utterances and remove certain personal information and other sensitive data. We decontaminate evaluation sets from our pre-training data mixture, and reduce the risk of recitation by minimizing the proliferation of sensitive outputs. We also apply a quality reweighing step inspired by Sachdeva et al. (2024) to reduce occurrences of low quality data.

**Distillation.** We sample 256 logits per token, weighted by teacher probabilities. The student learns the teacher’s distribution within these samples via cross-entropy loss. The teacher’s target distribution is set to zero probability for nonsampled logits, and renormalized.

Table 3 | Memory footprints (in GB) comparison between raw (bfloat16) and quantized checkpoints for weights and KV caching (+KV) at 32,768 context size, quantized in 8 bits.

---
## QUESTION chainG-009  [A / strong_chain]
**Q:** A speculative-decoding paper motivates itself with models that deliberate at length, and it speeds up a distilled 8B variant of an open one. For that model's predecessor, how large was the group of sampled answers?

**Reference answer:** The model is DeepSeek-R1; its RL-only precursor R1-Zero sampled 16 outputs per question.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['deepseek-r1', 'deepseek r1']

**Required facts (accepted phrases):**
- fact 0: identifies the model as DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'r1'] | chunks: ['li_2025_eagle3::s02::c00', 'deepseek_2025_r1::s04::c01']
- fact 1: 16 outputs per question | accept: ['16 outputs', '16 responses', '16 samples', 'group of 16', 'sample 16', '16'] | chunks: ['deepseek_2025_r1::s04::c01']

### GOLD CHUNK [li_2025_eagle3::s02::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Modern Large Language Models (LLMs) are being applied to more domains, with their improved capabilities driven by scaling model parameters—some LLMs now exceed hundreds of billions of parameters. In autoregressive generation, each token requires accessing all model parameters, making LLM inference slow and costly.

Recently, test-time scaling up has gained significant attention. Models like ChatGPT o1 and

<!-- Start of picture text -->
4.4<br>4.2<br>4.0<br>EAGLE-2<br>3.8<br>EAGLE-3<br>3.6<br>3.4<br>3.2<br>1 2 4 8<br>6.0<br>5.5<br>EAGLE-2<br>5.0<br>EAGLE-3<br>4.5<br>4.0<br>1 2 4 8<br>Speedup<br>Accept length<br><!-- End of picture text -->

Figure 1: Scaling law evaluated on the MT-bench using LLaMA-Instruct 3.1 8B as the target model, with the x-axis representing the data scale relative to ShareGPT. The new architectural designs in EAGLE-3 enable an increasing scaling curve, which was never observed in the previous works.

DeepSeek-R1 (Guo et al., 2025) engage in deliberate reasoning before responding, pushing the boundaries of LLM capabilities at the cost of longer inference time. However, these models often require lengthy reasoning processes, making them extremely costly, while the increased response time severely impacts user satisfaction. These reasoning models significantly increase the proportion of inference costs in the overall LLM pipeline, driving researchers to explore cheaper and faster inference optimization methods.

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

---
## QUESTION chainG-011  [A / strong_chain]
**Q:** A paper on accelerating decoding gives a distilled 8B version of an open reasoning model as a test target. For the RL stage of that model's predecessor, its creators chose not to use learned scorers for reasoning problems. What was their stated worry?

**Reference answer:** DeepSeek-R1 avoided outcome and process neural reward models because they are susceptible to reward hacking in large-scale RL, and retraining them costs compute and complicates the pipeline.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['deepseek-r1', 'deepseek r1']

**Required facts (accepted phrases):**
- fact 0: identifies the model as DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'r1'] | chunks: ['deepseek_2025_r1::s06::c01']
- fact 1: reward hacking | accept: ['reward hacking', 'reward hackings'] | chunks: ['deepseek_2025_r1::s06::c01']

### GOLD CHUNK [li_2025_eagle3::s02::c01]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Speculative sampling methods can reduce LLM latency by partially parallelizing the generation process. These methods rapidly generate draft tokens and then verify them in parallel. This allows multiple tokens to be produced in a single forward pass, significantly reducing inference latency. In vanilla speculative sampling, the draft model is a separate, smaller LLM, typically a lower-parameter version from the same series as the target model. This

<!-- Start of picture text -->
Vanilla Speculative sampling Medusa HASS EAGLE EAGLE-2 EAGLE-3<br>5.6x<br>5.0x<br>5 4.4x<br>4.1x 4.1x<br>4 3.1x 3.6x 3.2x 3.4x<br>3 2.8x<br>1.9x  2.1x<br>2<br>1.0x 1.0x 1.0x 1.0x<br>1<br>0<br>Vicuna 13B LLaMA-Instruct 3.1 8B LLaMA-Instruct 3.3 70B DeepSeek R1 LLaMA 8B<br>Speedup<br><!-- End of picture text -->

Figure 2: Speedup ratios of different methods at temperature=0. For the standard speculative sampling, Vicuna-13B uses Vicuna-68M as the draft model. In Table 1, we present comparisons with additional methods, but this figure only showcases a subset. Chat model’s evaluation dataset is MT-bench, and the reasoning model’s evaluation dataset is GSM8K. DeepSeek R1 LLaMA 8B refers to DeepSeek-R1-Distill-LLaMA 8B.

### GOLD CHUNK [deepseek_2025_r1::s06::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.2. Reward Design**

responses against a suite of predefined test cases, thereby generating objective feedback on correctness.

**Format rewards** complement the accuracy reward model by enforcing specific formatting requirements. In particular, the model is incentivized to encapsulate its reasoning process within designated tags, specifically ‘ `<think>` ’ and ‘ `</think>` ’. This ensures that the model’s thought process is explicitly delineated, enhancing interpretability and facilitating subsequent analysis.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑 rule =  𝑅𝑒𝑤𝑎𝑟𝑑 acc +  𝑅𝑒𝑤𝑎𝑟𝑑 format (4)<br><!-- End of picture text -->

The accuracy, reward and format reward are combined with the same weight. Notably, we abstain from applying neural reward models—whether outcome-based or process-based—to reasoning tasks. This decision is predicated on our observation that neural reward models are susceptible to reward hacking during large-scale reinforcement learning. Moreover, retraining such models necessitates substantial computational resources and introduces additional complexity into the training pipeline, thereby complicating the overall optimization process.

---
## QUESTION chainG-019  [A / strong_chain]
**Q:** A decoding-acceleration paper evaluates a distilled version of an open reasoning model. During its RL-only precursor's training, which common reflective word became suddenly much more frequent at an 'aha moment'?

**Reference answer:** DeepSeek-R1-Zero showed a sudden increase in the word 'wait' during reflections.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['deepseek-r1', 'deepseek r1']

**Required facts (accepted phrases):**
- fact 0: identifies the model as DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'r1'] | chunks: ['deepseek_2025_r1::s07::c02']
- fact 1: the word wait | accept: ['wait', 'waits'] | chunks: ['deepseek_2025_r1::s07::c02']

### GOLD CHUNK [li_2025_eagle3::s02::c01]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Speculative sampling methods can reduce LLM latency by partially parallelizing the generation process. These methods rapidly generate draft tokens and then verify them in parallel. This allows multiple tokens to be produced in a single forward pass, significantly reducing inference latency. In vanilla speculative sampling, the draft model is a separate, smaller LLM, typically a lower-parameter version from the same series as the target model. This

<!-- Start of picture text -->
Vanilla Speculative sampling Medusa HASS EAGLE EAGLE-2 EAGLE-3<br>5.6x<br>5.0x<br>5 4.4x<br>4.1x 4.1x<br>4 3.1x 3.6x 3.2x 3.4x<br>3 2.8x<br>1.9x  2.1x<br>2<br>1.0x 1.0x 1.0x 1.0x<br>1<br>0<br>Vicuna 13B LLaMA-Instruct 3.1 8B LLaMA-Instruct 3.3 70B DeepSeek R1 LLaMA 8B<br>Speedup<br><!-- End of picture text -->

Figure 2: Speedup ratios of different methods at temperature=0. For the standard speculative sampling, Vicuna-13B uses Vicuna-68M as the draft model. In Table 1, we present comparisons with additional methods, but this figure only showcases a subset. Chat model’s evaluation dataset is MT-bench, and the reasoning model’s evaluation dataset is GSM8K. DeepSeek R1 LLaMA 8B refers to DeepSeek-R1-Distill-LLaMA 8B.

### GOLD CHUNK [deepseek_2025_r1::s07::c02]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.3. Incentivize Reasoning Capability in LLMs**

As shown in Figure 1(b), DeepSeek-R1-Zero exhibits a steady increase in thinking time throughout training, driven solely by intrinsic adaptation rather than external modifications. Leveraging long CoT, the model progressively refines its reasoning, generating hundreds to thousands of tokens to explore and improve its problem-solving strategies.

The increase in thinking time fosters the autonomous development of sophisticated behaviors. Specifically, DeepSeek-R1-Zero increasingly exhibits advanced reasoning strategies such as reflective reasoning and systematic exploration of alternative solutions (see Figure 9(a) in Supplementary C.2 for details), significantly boosting its performance on verifiable tasks like math and coding. Notably, during training, DeepSeek-R1-Zero exhibits an “aha moment” (Table 2), characterized by a sudden increase in the use of the word “wait” during reflections (see Figure 9(b) in Supplementary C.2 for details). This moment marks a distinct change in reasoning patterns and clearly shows the self-evolution process of DeepSeek-R1-Zero.

The self-evolution of DeepSeek-R1-Zero underscores the power and beauty of RL: rather than explicitly teaching the model how to solve a problem, we simply provide it with the right incentives, and it autonomously develops advanced problem-solving strategies. This serves as a reminder of the potential of RL to unlock higher levels of capabilities in LLMs, paving the way for more autonomous and adaptive models in the future.

5

---
## QUESTION chainE-006  [A / strong_chain]
**Q:** A 671B MoE report says it learned from a teacher series. What kind of data did the first stage of that teacher's final recipe begin with?

**Reference answer:** The teacher is DeepSeek-R1. Its pipeline started from thousands of cold-start conversational thinking examples.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['R1']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'deepseekr1', 'r1 series', 'r1-zero', 'r1'] | chunks: ['deepseek_2024_v3::s06::c00']
- fact 1: cold-start data | accept: ['cold-start', 'cold start', 'coldstart'] | chunks: ['deepseek_2025_r1::s08::c00']

### GOLD CHUNK [deepseek_2024_v3::s06::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Post-Training: Knowledge Distillation from DeepSeek-R1**

- We introduce an innovative methodology to distill reasoning capabilities from the longChain-of-Thought (CoT) model, specifically from one of the DeepSeek R1 series models, into standard LLMs, particularly DeepSeek-V3. Our pipeline elegantly incorporates the

5

verification and reflection patterns of R1 into DeepSeek-V3 and notably improves its reasoning performance. Meanwhile, we also maintain control over the output style and length of DeepSeek-V3.

### GOLD CHUNK [deepseek_2025_r1::s08::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1**

Although DeepSeek-R1-Zero exhibits strong reasoning capabilities, it faces several issues. DeepSeek-R1-Zero struggles with challenges like poor readability, and language mixing, as DeepSeek-V3-Base is trained on multiple languages, especially English and Chinese. To address these issues, we develop DeepSeek-R1, whose pipeline is illustrated in Figure 2.

In the initial stage, we collect thousands of cold-start data that exhibits a conversational, human-aligned thinking process. RL training is then applied to improve the model performance with the conversational thinking process and language consistency. Subsequently, we apply rejection sampling and SFT once more. This stage incorporates both reasoning and nonreasoning datasets into the SFT process, enabling the model to not only excel in reasoning tasks but also demonstrate advanced writing capabilities. To further align the model with human preferences, we implement a secondary RL stage designed to enhance the model’s helpfulness and harmlessness while simultaneously refining its reasoning capabilities.

The remainder of this section details the key components of this pipeline: Section 3.1 introduces the Reward Model utilized in our RL stages, and Section 3.2 elaborates on the specific training methodologies and implementation details. Data we used in this stage is detailed in Supplementary B.3.

---
## QUESTION chainH-010  [A / strong_chain]
**Q:** ProLong cites a 2022 paper when explaining the stage that turns a base LM into a chat model, and evaluates all ablations after it. Which stages come after it in that paper?

**Reference answer:** The stage is supervised fine-tuning (SFT). In InstructGPT it is followed by reward model training and RL with PPO against that reward model.

**Bridge entity (unnamed in the question):** SFT  aliases: ['supervised fine-tuning']

**Required facts (accepted phrases):**
- fact 0: Bridge is SFT | accept: ['sft', 'supervised fine-tuning'] | chunks: ['gao_2024_prolong::s07::c00', 'ouyang_2022_instructgpt::s02::c03']
- fact 1: Reward model training | accept: ['reward model', 'rm'] | chunks: ['ouyang_2022_instructgpt::s02::c03']
- fact 2: RL with PPO | accept: ['ppo', 'proximal policy'] | chunks: ['ouyang_2022_instructgpt::s02::c03']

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
## QUESTION chainG-007  [A / strong_chain]
**Q:** An off-policy RL paper uses a particular engine as its example for generating rollouts. Its authors point out two unusual properties of the state kept per sequence. What are they?

**Reference answer:** In vLLM's analysis, the KV cache grows and shrinks dynamically as tokens are generated, and its lifetime and length are not known in advance.

**Bridge entity (unnamed in the question):** vLLM  aliases: ['vllm']

**Required facts (accepted phrases):**
- fact 0: identifies the serving engine as vLLM | accept: ['vllm', 'vllm engine'] | chunks: ['oapl_2026_offpolicy_rlvr::s01::c00', 'kwon_2023_pagedattention::s02::c02']
- fact 1: grows and shrinks dynamically | accept: ['grows and shrinks', 'grow and shrink', 'dynamically'] | chunks: ['kwon_2023_pagedattention::s02::c02']
- fact 2: length unknown a priori | accept: ['not known', 'unknown', 'a priori'] | chunks: ['kwon_2023_pagedattention::s02::c02']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s01::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction**

End-to-end optimization of Large Language Models (LLMs) via Reinforcement Learning (RL) unlocks LLMs’ reasoning capabilities. DeepSeek-R1 (Guo et al., 2025) is one representative work demonstrating that reasoning capabilities emerge naturally via large-scale RL optimization. Since DeepSeek-R1, the literature has mainly focused on improving the training stability of Group Relative Policy Optimization (Shao et al., 2024) (GRPO) – the RL method that powers the post-training of DeepSeek-R1.

A central reason training stability is hard to achieve in practice is that modern RL post-training infrastructures are often not truly on-policy. In particular, the trainer (e.g. a HuggingFace model (Wolf et al., 2020)) and the inference engine (e.g. a vLLM model (Kwon et al., 2023)) may produce different log-probabilities for the same sequence, even when both models have the same weights. This mismatch can arise because of differences between the trainer and inference engine kernel implementations (Yao et al., 2025; Liu et al., 2025b; Team et al., 2025b), or because of asynchronous training pipelines, where the inference engine may contain an older version of the trainer’s weights (Fu et al., 2025).

This discrepancy in log-probabilities makes practical policy-gradient training effectively **off-policy** : the data used to optimize the current policy is not generated by that policy. In contrast, classic policy gradient methods (e.g., REINFORCE (Williams, 1992)) from which modern policy optimization methods like GRPO and its predecessor PPO (Schulman et al., 2017) are derived, work under the assumption that sampling is **on-policy** : the data is generated from the current policy to be optimized.

### GOLD CHUNK [kwon_2023_pagedattention::s02::c02]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

<!-- Start of picture text -->
Token states Reservation Internal frag. External frag.& Others<br>100 8.9<br>80 41.6 36.6<br>60 57.3<br>13.6 25.2 96.3<br>40 17.9<br>13.3<br>20 38.2<br>20.4 26.8<br>0<br>Orca Orca Orca vLLM<br>(Max) (Pow2) (Oracle)<br>KV cache usage (%)<br><!-- End of picture text -->

**Figure 2.** Average percentage of memory wastes in different LLM serving systems during the experiment in §6.2.

percentage of memory is used for other data, including activations – the ephemeral tensors created when evaluating the LLM. Since the model weights are constant and the activations only occupy a small fraction of the GPU memory, the way the KV cache is managed is critical in determining the maximum batch size. When managed inefficiently, the KV cache memory can significantly limit the batch size and consequently the throughput of the LLM, as illustrated in Fig. 1 (right).

In this paper, we observe that existing LLM serving systems [31, 60] fall short of managing the KV cache memory efficiently. This is mainly because they store the KV cache of a request in contiguous memory space, as most deep learning frameworks [33, 39] require tensors to be stored in contiguous memory. However, unlike the tensors in the traditional deep learning workloads, the KV cache has unique characteristics: it dynamically grows and shrinks over time as the model generates new tokens, and its lifetime and length are not known a priori. These characteristics make the existing systems’ approach significantly inefficient in two ways:

---
## QUESTION chainE-015  [A / strong_chain]
**Q:** InstructGPT saw an alignment-tax regression on a French-to-English task from a yearly machine-translation shared-task series. Name the series, and give the original Transformer's BLEU on that series' 2014 English-to-German task.

**Reference answer:** The series is WMT. The original Transformer scored 28.4 BLEU on WMT 2014 English-to-German (and 41.8 on English-to-French).

**Bridge entity (unnamed in the question):** WMT  aliases: ['WMT 2014']

**Required facts (accepted phrases):**
- fact 0: Bridge: WMT | accept: ['wmt', 'wmt 2014', 'wmt14'] | chunks: ['ouyang_2022_instructgpt::s02::c04', 'vaswani_2017_transformer::s02::c00']
- fact 1: 28.4 BLEU | accept: ['28.4', '28.4 bleu', '28.40'] | chunks: ['vaswani_2017_transformer::s02::c00']

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c04]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

**InstructGPT models show improvements in truthfulness over GPT-3.** On the TruthfulQA benchmark, InstructGPT generates truthful and informative answers about twice as often as GPT-3. Our results are equally strong on the subset of questions that were not adversarially selected against GPT-3. On “closed-domain” tasks from our API prompt distribution, where the output should not contain information that is not present in the input (e.g. summarization and closed-domain QA), InstructGPT models make up information not present in the input about half as often as GPT-3 (a 21% vs. 41% hallucination rate, respectively).

**InstructGPT shows small improvements in toxicity over GPT-3, but not bias.** To measure toxicity, we use the RealToxicityPrompts dataset (Gehman et al., 2020) and conduct both automatic and human evaluations. InstructGPT models generate about 25% fewer toxic outputs than GPT-3 when prompted to be respectful. InstructGPT does not significantly improve over GPT-3 on the Winogender (Rudinger et al., 2018) and CrowSPairs (Nangia et al., 2020) datasets.

**We can minimize performance regressions on public NLP datasets by modifying our RLHF fine-tuning procedure.** During RLHF fine-tuning, we observe performance regressions compared to GPT-3 on certain public NLP datasets, notably SQuAD (Rajpurkar et al., 2018), DROP (Dua et al., 2019), HellaSwag (Zellers et al., 2019), and WMT 2015 French to English translation (Bojar et al., 2015). This is an example of an “alignment tax” since our alignment procedure comes at the cost of

3

### GOLD CHUNK [vaswani_2017_transformer::s02::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **Abstract**

The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. Our model achieves 28.4 BLEU on the WMT 2014 Englishto-German translation task, improving over the existing best results, including ensembles, by over 2 BLEU. On the WMT 2014 English-to-French translation task, our model establishes a new single-model state-of-the-art BLEU score of 41.8 after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models from the literature. We show that the Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data.

---
## QUESTION chainE-001  [A / strong_chain]
**Q:** A model's RL-only precursor was trained straight on a pretrained base with only a thinking-then-answer template, and its AIME 2024 pass@1 rose from 15.6% to 77.9%. A later chat model absorbed two behaviours from that lineage's flagship series. Name the series and the two behaviours.

**Reference answer:** The series is DeepSeek-R1 (its precursor is R1-Zero). DeepSeek-V3 distilled R1's long-CoT reasoning, incorporating its verification and reflection patterns.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['R1', 'DeepSeek-R1-Zero']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'deepseekr1', 'r1 series', 'r1-zero'] | chunks: ['deepseek_2025_r1::s07::c00']
- fact 1: verification pattern | accept: ['verification', 'verify', 'verifying'] | chunks: ['deepseek_2024_v3::s06::c00']
- fact 2: reflection pattern | accept: ['reflection', 'reflect', 'reflective'] | chunks: ['deepseek_2024_v3::s06::c00']

### GOLD CHUNK [deepseek_2025_r1::s07::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.3. Incentivize Reasoning Capability in LLMs**

Specifically, we apply the RL technique on the DeepSeek-V3 base to train DeepSeek-R1-Zero. During training, we design a straightforward template, to require DeepSeek-R1-Zero to first produce a reasoning process, followed by the final answer. We intentionally limit our constraints to this structural format, avoiding any content-specific biases to ensure that we can accurately observe the model’s natural progression during the RL process.

Figure 1(a) depicts the performance trajectory of DeepSeek-R1-Zero on the AIME 2024 benchmark throughout the RL training process, where the average pass@1 score on AIME 2024 shows a significant increase, jumping from an initial 15.6% to 77.9%. In addition, by leveraging the self-consistency decoding (Wang et al., 2023c), the model’s performance can be

4

Table 2 | An interesting “aha moment” of an intermediate version of DeepSeek-R1-Zero. The model learns to rethink using an anthropomorphic tone. This is also an aha moment for us, allowing us to witness the power and beauty of reinforcement learning.

Question: If _𝑎>_ 1, then the sum of the real solutions of ~~<u>√</u>~~ _𝑎_ −<sup>~~<u>√</u>~~</sup> _𝑎_ + _𝑥_ = _𝑥_ is equal to

### GOLD CHUNK [deepseek_2024_v3::s06::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Post-Training: Knowledge Distillation from DeepSeek-R1**

- We introduce an innovative methodology to distill reasoning capabilities from the longChain-of-Thought (CoT) model, specifically from one of the DeepSeek R1 series models, into standard LLMs, particularly DeepSeek-V3. Our pipeline elegantly incorporates the

5

verification and reflection patterns of R1 into DeepSeek-V3 and notably improves its reasoning performance. Meanwhile, we also maintain control over the output style and length of DeepSeek-V3.

---
## QUESTION chainI-012  [A / strong_chain]
**Q:** A DeepSeek long-context architecture runs three pathways in parallel, one for local context. In Gemma 3's ablation on the local-to-global layer ratio, what happened to validation perplexity even at 7 local layers per global?

**Reference answer:** The impact on perplexity was minimal, even at 7-to-1.

**Bridge entity (unnamed in the question):** sliding window attention  aliases: ['sliding window', 'sliding attention']

**Required facts (accepted phrases):**
- fact 0: Local mechanism is sliding window | accept: ['sliding window', 'sliding attention'] | chunks: ['deepseek_2025_nsa::s02::c02', 'gemma_2025_gemma3::s03::c00']
- fact 1: Impact on perplexity was minimal | accept: ['minimal', 'negligible', 'small'] | chunks: ['gemma_2025_gemma3::s13::c01']

### GOLD CHUNK [deepseek_2025_nsa::s02::c02]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

To address these limitations, the deployment of effective sparse attention must tackle two key challenges: (1) **_Hardware-aligned inference speedup_** : Converting theoretical computation reductions into actual speed improvements requires hardware-friendly algorithm design during both prefilling and decoding stages to mitigate memory access and hardware scheduling bottlenecks; (2) **_Training-aware algorithm design_** : Enabling end-to-end computation with trainable operators to reduce training costs while maintaining model performance. These requirements are crucial for real-world applications to achieve fast long-context inference or training. When considering both aspects, existing methods still exhibit a noticeable gap.

To achieve more effective and efficient sparse attention, we present NSA, a Natively trainable Sparse Attention architecture that integrates hierarchical token modeling. As shown in Figure 2, NSA reduces per-query computation by organizing keys and values into temporal blocks and processing them through three attention paths: compressed coarse-grained tokens, selectively retained fine-grained tokens, and sliding windows for local contextual information. Then

2

<!-- Start of picture text -->
Native Sparse Attention Mechanism<br>Split to Continuous Blocks<br>Compressed Attention Mask<br>Compress Selection<br>Compression<br>Sliding Selected Attention Mask<br>Compressed Attention Selected Attention Sliding Attention<br>Sliding Attention Mask<br>Output Output Output<br>Gated Output Attention Score Query Token Activated Token Evicted Token Ignored Token<br>...<br>Concat<br>Top-n Selection<br><!-- End of picture text -->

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

### GOLD CHUNK [gemma_2025_gemma3::s13::c01]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **5. Ablations** > **5.1. Pre-training ability probing**

code, factuality, multilinguality, reasoning, and vision. The details of the performance across the different public benchmarks used in these plots are summarized in the appendix. Overall, we see that the new versions improve in most categories, despite the addition of vision. We particularly focus on multilinguality in this version, and this directly impacts the quality of our models. However, despite the use of decontamination techniques, there is always a risk of contamination of these probes (Mirzadeh et al., 2024), making more definitive conclusions harder to assess.

<!-- Start of picture text -->
0.1 2B<br>9B<br>0.0<br>0.1<br>1:1 3:1 5:1 7:1<br>Local:Global<br> Perplexity<br><!-- End of picture text -->

Figure 3 | **Impact of Local:Global ratio** on the perplexity on a validation set. The impact is minimal, even with 7-to-1 local to global. This ablation is run with text-only models.

---
## QUESTION chainH-009  [A / strong_chain]
**Q:** In YaRN's intro, RoPE is applied to LLaMA, GPT-NeoX and a third family. How does that third family's attention layer organize its heads?

**Reference answer:** The family is PaLM. The GQA paper says PaLM already uses multi-query attention.

**Bridge entity (unnamed in the question):** PaLM  aliases: ['palm', 'palm family']

**Required facts (accepted phrases):**
- fact 0: Bridge is PaLM | accept: ['palm', 'palm family'] | chunks: ['peng_2023_yarn::s01::c01', 'ainslie_2023_gqa::s02::c00']
- fact 1: Uses multi-query attention | accept: ['multi-query', 'multiquery', 'mqa'] | chunks: ['ainslie_2023_gqa::s02::c00']

### GOLD CHUNK [peng_2023_yarn::s01::c01]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 1 INTRODUCTION

Some works have been done to overcome such limitation. (Chen et al., 2023) and concurrently (kaiokendev, 2023) proposed to extend the context length by slightly modifying RoPE via Position Interpolation (PI) and fine-tuning on a small amount of data. As an alternative, (bloc97, 2023a) proposed the "NTK-aware" interpolation by taking the loss of high frequency into account. Since then, two improvements of the "NTK-aware" interpolation have been proposed, with different emphasis:

- the "Dynamic NTK" interpolation method (emozilla, 2023) for pre-trained models without fine-tuning.

- the "NTK-by-parts" interpolation method (bloc97, 2023b) which performs the best when fine-tuned on a small amount of longer-context data.

> †Correspondence: {bloc,emozilla}@nousresearch.com

1

The "NTK-aware" interpolation and the "Dynamic NTK" interpolation have already seen their presence in the open-source models such as Code Llama (Rozière et al., 2023) (using "NTK-aware" interpolation) and Qwen 7B (qwe) (using "Dynamic NTK").

In this paper, in addition to making a complete account of the previous unpublished works on the "NTK-aware", the "Dynamic NTK" and the "NTK-by-parts" interpolations, we present YaRN (Yet another RoPE extensioN method), an improved method to efficiently extend the context window of models trained with Rotary Position Embeddings (RoPE) including the LLaMA (Touvron et al., 2023a), the GPT-NeoX (Black et al., 2022), and the PaLM (Chowdhery et al., 2022) families of models.

The relationship between different methods and how they evolve into YaRN can be summarized into the following diagram:

Figure 1: An outline of the relationship between different interpolation methods.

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
## QUESTION chainG-004  [A / strong_chain]
**Q:** An off-policy RL paper uses a particular engine as its example for generating rollouts. Its debut claimed what multiple of improvement over which two older systems?

**Reference answer:** vLLM improved throughput by roughly 2-4x over FasterTransformer and Orca at the same latency.

**Bridge entity (unnamed in the question):** vLLM  aliases: ['vllm']

**Required facts (accepted phrases):**
- fact 0: identifies the serving engine as vLLM | accept: ['vllm', 'vllm engine'] | chunks: ['kwon_2023_pagedattention::s01::c00']
- fact 1: 2-4x throughput gain | accept: ['2-4x', '2-4', '2 to 4', '2x to 4x', '2 4x'] | chunks: ['kwon_2023_pagedattention::s01::c00']
- fact 2: FasterTransformer baseline | accept: ['fastertransformer', 'fastertransformers'] | chunks: ['kwon_2023_pagedattention::s01::c00']
- fact 3: Orca baseline | accept: ['orca', 'orcas'] | chunks: ['kwon_2023_pagedattention::s01::c00']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s03::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **2 Background**

In modern RL post-training, there are generally two types of policies: the trainer _π_ and the inference engine _π_ vllm<sup>2</sup> . The trainer _π_ is used to compute gradient updates given generated sequences, while the inference engine _π_ vllm is used for fast generation. However, even when _π_ and _π_ vllm share the same weights, they can output different log-probabilities given the same sequence of tokens. This inherent difference in the log-probabilities from _π_ and _π_ vllm breaks the on-policy assumption of policy gradient-based methods. For example, Liu et al. (2025b) measure the KL divergence between the

> 1To compute these metrics, we sample 10 independent rollouts per prompt. Pass@k is then computed using the unbiased estimator from (Chen et al., 2021). For our code generation experiments, we sample 20 independent rollouts per prompt and use the same estimator.

> 2We use vLLM as our example inference engine throughout the text

2

LLMs Can Learn to Reason Via Off-Policy RL

inference engine and trainer, and found that sudden increases in that divergence contributed to training instability and policy collapse in GRPO. The gap between the inference engine and trainer can be further enlarged in an asynchronous RL training framework (e.g., _π_ vllm could be multiple gradient steps behind the trainer _π_ ).

### GOLD CHUNK [kwon_2023_pagedattention::s01::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **Abstract**

High throughput serving of large language models (LLMs) requires batching sufficiently many requests at a time. However, existing systems struggle because the key-value cache (KV cache) memory for each request is huge and grows and shrinks dynamically. When managed inefficiently, this memory can be significantly wasted by fragmentation and redundant duplication, limiting the batch size. To address this problem, we propose PagedAttention, an attention algorithm inspired by the classical virtual memory and paging techniques in operating systems. On top of it, we build vLLM, an LLM serving system that achieves (1) near-zero waste in KV cache memory and (2) flexible sharing of KV cache within and across requests to further reduce memory usage. Our evaluations show that vLLM improves the throughput of popular LLMs by 2-4× with the same level of latency compared to the state-of-the-art systems, such as FasterTransformer and Orca. The improvement is more pronounced with longer sequences, larger models, and more complex decoding algorithms. vLLM’s source code is publicly available at https://github.com/vllm-project/vllm.

---
## QUESTION chainF-008  [A / strong_chain]
**Q:** A residual-connection paper says it overlaps communication within a scheduling scheme from an earlier DeepSeek report. What does that report say makes the scheme beneficial, and what quantity must be kept fixed as the model grows?

**Reference answer:** The schedule is DualPipe. It has fewer pipeline bubbles and hides most communication behind computation; as long as the computation-to-communication ratio stays constant, near-zero all-to-all overhead is maintained when scaling.

**Bridge entity (unnamed in the question):** DualPipe  aliases: ['dualpipe schedule']

**Required facts (accepted phrases):**
- fact 0: Schedule is DualPipe | accept: ['dualpipe', 'dual pipe'] | chunks: ['deepseek_2025_mhc::s03::c03']
- fact 1: Fewer pipeline bubbles | accept: ['fewer pipeline bubbles', 'fewer bubbles', 'pipeline bubbles'] | chunks: ['deepseek_2024_v3::s03::c02']
- fact 2: Computation-to-communication ratio stays constant | accept: ['computation-to-communication ratio', 'computation to communication ratio', 'compute-to-communication ratio'] | chunks: ['deepseek_2024_v3::s03::c02']

### GOLD CHUNK [deepseek_2025_mhc::s03::c03]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

where _𝐿_ and _𝑙_ represent a deeper layer and a shallower layer, respectively. In contrast to Eq. (2), the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>in HC fails to preserve the global mean of the features.This</sup> discrepancy leads to unbounded signal amplification or attenuation, resulting in instability during large-scale training. A further consideration is that, while HC preserves computational efficiency in terms of FLOPs, the hardware efficiency concerning memory access costs for the widened residual stream remains unaddressed in the original design. These factors collectively restrict the practical scalability of HC and hinder its application in large-scale training. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), as shown in Fig. 1(c), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Specifically, _m_ HC utilizes the Sinkhorn-Knopp algorithm (Sinkhorn and Knopp, 1967) to entropically project H _𝑙_<sup>res</sup> onto the Birkhoff polytope. This operation effectively constrains the residual connection matrices within the manifold that is constituted by doubly stochastic matrices. Since the row and column sums of these matrices equal to 1, the operation H _𝑙_<sup>res</sup> **x** _𝑙_ functions as a convex combination of the input features. This characteristic facilitates a well-conditioned signal propagation where the feature mean is conserved, and the signal norm is strictly regularized, effectively mitigating the risk of vanishing or exploding signals. Furthermore, due to the closure of matrix multiplication for doubly stochastic matrices, the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>retains this conservation property.</sup> Consequently, _m_ HC effectively maintains the stability of identity mappings between arbitrary depths. To ensure efficiency, we employ kernel fusion and develop mixed precision kernels utilizing TileLang (Wang et al., 2025). Furthermore, we mitigate the memory footprint through selective recomputing and carefully overlap communication within the DualPipe schedule (Liu et al., 2024b).

### GOLD CHUNK [deepseek_2024_v3::s03::c02]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

In order to achieve efficient training, we support the FP8 mixed precision training and implement comprehensive optimizations for the training framework. Low-precision training has emerged as a promising solution for efficient training (Dettmers et al., 2022; Kalamkar et al., 2019; Narang et al., 2017; Peng et al., 2023b), its evolution being closely tied to advancements in hardware capabilities (Luo et al., 2024; Micikevicius et al., 2022; Rouhani et al., 2023a). In this work, we introduce an FP8 mixed precision training framework and, for the first time, validate its effectiveness on an extremely large-scale model. Through the support for FP8 computation and storage, we achieve both accelerated training and reduced GPU memory usage. As for the training framework, we design the DualPipe algorithm for efficient pipeline parallelism, which has fewer pipeline bubbles and hides most of the communication during training through computation-communication overlap. This overlap ensures that, as the model further scales up, as long as we maintain a constant computation-to-communication ratio, we can still employ fine-grained experts across nodes while achieving a near-zero all-to-all communication overhead. In addition, we also develop efficient cross-node all-to-all communication kernels to fully utilize InfiniBand (IB) and NVLink bandwidths. Furthermore, we meticulously optimize the memory footprint, making it possible to train DeepSeek-V3 without using costly tensor parallelism. Combining these efforts, we achieve high training efficiency.

---
## QUESTION chainF-002  [A / strong_chain]
**Q:** Due to memory constraints, the largest models (over 1B parameters) in the first neural scaling-law paper were trained with a particular method. A later study of sigmoid-gated feed-forward layers used it as well. What did that study remove relative to the original recipe it followed?

**Reference answer:** Both used Adafactor. The gated feed-forward variants paper followed T5 but used no dropout during pre-training, which it found gave better results.

**Bridge entity (unnamed in the question):** Adafactor  aliases: ['adafactor optimizer']

**Required facts (accepted phrases):**
- fact 0: Optimizer is Adafactor | accept: ['adafactor', 'adafactor optimizer'] | chunks: ['kaplan_2020_scaling::s09::c00']
- fact 1: No dropout during pre-training | accept: ['no dropout', 'without dropout', 'dropout was removed', 'removed dropout'] | chunks: ['shazeer_2020_glu::s06::c00']

### GOLD CHUNK [kaplan_2020_scaling::s09::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **2 Background and Methods** > **2.2 Training Procedures**

Unless otherwise noted, we train models with the Adam optimizer [KB14] for a fixed 2 _._ 5 _×_ 10<sup>5</sup> steps with a batch size of 512 sequences of 1024 tokens. Due to memory constraints, our largest models (more than 1B parameters) were trained with Adafactor [SS18]. We experimented with a variety of learning rates and schedules, as discussed in Appendix D.6. We found that results at convergence were largely independent of learning rate schedule. Unless otherwise noted, all training runs included in our data used a learning rate schedule with a 3000 step linear warmup followed by a cosine decay to zero.

### GOLD CHUNK [shazeer_2020_glu::s06::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **3 Experiments on Text-to-Text Transfer Transformer (T5)** > **3.2 Pre-Training and Perplexity Results**

Identically to [Raffel et al., 2019], we pre-train for 524,288 steps on the span-filling objective on the C4 dataset. Each training batch consists of 128 examples, each of which has an input of 512 tokens and an output of 114 tokens, the output containing multiple spans of tokens which were deleted from the input<sup>2</sup> . Similarly to [Raffel et al., 2019], we use the Adafactor optimizer [Shazeer and Stern, 2018] and an inversesquare-root learning-rate schedule. We also decay the learning rate linearly for the final 10 percent of the training steps. Our main departure from [Raffel et al., 2019] is that we use no dropout during pre-training. We find this to produce superior results. We compute the log-perplexity on the training objective on a heldout shard of C4, which we believe to be a good indicator of model quality. For each model architecture, we also trained four models for a shorter period (65,536 steps) to measure inter-run variability. The results are listed in table 1. The GEGLU and SwiGLU variants produce the best perplexities.

---
## QUESTION chainH-007  [A / strong_chain]
**Q:** YaRN's intro cites a 2018 relative encoding scheme. What reasoning did that scheme rely on to cap the offsets it handles?

**Reference answer:** The Shaw et al. scheme adds trainable relative position embeddings to keys and values and clips the relative distance, on the hypothesis that precise relative position information is not useful beyond a certain distance.

**Bridge entity (unnamed in the question):** Shaw et al.  aliases: ['shaw', 'shaw et al']

**Required facts (accepted phrases):**
- fact 0: Bridge is Shaw et al. | accept: ['shaw', 'shaw et al'] | chunks: ['peng_2023_yarn::s01::c00', 'su_2021_rope::s05::c00']
- fact 1: Distance is clipped | accept: ['clip', 'clipped', 'clipping'] | chunks: ['su_2021_rope::s05::c00']
- fact 2: Precise position not useful beyond some distance | accept: ['beyond a certain distance', 'not useful'] | chunks: ['su_2021_rope::s05::c00']

### GOLD CHUNK [peng_2023_yarn::s01::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 1 INTRODUCTION

Transformer-based Large Language Models(Vaswani et al., 2017) (LLMs) have become the nearubiquitous choice for many natural language processing (NLP) tasks where long-range abilities such as _in-context learning_ (ICL) has been crucial.

In performing the NLP tasks, the maximal length of the sequences (the _context window_ ) determined by its training processes has been one of the major limits of a pretrained LLM. Being able to dynamically extend the context window via a small amount of fine-tuning (or without fine-tuning) has become more and more desirable. To this end, the position encodings of transformers are the center of the discussions.

The original Transformer architecture used an absolute sinusoidal position encoding, which was later improved to a learnable absolute position encoding (Gehring et al., 2017). Since then, relative positional encoding schemes (Shaw et al., 2018) have further increased the performance of Transformers. Currently, the most popular relative positional encodings are _T5 Relative Bias_ (Roberts et al., 2019), _RoPE_ (Su et al., 2022), _XPos_ (Sun et al., 2022), and _ALiBi_ (Press et al., 2022).

One reoccurring limitation with positional encodings is the inability to generalize past the context window seen during training. While some methods such as ALiBi are able to do limited generalization, none are able to generalize to sequences significantly longer than their pre-trained length (Kazemnejad et al., 2023).

### GOLD CHUNK [su_2021_rope::s05::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **2 Background and Related Work** > **2.3 Relative position embedding**

The authors of Shaw et al. [2018] applied different settings of Equation (1) as following:

<!-- Start of picture text -->
fq ( x m ) :=  W  q x m<br>fk ( x n, n ) :=  W  k ( x n  + ˜ p k r ) (5)<br>fv ( x n, n ) :=  W  v ( x n  + ˜ p v r )<br><!-- End of picture text -->

where **_p_** ˜<sup>_k_</sup> _r_<sup>_,_˜</sup><sup>**_p_**</sup> _r_<sup>_v∈_R</sup><sup>_d_are trainable relative position embeddings.Note that</sup><sup>_r_=clip(</sup><sup>_m −n, r_min</sup><sup>_, r_max) represents the</sup> relative distance between position _m_ and _n_ . They clipped the relative distance with the hypothesis that precise relative position information is not useful beyond a certain distance. Keeping the form of Equation (3), the authors Dai et al. [2019] have proposed to decompose **_q_**<sup>⊺</sup> _m_<sup>**_k_**</sup><sup>_n_of Equation (2) as</sup>

<!-- Start of picture text -->
q ⊺ m k n =  x m ⊺ W  ⊺ q W  k x n +  x m ⊺ W  ⊺ q W  k p n +  p m ⊺ W  ⊺ q W  k x n +  p m ⊺ W  ⊺ q W  k p n , (6)<br><!-- End of picture text -->

the key idea is to replace the absolute position embedding **_p_** _n_ with its sinusoid-encoded relative counterpart **_p_** ˜ _m−n_ , while the absolute position **_p_** _m_ in the third and fourth term with two trainable vectors **u** and **v** independent of the query positions. Further, **_W_** _k_ is distinguished for the content-based and location-based key vectors **_x_** _n_ and **_p_** _n_ , denoted as **_W_** _k_ and **_W_**<sup>�</sup> _k_ , resulting in:

<!-- Start of picture text -->
q ⊺ m k n =  x ⊺ m W  ⊺ q W  k x n +  x m ⊺ W  ⊺ q W �  k p ˜ m−n  +  u ⊺ W ⊺ q W  k x n +  v ⊺ W  ⊺ q W �  k p ˜ m−n (7)<br><!-- End of picture text -->

---
## QUESTION chainI-008  [A / strong_chain]
**Q:** DeepSeek-V4 applies FP4 quantization-aware training to the MoE expert weights and to the QK path of one extra component that decides which context entries get picked. How is that component first fitted, and against what target?

**Reference answer:** It is warmed up with dense attention with everything else frozen, using a KL-divergence loss against the main attention distribution (head-summed, L1-normalized).

**Bridge entity (unnamed in the question):** lightning indexer  aliases: ['indexer']

**Required facts (accepted phrases):**
- fact 0: The component is the lightning indexer | accept: ['lightning indexer', 'indexer'] | chunks: ['deepseek_2026_v4::s03::c03']
- fact 1: KL-divergence loss | accept: ['kl', 'kl-divergence', 'kl divergence'] | chunks: ['deepseek_2025_v32_dsa::s04::c01']
- fact 2: Target is the L1-normalized summed main attention scores | accept: ['l1-normalized', 'l1 normalized', 'l1'] | chunks: ['deepseek_2025_v32_dsa::s04::c01']

### GOLD CHUNK [deepseek_2026_v4::s03::c03]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

To enable efficient training and inference for DeepSeek-V4 series as well as productive development, we introduce several infrastructure optimizations. First, we design and implement a single fused kernel for MoE modules that fully overlaps computation, communication, and memory access. Second, we employ TileLang (Wang et al., 2026), a Domain-Specific Language (DSL) to balance development productivity and runtime efficiency. Third, we provide efficient batch-invariant and deterministic kernel libraries to ensure bitwise reproducibility across training and inference. Fourth, for the training framework, we extend the autograd framework with tensor-level checkpointing for fine-grained recomputation control; and we enhance training efficiency with a hybrid ZeRO strategy for the Muon optimizer, cost-effective _m_ HC implementations via recomputation and fused kernels, and two-stage contextual parallelism to manage compressed attention. Fifth, for the inference framework, we design a heterogeneous KV cache structure with on-disk storage strategies to enable efficient shared-prefix reuse. In addition, during the post-training stage, we incorporate FP4 quantization-aware training for MoE expert weights and the indexer QK path to reduce memory and computation.

4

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
## QUESTION chainG-022  [A / strong_chain]
**Q:** One RL post-training paper cites a particular library's model implementation as an example trainer. In a compression paper's headline claim, what average multiple did it report over that library's baseline?

**Reference answer:** AWQ's TinyChat reported an average 3.2-3.3x speedup over the Hugging Face FP16 implementation.

**Bridge entity (unnamed in the question):** HuggingFace  aliases: ['Hugging Face']

**Required facts (accepted phrases):**
- fact 0: identifies Hugging Face | accept: ['huggingface', 'hugging face'] | chunks: ['oapl_2026_offpolicy_rlvr::s01::c00', 'lin_2023_awq::s02::c03']
- fact 1: 3.2-3.3x | accept: ['3.2-3.3', '3.2', '3.3x'] | chunks: ['lin_2023_awq::s02::c03']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s01::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction**

End-to-end optimization of Large Language Models (LLMs) via Reinforcement Learning (RL) unlocks LLMs’ reasoning capabilities. DeepSeek-R1 (Guo et al., 2025) is one representative work demonstrating that reasoning capabilities emerge naturally via large-scale RL optimization. Since DeepSeek-R1, the literature has mainly focused on improving the training stability of Group Relative Policy Optimization (Shao et al., 2024) (GRPO) – the RL method that powers the post-training of DeepSeek-R1.

A central reason training stability is hard to achieve in practice is that modern RL post-training infrastructures are often not truly on-policy. In particular, the trainer (e.g. a HuggingFace model (Wolf et al., 2020)) and the inference engine (e.g. a vLLM model (Kwon et al., 2023)) may produce different log-probabilities for the same sequence, even when both models have the same weights. This mismatch can arise because of differences between the trainer and inference engine kernel implementations (Yao et al., 2025; Liu et al., 2025b; Team et al., 2025b), or because of asynchronous training pipelines, where the inference engine may contain an older version of the trainer’s weights (Fu et al., 2025).

This discrepancy in log-probabilities makes practical policy-gradient training effectively **off-policy** : the data used to optimize the current policy is not generated by that policy. In contrast, classic policy gradient methods (e.g., REINFORCE (Williams, 1992)) from which modern policy optimization methods like GRPO and its predecessor PPO (Schulman et al., 2017) are derived, work under the assumption that sampling is **on-policy** : the data is generated from the current policy to be optimized.

### GOLD CHUNK [lin_2023_awq::s02::c03]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **1 INTRODUCTION**

To implement AWQ, we designed TinyChat, an efficient inference framework to convert theoretical memory savings from 4-bit LLM to measured speedup. Our framework significantly speeds up linear layers through on-the-fly dequantization. We also take advantage of efficient 4-bit weight packing and kernel fusion to minimize the inference overhead ( _e.g_ ., intermediate DRAM access and kernel launch overhead), such that we can better realize the speed up from quantizing the weights to 4-bit, despite the computer is byte-aligned.

Experiments show that AWQ outperforms existing work on various tasks for different model families ( _e.g_ ., LLaMA (Touvron et al., 2023a), OPT (Zhang et al., 2022)) and model sizes. Thanks to better generalization, it also achieves good quantization performance for _instructiontuned_ LMs ( _e.g_ ., Vicuna) and, for the first time, _multi-modal_ LMs (OpenFlamingo (Awadalla et al., 2023)). TinyChat further translates the _∼_ 4 _×_ lower memory footprint to mea-

sured speedup. On desktop, laptop and mobile GPUs, we consistently observe a **3.2-3.3** _×_ average speedup compared to the FP16 implementation by Huggingface across a diverse spectrum of LLMs. Furthermore, it facilitates effortless deployment of the Llama-2-70B model on a single NVIDIA Jetson Orin with 64GB of memory. It also democratizes 13 billion parameter LLM at an interactive pace of 30 tokens/second on a laptop RTX 4070 GPU with only 8GB of memory. AWQ has been widely adopted by industry and open-source community: HuggingFace Transformers, NVIDIA TensorRT-LLM, Microsfot DirectML, Google Vertex AI, Intel Neural Compressor, Amazon Sagemaker, AMD, FastChat, vLLM, LMDeploy, and enables Falcon180B deployable on a single H200 GPU.

---
## QUESTION chainE-012  [A / strong_chain]
**Q:** DAPO's introduction credits an OpenAI model line with starting the test-time-scaling paradigm of longer chain-of-thought. Which benchmark does a 671B MoE report single out as one where it beats that line's early preview?

**Reference answer:** The line is OpenAI o1. DeepSeek-V3 outperforms o1-preview on MATH-500.

**Bridge entity (unnamed in the question):** o1  aliases: ['o1-preview']

**Required facts (accepted phrases):**
- fact 0: Bridge: o1 | accept: ['o1', 'o1-preview', 'openai o1', 'o1 preview', 'o1preview'] | chunks: ['yu_2025_dapo::s02::c00', 'deepseek_2024_v3::s07::c00']
- fact 1: MATH-500 | accept: ['math-500', 'math 500', 'math500'] | chunks: ['deepseek_2024_v3::s07::c00']

### GOLD CHUNK [yu_2025_dapo::s02::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **1 Introduction**

Test-time scaling such as OpenAI’s o1 [1] and DeepSeek’s R1 [2] brings a profound paradigm shift to Large Language Models (LLMs) [3–7]. Test-time scaling enables longer Chain-of-Thought thinking and induces sophisticated reasoning behaviors, which makes the models superior in competitive math and coding tasks like AIME and Codeforces.

The central technique driving the revolution is large-scale Reinforcement Learning (RL), which elicits complex reasoning behaviors such as self-verification and iterative refinement. However, the actual algorithm and key recipe for scalable RL training remains a myth, hidden from technical reports of existing reasoning models [1, 2, 8–11]. In this paper, we reveal significant obstacles in large-scale RL training and open-source a scalable RL system with fully open-sourced algorithm, training code and dataset that provides democratized solutions with industry-level RL results.

We experiment over Qwen2.5-32B [12] as the pretrained model for RL. In our initial GRPO run, we achieved only 30 points on AIME — a performance significantly below DeepSeek’s RL (47 points). A thorough analysis reveals that the naive GRPO baseline suffers from several key issues such as entropy collapse, reward noise, and training instability. The broader community has encountered similar challenges in reproducing DeepSeek’s results [13–19] suggesting that critical training details may have been omitted in the R1 paper that are required to develop an industry-level, large-scale, and reproducible RL system.

### GOLD CHUNK [deepseek_2024_v3::s07::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Summary of Core Evaluation Results**

- **Knowledge** : (1) On educational benchmarks such as MMLU, MMLU-Pro, and GPQA, DeepSeek-V3 outperforms all other open-source models, achieving 88.5 on MMLU, 75.9 on MMLU-Pro, and 59.1 on GPQA. Its performance is comparable to leading closed-source models like GPT-4o and Claude-Sonnet-3.5, narrowing the gap between open-source and closed-source models in this domain. (2) For factuality benchmarks, DeepSeek-V3 demonstrates superior performance among open-source models on both SimpleQA and Chinese SimpleQA. While it trails behind GPT-4o and Claude-Sonnet-3.5 in English factual knowledge (SimpleQA), it surpasses these models in Chinese factual knowledge (Chinese SimpleQA), highlighting its strength in Chinese factual knowledge.

- **Code, Math, and Reasoning** : (1) DeepSeek-V3 achieves state-of-the-art performance on math-related benchmarks among all non-long-CoT open-source and closed-source models. Notably, it even outperforms o1-preview on specific benchmarks, such as MATH-500, demonstrating its robust mathematical reasoning capabilities. (2) On coding-related tasks, DeepSeek-V3 emerges as the top-performing model for coding competition benchmarks, such as LiveCodeBench, solidifying its position as the leading model in this domain. For engineering-related tasks, while DeepSeek-V3 performs slightly below Claude-Sonnet-3.5, it still outpaces all other models by a significant margin, demonstrating its competitiveness across diverse technical benchmarks.

---
## QUESTION chainG-017  [A / strong_chain]
**Q:** A paper accelerating decoding names an open model that deliberates at length as costly. What flaws in its predecessor's outputs led its creators to a staged recipe?

**Reference answer:** DeepSeek-R1-Zero had poor readability and language mixing (English and Chinese mixed in one chain of thought).

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['deepseek-r1', 'deepseek r1']

**Required facts (accepted phrases):**
- fact 0: identifies the model as DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'r1'] | chunks: ['li_2025_eagle3::s02::c00', 'deepseek_2025_r1::s02::c02']
- fact 1: language mixing | accept: ['language mixing', 'mixing english and chinese', 'mixes english and chinese', 'mix english and chinese'] | chunks: ['deepseek_2025_r1::s02::c02']

### GOLD CHUNK [li_2025_eagle3::s02::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Modern Large Language Models (LLMs) are being applied to more domains, with their improved capabilities driven by scaling model parameters—some LLMs now exceed hundreds of billions of parameters. In autoregressive generation, each token requires accessing all model parameters, making LLM inference slow and costly.

Recently, test-time scaling up has gained significant attention. Models like ChatGPT o1 and

<!-- Start of picture text -->
4.4<br>4.2<br>4.0<br>EAGLE-2<br>3.8<br>EAGLE-3<br>3.6<br>3.4<br>3.2<br>1 2 4 8<br>6.0<br>5.5<br>EAGLE-2<br>5.0<br>EAGLE-3<br>4.5<br>4.0<br>1 2 4 8<br>Speedup<br>Accept length<br><!-- End of picture text -->

Figure 1: Scaling law evaluated on the MT-bench using LLaMA-Instruct 3.1 8B as the target model, with the x-axis representing the data scale relative to ShareGPT. The new architectural designs in EAGLE-3 enable an increasing scaling curve, which was never observed in the previous works.

DeepSeek-R1 (Guo et al., 2025) engage in deliberate reasoning before responding, pushing the boundaries of LLM capabilities at the cost of longer inference time. However, these models often require lengthy reasoning processes, making them extremely costly, while the increased response time severely impacts user satisfaction. These reasoning models significantly increase the proportion of inference costs in the overall LLM pipeline, driving researchers to explore cheaper and faster inference optimization methods.

### GOLD CHUNK [deepseek_2025_r1::s02::c02]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

Although DeepSeek-R1-Zero demonstrates excellent reasoning capabilities, it faces challenges such as poor readability and language mixing, occasionally combining English and Chinese within a single chain-of-thought response. Furthermore, the rule-based RL training stage of DeepSeek-R1-Zero is narrowly focused on reasoning tasks, resulting in limited performance in broader areas such as writing and open-domain question answering. To address these challenges, we introduce DeepSeek-R1, a model trained through a multi-stage learning framework that integrates rejection sampling, reinforcement learning, and supervised finetuning, detailed in Section 3. This training pipeline enables DeepSeek-R1 to inherit the reasoning capabilities of its predecessor, DeepSeek-R1-Zero, while aligning model behavior with human preferences through additional non-reasoning data.

To enable broader access to powerful AI at a lower energy cost, we have distilled several smaller models and made them publicly available. These distilled models exhibit strong reasoning capabilities, surpassing the performance of their original instruction-tuned counterparts. We believe that these instruction-tuned versions will also significantly contribute to the research community by providing a valuable resource for understanding the mechanisms underlying long chain-of-thought (CoT) reasoning models and for fostering the development of more powerful reasoning models. We release DeepSeek-R1 series models to the public at `https://huggingface.co/deepseek-ai` .

---
## QUESTION chainJ-001  [A / strong_chain]
**Q:** The original Transformer paper uses an attention design with several parallel, reduced-dimension projections in its base configuration. How many of them does it use, and which serving constraint does a 2024 DeepSeek MoE paper blame on that same design's cached keys and values for long batches?

**Reference answer:** The base Transformer uses h = 8 parallel attention heads (d_k = d_v = 64). DeepSeek-V2 says standard MHA must cache 2 n_h d_h l elements per token, and this heavy cache limits the maximum batch size and sequence length.

**Bridge entity (unnamed in the question):** Multi-Head Attention  aliases: ['MHA', 'multi-head attention']

**Required facts (accepted phrases):**
- fact 0: Base model uses eight parallel heads | accept: ['eight heads', '8 heads', '8 parallel', 'eight parallel', 'eight'] | chunks: ['vaswani_2017_transformer::s10::c00']
- fact 1: Cache limits batch size and sequence length | accept: ['batch size', 'maximum batch size'] | chunks: ['deepseek_2024_v2::s06::c01']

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

### GOLD CHUNK [deepseek_2024_v2::s06::c01]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **_2.1.1. Preliminaries: Standard Multi-Head Attention_**

<!-- Start of picture text -->
[ k 𝑡 ,1; k 𝑡 ,2; ...;  k 𝑡 , 𝑛ℎ ] =  k 𝑡 , (5)<br><!-- End of picture text -->

<!-- Start of picture text -->
[ v 𝑡 ,1; v 𝑡 ,2; ...;  v 𝑡 , 𝑛ℎ ] =  v 𝑡 , (6)<br><!-- End of picture text -->

<!-- Start of picture text -->
q 𝑇 𝑡 , 𝑖 k 𝑗 , 𝑖<br>o 𝑡 , 𝑖 = ∑︁ 𝑡 Softmax 𝑗 ( ) v 𝑗 , 𝑖 , (7)<br>√ 𝑑ℎ<br>𝑗 =1<br><!-- End of picture text -->

<!-- Start of picture text -->
u 𝑡 =  𝑊 𝑂 [ o 𝑡 ,1;  o 𝑡 ,2; ...;  o 𝑡 , 𝑛ℎ ], (8)<br><!-- End of picture text -->

where **q** _𝑡_ , _𝑖_ , **k** _𝑡_ , _𝑖_ , **v** _𝑡_ , _𝑖_ ∈ **R**<sup>_𝑑ℎ_</sup> denote the query, key, and value of the _𝑖_ -th attention head, respectively; _𝑊_<sup>_𝑂_</sup> ∈ **R**<sup>_𝑑_×</sup><sup>_𝑑ℎ𝑛ℎ_</sup> denotes the output projection matrix. During inference, all keys and values need to be cached to accelerate inference, so MHA needs to cache 2 _𝑛ℎ𝑑ℎ𝑙_ elements for each token. In model deployment, this heavy KV cache is a large bottleneck that limits the maximum batch size and sequence length.

---
## QUESTION chainF-017  [A / strong_chain]
**Q:** DeepSeek-V3 builds on an earlier DeepSeek model. Compared with its dense 67B predecessor, by what percentages did that earlier model cut training cost and cache size?

**Reference answer:** The earlier model is DeepSeek-V2, which saves 42.5% of training costs and reduces the KV cache by 93.3%.

**Bridge entity (unnamed in the question):** DeepSeek-V2  aliases: ['deepseek v2', 'deepseekv2', 'deepseek-v2']

**Required facts (accepted phrases):**
- fact 0: Earlier model is DeepSeek-V2 | accept: ['deepseek-v2', 'deepseek v2', 'deepseekv2'] | chunks: ['deepseek_2024_v3::s04::c00']
- fact 1: 42.5% training cost saving | accept: ['42.5%', '42.5 percent'] | chunks: ['deepseek_2024_v2::s01::c00']
- fact 2: 93.3% cache reduction | accept: ['93.3%', '93.3 percent'] | chunks: ['deepseek_2024_v2::s01::c00']

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION chainG-015  [A / strong_chain]
**Q:** An off-policy RL paper says GRPO powers the post-training of one landmark reasoning model. What downside for users do inference-acceleration authors cite for reasoning models of that kind, beyond compute cost?

**Reference answer:** DeepSeek-R1-style models require lengthy reasoning, so the response time is long and hurts user satisfaction.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['deepseek-r1', 'deepseek r1']

**Required facts (accepted phrases):**
- fact 0: identifies DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1'] | chunks: ['oapl_2026_offpolicy_rlvr::s01::c00', 'li_2025_eagle3::s02::c00']
- fact 1: long response time hurts user satisfaction | accept: ['user satisfaction', 'satisfaction'] | chunks: ['li_2025_eagle3::s02::c00']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s01::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction**

End-to-end optimization of Large Language Models (LLMs) via Reinforcement Learning (RL) unlocks LLMs’ reasoning capabilities. DeepSeek-R1 (Guo et al., 2025) is one representative work demonstrating that reasoning capabilities emerge naturally via large-scale RL optimization. Since DeepSeek-R1, the literature has mainly focused on improving the training stability of Group Relative Policy Optimization (Shao et al., 2024) (GRPO) – the RL method that powers the post-training of DeepSeek-R1.

A central reason training stability is hard to achieve in practice is that modern RL post-training infrastructures are often not truly on-policy. In particular, the trainer (e.g. a HuggingFace model (Wolf et al., 2020)) and the inference engine (e.g. a vLLM model (Kwon et al., 2023)) may produce different log-probabilities for the same sequence, even when both models have the same weights. This mismatch can arise because of differences between the trainer and inference engine kernel implementations (Yao et al., 2025; Liu et al., 2025b; Team et al., 2025b), or because of asynchronous training pipelines, where the inference engine may contain an older version of the trainer’s weights (Fu et al., 2025).

This discrepancy in log-probabilities makes practical policy-gradient training effectively **off-policy** : the data used to optimize the current policy is not generated by that policy. In contrast, classic policy gradient methods (e.g., REINFORCE (Williams, 1992)) from which modern policy optimization methods like GRPO and its predecessor PPO (Schulman et al., 2017) are derived, work under the assumption that sampling is **on-policy** : the data is generated from the current policy to be optimized.

### GOLD CHUNK [li_2025_eagle3::s02::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Modern Large Language Models (LLMs) are being applied to more domains, with their improved capabilities driven by scaling model parameters—some LLMs now exceed hundreds of billions of parameters. In autoregressive generation, each token requires accessing all model parameters, making LLM inference slow and costly.

Recently, test-time scaling up has gained significant attention. Models like ChatGPT o1 and

<!-- Start of picture text -->
4.4<br>4.2<br>4.0<br>EAGLE-2<br>3.8<br>EAGLE-3<br>3.6<br>3.4<br>3.2<br>1 2 4 8<br>6.0<br>5.5<br>EAGLE-2<br>5.0<br>EAGLE-3<br>4.5<br>4.0<br>1 2 4 8<br>Speedup<br>Accept length<br><!-- End of picture text -->

Figure 1: Scaling law evaluated on the MT-bench using LLaMA-Instruct 3.1 8B as the target model, with the x-axis representing the data scale relative to ShareGPT. The new architectural designs in EAGLE-3 enable an increasing scaling curve, which was never observed in the previous works.

DeepSeek-R1 (Guo et al., 2025) engage in deliberate reasoning before responding, pushing the boundaries of LLM capabilities at the cost of longer inference time. However, these models often require lengthy reasoning processes, making them extremely costly, while the increased response time severely impacts user satisfaction. These reasoning models significantly increase the proportion of inference costs in the overall LLM pipeline, driving researchers to explore cheaper and faster inference optimization methods.

---
## QUESTION chainG-023  [A / strong_chain]
**Q:** A compression paper reports speed gains against one library's baseline. In RL training, a model from that library can serve as which component, and what discrepancy can result?

**Reference answer:** A HuggingFace model serves as the trainer, and its log-probabilities can differ from the inference engine's even with identical weights.

**Bridge entity (unnamed in the question):** HuggingFace  aliases: ['Hugging Face']

**Required facts (accepted phrases):**
- fact 0: identifies Hugging Face | accept: ['huggingface', 'hugging face'] | chunks: ['lin_2023_awq::s02::c03', 'oapl_2026_offpolicy_rlvr::s01::c00']
- fact 1: role as trainer | accept: ['trainer', 'trainers'] | chunks: ['oapl_2026_offpolicy_rlvr::s01::c00']
- fact 2: different log-probabilities | accept: ['log-probabilities', 'log probabilities', 'log probs'] | chunks: ['oapl_2026_offpolicy_rlvr::s01::c00']

### GOLD CHUNK [lin_2023_awq::s02::c03]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **1 INTRODUCTION**

To implement AWQ, we designed TinyChat, an efficient inference framework to convert theoretical memory savings from 4-bit LLM to measured speedup. Our framework significantly speeds up linear layers through on-the-fly dequantization. We also take advantage of efficient 4-bit weight packing and kernel fusion to minimize the inference overhead ( _e.g_ ., intermediate DRAM access and kernel launch overhead), such that we can better realize the speed up from quantizing the weights to 4-bit, despite the computer is byte-aligned.

Experiments show that AWQ outperforms existing work on various tasks for different model families ( _e.g_ ., LLaMA (Touvron et al., 2023a), OPT (Zhang et al., 2022)) and model sizes. Thanks to better generalization, it also achieves good quantization performance for _instructiontuned_ LMs ( _e.g_ ., Vicuna) and, for the first time, _multi-modal_ LMs (OpenFlamingo (Awadalla et al., 2023)). TinyChat further translates the _∼_ 4 _×_ lower memory footprint to mea-

sured speedup. On desktop, laptop and mobile GPUs, we consistently observe a **3.2-3.3** _×_ average speedup compared to the FP16 implementation by Huggingface across a diverse spectrum of LLMs. Furthermore, it facilitates effortless deployment of the Llama-2-70B model on a single NVIDIA Jetson Orin with 64GB of memory. It also democratizes 13 billion parameter LLM at an interactive pace of 30 tokens/second on a laptop RTX 4070 GPU with only 8GB of memory. AWQ has been widely adopted by industry and open-source community: HuggingFace Transformers, NVIDIA TensorRT-LLM, Microsfot DirectML, Google Vertex AI, Intel Neural Compressor, Amazon Sagemaker, AMD, FastChat, vLLM, LMDeploy, and enables Falcon180B deployable on a single H200 GPU.

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s01::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction**

End-to-end optimization of Large Language Models (LLMs) via Reinforcement Learning (RL) unlocks LLMs’ reasoning capabilities. DeepSeek-R1 (Guo et al., 2025) is one representative work demonstrating that reasoning capabilities emerge naturally via large-scale RL optimization. Since DeepSeek-R1, the literature has mainly focused on improving the training stability of Group Relative Policy Optimization (Shao et al., 2024) (GRPO) – the RL method that powers the post-training of DeepSeek-R1.

A central reason training stability is hard to achieve in practice is that modern RL post-training infrastructures are often not truly on-policy. In particular, the trainer (e.g. a HuggingFace model (Wolf et al., 2020)) and the inference engine (e.g. a vLLM model (Kwon et al., 2023)) may produce different log-probabilities for the same sequence, even when both models have the same weights. This mismatch can arise because of differences between the trainer and inference engine kernel implementations (Yao et al., 2025; Liu et al., 2025b; Team et al., 2025b), or because of asynchronous training pipelines, where the inference engine may contain an older version of the trainer’s weights (Fu et al., 2025).

This discrepancy in log-probabilities makes practical policy-gradient training effectively **off-policy** : the data used to optimize the current policy is not generated by that policy. In contrast, classic policy gradient methods (e.g., REINFORCE (Williams, 1992)) from which modern policy optimization methods like GRPO and its predecessor PPO (Schulman et al., 2017) are derived, work under the assumption that sampling is **on-policy** : the data is generated from the current policy to be optimized.

---
## QUESTION chainF-009  [A / strong_chain]
**Q:** The paper on inference-efficient architecture scaling laws names a second-generation open-weight Google family among the models that inspired its variants. In that family's successor, which logit-control mechanism was swapped out, and what replaced it?

**Reference answer:** The family is Gemma 2. Its successor, Gemma 3, replaced Gemma 2's soft-capping with QK-norm.

**Bridge entity (unnamed in the question):** Gemma 2  aliases: ['gemma 2', 'gemma-2', 'gemma2']

**Required facts (accepted phrases):**
- fact 0: Family is Gemma 2 | accept: ['gemma 2', 'gemma-2', 'gemma2'] | chunks: ['bian_2025_arch_scaling::s06::c00']
- fact 1: Soft-capping was replaced | accept: ['soft-capping', 'soft capping', 'softcapping'] | chunks: ['gemma_2025_gemma3::s03::c00']
- fact 2: Replaced by QK-norm | accept: ['qk-norm', 'qk norm'] | chunks: ['gemma_2025_gemma3::s03::c00']

### GOLD CHUNK [bian_2025_arch_scaling::s06::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.2 INFERENCE EFFICIENCY

Inspired by the success and widespread adoption of open-weight dense models such as Qwen3 (Yang et al., 2025), LLaMA-3.2 (Dubey et al., 2024), and the Gemma-2 (Team et al., 2024b) family, we construct architectural variants by modifying the configurations of the LLaMA-3.2 and Qwen3 dense models (Figure 12-14 in Appendix F). In addition to hidden size and the mlp-to-attention ratio, we find that group-query attention has a critical impact on inference efficiency, even though it only modestly reduces the number of attention parameters (by shrinking the key and value matrices). To disentangle these effects, we conduct controlled ablations of hidden size, MLP-to-attention ratio, and GQA under the following setups:

- _hidden size dmodel:_ fix _N_ non-embed, _r_ mlp _/_ attn and GQA= 4, vary _d_ model and number of attention heads _n_ head (Figure 3 left).

- _mlp-to-attention ratio rmlp/attn:_ fix _N_ non-embed, _d_ model and GQA= 4, vary _n_ head and intermediate size (Figure 3 right).

- _GQA:_ fix _N_ non-embed, _d_ model and _r_ mlp _/_ attn, vary _n_ head and number of key-value heads (Appendix F).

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
## QUESTION chainG-018  [A / strong_chain]
**Q:** A speculative-sampling paper evaluates a distilled 8B version of a known open reasoning model. How often did its predecessor swap in a new baseline policy?

**Reference answer:** DeepSeek-R1-Zero replaced the reference model with the latest policy every 400 steps.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['deepseek-r1', 'deepseek r1']

**Required facts (accepted phrases):**
- fact 0: identifies the model as DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'r1'] | chunks: ['deepseek_2025_r1::s04::c01']
- fact 1: every 400 steps | accept: ['400 steps', 'every 400', '400'] | chunks: ['deepseek_2025_r1::s04::c01']

### GOLD CHUNK [li_2025_eagle3::s02::c01]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Speculative sampling methods can reduce LLM latency by partially parallelizing the generation process. These methods rapidly generate draft tokens and then verify them in parallel. This allows multiple tokens to be produced in a single forward pass, significantly reducing inference latency. In vanilla speculative sampling, the draft model is a separate, smaller LLM, typically a lower-parameter version from the same series as the target model. This

<!-- Start of picture text -->
Vanilla Speculative sampling Medusa HASS EAGLE EAGLE-2 EAGLE-3<br>5.6x<br>5.0x<br>5 4.4x<br>4.1x 4.1x<br>4 3.1x 3.6x 3.2x 3.4x<br>3 2.8x<br>1.9x  2.1x<br>2<br>1.0x 1.0x 1.0x 1.0x<br>1<br>0<br>Vicuna 13B LLaMA-Instruct 3.1 8B LLaMA-Instruct 3.3 70B DeepSeek R1 LLaMA 8B<br>Speedup<br><!-- End of picture text -->

Figure 2: Speedup ratios of different methods at temperature=0. For the standard speculative sampling, Vicuna-13B uses Vicuna-68M as the draft model. In Table 1, we present comparisons with additional methods, but this figure only showcases a subset. Chat model’s evaluation dataset is MT-bench, and the reasoning model’s evaluation dataset is GSM8K. DeepSeek R1 LLaMA 8B refers to DeepSeek-R1-Distill-LLaMA 8B.

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

---
## QUESTION chainJ-003  [A / strong_chain]
**Q:** Xiong et al. show that one layer-norm placement, with normalization between residual blocks, collapses to about 8 BLEU without learning-rate warm-up. Which placement is that, and what extra normalization step did a 2025 Google open-weight family introduce alongside it?

**Reference answer:** The placement is Post-LN (post-norm). Gemma 3 uses post-norm together with pre-norm RMSNorm and replaces Gemma 2's soft-capping with QK-norm.

**Bridge entity (unnamed in the question):** Post-LN  aliases: ['post-norm', 'post norm']

**Required facts (accepted phrases):**
- fact 0: Placement is Post-LN | accept: ['post-ln', 'post-norm', 'post norm', 'postln'] | chunks: ['xiong_2020_preln::s04::c03']
- fact 1: Replaced soft-capping with QK-norm | accept: ['qk-norm', 'qk norm'] | chunks: ['gemma_2025_gemma3::s03::c00']

### GOLD CHUNK [xiong_2020_preln::s04::c03]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.2. The learning rate warm-up stage**

First, we can see that for both optimizers, the learning rate warm-up stage is essential. Without the warm-up stage, the BLEU score of the model trained with Adam optimizer can only achieve 8.45. As a comparison, the model trained using the warm-up stage can achieve around 34 in terms of BLEU score. The same trend can also be observed on the validation loss curves. Although the performance of the model trained with SGD is significantly worse than Adam, we can still see similar phenomena as Adam. The BLEU score is just above zero in 15 epochs without using the warm-up stage.

Second, we can see that the optimization process is sensitive to the value of _T_ warmup, which means _T_ warmup is an important hyper-parameter in training the Post-LN Transformer. For example, when setting _T_ warmup = 500, the learned models with Adam achieve only 31.16 and 2.77 in term of BLEU score for _lrmax_ = 5 _e_<sup>_−_4</sup> and 1 _e_<sup>_−_3</sup> respectively.

Such a warm-up stage has several disadvantages. First, its configuration significantly affects the final performance. The practitioners need a careful hyper-parameter tuning, which is computationally expensive for large-scale NLP tasks. Second, the warm-up stage could slow down the optimization. Standard optimization algorithms usually start

**On Layer Normalization in the Transformer Architecture**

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
## QUESTION chainH-013  [A / strong_chain]
**Q:** ProLong's long-token table has a scientific-preprint row at 5.2B. Which score does the 8-group variant get there?

**Reference answer:** The source is arXiv. GQA-8-XXL gets 45.4 ROUGE-1 on arXiv summarization.

**Bridge entity (unnamed in the question):** arXiv  aliases: ['arxiv']

**Required facts (accepted phrases):**
- fact 0: Bridge is arXiv | accept: ['arxiv', 'arxiv dataset'] | chunks: ['gao_2024_prolong::s10::c00', 'ainslie_2023_gqa::s05::c00']
- fact 1: 45.4 | accept: ['45.4', '45.4 rouge'] | chunks: ['ainslie_2023_gqa::s05::c00']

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
## QUESTION chainG-016  [A / strong_chain]
**Q:** A speculative-sampling paper speeds up a distilled version of a known open reasoning model. For its predecessor, at which iteration did the cap on response size increase, and to what size?

**Reference answer:** DeepSeek-R1-Zero raised the maximum length from 32,768 to 65,536 tokens at about step 8.2k.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['deepseek-r1', 'deepseek r1']

**Required facts (accepted phrases):**
- fact 0: identifies the model as DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'r1'] | chunks: ['deepseek_2025_r1::s04::c01']
- fact 1: 65,536 tokens | accept: ['65,536', '65536', '65k'] | chunks: ['deepseek_2025_r1::s04::c01']
- fact 2: step 8.2k | accept: ['8.2k', '8,200', '8.2'] | chunks: ['deepseek_2025_r1::s04::c01']

### GOLD CHUNK [li_2025_eagle3::s02::c01]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Speculative sampling methods can reduce LLM latency by partially parallelizing the generation process. These methods rapidly generate draft tokens and then verify them in parallel. This allows multiple tokens to be produced in a single forward pass, significantly reducing inference latency. In vanilla speculative sampling, the draft model is a separate, smaller LLM, typically a lower-parameter version from the same series as the target model. This

<!-- Start of picture text -->
Vanilla Speculative sampling Medusa HASS EAGLE EAGLE-2 EAGLE-3<br>5.6x<br>5.0x<br>5 4.4x<br>4.1x 4.1x<br>4 3.1x 3.6x 3.2x 3.4x<br>3 2.8x<br>1.9x  2.1x<br>2<br>1.0x 1.0x 1.0x 1.0x<br>1<br>0<br>Vicuna 13B LLaMA-Instruct 3.1 8B LLaMA-Instruct 3.3 70B DeepSeek R1 LLaMA 8B<br>Speedup<br><!-- End of picture text -->

Figure 2: Speedup ratios of different methods at temperature=0. For the standard speculative sampling, Vicuna-13B uses Vicuna-68M as the draft model. In Table 1, we present comparisons with additional methods, but this figure only showcases a subset. Chat model’s evaluation dataset is MT-bench, and the reasoning model’s evaluation dataset is GSM8K. DeepSeek R1 LLaMA 8B refers to DeepSeek-R1-Distill-LLaMA 8B.

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

---
## QUESTION chainF-004  [A / strong_chain]
**Q:** V3's auxiliary-loss-free strategy builds on an earlier DeepSeek model. Which policy-optimization algorithm did that earlier model use for its RL stage?

**Reference answer:** The earlier model, DeepSeek-V2, used Group Relative Policy Optimization (following DeepSeekMath) for its RL stage.

**Bridge entity (unnamed in the question):** DeepSeek-V2  aliases: ['deepseek v2', 'deepseekv2', 'deepseek-v2']

**Required facts (accepted phrases):**
- fact 0: Earlier model is DeepSeek-V2 | accept: ['deepseek-v2', 'deepseek v2'] | chunks: ['deepseek_2024_v3::s04::c00']
- fact 1: RL algorithm is GRPO | accept: ['grpo', 'group relative policy optimization'] | chunks: ['deepseek_2024_v2::s03::c02']

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

### GOLD CHUNK [deepseek_2024_v2::s03::c02]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

We construct a high-quality and multi-source pre-training corpus consisting of 8.1T tokens. Compared with the corpus used in DeepSeek 67B (our previous release) (DeepSeek-AI, 2024), this corpus features an extended amount of data, especially Chinese data, and higher data quality. We first pretrain DeepSeek-V2 on the full pre-training corpus. Then, we collect 1.5M conversational sessions, which encompass various domains such as math, code, writing, reasoning, safety, and more, to perform Supervised Fine-Tuning (SFT) for DeepSeek-V2 Chat (SFT). Finally, we follow DeepSeekMath (Shao et al., 2024) to employ Group Relative Policy Optimization (GRPO) to further align the model with human preference and produce DeepSeek-V2 Chat (RL).

We evaluate DeepSeek-V2 on a wide range of benchmarks in English and Chinese, and compare it with representative open-source models. Evaluation results show that even with only 21B activated parameters, DeepSeek-V2 still achieves top-tier performance among open-source models and becomes the strongest open-source MoE language model. Figure 1(a) highlights that, on MMLU, DeepSeek-V2 achieves top-ranking performance with only a small number of activated parameters. In addition, as shown in Figure 1(b), compared with DeepSeek 67B, DeepSeek-V2 saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We also evaluate DeepSeek-V2 Chat (SFT) and

4

---
## QUESTION chainE-017  [A / strong_chain]
**Q:** Anthropic's constitutional-AI paper rates models of different sizes by crowdworker comparisons with a particular rating system. Gemma 3's report uses the same rating system for its Chatbot Arena table. What score and rank did the Gemma-3 27B instruction-tuned model get?

**Reference answer:** The rating system is Elo. Gemma-3-27B-IT scored 1338 at rank 9.

**Bridge entity (unnamed in the question):** Elo  aliases: ['Elo score']

**Required facts (accepted phrases):**
- fact 0: Bridge: Elo | accept: ['elo', 'elo rating', 'elo scores'] | chunks: ['bai_2022_constitutional_ai::s03::c02', 'gemma_2025_gemma3::s10::c00']
- fact 1: 1338 | accept: ['1338', '1,338', '1338 elo'] | chunks: ['gemma_2025_gemma3::s10::c00']

### GOLD CHUNK [bai_2022_constitutional_ai::s03::c02]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **Scaling Supervision**

Here, we will test methods that reduce human input to an extreme, in order to study their viability. We will finetune AI models to be harmless using only of order ten<sup>2</sup> simple principles, stated in natural language.

> 2These principles were chosen in a fairly ad hoc and iterative way for research purposes. In the future, we believe such principles should be redeveloped and refined by a larger set of stakeholders, and that they should also be adapted depending on the intended usage and location in which the model may be deployed. Since such a small number of bits of information are involved in these principles, it’s worth studying these bits carefully.

3

<!-- Start of picture text -->
150<br>SL-CAI<br>100 Helpful RLHF 150<br>HH RLHF<br>100<br>50 RL-CAI<br>RL-CAI w/ CoT 50<br>0<br>0<br>50<br>50<br>100<br>100<br>150<br>150<br>200<br>200<br>250<br>10 10 5 10 10 10 10 5 10 10<br>Parameters Parameters<br>Helpfulness Elo Harmlessness Elo<br><!-- End of picture text -->

**Figure 3** This figure shows helpfulness and harmlessness Elo scores for models of varying sizes, as determined from comparison tests of crowdworker preferences in open-ended conversation. Helpful (H) RLHF and helpful & harmless (HH) RLHF are similar to prior work [Bai et al., 2022]. SL-CAI, RL-CAI, and RLCAI w/ CoT models are trained with our new constitutional method.

Although here we largely eliminate direct human supervision for harmlessness, rather than removing human supervision, in the longer term our goal is to make human supervision<sup>3</sup> as efficacious as possible.

### GOLD CHUNK [gemma_2025_gemma3::s10::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **4. Evaluation of final models** > **4.1. LMSYS Chatbot Arena**

In this section, we report the performance of our IT 27B model on LMSys Chatbot Arena (Chiang et al., 2024) in blind side-by-side evaluations by human raters against other state-of-the-art models. We report Elo scores in Table 5. Gemma 3 27B

4

Gemma 3 Technical Report

|Rank|Model|Elo|95% CI|Open|Type|#params/#activated|
|---|---|---|---|---|---|---|
|1|Grok-3-Preview-02-24|1412|+8/-10|-|-|-|
|1|GPT-4.5-Preview|1411|+11/-11|-|-|-|
|3|Gemini-2.0-Flash-Thinking-Exp-01-21|1384|+6/-5|-|-|-|
|3|Gemini-2.0-Pro-Exp-02-05|1380|+5/-6|-|-|-|
|3|ChatGPT-4o-latest (2025-01-29)|1377|+5/-4|-|-|-|
|6|DeepSeek-R1|1363|+8/-6|yes|MoE|671B/37B|
|6|Gemini-2.0-Flash-001|1357|+6/-5|-|-|-|
|8|o1-2024-12-17|1352|+4/-6|-|-|-|
|9|**Gemma-3-27B-IT**|**1338**|**+8/-9**|**yes**|**Dense**|**27B**|
|9|Qwen2.5-Max|1336|+7/-5|-|-|-|
|9|o1-preview|1335|+4/-3|-|-|-|
|9|o3-mini-high|1329|+8/-6|-|-|-|
|13|DeepSeek-V3|1318|+8/-6|yes|MoE|671B/37B|
|14|GLM-4-Plus-0111|1311|+8/-8|-|-|-|
|14|Qwen-Plus-0125|1310|+7/-5|-|-|-|
|14|Claude 3.7 Sonnet|1309|+9/-11|-|-|-|
|14|Gemini-2.0-Flash-Lite|1308|+5/-5|-|-|-|
|18|Step-2-16K-Exp|1305|+7/-6|-|-|-|
|18|o3-mini|1304|+5/-4|-|-|-|
|18|o1-mini|1304|+4/-3|-|-|-|
|18|Gemini-1.5-Pro-002|1302|+3/-3|-|-|-|
|...<br>28|Meta-Llama-3.1-405B-Instruct-bf16|1269|+4/-3|yes|Dense|405B|
|...<br>38|Llama-3.3-70B-Instruct|1257|+5/-3|yes|Dense|70B|
|...<br>39|Qwen2.5-72B-Instruct|1257|+3/-3|yes|Dense|72B|
|...<br>59|Gemma-2-27B-it|1220|+3/-2|yes|Dense|27B|

---
## QUESTION chainH-018  [A / strong_chain]
**Q:** ProLong's table gives Llama-3-8B 66.5 on a broad multi-subject task. How many points does a 2026 DeepSeek paper's abstract report for its memory-lookup model on that task?

**Reference answer:** The task is MMLU; the Engram abstract reports +3.4.

**Bridge entity (unnamed in the question):** MMLU  aliases: ['mmlu']

**Required facts (accepted phrases):**
- fact 0: Bridge is MMLU | accept: ['mmlu', 'massive multitask'] | chunks: ['gao_2024_prolong::s08::c00', 'deepseek_2026_engram::s01::c00']
- fact 1: +3.4 | accept: ['3.4', '3.4 points'] | chunks: ['deepseek_2026_engram::s01::c00']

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

### GOLD CHUNK [deepseek_2026_engram::s01::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract**

While Mixture-of-Experts (MoE) scales capacity via conditional computation, Transformers lack a native primitive for knowledge lookup, forcing them to inefficiently simulate retrieval through computation. To address this, we introduce conditional memory as a complementary sparsity axis, instantiated via **Engram** , a module that modernizes classic _𝑁_ -gram embedding for O(1) lookup. By formulating the _Sparsity Allocation_ problem, we uncover a U-shaped scaling law that optimizes the trade-off between neural computation (MoE) and static memory (Engram). Guided by this law, we scale Engram to 27B parameters, achieving superior performance over a strictly iso-parameter and iso-FLOPs MoE baseline. Most notably, while the memory module is expected to aid knowledge retrieval (e.g., MMLU +3.4; CMMLU +4.0), we observe even larger gains in general reasoning (e.g., BBH +5.0; ARC-Challenge +3.7) and code/math domains (HumanEval +3.0; MATH +2.4). Mechanistic analyses reveal that Engram relieves the backbone’s early layers from static reconstruction, effectively deepening the network for complex reasoning. Furthermore, by delegating local dependencies to lookups, it frees up attention capacity for global context, substantially boosting long-context retrieval (e.g., MultiQuery NIAH: 84.2 → 97.0). Finally, Engram establishes infrastructure-aware efficiency: its deterministic addressing enables runtime prefetching from host memory, incurring negligible overhead. We envision conditional memory as an indispensable modeling primitive for nextgeneration sparse models. Code available at: `https://github.com/deepseek-ai/Engram` .

---
## QUESTION chainI-003  [A / strong_chain]
**Q:** In DeepSeek-V4, the hybrid design's CSA branch compresses along the sequence and then hands off to a selection method inherited from an earlier DeepSeek release. Which piece of the inherited method still scales quadratically with length even though its overall cost drops to roughly length times budget?

**Reference answer:** DSA reduces core attention from O(L^2) to O(Lk). The lightning indexer still costs O(L^2), but it is far cheaper than MLA.

**Bridge entity (unnamed in the question):** DeepSeek Sparse Attention  aliases: ['DSA']

**Required facts (accepted phrases):**
- fact 0: The method is DSA | accept: ['dsa', 'deepseek sparse attention'] | chunks: ['deepseek_2026_v4::s03::c02']
- fact 1: Core attention complexity O(Lk) | accept: ['o(lk)', 'lk', 'l k', 'l*k'] | chunks: ['deepseek_2025_v32_dsa::s06::c00']
- fact 2: The lightning indexer remains quadratic | accept: ['lightning indexer', 'indexer'] | chunks: ['deepseek_2025_v32_dsa::s06::c00']

### GOLD CHUNK [deepseek_2026_v4::s03::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

Compared with the DeepSeek-V3 architecture (DeepSeek-AI, 2024), DeepSeek-V4 series retain the DeepSeekMoE framework (Dai et al., 2024) and Multi-Token Prediction (MTP) strategy, while introducing several key innovations in architecture and optimization. To enhance longcontext efficiency, we design a hybrid attention mechanism combining Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA). CSA compresses the KV caches along the sequence dimension and then performs DeepSeek Sparse Attention (DSA) (DeepSeekAI, 2025), whereas HCA applies more aggressive compression to the KV caches but keeps dense attention. To strengthen modeling capability, we incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) that upgrade conventional residual connections. Additionally, we introduce the Muon (Jordan et al., 2024; Liu et al., 2025) optimizer to the training of DeepSeek-V4 series, leading to faster convergence and improved training stability.

### GOLD CHUNK [deepseek_2025_v32_dsa::s06::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.3. Inference Costs**

DSA reduces the core attention complexity of the main model from O<sup>�</sup> _𝐿_<sup>2�</sup> to O( _𝐿𝑘_ ), where _𝑘_ (≪ _𝐿_ ) is the number of selected tokens. Although the lightning indexer still has a complexity of O<sup>�</sup> _𝐿_<sup>2�</sup> , it requires much less computation compared with MLA in DeepSeek-V3.1-Terminus. Combined with our optimized implementation, DSA achieves a significant end-to-end speedup in long-context scenarios. Figure 3 presents how token costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2 vary with the token position in the sequence. These costs are estimated from benchmarking the actual service deployed on H800 GPUs, at a rental price of 2 USD per GPU hour. Note that for short-sequence prefilling, we specially implement a masked MHA mode to simulate DSA, which can achieve higher efficiency under short-context conditions.

---
## QUESTION chainE-024  [A / strong_chain]
**Q:** An off-policy RL paper's related work says one open model's RL recipe discards rollouts whose likelihood is small under the current policy. Name it, and in which mode is its selection mechanism implemented?

**Reference answer:** The model is DeepSeek-V3.2. It implements DSA in the MQA mode of MLA.

**Bridge entity (unnamed in the question):** DeepSeek-V3.2  aliases: ['DeepSeek-v3.2']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-V3.2 | accept: ['deepseek-v3.2', 'deepseek v3.2', 'deepseekv3.2', 'v3.2'] | chunks: ['oapl_2026_offpolicy_rlvr::s07::c00']
- fact 1: MQA mode | accept: ['mqa', 'mqa mode', 'multi-query attention'] | chunks: ['deepseek_2025_v32_dsa::s03::c01']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s07::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **4 Related Work**

**Off-policy RL Post-Training** Approaches for dealing with off-policy sampling in RL post-training can broadly be divided into those that avoid importance sampling, and those that apply importance sampling or a related variation of it.

Examples of methods that avoid importance sampling include Melo et al. (2025), who estimate Fisher information for token masking, or Arnal et al. (2025), who bias their objective function for performance improvement guarantees. OAPL similarly avoids the added variance of importance sampling, but does not require additional estimation procedures while remaining unbiased. The most closely related works to ours in this category use squared regression losses for either on- or off-policy training, e.g. REBEL (Gao et al., 2024a), REFUEL (Gao et al., 2024b), AGRO (Tang et al., 2025) or Kimi K2 (Team et al., 2025a). However, these approaches do not estimate _V_<sup>_∗_</sup> as OAPL does, replacing it instead with group-relative baselines for variance reduction, similar to the RLOO estimator (Kool et al., 2019).

_π_ <u>(</u> _<u>y|x</u>_ <u>)</u> Approaches that rely on importance sampling, or just the importance ratio _π_ vllm( _y|x_ )<sup>, vary in exactly how they apply</sup> it. For instance, DeepSeek-v3.2 (Liu et al., 2025a) deletes rollouts whose likelihood is small under _π_ , and Zhao et al. (2025) and Zheng et al. (2025b) delete tokens whose token-level ratio is too large or too small. Roux et al. (2025) and Su et al. (2026) construct objective functions to bound the gradients of tokens with large importance ratios. By avoiding importance sampling, OAPL avoids having to delete samples or tokens that could be useful for learning, and does not incur bias or additional tuning costs by adding clipping to ratios or gradients.

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

<!-- Start of picture text -->
u 𝑡 = Attn � h 𝑡 , � c 𝑠 �� 𝐼𝑡 , 𝑠 ∈ Top-k� 𝐼𝑡 ,:���. (2)<br><!-- End of picture text -->

**Instantiate DSA Under MLA.** For the consideration of continued training from DeepSeekV3.1-Terminus, we instantiate DSA based on MLA (DeepSeek-AI, 2024) for DeepSeek-V3.2. At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency (Yuan et al., 2025). Therefore, we implement DSA based on the MQA (Shazeer, 2019) mode of MLA<sup>1</sup> , where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token. The DSA architecture based on MLA is illustrated in Figure 2. We also provide an open-source implementation of DeepSeek-V3.2<sup>2</sup> to specify the details unambiguously.

---
## QUESTION chainI-005  [A / strong_chain]
**Q:** In DeepSeek-V4, the hybrid design's CSA branch compresses along the sequence and then hands off to a selection method inherited from an earlier DeepSeek release. Before its final reinforcement learning, that release was trained via distillation from narrow experts. How many fields were they built for?

**Reference answer:** DSA is part of DeepSeek-V3.2, whose post-training built specialists in six domains (math, programming, logical reasoning, agentic tasks, agentic coding, agentic search).

**Bridge entity (unnamed in the question):** DeepSeek Sparse Attention  aliases: ['DSA']

**Required facts (accepted phrases):**
- fact 0: The method is DSA | accept: ['dsa', 'deepseek sparse attention'] | chunks: ['deepseek_2026_v4::s03::c02']
- fact 1: Six specialized domains | accept: ['six', '6'] | chunks: ['deepseek_2025_v32_dsa::s07::c01']

### GOLD CHUNK [deepseek_2026_v4::s03::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

Compared with the DeepSeek-V3 architecture (DeepSeek-AI, 2024), DeepSeek-V4 series retain the DeepSeekMoE framework (Dai et al., 2024) and Multi-Token Prediction (MTP) strategy, while introducing several key innovations in architecture and optimization. To enhance longcontext efficiency, we design a hybrid attention mechanism combining Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA). CSA compresses the KV caches along the sequence dimension and then performs DeepSeek Sparse Attention (DSA) (DeepSeekAI, 2025), whereas HCA applies more aggressive compression to the KV caches but keeps dense attention. To strengthen modeling capability, we incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) that upgrade conventional residual connections. Additionally, we introduce the Muon (Jordan et al., 2024; Liu et al., 2025) optimizer to the training of DeepSeek-V4 series, leading to faster convergence and improved training stability.

### GOLD CHUNK [deepseek_2025_v32_dsa::s07::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **3. Post-Training**

pre-trained DeepSeek-V3.2 base checkpoint. In addition to writing tasks and general questionanswering, our framework encompasses six specialized domains: mathematics, programming, general logical reasoning, general agentic tasks, agentic coding, and agentic search, with all the domains supporting both thinking and non-thinking modes. Each specialist is trained with largescale Reinforcement Learning (RL) computing. Furthermore, we employ different models to generate training data for long chain-of-thought reasoning (thinking mode) and direct response generation (non-thinking mode). Once the specialist models are prepared, they are used to produce the domain-specific data for the final checkpoint. Experimental results demonstrate that models trained on the distilled data achieve performance levels only marginally below those of domain-specific specialists, with the performance gap being effectively eliminated through subsequent RL training.

**Mixed RL Training** For DeepSeek-V3.2, we still adopt Group Relative Policy Optimization (GRPO) (DeepSeek-AI, 2025; Shao et al., 2024) as the RL training algorithm. As DeepSeekV3.2-Exp, we merge reasoning, agent, and human alignment training into one RL stage. This approach effectively balances performance across diverse domains while circumventing the catastrophic forgetting issues commonly associated with multi-stage training paradigms. For reasoning and agent tasks, we employ rule-based outcome reward, length penalty, and language consistency reward. For general tasks, we employ a generative reward model where each prompt has its own rubrics for evaluation.
