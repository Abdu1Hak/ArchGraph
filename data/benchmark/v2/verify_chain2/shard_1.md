# Chain verification shard 1 of 3 (38 questions)

---
## QUESTION chainF-018  [A / strong_chain]
**Q:** DeepSeek-V3's post-training distills reasoning from one specific long chain-of-thought model series. A Google open-model report lists that series; what rating does it show for it?

**Reference answer:** The series is DeepSeek-R1. In Gemma 3's table it has an Elo of 1363 and is listed as a mixture-of-experts model (671B total / 37B active).

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['deepseek r1', 'r1']

**Required facts (accepted phrases):**
- fact 0: Series is DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'r1'] | chunks: ['deepseek_2024_v3::s06::c00']
- fact 1: Elo 1363 | accept: ['1363', '1363 elo'] | chunks: ['gemma_2025_gemma3::s10::c00']
- fact 2: Mixture-of-experts type | accept: ['moe', 'mixture-of-experts', 'mixture of experts'] | chunks: ['gemma_2025_gemma3::s10::c00']

### GOLD CHUNK [deepseek_2024_v3::s06::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Post-Training: Knowledge Distillation from DeepSeek-R1**

- We introduce an innovative methodology to distill reasoning capabilities from the longChain-of-Thought (CoT) model, specifically from one of the DeepSeek R1 series models, into standard LLMs, particularly DeepSeek-V3. Our pipeline elegantly incorporates the

5

verification and reflection patterns of R1 into DeepSeek-V3 and notably improves its reasoning performance. Meanwhile, we also maintain control over the output style and length of DeepSeek-V3.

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
## QUESTION chainG-021  [A / strong_chain]
**Q:** A consensus-of-many-samples technique raised a pure-RL reasoner from 77.9% on a 2024 invitational exam to a higher value. Which data structure does one language-model-program runtime use to serve such repeated sampling cheaply?

**Reference answer:** Self-consistency; SGLang's RadixAttention keeps a radix tree of KV cache so repeated samples reuse the shared prefix.

**Bridge entity (unnamed in the question):** self-consistency  aliases: ['self consistency']

**Required facts (accepted phrases):**
- fact 0: identifies self-consistency | accept: ['self-consistency', 'self consistency'] | chunks: ['deepseek_2025_r1::s07::c00', 'zheng_2023_sglang::s04::c04']
- fact 1: radix tree | accept: ['radix tree', 'radixattention'] | chunks: ['zheng_2023_sglang::s04::c01']

### GOLD CHUNK [deepseek_2025_r1::s07::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.3. Incentivize Reasoning Capability in LLMs**

Specifically, we apply the RL technique on the DeepSeek-V3 base to train DeepSeek-R1-Zero. During training, we design a straightforward template, to require DeepSeek-R1-Zero to first produce a reasoning process, followed by the final answer. We intentionally limit our constraints to this structural format, avoiding any content-specific biases to ensure that we can accurately observe the model’s natural progression during the RL process.

Figure 1(a) depicts the performance trajectory of DeepSeek-R1-Zero on the AIME 2024 benchmark throughout the RL training process, where the average pass@1 score on AIME 2024 shows a significant increase, jumping from an initial 15.6% to 77.9%. In addition, by leveraging the self-consistency decoding (Wang et al., 2023c), the model’s performance can be

4

Table 2 | An interesting “aha moment” of an intermediate version of DeepSeek-R1-Zero. The model learns to rethink using an anthropomorphic tone. This is also an aha moment for us, allowing us to witness the power and beauty of reinforcement learning.

Question: If _𝑎>_ 1, then the sum of the real solutions of ~~<u>√</u>~~ _𝑎_ −<sup>~~<u>√</u>~~</sup> _𝑎_ + _𝑥_ = _𝑥_ is equal to

### GOLD CHUNK [zheng_2023_sglang::s04::c04]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **3 Efficient KV Cache Reuse with RadixAttention**

Figure 3: Examples of RadixAttention operations with an LRU eviction policy, illustrated across nine time points. The figure demonstrates the dynamic evolution of the radix tree in response to various requests. These requests include two chat sessions, a batch of few-shot learning inquiries, and a self-consistency sampling. Each tree edge carries a label denoting a substring or a sequence of tokens. The nodes are color-coded to reflect different states: green for newly added nodes, blue for cached nodes accessed during the time point, and red for nodes that have been evicted. In step (1), the radix tree is initially empty. In step (2), the server processes an incoming user message "Hello" and responds with the LLM output "Hi". The system prompt "You are a helpful assistant", the user message "Hello!", and the LLM reply "Hi!" are consolidated into the tree as a single edge linked to a new node. In step (3), a new prompt arrives and the server finds the prefix of the prompt (i.e., the first turn of the conversation) in the radix tree and reuses its KV cache. The new turn is appended to the tree as a new node. In step (4), a new chat session begins. The node “b” from (3) is split into two nodes to allow the two chat sessions to share the system prompt. In step (5), the second chat session continues. However, due to the memory limit, node "c" from (4) must be evicted. The new turn is appended after node "d" in (4). In step (6), the server receives a few-shot learning query, processes it, and inserts it into the tree. The root node is split because the new query does not share any prefix with existing nodes. In step (7), the server receives a batch of additional few-shot learning queries. These queries share the same set of few-shot examples, so we split node ’e’ from (6) to enable sharing. In step (8), the server receives a new message from the first chat session. It evicts all nodes from the second chat session (node "g" and "h") as they are least recently used. In step (9), the server receives a request to sample more answers for the questions in node "j" from (8), likely for self-consistency prompting. To make space for these requests, we evict node "i", "k", and "l" in (8).

### GOLD CHUNK [zheng_2023_sglang::s04::c01]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **3 Efficient KV Cache Reuse with RadixAttention**

This section introduces RadixAttention, a novel technique for automatic and systematic KV cache reuse during runtime. Unlike existing systems that discard the KV cache after a generation request finishes, our system retains the cache for prompts and generation results in a radix tree, enabling efficient prefix search, reuse, insertion, and eviction. We implement an LRU eviction policy and a cache-aware scheduling policy to enhance the cache hit rate. RadixAttention is compatible with techniques like continuous batching [60], paged attention [23], and tensor parallelism [44]. In addition, it introduces only negligible memory and time overhead when there is no cache hit.

**RadixAttention.** A radix tree is a data structure that serves as a space-efficient alternative to a classical trie (prefix tree). Unlike typical trees, the edges of a radix tree can be labeled not just with single elements but also with sequences of elements of varying lengths, significantly enhancing efficiency. In our system, we utilize a radix tree to manage a mapping between sequences of tokens, and their corresponding KV cache tensors. These KV cache tensors are stored in a non-contiguous, paged layout, where the size of each page is equivalent to one token. Because GPU memory is quickly filled by the KV cahce, we introduce a simple LRU eviction policy that evicts the least recently used leaf first. By evicting leaves first, we enable the re-use of their common ancestors until those ancestors become leaves and are also evicted.

---
## QUESTION chainH-015  [A / strong_chain]
**Q:** Which DeepSeek model omitted the step ProLong evaluates after, and what reason was given?

**Reference answer:** DeepSeek-R1-Zero bypassed SFT before RL, hypothesizing that human-defined reasoning patterns may limit model exploration.

**Bridge entity (unnamed in the question):** SFT  aliases: ['supervised fine-tuning']

**Required facts (accepted phrases):**
- fact 0: Bridge is SFT | accept: ['sft', 'supervised fine-tuning'] | chunks: ['gao_2024_prolong::s07::c00', 'deepseek_2025_r1::s02::c01']
- fact 1: Model is R1-Zero | accept: ['r1-zero', 'r1 zero'] | chunks: ['deepseek_2025_r1::s02::c01']
- fact 2: Human-defined patterns limit exploration | accept: ['limit model exploration', 'limit exploration', 'human-defined'] | chunks: ['deepseek_2025_r1::s02::c01']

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

### GOLD CHUNK [deepseek_2025_r1::s02::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

To tackle these issues, we aim to explore the potential of LLMs for developing reasoning abilities through self-evolution in an RL framework, with minimal reliance on human labeling efforts. Specifically, we build upon DeepSeek-V3-Base (DeepSeek-AI, 2024b) and employ Group Relative Policy Optimization (GRPO) (Shao et al., 2024) as our RL framework. The reward signal is solely based on the correctness of final predictions against ground-truth answers, without imposing constraints on the reasoning process itself. Notably, we bypass the conventional supervised fine-tuning (SFT) phase before RL training. This design choice stems from our hypothesis that human-defined reasoning patterns may limit model exploration, whereas unrestricted RL training can better incentivize the emergence of novel reasoning capabilities in LLMs. Through this process, detailed in Section 2, our model (referred to as DeepSeek-R1Zero) naturally developed diverse and sophisticated reasoning behaviors. In solving reasoning problems, the model exhibits a tendency to generate longer responses, incorporating verification, reflection, and the exploration of alternative approaches within each response. Although we do not explicitly teach the model how to reason, it successfully learns improved reasoning strategies through reinforcement learning.

---
## QUESTION chainE-022  [A / strong_chain]
**Q:** An off-policy RL paper's related work says one open model's RL recipe discards rollouts whose likelihood is small under the current policy. Name it, and what complexity does its core attention reduce to?

**Reference answer:** The model is DeepSeek-V3.2. DSA reduces core attention complexity from O(L^2) to O(Lk).

**Bridge entity (unnamed in the question):** DeepSeek-V3.2  aliases: ['DeepSeek-v3.2']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-V3.2 | accept: ['deepseek-v3.2', 'deepseek v3.2', 'deepseekv3.2', 'v3.2'] | chunks: ['oapl_2026_offpolicy_rlvr::s07::c00']
- fact 1: O(Lk) complexity | accept: ['o(lk)', 'o(l k)', 'lk'] | chunks: ['deepseek_2025_v32_dsa::s06::c00']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s07::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **4 Related Work**

**Off-policy RL Post-Training** Approaches for dealing with off-policy sampling in RL post-training can broadly be divided into those that avoid importance sampling, and those that apply importance sampling or a related variation of it.

Examples of methods that avoid importance sampling include Melo et al. (2025), who estimate Fisher information for token masking, or Arnal et al. (2025), who bias their objective function for performance improvement guarantees. OAPL similarly avoids the added variance of importance sampling, but does not require additional estimation procedures while remaining unbiased. The most closely related works to ours in this category use squared regression losses for either on- or off-policy training, e.g. REBEL (Gao et al., 2024a), REFUEL (Gao et al., 2024b), AGRO (Tang et al., 2025) or Kimi K2 (Team et al., 2025a). However, these approaches do not estimate _V_<sup>_∗_</sup> as OAPL does, replacing it instead with group-relative baselines for variance reduction, similar to the RLOO estimator (Kool et al., 2019).

_π_ <u>(</u> _<u>y|x</u>_ <u>)</u> Approaches that rely on importance sampling, or just the importance ratio _π_ vllm( _y|x_ )<sup>, vary in exactly how they apply</sup> it. For instance, DeepSeek-v3.2 (Liu et al., 2025a) deletes rollouts whose likelihood is small under _π_ , and Zhao et al. (2025) and Zheng et al. (2025b) delete tokens whose token-level ratio is too large or too small. Roux et al. (2025) and Su et al. (2026) construct objective functions to bound the gradients of tokens with large importance ratios. By avoiding importance sampling, OAPL avoids having to delete samples or tokens that could be useful for learning, and does not incur bias or additional tuning costs by adding clipping to ratios or gradients.

### GOLD CHUNK [deepseek_2025_v32_dsa::s06::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.3. Inference Costs**

DSA reduces the core attention complexity of the main model from O<sup>�</sup> _𝐿_<sup>2�</sup> to O( _𝐿𝑘_ ), where _𝑘_ (≪ _𝐿_ ) is the number of selected tokens. Although the lightning indexer still has a complexity of O<sup>�</sup> _𝐿_<sup>2�</sup> , it requires much less computation compared with MLA in DeepSeek-V3.1-Terminus. Combined with our optimized implementation, DSA achieves a significant end-to-end speedup in long-context scenarios. Figure 3 presents how token costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2 vary with the token position in the sequence. These costs are estimated from benchmarking the actual service deployed on H800 GPUs, at a rental price of 2 USD per GPU hour. Note that for short-sequence prefilling, we specially implement a masked MHA mode to simulate DSA, which can achieve higher efficiency under short-context conditions.

---
## QUESTION chainI-014  [A / strong_chain]
**Q:** A DeepSeek long-context architecture runs three pathways in parallel, one for local context. Another lab's open multimodal family limits cache growth with that same local mechanism. In that family, how large is the rotary-position base for layers that see the full context?

**Reference answer:** Gemma 3 uses an RoPE base frequency of 1M on its global layers.

**Bridge entity (unnamed in the question):** sliding window attention  aliases: ['sliding window', 'sliding attention']

**Required facts (accepted phrases):**
- fact 0: Local mechanism is sliding window | accept: ['sliding window', 'sliding attention'] | chunks: ['deepseek_2025_nsa::s02::c02', 'gemma_2025_gemma3::s03::c00']
- fact 1: Global base 1M | accept: ['1m', '1 million', '1,000,000'] | chunks: ['gemma_2025_gemma3::s03::c00']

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

---
## QUESTION chainF-007  [A / strong_chain]
**Q:** Alongside the main release, the predecessor that DeepSeek-V3 builds on also shipped a small open model for the research community. What were that small model's total and activated parameter counts?

**Reference answer:** DeepSeek-V2 shipped DeepSeek-V2-Lite with 15.7B total parameters and 2.4B activated per token.

**Bridge entity (unnamed in the question):** DeepSeek-V2  aliases: ['deepseek v2', 'deepseekv2', 'deepseek-v2']

**Required facts (accepted phrases):**
- fact 0: Predecessor is DeepSeek-V2 | accept: ['deepseek-v2', 'deepseek v2'] | chunks: ['deepseek_2024_v3::s04::c00']
- fact 1: 15.7B total parameters | accept: ['15.7b', '15.7 billion'] | chunks: ['deepseek_2024_v2::s03::c04']
- fact 2: 2.4B activated parameters | accept: ['2.4b', '2.4 billion'] | chunks: ['deepseek_2024_v2::s03::c04']

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

### GOLD CHUNK [deepseek_2024_v2::s03::c04]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

In order to facilitate further research and development on MLA and DeepSeekMoE, we also release DeepSeek-V2-Lite, a smaller model equipped with MLA and DeepSeekMoE, for the open-source community. It has a total of 15.7B parameters, where 2.4B are activated for each token. Detailed descriptions about DeepSeek-V2-Lite can be found in Appendix B.

In the rest of this paper, we first provide a detailed description of the model architecture of DeepSeek-V2 (Section 2). Subsequently, we introduce our pre-training endeavors, including the training data construction, hyper-parameter settings, infrastructures, long context extension, and the evaluation of model performance and efficiency (Section 3). Following this, we demonstrate our efforts in alignment, encompassing Supervised Fine-Tuning (SFT), Reinforcement

5

Learning (RL), the evaluation results, and other discussion (Section 4). Finally, we summarize the conclusion, deliberate on the current limitations of DeepSeek-V2, and outline our future work (Section 5).

---
## QUESTION chainE-007  [A / strong_chain]
**Q:** A 671B MoE report learned from a certain reasoning-model series. In that series' RL-only precursor, how many distinct prompts go into each training step?

**Reference answer:** The series is DeepSeek-R1. Each training step consists of 32 unique questions.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['R1']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'deepseekr1', 'r1 series', 'r1-zero', 'r1'] | chunks: ['deepseek_2024_v3::s06::c00']
- fact 1: 32 questions per step | accept: ['32', 'thirty-two', 'thirty two', 'thirtytwo', '32 unique'] | chunks: ['deepseek_2025_r1::s04::c01']

### GOLD CHUNK [deepseek_2024_v3::s06::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Post-Training: Knowledge Distillation from DeepSeek-R1**

- We introduce an innovative methodology to distill reasoning capabilities from the longChain-of-Thought (CoT) model, specifically from one of the DeepSeek R1 series models, into standard LLMs, particularly DeepSeek-V3. Our pipeline elegantly incorporates the

5

verification and reflection patterns of R1 into DeepSeek-V3 and notably improves its reasoning performance. Meanwhile, we also maintain control over the output style and length of DeepSeek-V3.

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

---
## QUESTION chainE-014  [A / strong_chain]
**Q:** In InstructGPT's list of public datasets where RLHF caused regressions, the second item follows an extractive-QA benchmark. DeepSeek's lookup-memory model is scored against a matched baseline on that second dataset. By how many points does it improve?

**Reference answer:** The dataset is DROP. Engram-27B improves DROP by +3.3 over the MoE-27B baseline.

**Bridge entity (unnamed in the question):** DROP  aliases: []

**Required facts (accepted phrases):**
- fact 0: Bridge: DROP | accept: ['drop', 'drop benchmark', 'drop dataset'] | chunks: ['ouyang_2022_instructgpt::s02::c04', 'deepseek_2026_engram::s02::c03']
- fact 1: +3.3 points | accept: ['3.3', '+3.3', '3.3 points'] | chunks: ['deepseek_2026_engram::s02::c03']

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c04]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

**InstructGPT models show improvements in truthfulness over GPT-3.** On the TruthfulQA benchmark, InstructGPT generates truthful and informative answers about twice as often as GPT-3. Our results are equally strong on the subset of questions that were not adversarially selected against GPT-3. On “closed-domain” tasks from our API prompt distribution, where the output should not contain information that is not present in the input (e.g. summarization and closed-domain QA), InstructGPT models make up information not present in the input about half as often as GPT-3 (a 21% vs. 41% hallucination rate, respectively).

**InstructGPT shows small improvements in toxicity over GPT-3, but not bias.** To measure toxicity, we use the RealToxicityPrompts dataset (Gehman et al., 2020) and conduct both automatic and human evaluations. InstructGPT models generate about 25% fewer toxic outputs than GPT-3 when prompted to be respectful. InstructGPT does not significantly improve over GPT-3 on the Winogender (Rudinger et al., 2018) and CrowSPairs (Nangia et al., 2020) datasets.

**We can minimize performance regressions on public NLP datasets by modifying our RLHF fine-tuning procedure.** During RLHF fine-tuning, we observe performance regressions compared to GPT-3 on certain public NLP datasets, notably SQuAD (Rajpurkar et al., 2018), DROP (Dua et al., 2019), HellaSwag (Zellers et al., 2019), and WMT 2015 French to English translation (Bojar et al., 2015). This is an example of an “alignment tax” since our alignment procedure comes at the cost of

3

### GOLD CHUNK [deepseek_2026_engram::s02::c03]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **1. Introduction**

To quantify the synergy between these two primitives, we formulate the _Sparsity Allocation_ problem: given a fixed total parameter budget, how should capacity be distributed between MoE experts and Engram memory? Our experiments uncover a distinct U-shaped scaling law, revealing that even simple lookup mechanisms, when treated as a first-class modeling primitive, act as essential complements to neural computation. Guided by this allocation law, we scale Engram to a 27B-parameter model. Compared to a strictly iso-parameter and isoFLOPs MoE-27B baseline, Engram-27B achieves superior efficiency across diverse domains. Crucially, the gains are not limited to knowledge-intensive tasks (e.g., MMLU: +3.4; CMMLU: +4.0; MMLU-Pro: +1.8), where memory capacity is intuitively beneficial; we observe even more significant improvements in general reasoning (e.g., BBH: +5.0; ARC-Challenge: +3.7; DROP: +3.3) and code/math domains (e.g., HumanEval: +3.0; MATH: +2.4; GSM8K: +2.2).

Mechanistic analysis via LogitLens (nostalgebraist, 2020) and CKA (Hendrycks et al., 2021a) reveals the source of these gains: Engram relieves the backbone from reconstructing static knowledge in early layers, thereby increasing effective depth available for complex reasoning. Furthermore, by delegating local dependencies to lookups, Engram frees up attention capacity to focus on global context, enabling exceptional performance in long-context scenarios—substantially outperforming baselines on LongPPL (Fang et al.) and RULER (Hsieh et al.) (e.g., Multi-Query NIAH: 97.0 vs. 84.2; Variable Tracking: 89.0 vs. 77.0).

Finally, we establish infrastructure-aware efficiency as a first-class principle. Unlike MoE’s dynamic routing, Engram employs deterministic IDs to enable runtime prefetching, overlapping

2

---
## QUESTION chainE-021  [A / strong_chain]
**Q:** An off-policy RL paper's related work says one open model's RL recipe discards rollouts whose likelihood is small under the current policy. Name it, and how many specialised areas does its pipeline cover?

**Reference answer:** The model is DeepSeek-V3.2. It covers six specialized domains and distills domain-specific data from specialist models.

**Bridge entity (unnamed in the question):** DeepSeek-V3.2  aliases: ['DeepSeek-v3.2']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-V3.2 | accept: ['deepseek-v3.2', 'deepseek v3.2', 'deepseekv3.2', 'v3.2'] | chunks: ['oapl_2026_offpolicy_rlvr::s07::c00']
- fact 1: six domains | accept: ['six', '6'] | chunks: ['deepseek_2025_v32_dsa::s07::c01']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s07::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **4 Related Work**

**Off-policy RL Post-Training** Approaches for dealing with off-policy sampling in RL post-training can broadly be divided into those that avoid importance sampling, and those that apply importance sampling or a related variation of it.

Examples of methods that avoid importance sampling include Melo et al. (2025), who estimate Fisher information for token masking, or Arnal et al. (2025), who bias their objective function for performance improvement guarantees. OAPL similarly avoids the added variance of importance sampling, but does not require additional estimation procedures while remaining unbiased. The most closely related works to ours in this category use squared regression losses for either on- or off-policy training, e.g. REBEL (Gao et al., 2024a), REFUEL (Gao et al., 2024b), AGRO (Tang et al., 2025) or Kimi K2 (Team et al., 2025a). However, these approaches do not estimate _V_<sup>_∗_</sup> as OAPL does, replacing it instead with group-relative baselines for variance reduction, similar to the RLOO estimator (Kool et al., 2019).

_π_ <u>(</u> _<u>y|x</u>_ <u>)</u> Approaches that rely on importance sampling, or just the importance ratio _π_ vllm( _y|x_ )<sup>, vary in exactly how they apply</sup> it. For instance, DeepSeek-v3.2 (Liu et al., 2025a) deletes rollouts whose likelihood is small under _π_ , and Zhao et al. (2025) and Zheng et al. (2025b) delete tokens whose token-level ratio is too large or too small. Roux et al. (2025) and Su et al. (2026) construct objective functions to bound the gradients of tokens with large importance ratios. By avoiding importance sampling, OAPL avoids having to delete samples or tokens that could be useful for learning, and does not incur bias or additional tuning costs by adding clipping to ratios or gradients.

### GOLD CHUNK [deepseek_2025_v32_dsa::s07::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **3. Post-Training**

pre-trained DeepSeek-V3.2 base checkpoint. In addition to writing tasks and general questionanswering, our framework encompasses six specialized domains: mathematics, programming, general logical reasoning, general agentic tasks, agentic coding, and agentic search, with all the domains supporting both thinking and non-thinking modes. Each specialist is trained with largescale Reinforcement Learning (RL) computing. Furthermore, we employ different models to generate training data for long chain-of-thought reasoning (thinking mode) and direct response generation (non-thinking mode). Once the specialist models are prepared, they are used to produce the domain-specific data for the final checkpoint. Experimental results demonstrate that models trained on the distilled data achieve performance levels only marginally below those of domain-specific specialists, with the performance gap being effectively eliminated through subsequent RL training.

**Mixed RL Training** For DeepSeek-V3.2, we still adopt Group Relative Policy Optimization (GRPO) (DeepSeek-AI, 2025; Shao et al., 2024) as the RL training algorithm. As DeepSeekV3.2-Exp, we merge reasoning, agent, and human alignment training into one RL stage. This approach effectively balances performance across diverse domains while circumventing the catastrophic forgetting issues commonly associated with multi-stage training paradigms. For reasoning and agent tasks, we employ rule-based outcome reward, length penalty, and language consistency reward. For general tasks, we employ a generative reward model where each prompt has its own rubrics for evaluation.

---
## QUESTION chainG-024  [A / strong_chain]
**Q:** A decoding acceleration paper opens by noting a trend where models spend more compute while answering. A large-scale RL recipe paper says the central technique behind that trend elicits which two behaviors?

**Reference answer:** In DAPO, large-scale RL elicits self-verification and iterative refinement.

**Bridge entity (unnamed in the question):** test-time scaling  aliases: ['test time scaling']

**Required facts (accepted phrases):**
- fact 0: identifies test-time scaling | accept: ['test-time scaling', 'test time scaling'] | chunks: ['li_2025_eagle3::s02::c00', 'yu_2025_dapo::s02::c00']
- fact 1: self-verification | accept: ['self-verification', 'self verification'] | chunks: ['yu_2025_dapo::s02::c00']
- fact 2: iterative refinement | accept: ['iterative refinement', 'iterative refinements'] | chunks: ['yu_2025_dapo::s02::c00']

### GOLD CHUNK [li_2025_eagle3::s02::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Modern Large Language Models (LLMs) are being applied to more domains, with their improved capabilities driven by scaling model parameters—some LLMs now exceed hundreds of billions of parameters. In autoregressive generation, each token requires accessing all model parameters, making LLM inference slow and costly.

Recently, test-time scaling up has gained significant attention. Models like ChatGPT o1 and

<!-- Start of picture text -->
4.4<br>4.2<br>4.0<br>EAGLE-2<br>3.8<br>EAGLE-3<br>3.6<br>3.4<br>3.2<br>1 2 4 8<br>6.0<br>5.5<br>EAGLE-2<br>5.0<br>EAGLE-3<br>4.5<br>4.0<br>1 2 4 8<br>Speedup<br>Accept length<br><!-- End of picture text -->

Figure 1: Scaling law evaluated on the MT-bench using LLaMA-Instruct 3.1 8B as the target model, with the x-axis representing the data scale relative to ShareGPT. The new architectural designs in EAGLE-3 enable an increasing scaling curve, which was never observed in the previous works.

DeepSeek-R1 (Guo et al., 2025) engage in deliberate reasoning before responding, pushing the boundaries of LLM capabilities at the cost of longer inference time. However, these models often require lengthy reasoning processes, making them extremely costly, while the increased response time severely impacts user satisfaction. These reasoning models significantly increase the proportion of inference costs in the overall LLM pipeline, driving researchers to explore cheaper and faster inference optimization methods.

### GOLD CHUNK [yu_2025_dapo::s02::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **1 Introduction**

Test-time scaling such as OpenAI’s o1 [1] and DeepSeek’s R1 [2] brings a profound paradigm shift to Large Language Models (LLMs) [3–7]. Test-time scaling enables longer Chain-of-Thought thinking and induces sophisticated reasoning behaviors, which makes the models superior in competitive math and coding tasks like AIME and Codeforces.

The central technique driving the revolution is large-scale Reinforcement Learning (RL), which elicits complex reasoning behaviors such as self-verification and iterative refinement. However, the actual algorithm and key recipe for scalable RL training remains a myth, hidden from technical reports of existing reasoning models [1, 2, 8–11]. In this paper, we reveal significant obstacles in large-scale RL training and open-source a scalable RL system with fully open-sourced algorithm, training code and dataset that provides democratized solutions with industry-level RL results.

We experiment over Qwen2.5-32B [12] as the pretrained model for RL. In our initial GRPO run, we achieved only 30 points on AIME — a performance significantly below DeepSeek’s RL (47 points). A thorough analysis reveals that the naive GRPO baseline suffers from several key issues such as entropy collapse, reward noise, and training instability. The broader community has encountered similar challenges in reproducing DeepSeek’s results [13–19] suggesting that critical training details may have been omitted in the R1 paper that are required to develop an industry-level, large-scale, and reproducible RL system.

---
## QUESTION chainG-010  [A / strong_chain]
**Q:** A decoding-acceleration paper cites an open reasoning model as costly because of lengthy deliberation. What two categories of programmatic scoring signals trained that model's predecessor?

**Reference answer:** DeepSeek-R1-Zero used rule-based accuracy rewards and format rewards.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['deepseek-r1', 'deepseek r1']

**Required facts (accepted phrases):**
- fact 0: identifies the model as DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'r1'] | chunks: ['li_2025_eagle3::s02::c00', 'deepseek_2025_r1::s06::c00']
- fact 1: accuracy reward | accept: ['accuracy reward', 'accuracy rewards'] | chunks: ['deepseek_2025_r1::s06::c00']
- fact 2: format reward | accept: ['format reward', 'format rewards'] | chunks: ['deepseek_2025_r1::s06::c00']

### GOLD CHUNK [li_2025_eagle3::s02::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Modern Large Language Models (LLMs) are being applied to more domains, with their improved capabilities driven by scaling model parameters—some LLMs now exceed hundreds of billions of parameters. In autoregressive generation, each token requires accessing all model parameters, making LLM inference slow and costly.

Recently, test-time scaling up has gained significant attention. Models like ChatGPT o1 and

<!-- Start of picture text -->
4.4<br>4.2<br>4.0<br>EAGLE-2<br>3.8<br>EAGLE-3<br>3.6<br>3.4<br>3.2<br>1 2 4 8<br>6.0<br>5.5<br>EAGLE-2<br>5.0<br>EAGLE-3<br>4.5<br>4.0<br>1 2 4 8<br>Speedup<br>Accept length<br><!-- End of picture text -->

Figure 1: Scaling law evaluated on the MT-bench using LLaMA-Instruct 3.1 8B as the target model, with the x-axis representing the data scale relative to ShareGPT. The new architectural designs in EAGLE-3 enable an increasing scaling curve, which was never observed in the previous works.

DeepSeek-R1 (Guo et al., 2025) engage in deliberate reasoning before responding, pushing the boundaries of LLM capabilities at the cost of longer inference time. However, these models often require lengthy reasoning processes, making them extremely costly, while the increased response time severely impacts user satisfaction. These reasoning models significantly increase the proportion of inference costs in the overall LLM pipeline, driving researchers to explore cheaper and faster inference optimization methods.

### GOLD CHUNK [deepseek_2025_r1::s06::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.2. Reward Design**

The reward is the source of the training signal, which decides the direction of RL optimization. For DeepSeek-R1-Zero, we employ rule-based rewards to deliver precise feedback for data in mathematical, coding, and logical reasoning domains. Our rule-based reward system mainly consists of two types of rewards: accuracy rewards and format rewards.

**Accuracy rewards** evaluate whether the response is correct. For example, in the case of math problems with deterministic results, the model is required to provide the final answer in a specified format (e.g., within a box), enabling reliable rule-based verification of correctness. Similarly, for code competition prompts, a compiler can be utilized to evaluate the model’s

3

<!-- Start of picture text -->
0.9 DeepSeek-R1-Zero AIME accuracy during training DeepSeek-R1-Zero average length per response during training<br>r1-zero-pass@1 20000<br>0.8 r1-zero-cons@16<br>human participants 17500<br>0.7 15000<br>0.6 12500<br>0.5 10000<br>0.4 7500<br>5000<br>0.3<br>2500<br>0.2<br>0<br>0 2000 4000 6000 8000 10000 0 2000 4000 6000 8000 10000<br>Steps Steps<br>Accuracy<br>Average length per response<br><!-- End of picture text -->

Figure 1 | (a) AIME accuracy of DeepSeek-R1-Zero during training. AIME takes a mathematical problem as input and a number as output, illustrated in Table 32. Pass@1 and Cons@16 are described in Supplementary D.1. The baseline is the average score achieved by human participants in the AIME competition. (b) The average response length of DeepSeek-R1-Zero on the training set during the RL process. DeepSeek-R1-Zero naturally learns to solve reasoning tasks with more thinking time. Note that a training step refers to a single policy update operation.

---
## QUESTION chainI-017  [A / strong_chain]
**Q:** DeepSeek-V4 employs a domain-specific language to balance development productivity and runtime efficiency. In the earlier residual-connection paper, which two kernel-level techniques were built with that language?

**Reference answer:** mHC used TileLang for kernel fusion and mixed-precision kernels.

**Bridge entity (unnamed in the question):** TileLang  aliases: ['Tilelang']

**Required facts (accepted phrases):**
- fact 0: Language is TileLang | accept: ['tilelang', 'tile lang'] | chunks: ['deepseek_2026_v4::s03::c03']
- fact 1: Kernel fusion | accept: ['kernel fusion', 'fused kernel', 'kernel fusing'] | chunks: ['deepseek_2025_mhc::s03::c03']
- fact 2: Mixed precision kernels | accept: ['mixed precision', 'mixed-precision'] | chunks: ['deepseek_2025_mhc::s03::c03']

### GOLD CHUNK [deepseek_2026_v4::s03::c03]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

To enable efficient training and inference for DeepSeek-V4 series as well as productive development, we introduce several infrastructure optimizations. First, we design and implement a single fused kernel for MoE modules that fully overlaps computation, communication, and memory access. Second, we employ TileLang (Wang et al., 2026), a Domain-Specific Language (DSL) to balance development productivity and runtime efficiency. Third, we provide efficient batch-invariant and deterministic kernel libraries to ensure bitwise reproducibility across training and inference. Fourth, for the training framework, we extend the autograd framework with tensor-level checkpointing for fine-grained recomputation control; and we enhance training efficiency with a hybrid ZeRO strategy for the Muon optimizer, cost-effective _m_ HC implementations via recomputation and fused kernels, and two-stage contextual parallelism to manage compressed attention. Fifth, for the inference framework, we design a heterogeneous KV cache structure with on-disk storage strategies to enable efficient shared-prefix reuse. In addition, during the post-training stage, we incorporate FP4 quantization-aware training for MoE expert weights and the indexer QK path to reduce memory and computation.

4

### GOLD CHUNK [deepseek_2025_mhc::s03::c03]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

where _𝐿_ and _𝑙_ represent a deeper layer and a shallower layer, respectively. In contrast to Eq. (2), the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>in HC fails to preserve the global mean of the features.This</sup> discrepancy leads to unbounded signal amplification or attenuation, resulting in instability during large-scale training. A further consideration is that, while HC preserves computational efficiency in terms of FLOPs, the hardware efficiency concerning memory access costs for the widened residual stream remains unaddressed in the original design. These factors collectively restrict the practical scalability of HC and hinder its application in large-scale training. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), as shown in Fig. 1(c), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Specifically, _m_ HC utilizes the Sinkhorn-Knopp algorithm (Sinkhorn and Knopp, 1967) to entropically project H _𝑙_<sup>res</sup> onto the Birkhoff polytope. This operation effectively constrains the residual connection matrices within the manifold that is constituted by doubly stochastic matrices. Since the row and column sums of these matrices equal to 1, the operation H _𝑙_<sup>res</sup> **x** _𝑙_ functions as a convex combination of the input features. This characteristic facilitates a well-conditioned signal propagation where the feature mean is conserved, and the signal norm is strictly regularized, effectively mitigating the risk of vanishing or exploding signals. Furthermore, due to the closure of matrix multiplication for doubly stochastic matrices, the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>retains this conservation property.</sup> Consequently, _m_ HC effectively maintains the stability of identity mappings between arbitrary depths. To ensure efficiency, we employ kernel fusion and develop mixed precision kernels utilizing TileLang (Wang et al., 2025). Furthermore, we mitigate the memory footprint through selective recomputing and carefully overlap communication within the DualPipe schedule (Liu et al., 2024b).

---
## QUESTION chainG-013  [A / strong_chain]
**Q:** A decoding acceleration paper names a closed reasoning model next to an open one. An open RL recipe paper on Qwen2.5-32B says the open one's Qwen-32B variant scored how many points on a 2024 invitational exam?

**Reference answer:** The open model's R1-Zero-Qwen-32B variant scored 47 points on AIME 2024, versus 50 for DAPO.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['deepseek-r1', 'deepseek r1', 'deepseek-r1-zero-qwen-32b']

**Required facts (accepted phrases):**
- fact 0: identifies the model as DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'r1'] | chunks: ['li_2025_eagle3::s02::c00', 'yu_2025_dapo::s02::c01']
- fact 1: 47 points | accept: ['47 points', '47'] | chunks: ['yu_2025_dapo::s02::c01']

### GOLD CHUNK [li_2025_eagle3::s02::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Modern Large Language Models (LLMs) are being applied to more domains, with their improved capabilities driven by scaling model parameters—some LLMs now exceed hundreds of billions of parameters. In autoregressive generation, each token requires accessing all model parameters, making LLM inference slow and costly.

Recently, test-time scaling up has gained significant attention. Models like ChatGPT o1 and

<!-- Start of picture text -->
4.4<br>4.2<br>4.0<br>EAGLE-2<br>3.8<br>EAGLE-3<br>3.6<br>3.4<br>3.2<br>1 2 4 8<br>6.0<br>5.5<br>EAGLE-2<br>5.0<br>EAGLE-3<br>4.5<br>4.0<br>1 2 4 8<br>Speedup<br>Accept length<br><!-- End of picture text -->

Figure 1: Scaling law evaluated on the MT-bench using LLaMA-Instruct 3.1 8B as the target model, with the x-axis representing the data scale relative to ShareGPT. The new architectural designs in EAGLE-3 enable an increasing scaling curve, which was never observed in the previous works.

DeepSeek-R1 (Guo et al., 2025) engage in deliberate reasoning before responding, pushing the boundaries of LLM capabilities at the cost of longer inference time. However, these models often require lengthy reasoning processes, making them extremely costly, while the increased response time severely impacts user satisfaction. These reasoning models significantly increase the proportion of inference costs in the overall LLM pipeline, driving researchers to explore cheaper and faster inference optimization methods.

### GOLD CHUNK [yu_2025_dapo::s02::c01]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **1 Introduction**

To close this gap, we release an open-source state-of-the-art system for large-scale LLM RL, which achieves 50 points on AIME 2024 based on Qwen2.5-32B model, outperforming previous state-of-the-art results achieved by DeepSeek-R1-Zero-Qwen-32B [2] (47 points) using 50% training steps (Figure 1). We propose the **D** ecoupled Clip and **D** ynamic s **A** mpling **P** olicy **O** ptimization ( **DAPO** ) algorithm, and introduce 4 key techniques to make RL shine in the long-CoT RL scenario. Details are presented in Section 3.

1. **Clip-Higher** , which promotes the diversity of the system and avoids entropy collapse;

2. **Dynamic Sampling** , which improves training efficiency and stability;

3. **Token-Level Policy Gradient Loss** , which is critical in long-CoT RL scenarios;

4. **Overlong Reward Shaping** , which reduces reward noise and stabilizes training.

Our implementation is based on verl [20]. By fully releasing our state-of-the-art RL system including training code and data, we aim to reveal valuable insights to large-scale LLM RL that benefit the larger community.

---
## QUESTION chainG-006  [A / strong_chain]
**Q:** An off-policy RL paper uses a particular engine as its example for generating rollouts. In that engine's own background section, which arithmetic operation makes each decoding step inefficient?

**Reference answer:** In vLLM's description, the autoregressive phase uses matrix-vector multiplication for each new token, which underutilizes GPU compute and is memory-bound.

**Bridge entity (unnamed in the question):** vLLM  aliases: ['vllm']

**Required facts (accepted phrases):**
- fact 0: identifies the serving engine as vLLM | accept: ['vllm', 'vllm engine'] | chunks: ['kwon_2023_pagedattention::s05::c01']
- fact 1: matrix-vector multiplication | accept: ['matrix-vector', 'matrix vector'] | chunks: ['kwon_2023_pagedattention::s05::c01']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s03::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **2 Background**

In modern RL post-training, there are generally two types of policies: the trainer _π_ and the inference engine _π_ vllm<sup>2</sup> . The trainer _π_ is used to compute gradient updates given generated sequences, while the inference engine _π_ vllm is used for fast generation. However, even when _π_ and _π_ vllm share the same weights, they can output different log-probabilities given the same sequence of tokens. This inherent difference in the log-probabilities from _π_ and _π_ vllm breaks the on-policy assumption of policy gradient-based methods. For example, Liu et al. (2025b) measure the KL divergence between the

> 1To compute these metrics, we sample 10 independent rollouts per prompt. Pass@k is then computed using the unbiased estimator from (Chen et al., 2021). For our code generation experiments, we sample 20 independent rollouts per prompt and use the same estimator.

> 2We use vLLM as our example inference engine throughout the text

2

LLMs Can Learn to Reason Via Off-Policy RL

inference engine and trainer, and found that sudden increases in that divergence contributed to training instability and policy collapse in GRPO. The gap between the inference engine and trainer can be further enlarged in an asynchronous RL training framework (e.g., _π_ vllm could be multiple gradient steps behind the trainer _π_ ).

### GOLD CHUNK [kwon_2023_pagedattention::s05::c01]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **2 Background** > **2.2 LLM Service & Autoregressive Generation**

**The autoregressive generation phase** generates the remaining new tokens sequentially. At iteration _𝑡_ , the model takes one token _𝑥𝑛_ + _𝑡_ as input and computes the probability _𝑃_ ( _𝑥𝑛_ + _𝑡_ +1 | _𝑥_ 1 _, . . . ,𝑥𝑛_ + _𝑡_ ) with the key vectors _𝑘_ 1 _, . . . ,𝑘𝑛_ + _𝑡_ and value vectors _𝑣_ 1 _, . . . , 𝑣𝑛_ + _𝑡_ . Note that the key and value vectors at positions 1 to _𝑛_ + _𝑡_ − 1 are cached at previous iterations, only the new key and value vector _𝑘𝑛_ + _𝑡_ and _𝑣𝑛_ + _𝑡_ are computed at this iteration. This phase completes either when the sequence reaches a maximum length (specified by users or limited by LLMs) or when an end-of-sequence ( _<eos>_ ) token is emitted. The computation at different iterations cannot be parallelized due to the data dependency and often uses matrix-vector multiplication, which is less efficient. As a result, this phase severely underutilizes GPU computation and becomes memory-bound, being responsible for most portion of the latency of a single request.

---
## QUESTION chainI-013  [A / strong_chain]
**Q:** A DeepSeek long-context architecture runs three pathways in parallel, one for local context. Another lab's open multimodal family limits cache growth with that same local mechanism; in that family, what window span does it use?

**Reference answer:** Gemma 3 uses a 1024-token span for its local layers.

**Bridge entity (unnamed in the question):** sliding window attention  aliases: ['sliding window', 'sliding attention']

**Required facts (accepted phrases):**
- fact 0: Local mechanism is sliding window | accept: ['sliding window', 'sliding attention'] | chunks: ['deepseek_2025_nsa::s02::c02', 'gemma_2025_gemma3::s03::c00']
- fact 1: 1024-token span | accept: ['1024', '1,024'] | chunks: ['gemma_2025_gemma3::s02::c00']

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

### GOLD CHUNK [gemma_2025_gemma3::s02::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **1. Introduction**

We present the newest version of Gemma open language models (Gemma Team, 2024a), codesigned with the family of Gemini frontier models (Gemini Team, 2023). This new version comes in sizes comparable to Gemma 2 (Gemma Team, 2024b), with the addition of a 1B model. These models are designed to run on standard consumer-grade hardware such as phones, laptops, and high-end GPUs. This version comes with several new abilities to the Gemma family; namely, multimodality, long context, and multilinguality, while preserving or surpassing the performance of prior versions.

In terms of multimodality, most Gemma 3 models are compatible with a tailored version of the SigLIP vision encoder (Zhai et al., 2023). The language models treat images as a sequence of soft tokens encoded by SigLIP. We reduce the inference cost of image processing by condensing the vision embeddings into a fixed size of 256 vectors. The encoder works at a fixed resolution and we take inspiration from LLaVA (Liu et al., 2024) to enable flexible resolutions with a Pan and Scan (P&S) method.

The second main architectural improvement is an increase in context size to 128K tokens, without reducing performance. A challenge with long context is the memory explosion of the KV cache during inference. To reduce this issue, we interleave multiple local layers between each global

layer, and assign a smaller span of only 1024 tokens to the local layers. Therefore, only the global layers attend to long context, and we have 1 global for every 5 local layers.

---
## QUESTION chainI-004  [A / strong_chain]
**Q:** In DeepSeek-V4, the hybrid design's CSA branch compresses along the sequence and then hands off to a selection method inherited from an earlier DeepSeek release. Which mode of the underlying design was that method built upon?

**Reference answer:** DSA is implemented in the MQA mode of MLA, so each latent key-value vector is shared by all query heads of a token.

**Bridge entity (unnamed in the question):** DeepSeek Sparse Attention  aliases: ['DSA']

**Required facts (accepted phrases):**
- fact 0: The method is DSA | accept: ['dsa', 'deepseek sparse attention'] | chunks: ['deepseek_2026_v4::s03::c02']
- fact 1: MQA mode of MLA | accept: ['mqa', 'multi-query attention', 'multi-query'] | chunks: ['deepseek_2025_v32_dsa::s03::c01']

### GOLD CHUNK [deepseek_2026_v4::s03::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

Compared with the DeepSeek-V3 architecture (DeepSeek-AI, 2024), DeepSeek-V4 series retain the DeepSeekMoE framework (Dai et al., 2024) and Multi-Token Prediction (MTP) strategy, while introducing several key innovations in architecture and optimization. To enhance longcontext efficiency, we design a hybrid attention mechanism combining Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA). CSA compresses the KV caches along the sequence dimension and then performs DeepSeek Sparse Attention (DSA) (DeepSeekAI, 2025), whereas HCA applies more aggressive compression to the KV caches but keeps dense attention. To strengthen modeling capability, we incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) that upgrade conventional residual connections. Additionally, we introduce the Muon (Jordan et al., 2024; Liu et al., 2025) optimizer to the training of DeepSeek-V4 series, leading to faster convergence and improved training stability.

### GOLD CHUNK [deepseek_2025_v32_dsa::s03::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

<!-- Start of picture text -->
u 𝑡 = Attn � h 𝑡 , � c 𝑠 �� 𝐼𝑡 , 𝑠 ∈ Top-k� 𝐼𝑡 ,:���. (2)<br><!-- End of picture text -->

**Instantiate DSA Under MLA.** For the consideration of continued training from DeepSeekV3.1-Terminus, we instantiate DSA based on MLA (DeepSeek-AI, 2024) for DeepSeek-V3.2. At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency (Yuan et al., 2025). Therefore, we implement DSA based on the MQA (Shazeer, 2019) mode of MLA<sup>1</sup> , where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token. The DSA architecture based on MLA is illustrated in Figure 2. We also provide an open-source implementation of DeepSeek-V3.2<sup>2</sup> to specify the details unambiguously.

---
## QUESTION chainE-009  [A / strong_chain]
**Q:** The GSPO paper credits its gains to the latest models of an open-weight family. An inference-efficiency scaling-law paper shows an older 1.5B model from the same lab beating the smallest 0.6B member of that family. Which family is it, and which three design factors explain the older model's lead?

**Reference answer:** The family is Qwen3. Qwen2.5-1.5B has higher throughput than Qwen3-0.6B thanks to a larger hidden size, GQA, and a higher MLP-to-attention ratio.

**Bridge entity (unnamed in the question):** Qwen3  aliases: ['Qwen3-0.6B', 'Qwen3-30B-A3B']

**Required facts (accepted phrases):**
- fact 0: Bridge: Qwen3 | accept: ['qwen3', 'qwen 3', 'qwen3 family'] | chunks: ['qwen_2025_gspo::s02::c00']
- fact 1: hidden size | accept: ['hidden size', 'larger hidden size', 'hidden dimension'] | chunks: ['bian_2025_arch_scaling::s03::c02']
- fact 2: mlp-to-attention ratio | accept: ['mlp-to-attention', 'mlp to attention', 'mlptoattention'] | chunks: ['bian_2025_arch_scaling::s03::c02']

### GOLD CHUNK [qwen_2025_gspo::s02::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **Abstract**

This paper introduces Group Sequence Policy Optimization (GSPO), our stable, efficient, and performant reinforcement learning algorithm for training large language models. Unlike previous algorithms that adopt token-level importance ratios, GSPO defines the importance ratio based on sequence likelihood and performs sequence-level clipping, rewarding, and optimization. We demonstrate that GSPO achieves superior training efficiency and performance compared to the GRPO algorithm, notably stabilizes Mixtureof-Experts (MoE) RL training, and has the potential for simplifying the design of RL infrastructure. These merits of GSPO have contributed to the remarkable improvements in the latest Qwen3 models.

### GOLD CHUNK [bian_2025_arch_scaling::s03::c02]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 1 INTRODUCTION

Our primary goal is to investigate how model architecBatch Size ture influences both inference efficiency and model acFigure 2: Although larger models genercuracy. We begin by comparing the inference efficiency ally achieve lower inference throughput of models with identical parameter counts but varying than smaller ones, Qwen2.5-1.5B outperarchitectures. Next, we train over 200 models, ranging forms Qwen3-0.6B. Despite having the from 80M to 297M parameters on up to 30B tokens, same number of layers, Qwen2.5-1.5B to systematically characterize the relationship between benefits from a higher hidden size, GQA, architectural design and accuracy. Guided by these emand mlp-to-attention ratio. pirical findings, we introduce a conditional extension of the Chinchilla scaling laws that incorporates architectural parameters, establishing a general framework for identifying model architectures that balance inference efficiency and performance.

Finally, we validate this framework by fitting the proposed scaling law on models between 80M and 297M parameters, and evaluating its predictions when scaling up to pretrain 3B-parameter models. Our results demonstrate that, under identical training setups, the derived optimal 3B-parameter ar-

2

Published as a conference paper at ICLR 2026

chitecture achieves up to 42% higher inference throughput than the LLaMA-3.2-3B architecture, while maintaining better accuracy.

---
## QUESTION chainF-015  [A / strong_chain]
**Q:** DeepSeek-V3 built its auxiliary-loss-free strategy on an earlier DeepSeek model. In that model, which tensor is down-projected only to save training-time memory, and what is saved?

**Reference answer:** The earlier model is DeepSeek-V2. It also compresses the queries, which reduces activation memory during training even though it does not reduce the KV cache.

**Bridge entity (unnamed in the question):** DeepSeek-V2  aliases: ['deepseek v2', 'deepseekv2', 'deepseek-v2']

**Required facts (accepted phrases):**
- fact 0: Earlier model is DeepSeek-V2 | accept: ['deepseek-v2', 'deepseek v2', 'deepseekv2'] | chunks: ['deepseek_2024_v3::s04::c00']
- fact 1: Queries are compressed | accept: ['queries', 'query'] | chunks: ['deepseek_2024_v2::s07::c00']
- fact 2: Reduces activation memory in training | accept: ['activation memory', 'training memory'] | chunks: ['deepseek_2024_v2::s07::c00']

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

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
## QUESTION chainI-016  [A / strong_chain]
**Q:** The fused mixed-precision kernels of a residual-connection method were written in a domain-specific language. DeepSeek-V4 also adopts that language; what trade-off does it aim to balance?

**Reference answer:** TileLang; it is used to balance development productivity against runtime efficiency.

**Bridge entity (unnamed in the question):** TileLang  aliases: ['Tilelang']

**Required facts (accepted phrases):**
- fact 0: Language is TileLang | accept: ['tilelang', 'tile lang'] | chunks: ['deepseek_2025_mhc::s03::c03']
- fact 1: Balance productivity and runtime efficiency | accept: ['productivity', 'development productivity', 'developer productivity'] | chunks: ['deepseek_2026_v4::s03::c03']

### GOLD CHUNK [deepseek_2025_mhc::s03::c03]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

where _𝐿_ and _𝑙_ represent a deeper layer and a shallower layer, respectively. In contrast to Eq. (2), the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>in HC fails to preserve the global mean of the features.This</sup> discrepancy leads to unbounded signal amplification or attenuation, resulting in instability during large-scale training. A further consideration is that, while HC preserves computational efficiency in terms of FLOPs, the hardware efficiency concerning memory access costs for the widened residual stream remains unaddressed in the original design. These factors collectively restrict the practical scalability of HC and hinder its application in large-scale training. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), as shown in Fig. 1(c), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Specifically, _m_ HC utilizes the Sinkhorn-Knopp algorithm (Sinkhorn and Knopp, 1967) to entropically project H _𝑙_<sup>res</sup> onto the Birkhoff polytope. This operation effectively constrains the residual connection matrices within the manifold that is constituted by doubly stochastic matrices. Since the row and column sums of these matrices equal to 1, the operation H _𝑙_<sup>res</sup> **x** _𝑙_ functions as a convex combination of the input features. This characteristic facilitates a well-conditioned signal propagation where the feature mean is conserved, and the signal norm is strictly regularized, effectively mitigating the risk of vanishing or exploding signals. Furthermore, due to the closure of matrix multiplication for doubly stochastic matrices, the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>retains this conservation property.</sup> Consequently, _m_ HC effectively maintains the stability of identity mappings between arbitrary depths. To ensure efficiency, we employ kernel fusion and develop mixed precision kernels utilizing TileLang (Wang et al., 2025). Furthermore, we mitigate the memory footprint through selective recomputing and carefully overlap communication within the DualPipe schedule (Liu et al., 2024b).

### GOLD CHUNK [deepseek_2026_v4::s03::c03]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

To enable efficient training and inference for DeepSeek-V4 series as well as productive development, we introduce several infrastructure optimizations. First, we design and implement a single fused kernel for MoE modules that fully overlaps computation, communication, and memory access. Second, we employ TileLang (Wang et al., 2026), a Domain-Specific Language (DSL) to balance development productivity and runtime efficiency. Third, we provide efficient batch-invariant and deterministic kernel libraries to ensure bitwise reproducibility across training and inference. Fourth, for the training framework, we extend the autograd framework with tensor-level checkpointing for fine-grained recomputation control; and we enhance training efficiency with a hybrid ZeRO strategy for the Muon optimizer, cost-effective _m_ HC implementations via recomputation and fused kernels, and two-stage contextual parallelism to manage compressed attention. Fifth, for the inference framework, we design a heterogeneous KV cache structure with on-disk storage strategies to enable efficient shared-prefix reuse. In addition, during the post-training stage, we incorporate FP4 quantization-aware training for MoE expert weights and the indexer QK path to reduce memory and computation.

4

---
## QUESTION chainH-003  [A / strong_chain]
**Q:** ProLong's short-context check has a task where Llama-3-8B scores 59.4. What gain on it does a 2026 DeepSeek abstract report?

**Reference answer:** The benchmark is ARC-Challenge (ARC-c); the memory model gains 3.7 points.

**Bridge entity (unnamed in the question):** ARC-Challenge  aliases: ['ARC-c', 'ARC-Challenge']

**Required facts (accepted phrases):**
- fact 0: Bridge is ARC-Challenge | accept: ['arc-challenge', 'arc-c', 'arc challenge'] | chunks: ['gao_2024_prolong::s08::c00', 'deepseek_2026_engram::s01::c00']
- fact 1: Gain of 3.7 points | accept: ['3.7', '3.7 points'] | chunks: ['deepseek_2026_engram::s01::c00']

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
## QUESTION chainI-021  [A / strong_chain]
**Q:** DeepSeek-V4's residual upgrade is framed against a naive baseline. Per the earlier DeepSeek paper on it, how is each coefficient set of that baseline built from two sources?

**Reference answer:** Each mapping combines a dynamic, input-dependent part and a static, global part.

**Bridge entity (unnamed in the question):** Hyper-Connections  aliases: ['HC']

**Required facts (accepted phrases):**
- fact 0: Baseline is Hyper-Connections | accept: ['hyper-connections', 'hc'] | chunks: ['deepseek_2026_v4::s07::c00']
- fact 1: Dynamic and static coefficients | accept: ['dynamic', 'input-dependent', 'input dependent'] | chunks: ['deepseek_2025_mhc::s07::c00']
- fact 2: Static | accept: ['static', 'global coefficients', 'global part'] | chunks: ['deepseek_2025_mhc::s07::c00']

### GOLD CHUNK [deepseek_2026_v4::s07::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **2. Architecture** > **2.2. Manifold-Constrained Hyper-Connections**

As shown in Figure 2, DeepSeek-V4 series incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) to strengthen the conventional residual connections between adjacent Transformer blocks. Compared with naive Hyper-Connections (HC) (Zhu et al., 2025), the core idea of _m_ HC is to constrain the residual mapping onto a specific manifold, and thus enhance the stability of signal propagation across layers while preserving model expressivity. This subsection briefly introduces the standard HC and describes how we design _m_ HC for stable training.

**Standard Hyper-Connections.** The standard HC expands the width of the residual stream by a factor of _𝑛_ hc. Specifically, the shape of the residual stream is expanded from **R**<sup>_𝑑_</sup> to **R**<sup>_𝑛_hc×</sup><sup>_𝑑_</sup> , where _𝑑_ is the hidden size of the actual layer input. Let _𝑋𝑙_ = [ **x** _𝑙_ ,1; _. . ._ ; **x** _𝑙_ , _𝑛_ hc]<sup>_𝑇_</sup> ∈ **R**<sup>_𝑛_hc×</sup><sup>_𝑑_</sup> be the residual state before the _𝑙_ -th layer. HC introduces three linear mappings: an input mapping _𝐴𝑙_ ∈ **R**<sup>1×</sup><sup>_𝑛_hc</sup> , a residual transformation _𝐵𝑙_ ∈ **R**<sup>_𝑛_hc×</sup><sup>_𝑛_hc</sup> , and an output mapping _𝐶𝑙_ ∈ **R**<sup>_𝑛_hc×1</sup> . The update of the residual state is then formulated as:

<!-- Start of picture text -->
𝑋𝑙 +1 = 𝐵𝑙 𝑋𝑙 +  𝐶𝑙 F 𝑙 ( 𝐴𝑙 𝑋𝑙 ), (1)<br><!-- End of picture text -->

where F _𝑙_ denotes the _𝑙_ -th layer (e.g., an MoE layer), whose input and output shapes are both **R**<sup>_𝑑_</sup> . Note that the actual layer input _𝐴𝑙 𝑋𝑙_ ∈ **R**<sup>_𝑑_</sup> is also _𝑑_ -dimensional, so the expanded residual

7

### GOLD CHUNK [deepseek_2025_mhc::s07::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **3. Preliminary**

We first establish the notation used in this work. In the HC formulation, the input to the _𝑙_ -th layer, **x** _𝑙_ ∈ **R**<sup>1×</sup><sup>_𝐶_</sup> , is expanded by a factor of _𝑛_ to construct a hidden matrix **x** _𝑙_ = ( **x**<sup>⊤</sup> _𝑙_ ,0<sup>,</sup><sup>_. . ._,</sup><sup>**x**⊤</sup> _𝑙_ , _𝑛_ −1<sup>)⊤∈</sup><sup>**R**</sup><sup>_𝑛_×</sup><sup>_𝐶_</sup> which can be viewed as _𝑛_ -stream residual. This operation effectively broadens the width of the residual stream. To govern the read-out, write-in, and updating processes of this stream, HC introduces three learnable linear mappings—H _𝑙_<sup>pre</sup> , H _𝑙_<sup>post</sup> ∈ **R**<sup>1×</sup><sup>_𝑛_</sup> , and H _𝑙_<sup>res</sup> ∈ **R**<sup>_𝑛_×</sup><sup>_𝑛_</sup> . These mappings modify the standard residual connection shown in Eq. (1), resulting in the formulation given in Eq. (3).

In the HC formulation, learnable mappings are composed of two parts of coefficients: the input-dependent one and the global one, referred to as dynamic mappings and static mappings, respectively. Formally, HC computes the coefficients as follows:

<!-- Start of picture text -->
x ˜ 𝑙 = RMSNorm( x 𝑙 )<br>H 𝑙 pre =  𝛼 pre 𝑙 · tanh( 𝜃𝑙 pre x ˜ ⊤ 𝑙 ) +  b pre 𝑙 (5)<br>H 𝑙 post =  𝛼 post 𝑙 · tanh( 𝜃𝑙 post x ˜ ⊤ 𝑙 ) +  b post 𝑙<br>H 𝑙 res =  𝛼 res 𝑙 · tanh( 𝜃𝑙 res x ˜ ⊤ 𝑙 ) +  b res 𝑙 ,<br><!-- End of picture text -->

where RMSNorm(·) (Zhang and Sennrich, 2019) is applied to the last dimension, and the scalars _𝛼_<sup>pre</sup> _𝑙_ , _𝛼_<sup>post</sup> _𝑙_ and _𝛼_<sup>res</sup> _𝑙_ ∈ **R** are learnable gating factors initialized to small values. The dynamic

5

---
## QUESTION chainG-025  [A / strong_chain]
**Q:** A decoding acceleration paper names a closed reasoning model next to an open one. According to an open RL recipe paper, where are the closed model's technical details concealed?

**Reference answer:** OpenAI's o1 details are hidden in its blog (post), per DAPO.

**Bridge entity (unnamed in the question):** o1  aliases: ['OpenAI o1', 'ChatGPT o1']

**Required facts (accepted phrases):**
- fact 0: identifies o1 | accept: ['o1', 'openai o1', 'chatgpt o1'] | chunks: ['li_2025_eagle3::s02::c00', 'yu_2025_dapo::s01::c00']
- fact 1: blog | accept: ['blog', 'blogs'] | chunks: ['yu_2025_dapo::s01::c00']

### GOLD CHUNK [li_2025_eagle3::s02::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Modern Large Language Models (LLMs) are being applied to more domains, with their improved capabilities driven by scaling model parameters—some LLMs now exceed hundreds of billions of parameters. In autoregressive generation, each token requires accessing all model parameters, making LLM inference slow and costly.

Recently, test-time scaling up has gained significant attention. Models like ChatGPT o1 and

<!-- Start of picture text -->
4.4<br>4.2<br>4.0<br>EAGLE-2<br>3.8<br>EAGLE-3<br>3.6<br>3.4<br>3.2<br>1 2 4 8<br>6.0<br>5.5<br>EAGLE-2<br>5.0<br>EAGLE-3<br>4.5<br>4.0<br>1 2 4 8<br>Speedup<br>Accept length<br><!-- End of picture text -->

Figure 1: Scaling law evaluated on the MT-bench using LLaMA-Instruct 3.1 8B as the target model, with the x-axis representing the data scale relative to ShareGPT. The new architectural designs in EAGLE-3 enable an increasing scaling curve, which was never observed in the previous works.

DeepSeek-R1 (Guo et al., 2025) engage in deliberate reasoning before responding, pushing the boundaries of LLM capabilities at the cost of longer inference time. However, these models often require lengthy reasoning processes, making them extremely costly, while the increased response time severely impacts user satisfaction. These reasoning models significantly increase the proportion of inference costs in the overall LLM pipeline, driving researchers to explore cheaper and faster inference optimization methods.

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
## QUESTION chainI-018  [A / strong_chain]
**Q:** Engram's default backbone widens the residual stream into M parallel branches governed by learnable connection weights. The original, unconstrained form of that scheme was criticized for a failure of its composite residual mapping across many layers. What failure, and what results from it?

**Reference answer:** In Hyper-Connections the composite mapping does not preserve the global mean of the features, so signals are amplified or attenuated without bound, destabilizing large-scale training.

**Bridge entity (unnamed in the question):** Hyper-Connections  aliases: ['HC']

**Required facts (accepted phrases):**
- fact 0: Scheme is Hyper-Connections | accept: ['hyper-connections', 'hc'] | chunks: ['deepseek_2026_engram::s06::c01']
- fact 1: Does not preserve identity mapping / global mean | accept: ['global mean', 'identity mapping', 'mean'] | chunks: ['deepseek_2025_mhc::s03::c03']
- fact 2: Unbounded amplification or attenuation | accept: ['amplification', 'attenuation', 'explosion', 'vanishing'] | chunks: ['deepseek_2025_mhc::s03::c03']

### GOLD CHUNK [deepseek_2026_engram::s06::c01]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.4. Integration with Multi-branch Architecture**

The retrieved memory is then modulated by these independent gates applied to the shared value vector: **u** _𝑡_<sup>(</sup><sup>_𝑚_)</sup> = _𝛼𝑡_<sup>(</sup><sup>_𝑚_)</sup> · ( **W** _𝑉_ **e** _𝑡_ ). This design allows the linear projections (one **W** _𝑉_ and _𝑀_ distinct **W** _𝐾_<sup>(</sup><sup>_𝑚_)</sup> ) to be fused into a single dense FP8 matrix multiplication, maximizing the compute utilization of modern GPUs. Unless otherwise stated, all experiments utilize this integration with Manifold-Constrained Hyper-Connections ( _𝑀_ = 4) (Xie et al., 2025).

### GOLD CHUNK [deepseek_2025_mhc::s03::c03]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

where _𝐿_ and _𝑙_ represent a deeper layer and a shallower layer, respectively. In contrast to Eq. (2), the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>in HC fails to preserve the global mean of the features.This</sup> discrepancy leads to unbounded signal amplification or attenuation, resulting in instability during large-scale training. A further consideration is that, while HC preserves computational efficiency in terms of FLOPs, the hardware efficiency concerning memory access costs for the widened residual stream remains unaddressed in the original design. These factors collectively restrict the practical scalability of HC and hinder its application in large-scale training. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), as shown in Fig. 1(c), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Specifically, _m_ HC utilizes the Sinkhorn-Knopp algorithm (Sinkhorn and Knopp, 1967) to entropically project H _𝑙_<sup>res</sup> onto the Birkhoff polytope. This operation effectively constrains the residual connection matrices within the manifold that is constituted by doubly stochastic matrices. Since the row and column sums of these matrices equal to 1, the operation H _𝑙_<sup>res</sup> **x** _𝑙_ functions as a convex combination of the input features. This characteristic facilitates a well-conditioned signal propagation where the feature mean is conserved, and the signal norm is strictly regularized, effectively mitigating the risk of vanishing or exploding signals. Furthermore, due to the closure of matrix multiplication for doubly stochastic matrices, the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>retains this conservation property.</sup> Consequently, _m_ HC effectively maintains the stability of identity mappings between arbitrary depths. To ensure efficiency, we employ kernel fusion and develop mixed precision kernels utilizing TileLang (Wang et al., 2025). Furthermore, we mitigate the memory footprint through selective recomputing and carefully overlap communication within the DualPipe schedule (Liu et al., 2024b).

---
## QUESTION chainE-016  [A / strong_chain]
**Q:** The process-supervision paper solves 78% of a representative subset of a challenging set of competition problems. Name that set, and say by how many points DeepSeek's lookup-memory model beats its matched baseline on it.

**Reference answer:** The dataset is MATH. Engram-27B improves it by +2.4.

**Bridge entity (unnamed in the question):** MATH  aliases: ['MATH dataset']

**Required facts (accepted phrases):**
- fact 0: Bridge: MATH | accept: ['math', 'math dataset', 'math benchmark'] | chunks: ['lightman_2023_prm::s01::c00', 'deepseek_2026_engram::s02::c03']
- fact 1: +2.4 points | accept: ['2.4', '+2.4', '2.4 points'] | chunks: ['deepseek_2026_engram::s02::c03']

### GOLD CHUNK [lightman_2023_prm::s01::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **Abstract**

In recent years, large language models have greatly improved in their ability to perform complex multi-step reasoning. However, even stateof-the-art models still regularly produce logical mistakes. To train more reliable models, we can turn either to outcome supervision, which provides feedback for a final result, or process supervision, which provides feedback for each intermediate reasoning step. Given the importance of training reliable models, and given the high cost of human feedback, it is important to carefully compare the both methods. Recent work has already begun this comparison, but many questions still remain. We conduct our own investigation, finding that process supervision significantly outperforms outcome supervision for training models to solve problems from the challenging MATH dataset. Our process-supervised model solves 78% of problems from a representative subset of the MATH test set. Additionally, we show that active learning significantly improves the efficacy of process supervision. To support related research, we also release PRM800K, the complete dataset of 800,000 step-level human feedback labels used to train our best reward model.

### GOLD CHUNK [deepseek_2026_engram::s02::c03]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **1. Introduction**

To quantify the synergy between these two primitives, we formulate the _Sparsity Allocation_ problem: given a fixed total parameter budget, how should capacity be distributed between MoE experts and Engram memory? Our experiments uncover a distinct U-shaped scaling law, revealing that even simple lookup mechanisms, when treated as a first-class modeling primitive, act as essential complements to neural computation. Guided by this allocation law, we scale Engram to a 27B-parameter model. Compared to a strictly iso-parameter and isoFLOPs MoE-27B baseline, Engram-27B achieves superior efficiency across diverse domains. Crucially, the gains are not limited to knowledge-intensive tasks (e.g., MMLU: +3.4; CMMLU: +4.0; MMLU-Pro: +1.8), where memory capacity is intuitively beneficial; we observe even more significant improvements in general reasoning (e.g., BBH: +5.0; ARC-Challenge: +3.7; DROP: +3.3) and code/math domains (e.g., HumanEval: +3.0; MATH: +2.4; GSM8K: +2.2).

Mechanistic analysis via LogitLens (nostalgebraist, 2020) and CKA (Hendrycks et al., 2021a) reveals the source of these gains: Engram relieves the backbone from reconstructing static knowledge in early layers, thereby increasing effective depth available for complex reasoning. Furthermore, by delegating local dependencies to lookups, Engram frees up attention capacity to focus on global context, enabling exceptional performance in long-context scenarios—substantially outperforming baselines on LongPPL (Fang et al.) and RULER (Hsieh et al.) (e.g., Multi-Query NIAH: 97.0 vs. 84.2; Variable Tracking: 89.0 vs. 77.0).

Finally, we establish infrastructure-aware efficiency as a first-class principle. Unlike MoE’s dynamic routing, Engram employs deterministic IDs to enable runtime prefetching, overlapping

2

---
## QUESTION chainG-003  [A / strong_chain]
**Q:** An off-policy RL paper uses a particular engine as its example for generating rollouts. Its authors say older systems lose capacity in which three ways?

**Reference answer:** Reserved slots for future tokens, internal fragmentation from over-provisioning to the maximum length, and external fragmentation from the memory allocator.

**Bridge entity (unnamed in the question):** vLLM  aliases: ['vllm']

**Required facts (accepted phrases):**
- fact 0: identifies the serving engine as vLLM | accept: ['vllm', 'vllm engine'] | chunks: ['oapl_2026_offpolicy_rlvr::s01::c00', 'kwon_2023_pagedattention::s08::c00']
- fact 1: reserved slots | accept: ['reserved', 'reserveds'] | chunks: ['kwon_2023_pagedattention::s08::c00']
- fact 2: internal fragmentation | accept: ['internal fragmentation', 'internal fragmentations'] | chunks: ['kwon_2023_pagedattention::s08::c00']
- fact 3: external fragmentation | accept: ['external fragmentation', 'external fragmentations'] | chunks: ['kwon_2023_pagedattention::s08::c00']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s01::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction**

End-to-end optimization of Large Language Models (LLMs) via Reinforcement Learning (RL) unlocks LLMs’ reasoning capabilities. DeepSeek-R1 (Guo et al., 2025) is one representative work demonstrating that reasoning capabilities emerge naturally via large-scale RL optimization. Since DeepSeek-R1, the literature has mainly focused on improving the training stability of Group Relative Policy Optimization (Shao et al., 2024) (GRPO) – the RL method that powers the post-training of DeepSeek-R1.

A central reason training stability is hard to achieve in practice is that modern RL post-training infrastructures are often not truly on-policy. In particular, the trainer (e.g. a HuggingFace model (Wolf et al., 2020)) and the inference engine (e.g. a vLLM model (Kwon et al., 2023)) may produce different log-probabilities for the same sequence, even when both models have the same weights. This mismatch can arise because of differences between the trainer and inference engine kernel implementations (Yao et al., 2025; Liu et al., 2025b; Team et al., 2025b), or because of asynchronous training pipelines, where the inference engine may contain an older version of the trainer’s weights (Fu et al., 2025).

This discrepancy in log-probabilities makes practical policy-gradient training effectively **off-policy** : the data used to optimize the current policy is not generated by that policy. In contrast, classic policy gradient methods (e.g., REINFORCE (Williams, 1992)) from which modern policy optimization methods like GRPO and its predecessor PPO (Schulman et al., 2017) are derived, work under the assumption that sampling is **on-policy** : the data is generated from the current policy to be optimized.

### GOLD CHUNK [kwon_2023_pagedattention::s08::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving** > **3.1 Memory Management in Existing Systems**

Since most operators in current deep learning frameworks [33, 39] require tensors to be stored in contiguous memory, previous LLM serving systems [31, 60] also store the KV cache of one request as a contiguous tensor across the different positions. Due to the unpredictable output lengths from the LLM, they statically allocate a chunk of memory for a request based on the request’s maximum possible sequence length, irrespective of the actual input or eventual output length of the request.

Fig. 3 illustrates two requests: request A with 2048 maximum possible sequence length and request B with a maximum of 512. The chunk pre-allocation scheme in existing systems has three primary sources of memory wastes: _reserved_ slots for future tokens, _internal fragmentation_ due to over-provisioning for potential maximum sequence lengths, and _external fragmentation_ from the memory allocator like the buddy allocator. The external fragmentation will never be used for generated tokens, which is known before serving a request. Internal fragmentation also remains unused, but this is only realized after a request has finished sampling. They are both pure memory waste. Although the reserved memory is eventually used, reserving this space for the entire request’s duration, especially when the reserved space is large, occupies the space that could otherwise be used to process other requests. We visualize the average percentage of memory wastes in our experiments in Fig. 2, revealing that the actual effective memory in previous systems can be as low as 20.4%.

4

---
## QUESTION chainH-006  [A / strong_chain]
**Q:** YaRN's intro says the original Transformer used one kind of absolute scheme for token order, later superseded by trainable tables. Back in 2017, what did the authors report when they swapped it for those trainable tables, and what benefit did they hope to get from keeping it?

**Reference answer:** The scheme is sinusoidal encoding. It gave nearly identical results to learned positional embeddings, and was chosen because it may extrapolate to sequence lengths longer than those seen in training.

**Bridge entity (unnamed in the question):** sinusoidal  aliases: ['sinusoidal position encoding']

**Required facts (accepted phrases):**
- fact 0: Bridge is sinusoidal encoding | accept: ['sinusoidal', 'sine and cosine'] | chunks: ['peng_2023_yarn::s01::c00', 'vaswani_2017_transformer::s14::c00']
- fact 1: Nearly identical to learned | accept: ['nearly identical', 'almost identical', 'same results'] | chunks: ['vaswani_2017_transformer::s14::c00']
- fact 2: Extrapolate to longer sequences | accept: ['extrapolate', 'longer than'] | chunks: ['vaswani_2017_transformer::s14::c00']

### GOLD CHUNK [peng_2023_yarn::s01::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 1 INTRODUCTION

Transformer-based Large Language Models(Vaswani et al., 2017) (LLMs) have become the nearubiquitous choice for many natural language processing (NLP) tasks where long-range abilities such as _in-context learning_ (ICL) has been crucial.

In performing the NLP tasks, the maximal length of the sequences (the _context window_ ) determined by its training processes has been one of the major limits of a pretrained LLM. Being able to dynamically extend the context window via a small amount of fine-tuning (or without fine-tuning) has become more and more desirable. To this end, the position encodings of transformers are the center of the discussions.

The original Transformer architecture used an absolute sinusoidal position encoding, which was later improved to a learnable absolute position encoding (Gehring et al., 2017). Since then, relative positional encoding schemes (Shaw et al., 2018) have further increased the performance of Transformers. Currently, the most popular relative positional encodings are _T5 Relative Bias_ (Roberts et al., 2019), _RoPE_ (Su et al., 2022), _XPos_ (Sun et al., 2022), and _ALiBi_ (Press et al., 2022).

One reoccurring limitation with positional encodings is the inability to generalize past the context window seen during training. While some methods such as ALiBi are able to do limited generalization, none are able to generalize to sequences significantly longer than their pre-trained length (Kazemnejad et al., 2023).

### GOLD CHUNK [vaswani_2017_transformer::s14::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.5 Positional Encoding**

Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence. To this end, we add "positional encodings" to the input embeddings at the bottoms of the encoder and decoder stacks. The positional encodings have the same dimension _d_ model as the embeddings, so that the two can be summed. There are many choices of positional encodings, learned and fixed [9].

In this work, we use sine and cosine functions of different frequencies:

<!-- Start of picture text -->
PE ( pos, 2 i ) =  sin ( pos/ 10000 2 i/d model )<br>PE ( pos, 2 i +1) =  cos ( pos/ 10000 2 i/d model )<br><!-- End of picture text -->

where _pos_ is the position and _i_ is the dimension. That is, each dimension of the positional encoding corresponds to a sinusoid. The wavelengths form a geometric progression from 2 _π_ to 10000 _·_ 2 _π_ . We chose this function because we hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset _k_ , _PEpos_ + _k_ can be represented as a linear function of _PEpos_ .

We also experimented with using learned positional embeddings [9] instead, and found that the two versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version because it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training.

---
## QUESTION chainG-002  [A / strong_chain]
**Q:** An off-policy RL paper uses a particular engine as its example for generating rollouts. When that engine's authors profiled older systems, what range of utilization did they find?

**Reference answer:** vLLM's profiling showed only about 20.4% to 38.2% of KV cache memory stored actual token states in existing systems.

**Bridge entity (unnamed in the question):** vLLM  aliases: ['vllm']

**Required facts (accepted phrases):**
- fact 0: identifies the serving engine as vLLM | accept: ['vllm', 'vllm engine'] | chunks: ['oapl_2026_offpolicy_rlvr::s01::c00', 'kwon_2023_pagedattention::s02::c03']
- fact 1: lower bound 20.4% | accept: ['20.4%', '20.4 percent', '20.4'] | chunks: ['kwon_2023_pagedattention::s02::c03']
- fact 2: upper bound 38.2% | accept: ['38.2%', '38.2 percent', '38.2'] | chunks: ['kwon_2023_pagedattention::s02::c03']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s01::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction**

End-to-end optimization of Large Language Models (LLMs) via Reinforcement Learning (RL) unlocks LLMs’ reasoning capabilities. DeepSeek-R1 (Guo et al., 2025) is one representative work demonstrating that reasoning capabilities emerge naturally via large-scale RL optimization. Since DeepSeek-R1, the literature has mainly focused on improving the training stability of Group Relative Policy Optimization (Shao et al., 2024) (GRPO) – the RL method that powers the post-training of DeepSeek-R1.

A central reason training stability is hard to achieve in practice is that modern RL post-training infrastructures are often not truly on-policy. In particular, the trainer (e.g. a HuggingFace model (Wolf et al., 2020)) and the inference engine (e.g. a vLLM model (Kwon et al., 2023)) may produce different log-probabilities for the same sequence, even when both models have the same weights. This mismatch can arise because of differences between the trainer and inference engine kernel implementations (Yao et al., 2025; Liu et al., 2025b; Team et al., 2025b), or because of asynchronous training pipelines, where the inference engine may contain an older version of the trainer’s weights (Fu et al., 2025).

This discrepancy in log-probabilities makes practical policy-gradient training effectively **off-policy** : the data used to optimize the current policy is not generated by that policy. In contrast, classic policy gradient methods (e.g., REINFORCE (Williams, 1992)) from which modern policy optimization methods like GRPO and its predecessor PPO (Schulman et al., 2017) are derived, work under the assumption that sampling is **on-policy** : the data is generated from the current policy to be optimized.

### GOLD CHUNK [kwon_2023_pagedattention::s02::c03]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

First, the existing systems [31, 60] suffer from internal and external memory fragmentation. To store the KV cache of a request in contiguous space, they _pre-allocate_ a contiguous chunk of memory with the request’s maximum length (e.g., 2048 tokens). This can result in severe internal fragmentation, since the request’s actual length can be much shorter than its maximum length (e.g., Fig. 11). Moreover, even if the actual length is known a priori, the pre-allocation is still inefficient: As the entire chunk is reserved during the request’s lifetime, other shorter requests cannot utilize any part of the chunk that is currently unused. Besides, external memory fragmentation can also be significant, since the preallocated size can be different for each request. Indeed, our profiling results in Fig. 2 show that only 20.4% - 38.2% of the KV cache memory is used to store the actual token states in the existing systems.

Second, the existing systems cannot exploit the opportunities for memory sharing. LLM services often use advanced

decoding algorithms, such as parallel sampling and beam search, that generate multiple outputs per request. In these scenarios, the request consists of multiple sequences that can partially share their KV cache. However, memory sharing is not possible in the existing systems because the KV cache of the sequences is stored in separate contiguous spaces.

---
## QUESTION chainI-009  [A / strong_chain]
**Q:** DeepSeek-V4-Pro at 1M tokens needs only 27% of the single-token FLOPs of a predecessor. From which checkpoint was that predecessor derived?

**Reference answer:** DeepSeek-V3.2 was continued from the DeepSeek-V3.1-Terminus checkpoint.

**Bridge entity (unnamed in the question):** DeepSeek-V3.2  aliases: ['V3.2']

**Required facts (accepted phrases):**
- fact 0: The predecessor is DeepSeek-V3.2 | accept: ['deepseek-v3.2', 'v3.2'] | chunks: ['deepseek_2026_v4::s03::c04']
- fact 1: Started from V3.1-Terminus | accept: ['terminus', 'v3.1-terminus'] | chunks: ['deepseek_2025_v32_dsa::s04::c00']

### GOLD CHUNK [deepseek_2026_v4::s03::c04]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

By employing hybrid CSA and HCA, along with precision optimizations on computation and storage, DeepSeek-V4 series achieve significantly lower inference FLOPs and a substantially reduced KV cache size compared with DeepSeek-V3.2, especially in long-context settings. The right part of Figure 1 demonstrates the estimated single-token inference FLOPs and accumulated KV cache size of DeepSeek-V3.2 and DeepSeek-V4 series. In the scenario of 1M-token context, even DeepSeek-V4-Pro, which has a larger number of activated parameters, attains only 27% of the single-token FLOPs (measured in equivalent FP8 FLOPs) and 10% of the KV cache size relative to DeepSeek-V3.2. Furthermore, DeepSeek-V4-Flash, with its smaller number of activated parameters, pushes efficiency even further: in the 1M-token context setting, it achieves only 10% of the single-token FLOPs and 7% of the KV cache size compared with DeepSeek-V3.2. Additionally, for DeepSeek-V4 series, the routed expert parameters utilize FP4 precision. While the peak FLOPs for FP4 × FP8 operations are currently the same as FP8 × FP8 on existing hardware, they can theoretically be implemented to be 1/3 more efficient on future hardware, which will further enhance the efficiency of DeepSeek-V4 series.

### GOLD CHUNK [deepseek_2025_v32_dsa::s04::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **_2.1.1. Continued Pre-Training_**

Starting from a base checkpoint of DeepSeek-V3.1-Terminus, whose context length has been extended to 128K, we perform continued pre-training followed by post-training to create DeepSeekV3.2.

The continued pre-training of DeepSeek-V3.2 consists of two training stages. For both stages, the distribution of training data is totally aligned with the 128K long context extension data used for DeepSeek-V3.1-Terminus.

> 1We illustrate the difference between the MQA and MHA modes of MLA in Appendix A.

> 2 `https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference`

3

<!-- Start of picture text -->
···  ···<br>Output Hidden  𝐮𝐮𝑡𝑡 ·· ·<br>𝐶𝐶 }<br>{𝐨𝐨𝑡𝑡,𝑖𝑖 {𝐨𝐨𝑡𝑡,𝑖𝑖}<br>Multi-Query Attention (Core Attention)<br>···<br>Top-k Selector<br>𝑅𝑅 ]} concatenate<br>{[𝐪𝐪𝑡𝑡,𝑖𝑖𝐴𝐴 ; 𝐪𝐪𝑡𝑡,𝑖𝑖<br>Lightning<br>𝐴𝐴 } ··· 𝑅𝑅 concatenate ]} ··· Indexer<br>{𝐪𝐪𝑡𝑡,𝑖𝑖 {[𝐜𝐜𝑡𝑡𝐾 𝐾 ; 𝐤𝐤𝑡𝑡<br>𝑅𝑅 }<br>apply RoPE 𝐾 ···<br>{𝐪𝐪𝑡𝑡,𝑖𝑖<br>𝐶𝐶 } partially 𝐼𝐼 } partially 𝐼𝐼 𝐼𝐼 }<br>{𝐪𝐪𝑡𝑡,𝑖𝑖 apply RoPE 𝑅𝑅 {𝑤𝑤𝑡𝑡,𝑗𝑗<br>··· 𝐤𝐤𝑡𝑡 𝐜𝐜𝑡𝑡 apply RoPE {𝐪𝐪𝑡𝑡,𝑗𝑗 apply RoPE 𝐤𝐤𝑡𝑡<br>𝑄𝑄<br>𝐜𝐜𝑡𝑡 ···  ···<br>Input Hidden  𝐡𝐡𝑡𝑡<br>Figure 2 | Attention architecture of DeepSeek-V3.2, where DSA is instantiated under MLA. The | Attention architecture of DeepSeek-V3.2, where DSA is instantiated under MLA. The Attention architecture of DeepSeek-V3.2, where DSA is instantiated under MLA. The<br><!-- End of picture text -->

Figure 2 | Attention architecture of DeepSeek-V3.2, where DSA is instantiated under MLA. The | Attention architecture of DeepSeek-V3.2, where DSA is instantiated under MLA. The Attention architecture of DeepSeek-V3.2, where DSA is instantiated under MLA. The green part illustrates how DSA selects the top-k key-value entries according to the indexer.

---
## QUESTION chainE-011  [A / strong_chain]
**Q:** GSPO's authors say GRPO breaks down on one sparse architecture type because the experts chosen for a response shift after each update. In the newest DeepSeek model of that architecture type, which function replaced Sigmoid for computing expert affinity scores, and what routing is used for the first few layers in place of dense FFNs?

**Reference answer:** The architecture is Mixture-of-Experts. DeepSeek-V4 computes affinity with Sqrt(Softplus(.)) instead of Sigmoid, and replaces the early dense FFN layers with MoE layers using Hash routing.

**Bridge entity (unnamed in the question):** Mixture-of-Experts  aliases: ['MoE']

**Required facts (accepted phrases):**
- fact 0: Bridge: Mixture-of-Experts | accept: ['mixture-of-experts', 'mixture of experts', 'mixtureofexperts', 'moe'] | chunks: ['qwen_2025_gspo::s11::c00', 'qwen_2025_gspo::s02::c00']
- fact 1: Sqrt(Softplus) affinity | accept: ['softplus', 'sqrt softplus', 'sqrt(softplus)'] | chunks: ['deepseek_2026_v4::s06::c00']
- fact 2: Hash routing | accept: ['hash routing', 'hash', 'hash function'] | chunks: ['deepseek_2026_v4::s06::c00']

### GOLD CHUNK [qwen_2025_gspo::s02::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **Abstract**

This paper introduces Group Sequence Policy Optimization (GSPO), our stable, efficient, and performant reinforcement learning algorithm for training large language models. Unlike previous algorithms that adopt token-level importance ratios, GSPO defines the importance ratio based on sequence likelihood and performs sequence-level clipping, rewarding, and optimization. We demonstrate that GSPO achieves superior training efficiency and performance compared to the GRPO algorithm, notably stabilizes Mixtureof-Experts (MoE) RL training, and has the potential for simplifying the design of RL infrastructure. These merits of GSPO have contributed to the remarkable improvements in the latest Qwen3 models.

### GOLD CHUNK [qwen_2025_gspo::s11::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.3 Benefit of GSPO for MoE Training**

**Background** Compared to the RL training of dense models, the sparse activation nature of MoE models introduces unique stability challenges. In particular, we found that when adopting the GRPO algorithm, the _expert-activation volatility_ of MoE models can prevent RL training from converging properly. To be specific, after one or more gradient updates, the experts activated for the same response can change significantly. For example, with the 48-layer Qwen3-30B-A3B-Base model, after each RL gradient update and for the same rollout sample, there are roughly 10% of the experts activated under the new policy _πθ_ that are different from those under the old policy _πθ_ old. This phenomenon, which becomes more _πθ_ <u>(</u> _<u>yi</u>_ <u>,</u> _<u>t|x</u>_ , _<u>yi</u>_ <u>,</u> _<u><t</u>_ <u>)</u> prominent in deeper MoE models, makes the token-level importance ratios _wi_ , _t_ ( _θ_ ) = _πθ_ old ( _yi_ , _t|x_ , _yi_ , _<t_ ) fluctuate drastically and further invalidates them, as discussed in § 3 and 4.2, consequently hindering the normal convergence of RL training.

### GOLD CHUNK [deepseek_2026_v4::s06::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **2. Architecture** > **2.1. Designs Inherited from DeepSeek-V3**

**Mixture-of-Experts.** As previous DeepSeek-series models (DeepSeek-AI, 2024; DeepSeek-AI, 2024), DeepSeek-V4 series also adopt the DeepSeekMoE paradigm (Dai et al., 2024) for FeedForward Networks (FFNs), which sets fine-grained routed experts and shared experts. Different from DeepSeek-V3, we change the activation function that computes the affinity scores from Sigmoid(·) into Sqrt(Softplus(·)). For load balancing, we also employ the auxiliary-loss-free strategy (DeepSeek-AI, 2024; Wang et al., 2024a), augmented by a slight sequence-wise balance loss that prevents extreme imbalance within individual sequences. For DeepSeek-V4, we remove the constraint on the number of routing target nodes, and carefully redesign the parallelism strategy to maintain training efficiency. Furthermore, compared with DeepSeek-V3, we replace the dense FFN layers in the initial several Transformer blocks with MoE layers that employ Hash routing (Roller et al., 2021). The Hash routing strategy determines the target experts of each token according to a predefined hash function with regard to the input token ID.

**Multi-Token Prediction.** As DeepSeek-V3, DeepSeek-V4 series also set MTP modules and objectives. Given that the MTP strategy has been validated in DeepSeek-V3, we adopt the same strategy for DeepSeek-V4 series without modification.

---
## QUESTION chainE-002  [A / strong_chain]
**Q:** A 671B MoE report says it learned from one particular reasoning-model series. For that series' RL-only precursor, how many optimisation steps were run in total?

**Reference answer:** The series is DeepSeek-R1. Its R1-Zero precursor ran 10,400 steps.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['R1', 'DeepSeek-R1-Zero']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'deepseekr1', 'r1 series', 'r1-zero', 'r1 zero'] | chunks: ['deepseek_2024_v3::s06::c00']
- fact 1: 10,400 steps | accept: ['10,400', '10400'] | chunks: ['deepseek_2025_r1::s04::c01']

### GOLD CHUNK [deepseek_2024_v3::s06::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Post-Training: Knowledge Distillation from DeepSeek-R1**

- We introduce an innovative methodology to distill reasoning capabilities from the longChain-of-Thought (CoT) model, specifically from one of the DeepSeek R1 series models, into standard LLMs, particularly DeepSeek-V3. Our pipeline elegantly incorporates the

5

verification and reflection patterns of R1 into DeepSeek-V3 and notably improves its reasoning performance. Meanwhile, we also maintain control over the output style and length of DeepSeek-V3.

### GOLD CHUNK [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

---
## QUESTION chainI-015  [A / strong_chain]
**Q:** Engram normalizes the query and key of its gate with RMSNorm, citing prior work. Which Google open model family adopted that same trick, replacing what from its predecessor?

**Reference answer:** Gemma 3 replaced Gemma 2's soft-capping with QK-norm, following Dehghani et al. (2023), the work Engram also cites.

**Bridge entity (unnamed in the question):** Dehghani et al. (2023)  aliases: ['Dehghani']

**Required facts (accepted phrases):**
- fact 0: Cited stabilization work is Dehghani et al. | accept: ['dehghani', 'qk-norm', 'qk norm'] | chunks: ['deepseek_2026_engram::s05::c00', 'gemma_2025_gemma3::s03::c00']
- fact 1: Replaced soft-capping | accept: ['soft-capping', 'soft capping', 'softcapping'] | chunks: ['gemma_2025_gemma3::s03::c00']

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
## QUESTION chainJ-006  [A / strong_chain]
**Q:** In the original Transformer, each sub-layer's output is wrapped as LayerNorm(x + Sublayer(x)). What is the skip pathway in that formula called, and what did a 2026 Moonshot paper propose in its place?

**Reference answer:** It is the residual connection. Attention Residuals replaces the fixed unit-weight accumulation of layer outputs with softmax attention over preceding layer outputs.

**Bridge entity (unnamed in the question):** residual connection  aliases: ['residual connections', 'residual']

**Required facts (accepted phrases):**
- fact 0: Skip pathway is the residual connection | accept: ['residual connection', 'residual connections', 'residual'] | chunks: ['vaswani_2017_transformer::s06::c00']
- fact 1: Replaced by softmax attention over preceding layer outputs | accept: ['softmax attention', 'attention over preceding', 'depth-wise attention', 'attention over depth'] | chunks: ['kimi_2026_attnres::s02::c00']

### GOLD CHUNK [vaswani_2017_transformer::s06::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.1 Encoder and Decoder Stacks**

**Encoder:** The encoder is composed of a stack of _N_ = 6 identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, positionwise fully connected feed-forward network. We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is LayerNorm( _x_ + Sublayer( _x_ )), where Sublayer( _x_ ) is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension _d_ model = 512.

**Decoder:** The decoder is also composed of a stack of _N_ = 6 identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Similar to the encoder, we employ residual connections around each of the sub-layers, followed by layer normalization. We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position _i_ can depend only on the known outputs at positions less than _i_ .

### GOLD CHUNK [kimi_2026_attnres::s02::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **ABSTRACT**

Residual connections [12] with PreNorm [60] are standard in modern LLMs, yet they accumulate all layer outputs with fixed unit weights. This uniform aggregation causes uncontrolled hidden-state growth with depth, progressively diluting each layer’s contribution [27]. We propose _Attention Residuals (AttnRes)_ , which replaces this fixed accumulation with softmax attention over preceding layer outputs, allowing each layer to selectively aggregate earlier representations with learned, inputdependent weights. To address the memory and communication overhead of attending over all preceding layer outputs for large-scale model training, we introduce _Block AttnRes_ , which partitions layers into blocks and attends over block-level representations, reducing the memory footprint while preserving most of the gains of full AttnRes. Combined with cache-based pipeline communication and a two-phase computation strategy, Block AttnRes becomes a practical drop-in replacement for standard residual connections with minimal overhead.

Scaling law experiments confirm that the improvement is consistent across model sizes, and ablations validate the benefit of content-dependent depth-wise selection. We further integrate AttnRes into the Kimi Linear architecture [69] (48B total / 3B activated parameters) and pre-train on 1.4T tokens, where AttnRes mitigates PreNorm dilution, yielding more uniform output magnitudes and gradient distribution across depth, and improves downstream performance across all evaluated tasks.

---
## QUESTION chainE-010  [A / strong_chain]
**Q:** An inference-efficiency scaling-law paper builds architecture variants by modifying LLaMA-3.2 and one other open-weight dense family. Which algorithm do that family's developers credit for gains in its newest release?

**Reference answer:** The family is Qwen3. Its developers credit Group Sequence Policy Optimization (GSPO).

**Bridge entity (unnamed in the question):** Qwen3  aliases: ['Qwen3-30B-A3B-Base']

**Required facts (accepted phrases):**
- fact 0: Bridge: Qwen3 | accept: ['qwen3', 'qwen 3', 'qwen3 family'] | chunks: ['bian_2025_arch_scaling::s06::c00']
- fact 1: GSPO | accept: ['gspo', 'group sequence policy optimization'] | chunks: ['qwen_2025_gspo::s02::c00']

### GOLD CHUNK [bian_2025_arch_scaling::s06::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.2 INFERENCE EFFICIENCY

Inspired by the success and widespread adoption of open-weight dense models such as Qwen3 (Yang et al., 2025), LLaMA-3.2 (Dubey et al., 2024), and the Gemma-2 (Team et al., 2024b) family, we construct architectural variants by modifying the configurations of the LLaMA-3.2 and Qwen3 dense models (Figure 12-14 in Appendix F). In addition to hidden size and the mlp-to-attention ratio, we find that group-query attention has a critical impact on inference efficiency, even though it only modestly reduces the number of attention parameters (by shrinking the key and value matrices). To disentangle these effects, we conduct controlled ablations of hidden size, MLP-to-attention ratio, and GQA under the following setups:

- _hidden size dmodel:_ fix _N_ non-embed, _r_ mlp _/_ attn and GQA= 4, vary _d_ model and number of attention heads _n_ head (Figure 3 left).

- _mlp-to-attention ratio rmlp/attn:_ fix _N_ non-embed, _d_ model and GQA= 4, vary _n_ head and intermediate size (Figure 3 right).

- _GQA:_ fix _N_ non-embed, _d_ model and _r_ mlp _/_ attn, vary _n_ head and number of key-value heads (Appendix F).

### GOLD CHUNK [qwen_2025_gspo::s02::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **Abstract**

This paper introduces Group Sequence Policy Optimization (GSPO), our stable, efficient, and performant reinforcement learning algorithm for training large language models. Unlike previous algorithms that adopt token-level importance ratios, GSPO defines the importance ratio based on sequence likelihood and performs sequence-level clipping, rewarding, and optimization. We demonstrate that GSPO achieves superior training efficiency and performance compared to the GRPO algorithm, notably stabilizes Mixtureof-Experts (MoE) RL training, and has the potential for simplifying the design of RL infrastructure. These merits of GSPO have contributed to the remarkable improvements in the latest Qwen3 models.

---
## QUESTION chainI-011  [A / strong_chain]
**Q:** Gemma 3 mixes local-window and global layers. One DeepSeek long-context architecture builds the same local mechanism into each layer, in parallel with two other pathways. What are those two other pathways?

**Reference answer:** NSA's other two paths are token compression and token selection.

**Bridge entity (unnamed in the question):** sliding window attention  aliases: ['sliding window', 'sliding attention']

**Required facts (accepted phrases):**
- fact 0: Local mechanism is sliding window | accept: ['sliding window', 'sliding attention'] | chunks: ['gemma_2025_gemma3::s03::c00']
- fact 1: Compression pathway | accept: ['compression', 'compressed'] | chunks: ['deepseek_2025_nsa::s02::c02']
- fact 2: Selection pathway | accept: ['selection', 'selected'] | chunks: ['deepseek_2025_nsa::s02::c02']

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

### GOLD CHUNK [deepseek_2025_nsa::s02::c02]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

To address these limitations, the deployment of effective sparse attention must tackle two key challenges: (1) **_Hardware-aligned inference speedup_** : Converting theoretical computation reductions into actual speed improvements requires hardware-friendly algorithm design during both prefilling and decoding stages to mitigate memory access and hardware scheduling bottlenecks; (2) **_Training-aware algorithm design_** : Enabling end-to-end computation with trainable operators to reduce training costs while maintaining model performance. These requirements are crucial for real-world applications to achieve fast long-context inference or training. When considering both aspects, existing methods still exhibit a noticeable gap.

To achieve more effective and efficient sparse attention, we present NSA, a Natively trainable Sparse Attention architecture that integrates hierarchical token modeling. As shown in Figure 2, NSA reduces per-query computation by organizing keys and values into temporal blocks and processing them through three attention paths: compressed coarse-grained tokens, selectively retained fine-grained tokens, and sliding windows for local contextual information. Then

2

<!-- Start of picture text -->
Native Sparse Attention Mechanism<br>Split to Continuous Blocks<br>Compressed Attention Mask<br>Compress Selection<br>Compression<br>Sliding Selected Attention Mask<br>Compressed Attention Selected Attention Sliding Attention<br>Sliding Attention Mask<br>Output Output Output<br>Gated Output Attention Score Query Token Activated Token Evicted Token Ignored Token<br>...<br>Concat<br>Top-n Selection<br><!-- End of picture text -->

---
## QUESTION chainE-019  [A / strong_chain]
**Q:** An off-policy RL paper's related work says one open model's RL recipe discards rollouts whose likelihood is small under the current policy. Name it, and say which divergence-based objective its scorer is first trained with.

**Reference answer:** The model is DeepSeek-V3.2. Indexer warm-up uses a KL-divergence loss against the L1-normalised main attention distribution.

**Bridge entity (unnamed in the question):** DeepSeek-V3.2  aliases: ['DeepSeek-v3.2']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-V3.2 | accept: ['deepseek-v3.2', 'deepseek v3.2', 'deepseekv3.2', 'v3.2'] | chunks: ['oapl_2026_offpolicy_rlvr::s07::c00']
- fact 1: KL-divergence loss | accept: ['kl-divergence', 'kl divergence', 'kldivergence', 'kl loss'] | chunks: ['deepseek_2025_v32_dsa::s04::c01']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s07::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **4 Related Work**

**Off-policy RL Post-Training** Approaches for dealing with off-policy sampling in RL post-training can broadly be divided into those that avoid importance sampling, and those that apply importance sampling or a related variation of it.

Examples of methods that avoid importance sampling include Melo et al. (2025), who estimate Fisher information for token masking, or Arnal et al. (2025), who bias their objective function for performance improvement guarantees. OAPL similarly avoids the added variance of importance sampling, but does not require additional estimation procedures while remaining unbiased. The most closely related works to ours in this category use squared regression losses for either on- or off-policy training, e.g. REBEL (Gao et al., 2024a), REFUEL (Gao et al., 2024b), AGRO (Tang et al., 2025) or Kimi K2 (Team et al., 2025a). However, these approaches do not estimate _V_<sup>_∗_</sup> as OAPL does, replacing it instead with group-relative baselines for variance reduction, similar to the RLOO estimator (Kool et al., 2019).

_π_ <u>(</u> _<u>y|x</u>_ <u>)</u> Approaches that rely on importance sampling, or just the importance ratio _π_ vllm( _y|x_ )<sup>, vary in exactly how they apply</sup> it. For instance, DeepSeek-v3.2 (Liu et al., 2025a) deletes rollouts whose likelihood is small under _π_ , and Zhao et al. (2025) and Zheng et al. (2025b) delete tokens whose token-level ratio is too large or too small. Roux et al. (2025) and Su et al. (2026) construct objective functions to bound the gradients of tokens with large importance ratios. By avoiding importance sampling, OAPL avoids having to delete samples or tokens that could be useful for learning, and does not incur bias or additional tuning costs by adding clipping to ratios or gradients.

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
## QUESTION chainI-001  [A / strong_chain]
**Q:** In DeepSeek-V4, the hybrid design's CSA branch compresses along the sequence and then hands off to a selection method inherited from an earlier DeepSeek release. What fixed per-query budget did that inherited method use?

**Reference answer:** The method is DeepSeek Sparse Attention (DSA) from DeepSeek-V3.2. In its sparse training stage each query token selects 2048 key-value tokens.

**Bridge entity (unnamed in the question):** DeepSeek Sparse Attention  aliases: ['DSA']

**Required facts (accepted phrases):**
- fact 0: The method is DeepSeek Sparse Attention | accept: ['dsa', 'deepseek sparse attention'] | chunks: ['deepseek_2026_v4::s03::c02']
- fact 1: 2048 tokens selected per query | accept: ['2048', '2,048'] | chunks: ['deepseek_2025_v32_dsa::s04::c02']

### GOLD CHUNK [deepseek_2026_v4::s03::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

Compared with the DeepSeek-V3 architecture (DeepSeek-AI, 2024), DeepSeek-V4 series retain the DeepSeekMoE framework (Dai et al., 2024) and Multi-Token Prediction (MTP) strategy, while introducing several key innovations in architecture and optimization. To enhance longcontext efficiency, we design a hybrid attention mechanism combining Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA). CSA compresses the KV caches along the sequence dimension and then performs DeepSeek Sparse Attention (DSA) (DeepSeekAI, 2025), whereas HCA applies more aggressive compression to the KV caches but keeps dense attention. To strengthen modeling capability, we incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) that upgrade conventional residual connections. Additionally, we introduce the Muon (Jordan et al., 2024; Liu et al., 2025) optimizer to the training of DeepSeek-V4 series, leading to faster convergence and improved training stability.

### GOLD CHUNK [deepseek_2025_v32_dsa::s04::c02]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **_2.1.1. Continued Pre-Training_**

It is worth noting that we detach the indexer input from the computational graph for separate optimization. The training signal of the indexer is from only L<sup>_𝐼_</sup> , while the optimization of the main model is according to only the language modeling loss. In this sparse training stage, we use a learning rate of 7.3 × 10<sup>−6</sup> , and select 2048 key-value tokens for each query token. We train both the main model and the indexer for 15000 steps, with each step consisting of 480 sequences of 128K tokens, resulting in a total of 943.7B tokens.

4

---
## QUESTION chainJ-005  [A / strong_chain]
**Q:** Dauphin's gated linear unit multiplies two linear projections, one of which first passes through a squashing nonlinearity. Which nonlinearity is that, and which two of the three branches does a 2025 DeepSeek long-context design merge with scores from that same function, apart from key/value selection?

**Reference answer:** The GLU gate uses a sigmoid. NSA computes gate scores with an MLP and sigmoid to combine compression, selection and sliding-window branches.

**Bridge entity (unnamed in the question):** sigmoid  aliases: ['sigmoid gate']

**Required facts (accepted phrases):**
- fact 0: Gate uses sigmoid | accept: ['sigmoid', 'sigmoid function', 'logistic sigmoid'] | chunks: ['shazeer_2020_glu::s03::c00']
- fact 1: Branches include compression | accept: ['compression', 'compressed', 'compress'] | chunks: ['deepseek_2025_nsa::s09::c00']
- fact 2: Branches include sliding window | accept: ['sliding window', 'sliding windows', 'window'] | chunks: ['deepseek_2025_nsa::s09::c00']

### GOLD CHUNK [shazeer_2020_glu::s03::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **2 Gated Linear Units (GLU) and Variants**

[Dauphin et al., 2016] introduced Gated Linear Units (GLU), a neural network layer defined as the componentwise product of two linear transformations of the input, one of which is sigmoid-activated. They also suggest omitting the activation, which they call a "bilinear" layer and attribute to [Mnih and Hinton, 2007].

<!-- Start of picture text -->
GLU( x, W, V, b, c ) =  σ ( xW +  b ) ⊗ ( xV +  c )<br>(4)<br>Bilinear( x, W, V, b, c ) = ( xW +  b ) ⊗ ( xV +  c )<br><!-- End of picture text -->

We can also define GLU variants using other activation functions:

> 1Also in the interest of ML fairness.

1

<!-- Start of picture text -->
ReGLU( x, W, V, b, c ) = max(0 , xW +  b ) ⊗ ( xV +  c )<br>GEGLU( x, W, V, b, c ) = GELU( xW +  b ) ⊗ ( xV +  c ) (5)<br>SwiGLU( x, W, V, b, c, β ) = Swish β ( xW +  b ) ⊗ ( xV +  c )<br><!-- End of picture text -->

In this paper, we propose additional variations on the Transformer FFN layer which use GLU or one of its variants in place of the first linear transformation and the activation function. Again, we omit the bias terms.

<!-- Start of picture text -->
FFNGLU( x, W, V, W 2) = ( σ ( xW ) ⊗ xV  ) W 2<br>FFNBilinear( x, W, V, W 2) = ( xW ⊗ xV  ) W 2<br>FFNReGLU( x, W, V, W 2) = (max(0 , xW ) ⊗ xV  ) W 2 (6)<br>FFNGEGLU( x, W, V, W 2) = (GELU( xW ) ⊗ xV  ) W 2<br>FFNSwiGLU( x, W, V, W 2) = (Swish1( xW ) ⊗ xV  ) W 2<br><!-- End of picture text -->

All of these layers have three weight matrices, as opposed to two for the original FFN. To keep the number of parameters and the amount of computation constant, we reduce the number of hidden units _dff_ (the second dimension of _W_ and _V_ and the first dimension of _W_ 2) by a factor of 3<sup>2whencomparingthese</sup> layers to the original two-matrix version.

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
## QUESTION chainF-010  [A / strong_chain]
**Q:** The paper on inference-efficient architecture scaling laws names a second-generation open-weight Google family among the models that inspired its variants. How does that family's successor arrange normalization around each sub-layer, and which normalization type does it use?

**Reference answer:** The family is Gemma 2. Gemma 3 applies both post-norm and pre-norm around sub-layers, using RMSNorm.

**Bridge entity (unnamed in the question):** Gemma 2  aliases: ['gemma 2', 'gemma-2', 'gemma2']

**Required facts (accepted phrases):**
- fact 0: Family is Gemma 2 | accept: ['gemma 2', 'gemma-2', 'gemma2'] | chunks: ['bian_2025_arch_scaling::s06::c00']
- fact 1: Both post-norm and pre-norm | accept: ['post-norm', 'post norm'] | chunks: ['gemma_2025_gemma3::s03::c00']
- fact 2: RMSNorm | accept: ['rmsnorm', 'rms norm'] | chunks: ['gemma_2025_gemma3::s03::c00']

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
