# Chain verification shard 3 of 3 (37 questions)

---
## QUESTION chainI-002  [A / strong_chain]
**Q:** In DeepSeek-V4, the hybrid design's CSA branch compresses along the sequence and then hands off to a selection method inherited from an earlier DeepSeek release. Its final phase updated the whole network. How many optimizer steps did that phase last, and what total token count did it consume?

**Reference answer:** DSA's sparse training stage ran for 15000 steps of 480 sequences of 128K tokens, 943.7B tokens in total.

**Bridge entity (unnamed in the question):** DeepSeek Sparse Attention  aliases: ['DSA']

**Required facts (accepted phrases):**
- fact 0: The method is DSA | accept: ['dsa', 'deepseek sparse attention'] | chunks: ['deepseek_2026_v4::s03::c02']
- fact 1: 15000 steps | accept: ['15000', '15,000'] | chunks: ['deepseek_2025_v32_dsa::s04::c02']
- fact 2: 943.7B tokens | accept: ['943.7b', '943.7 billion'] | chunks: ['deepseek_2025_v32_dsa::s04::c02']

### GOLD CHUNK [deepseek_2026_v4::s03::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

Compared with the DeepSeek-V3 architecture (DeepSeek-AI, 2024), DeepSeek-V4 series retain the DeepSeekMoE framework (Dai et al., 2024) and Multi-Token Prediction (MTP) strategy, while introducing several key innovations in architecture and optimization. To enhance longcontext efficiency, we design a hybrid attention mechanism combining Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA). CSA compresses the KV caches along the sequence dimension and then performs DeepSeek Sparse Attention (DSA) (DeepSeekAI, 2025), whereas HCA applies more aggressive compression to the KV caches but keeps dense attention. To strengthen modeling capability, we incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) that upgrade conventional residual connections. Additionally, we introduce the Muon (Jordan et al., 2024; Liu et al., 2025) optimizer to the training of DeepSeek-V4 series, leading to faster convergence and improved training stability.

### GOLD CHUNK [deepseek_2025_v32_dsa::s04::c02]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **_2.1.1. Continued Pre-Training_**

It is worth noting that we detach the indexer input from the computational graph for separate optimization. The training signal of the indexer is from only L<sup>_𝐼_</sup> , while the optimization of the main model is according to only the language modeling loss. In this sparse training stage, we use a learning rate of 7.3 × 10<sup>−6</sup> , and select 2048 key-value tokens for each query token. We train both the main model and the indexer for 15000 steps, with each step consisting of 480 sequences of 128K tokens, resulting in a total of 943.7B tokens.

4

---
## QUESTION chainF-020  [A / strong_chain]
**Q:** The Gemma 3 report compares the Elo of its flagship model with that of the earlier generation of the family. The scaling-law paper on inference-efficient architectures cites that earlier generation as a template. What Elo does the earlier generation have?

**Reference answer:** The earlier generation is Gemma 2, with an Elo of 1220 according to the Gemma 3 report.

**Bridge entity (unnamed in the question):** Gemma 2  aliases: ['gemma-2', 'gemma2']

**Required facts (accepted phrases):**
- fact 0: Earlier generation is Gemma 2 | accept: ['gemma 2', 'gemma-2', 'gemma2'] | chunks: ['bian_2025_arch_scaling::s06::c00']
- fact 1: Elo 1220 | accept: ['1220', '1220 elo'] | chunks: ['gemma_2025_gemma3::s10::c01']

### GOLD CHUNK [bian_2025_arch_scaling::s06::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.2 INFERENCE EFFICIENCY

Inspired by the success and widespread adoption of open-weight dense models such as Qwen3 (Yang et al., 2025), LLaMA-3.2 (Dubey et al., 2024), and the Gemma-2 (Team et al., 2024b) family, we construct architectural variants by modifying the configurations of the LLaMA-3.2 and Qwen3 dense models (Figure 12-14 in Appendix F). In addition to hidden size and the mlp-to-attention ratio, we find that group-query attention has a critical impact on inference efficiency, even though it only modestly reduces the number of attention parameters (by shrinking the key and value matrices). To disentangle these effects, we conduct controlled ablations of hidden size, MLP-to-attention ratio, and GQA under the following setups:

- _hidden size dmodel:_ fix _N_ non-embed, _r_ mlp _/_ attn and GQA= 4, vary _d_ model and number of attention heads _n_ head (Figure 3 left).

- _mlp-to-attention ratio rmlp/attn:_ fix _N_ non-embed, _d_ model and GQA= 4, vary _n_ head and intermediate size (Figure 3 right).

- _GQA:_ fix _N_ non-embed, _d_ model and _r_ mlp _/_ attn, vary _n_ head and number of key-value heads (Appendix F).

### GOLD CHUNK [gemma_2025_gemma3::s10::c01]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **4. Evaluation of final models** > **4.1. LMSYS Chatbot Arena**

Table 5 | Evaluation of Gemma 3 27B IT model in the Chatbot Arena (Chiang et al., 2024). All the models are evaluated against each other through blind side-by-side evaluations by human raters. Each model is attributed a score, based on the Elo rating system. _Gemma-3-27B-IT numbers are preliminary results received on March 8, 2025_ .

IT (1338) is among the top 10 best models, with a score above other non-thinking open models, such as DeepSeek-V3 (1318), LLaMA 3 405B (1257), and Qwen2.5-70B (1257), which are much larger models. Finally, the Elo of Gemma 3 is significantly higher than Gemma 2, at 1220. Note that Elo scores do not take into account visual abilities, which none of the aforementioned models have.

---
## QUESTION chainH-012  [A / strong_chain]
**Q:** ProLong's SlimPajama table credits one source with 15.3B long tokens, behind books. What was that source's role in the 2020 OpenAI study of loss versus model size?

**Reference answer:** The source is Common Crawl. The scaling-laws paper trained on WebText2 and used Common Crawl only as one of several other text distributions for testing generalization.

**Bridge entity (unnamed in the question):** Common Crawl  aliases: ['CommonCrawl']

**Required facts (accepted phrases):**
- fact 0: Bridge is Common Crawl | accept: ['common crawl', 'commoncrawl'] | chunks: ['gao_2024_prolong::s10::c00', 'kaplan_2020_scaling::s10::c00']
- fact 1: Used as a test distribution | accept: ['test', 'evaluat'] | chunks: ['kaplan_2020_scaling::s10::c00']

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

### GOLD CHUNK [kaplan_2020_scaling::s10::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **2 Background and Methods** > **2.3 Datasets**

We train our models on an extended version of the WebText dataset described in [RWC<sup>+</sup> 19]. The original WebText dataset was a web scrape of outbound links from Reddit through December 2017 which received at least 3 karma. In the second version, WebText2, we added outbound Reddit links from the period of January to October 2018, also with a minimum of 3 karma. The karma threshold served as a heuristic for whether people found the link interesting or useful. The text of the new links was extracted with the Newspaper3k python library. In total, the dataset consists of 20.3M documents containing 96 GB of text and 1 _._ 62 _×_ 10<sup>10</sup> words (as defined by `wc` ). We then apply the reversible tokenizer described in [RWC<sup>+</sup> 19], which yields 2 _._ 29 _×_ 10<sup>10</sup> tokens. We reserve 6 _._ 6 _×_ 10<sup>8</sup> of these tokens for use as a test set, and we also test on similarlyprepared samples of Books Corpus [ZKZ<sup>+</sup> 15], Common Crawl [Fou], English Wikipedia, and a collection of publicly-available Internet Books.

---
## QUESTION chainI-010  [A / strong_chain]
**Q:** Gemma 3's report ranks its 27B chat model on a crowd-sourced voting leaderboard. Which two checkpoints did one DeepSeek report compare on that same venue?

**Reference answer:** The framework is Chatbot Arena. Gemma-3-27B-IT scored 1338 (preliminary) and Gemma 2 scored 1220.

**Bridge entity (unnamed in the question):** Chatbot Arena  aliases: ['ChatbotArena', 'LMSYS Chatbot Arena']

**Required facts (accepted phrases):**
- fact 0: The framework is Chatbot Arena | accept: ['chatbot arena', 'chatbotarena', 'lmsys'] | chunks: ['deepseek_2025_v32_dsa::s05::c00']
- fact 1: Gemma 3 27B IT 1338 | accept: ['1338', '1,338'] | chunks: ['gemma_2025_gemma3::s10::c01']
- fact 2: Gemma 2 1220 | accept: ['1220', '1,220'] | chunks: ['gemma_2025_gemma3::s10::c01']

### GOLD CHUNK [deepseek_2025_v32_dsa::s05::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.2. Parity Evaluation**

**Standard Benchmark** In September 2025, we evaluate DeepSeek-V3.2-Exp on a suite of benchmarks, which focus on diverse capabilities, and compare it with DeepSeek-V3.1-Terminus showing similar performance. While DeepSeek V3.2 Exp significantly improves computational efficiency on long sequences, we do not observe substantial performance degradation compared with DeepSeek-V3.1-Terminus, on both short- and long-context tasks.

**Human Preference** Given that direct human preference assessments are inherently susceptible to bias, we employ ChatbotArena as an indirect evaluation framework to approximate user preferences for the newly developed base models. Both DeepSeek-V3.1-Terminus and DeepSeek-V3.2-Exp share an identical post-training strategy, and their Elo scores, obtained from evaluations conducted on 10 November 2025, are closely matched. These results suggest that the new base model achieves performance on par with the previous iteration, despite incorporating a sparse attention mechanism.

**Long Context Eval** Following the release of DeepSeek-V3.2-Exp, several independent long-context evaluations were conducted using previously unseen test sets. A representative benchmark is AA-LCR<sup>3</sup> , in which DeepSeek-V3.2-Exp scores four points higher than DeepSeek-V3.1Terminus in reasoning mode. In the Fiction.liveBench evaluation<sup>4</sup> , DeepSeek-V3.2-Exp consistently outperforms DeepSeek-V3.1-Terminus across multiple metrics. This evidence indicates the base checkpoint of DeepSeek-V3.2-Exp does not regress on long context tasks.

### GOLD CHUNK [gemma_2025_gemma3::s10::c01]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **4. Evaluation of final models** > **4.1. LMSYS Chatbot Arena**

Table 5 | Evaluation of Gemma 3 27B IT model in the Chatbot Arena (Chiang et al., 2024). All the models are evaluated against each other through blind side-by-side evaluations by human raters. Each model is attributed a score, based on the Elo rating system. _Gemma-3-27B-IT numbers are preliminary results received on March 8, 2025_ .

IT (1338) is among the top 10 best models, with a score above other non-thinking open models, such as DeepSeek-V3 (1318), LLaMA 3 405B (1257), and Qwen2.5-70B (1257), which are much larger models. Finally, the Elo of Gemma 3 is significantly higher than Gemma 2, at 1220. Note that Elo scores do not take into account visual abilities, which none of the aforementioned models have.

---
## QUESTION chainI-019  [A / strong_chain]
**Q:** Engram's default backbone widens the residual stream into M parallel branches governed by learnable connection weights. Beyond signal behaviour, what other practical cost did the original scheme's design leave unresolved?

**Reference answer:** The memory-access cost of the widened residual stream, which hurts hardware efficiency even though FLOPs are unchanged.

**Bridge entity (unnamed in the question):** Hyper-Connections  aliases: ['HC']

**Required facts (accepted phrases):**
- fact 0: Scheme is Hyper-Connections | accept: ['hyper-connections', 'hc'] | chunks: ['deepseek_2026_engram::s06::c01']
- fact 1: Memory access cost of the widened stream | accept: ['memory access', 'memory-access'] | chunks: ['deepseek_2025_mhc::s03::c03']

### GOLD CHUNK [deepseek_2026_engram::s06::c01]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.4. Integration with Multi-branch Architecture**

The retrieved memory is then modulated by these independent gates applied to the shared value vector: **u** _𝑡_<sup>(</sup><sup>_𝑚_)</sup> = _𝛼𝑡_<sup>(</sup><sup>_𝑚_)</sup> · ( **W** _𝑉_ **e** _𝑡_ ). This design allows the linear projections (one **W** _𝑉_ and _𝑀_ distinct **W** _𝐾_<sup>(</sup><sup>_𝑚_)</sup> ) to be fused into a single dense FP8 matrix multiplication, maximizing the compute utilization of modern GPUs. Unless otherwise stated, all experiments utilize this integration with Manifold-Constrained Hyper-Connections ( _𝑀_ = 4) (Xie et al., 2025).

### GOLD CHUNK [deepseek_2025_mhc::s03::c03]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

where _𝐿_ and _𝑙_ represent a deeper layer and a shallower layer, respectively. In contrast to Eq. (2), the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>in HC fails to preserve the global mean of the features.This</sup> discrepancy leads to unbounded signal amplification or attenuation, resulting in instability during large-scale training. A further consideration is that, while HC preserves computational efficiency in terms of FLOPs, the hardware efficiency concerning memory access costs for the widened residual stream remains unaddressed in the original design. These factors collectively restrict the practical scalability of HC and hinder its application in large-scale training. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), as shown in Fig. 1(c), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Specifically, _m_ HC utilizes the Sinkhorn-Knopp algorithm (Sinkhorn and Knopp, 1967) to entropically project H _𝑙_<sup>res</sup> onto the Birkhoff polytope. This operation effectively constrains the residual connection matrices within the manifold that is constituted by doubly stochastic matrices. Since the row and column sums of these matrices equal to 1, the operation H _𝑙_<sup>res</sup> **x** _𝑙_ functions as a convex combination of the input features. This characteristic facilitates a well-conditioned signal propagation where the feature mean is conserved, and the signal norm is strictly regularized, effectively mitigating the risk of vanishing or exploding signals. Furthermore, due to the closure of matrix multiplication for doubly stochastic matrices, the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>retains this conservation property.</sup> Consequently, _m_ HC effectively maintains the stability of identity mappings between arbitrary depths. To ensure efficiency, we employ kernel fusion and develop mixed precision kernels utilizing TileLang (Wang et al., 2025). Furthermore, we mitigate the memory footprint through selective recomputing and carefully overlap communication within the DualPipe schedule (Liu et al., 2024b).

---
## QUESTION chainE-020  [A / strong_chain]
**Q:** An off-policy RL paper's related work says one open model's RL recipe discards rollouts whose likelihood is small under the current policy. Name it, and say how many tokens each query attends to in its second training phase and how many tokens that phase consumes in total.

**Reference answer:** The model is DeepSeek-V3.2. Sparse stage selects 2048 KV tokens per query and trains on 943.7B tokens.

**Bridge entity (unnamed in the question):** DeepSeek-V3.2  aliases: ['DeepSeek-v3.2']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-V3.2 | accept: ['deepseek-v3.2', 'deepseek v3.2', 'deepseekv3.2', 'v3.2'] | chunks: ['oapl_2026_offpolicy_rlvr::s07::c00']
- fact 1: 2048 tokens | accept: ['2048', '2,048', '2048 tokens'] | chunks: ['deepseek_2025_v32_dsa::s04::c02']
- fact 2: 943.7B tokens | accept: ['943.7', '943.7b', '943.7 billion'] | chunks: ['deepseek_2025_v32_dsa::s04::c02']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s07::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **4 Related Work**

**Off-policy RL Post-Training** Approaches for dealing with off-policy sampling in RL post-training can broadly be divided into those that avoid importance sampling, and those that apply importance sampling or a related variation of it.

Examples of methods that avoid importance sampling include Melo et al. (2025), who estimate Fisher information for token masking, or Arnal et al. (2025), who bias their objective function for performance improvement guarantees. OAPL similarly avoids the added variance of importance sampling, but does not require additional estimation procedures while remaining unbiased. The most closely related works to ours in this category use squared regression losses for either on- or off-policy training, e.g. REBEL (Gao et al., 2024a), REFUEL (Gao et al., 2024b), AGRO (Tang et al., 2025) or Kimi K2 (Team et al., 2025a). However, these approaches do not estimate _V_<sup>_∗_</sup> as OAPL does, replacing it instead with group-relative baselines for variance reduction, similar to the RLOO estimator (Kool et al., 2019).

_π_ <u>(</u> _<u>y|x</u>_ <u>)</u> Approaches that rely on importance sampling, or just the importance ratio _π_ vllm( _y|x_ )<sup>, vary in exactly how they apply</sup> it. For instance, DeepSeek-v3.2 (Liu et al., 2025a) deletes rollouts whose likelihood is small under _π_ , and Zhao et al. (2025) and Zheng et al. (2025b) delete tokens whose token-level ratio is too large or too small. Roux et al. (2025) and Su et al. (2026) construct objective functions to bound the gradients of tokens with large importance ratios. By avoiding importance sampling, OAPL avoids having to delete samples or tokens that could be useful for learning, and does not incur bias or additional tuning costs by adding clipping to ratios or gradients.

### GOLD CHUNK [deepseek_2025_v32_dsa::s04::c02]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **_2.1.1. Continued Pre-Training_**

It is worth noting that we detach the indexer input from the computational graph for separate optimization. The training signal of the indexer is from only L<sup>_𝐼_</sup> , while the optimization of the main model is according to only the language modeling loss. In this sparse training stage, we use a learning rate of 7.3 × 10<sup>−6</sup> , and select 2048 key-value tokens for each query token. We train both the main model and the indexer for 15000 steps, with each step consisting of 480 sequences of 128K tokens, resulting in a total of 943.7B tokens.

4

---
## QUESTION chainH-011  [A / strong_chain]
**Q:** ProLong finds that a short-prompt step using UltraChat already gives strong long-context results. How many conversations were gathered for that step by DeepSeek's 236B model?

**Reference answer:** The stage is SFT. DeepSeek-V2 collected 1.5M conversational sessions for it.

**Bridge entity (unnamed in the question):** SFT  aliases: ['supervised fine-tuning']

**Required facts (accepted phrases):**
- fact 0: Bridge is SFT | accept: ['sft', 'supervised fine-tuning'] | chunks: ['gao_2024_prolong::s03::c00', 'deepseek_2024_v2::s03::c02']
- fact 1: 1.5M sessions | accept: ['1.5m', '1.5 million', '1.5m sessions'] | chunks: ['deepseek_2024_v2::s03::c02']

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

### GOLD CHUNK [deepseek_2024_v2::s03::c02]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

We construct a high-quality and multi-source pre-training corpus consisting of 8.1T tokens. Compared with the corpus used in DeepSeek 67B (our previous release) (DeepSeek-AI, 2024), this corpus features an extended amount of data, especially Chinese data, and higher data quality. We first pretrain DeepSeek-V2 on the full pre-training corpus. Then, we collect 1.5M conversational sessions, which encompass various domains such as math, code, writing, reasoning, safety, and more, to perform Supervised Fine-Tuning (SFT) for DeepSeek-V2 Chat (SFT). Finally, we follow DeepSeekMath (Shao et al., 2024) to employ Group Relative Policy Optimization (GRPO) to further align the model with human preference and produce DeepSeek-V2 Chat (RL).

We evaluate DeepSeek-V2 on a wide range of benchmarks in English and Chinese, and compare it with representative open-source models. Evaluation results show that even with only 21B activated parameters, DeepSeek-V2 still achieves top-tier performance among open-source models and becomes the strongest open-source MoE language model. Figure 1(a) highlights that, on MMLU, DeepSeek-V2 achieves top-ranking performance with only a small number of activated parameters. In addition, as shown in Figure 1(b), compared with DeepSeek 67B, DeepSeek-V2 saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We also evaluate DeepSeek-V2 Chat (SFT) and

4

---
## QUESTION chainF-016  [A / strong_chain]
**Q:** DeepSeek-V3 built its auxiliary-loss-free strategy on an earlier DeepSeek model. At inference, what algebraic trick lets that model skip building full-size K and V?

**Reference answer:** The earlier model is DeepSeek-V2. The key up-projection matrix can be absorbed into the query projection and the value up-projection into the output projection, so only the compressed latent needs caching and keys and values need not be computed.

**Bridge entity (unnamed in the question):** DeepSeek-V2  aliases: ['deepseek v2', 'deepseekv2', 'deepseek-v2']

**Required facts (accepted phrases):**
- fact 0: Earlier model is DeepSeek-V2 | accept: ['deepseek-v2', 'deepseek v2', 'deepseekv2'] | chunks: ['deepseek_2024_v3::s04::c00']
- fact 1: Up-projection matrices are absorbed | accept: ['absorbed', 'absorb'] | chunks: ['deepseek_2024_v2::s07::c00']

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
## QUESTION chainF-003  [A / strong_chain]
**Q:** DeepSeek-V3 pioneered an auxiliary-loss-free strategy on top of the efficient architecture of which earlier model, and what context window did that earlier model support?

**Reference answer:** The earlier model is DeepSeek-V2, which supports a context length of 128K tokens.

**Bridge entity (unnamed in the question):** DeepSeek-V2  aliases: ['deepseek v2', 'deepseekv2', 'deepseek-v2']

**Required facts (accepted phrases):**
- fact 0: Earlier model is DeepSeek-V2 | accept: ['deepseek-v2', 'deepseek v2'] | chunks: ['deepseek_2024_v3::s04::c00']
- fact 1: 128K context window | accept: ['128k', '128,000', '128 thousand'] | chunks: ['deepseek_2024_v2::s01::c00']

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

---
## QUESTION chainF-019  [A / strong_chain]
**Q:** A residual-connection paper says it overlaps communication within a scheduling scheme from an earlier DeepSeek report. In large-scale training, what additional time overhead did that paper report for an expansion rate of 4?

**Reference answer:** The scheme is DualPipe. The residual-connection paper (mHC) reports only a 6.7% additional time overhead at expansion rate 4.

**Bridge entity (unnamed in the question):** DualPipe  aliases: ['dual pipe']

**Required facts (accepted phrases):**
- fact 0: Scheme is DualPipe | accept: ['dualpipe', 'dual pipe'] | chunks: ['deepseek_2025_mhc::s03::c03']
- fact 1: 6.7% additional time | accept: ['6.7%', '6.7 percent'] | chunks: ['deepseek_2025_mhc::s03::c04']

### GOLD CHUNK [deepseek_2025_mhc::s03::c03]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

where _𝐿_ and _𝑙_ represent a deeper layer and a shallower layer, respectively. In contrast to Eq. (2), the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>in HC fails to preserve the global mean of the features.This</sup> discrepancy leads to unbounded signal amplification or attenuation, resulting in instability during large-scale training. A further consideration is that, while HC preserves computational efficiency in terms of FLOPs, the hardware efficiency concerning memory access costs for the widened residual stream remains unaddressed in the original design. These factors collectively restrict the practical scalability of HC and hinder its application in large-scale training. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), as shown in Fig. 1(c), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Specifically, _m_ HC utilizes the Sinkhorn-Knopp algorithm (Sinkhorn and Knopp, 1967) to entropically project H _𝑙_<sup>res</sup> onto the Birkhoff polytope. This operation effectively constrains the residual connection matrices within the manifold that is constituted by doubly stochastic matrices. Since the row and column sums of these matrices equal to 1, the operation H _𝑙_<sup>res</sup> **x** _𝑙_ functions as a convex combination of the input features. This characteristic facilitates a well-conditioned signal propagation where the feature mean is conserved, and the signal norm is strictly regularized, effectively mitigating the risk of vanishing or exploding signals. Furthermore, due to the closure of matrix multiplication for doubly stochastic matrices, the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>retains this conservation property.</sup> Consequently, _m_ HC effectively maintains the stability of identity mappings between arbitrary depths. To ensure efficiency, we employ kernel fusion and develop mixed precision kernels utilizing TileLang (Wang et al., 2025). Furthermore, we mitigate the memory footprint through selective recomputing and carefully overlap communication within the DualPipe schedule (Liu et al., 2024b).

### GOLD CHUNK [deepseek_2025_mhc::s03::c04]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

Extensive experiments on language model pretraining demonstrate that _m_ HC exhibits exceptional stability and scalability while maintaining the performance advantages of HC. Inhouse large-scale training indicates that _m_ HC supports training at scale and introduces only a 6.7% additional time overhead when expansion rate _𝑛_ = 4.

### GOLD CHUNK [deepseek_2024_v3::s03::c02]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

In order to achieve efficient training, we support the FP8 mixed precision training and implement comprehensive optimizations for the training framework. Low-precision training has emerged as a promising solution for efficient training (Dettmers et al., 2022; Kalamkar et al., 2019; Narang et al., 2017; Peng et al., 2023b), its evolution being closely tied to advancements in hardware capabilities (Luo et al., 2024; Micikevicius et al., 2022; Rouhani et al., 2023a). In this work, we introduce an FP8 mixed precision training framework and, for the first time, validate its effectiveness on an extremely large-scale model. Through the support for FP8 computation and storage, we achieve both accelerated training and reduced GPU memory usage. As for the training framework, we design the DualPipe algorithm for efficient pipeline parallelism, which has fewer pipeline bubbles and hides most of the communication during training through computation-communication overlap. This overlap ensures that, as the model further scales up, as long as we maintain a constant computation-to-communication ratio, we can still employ fine-grained experts across nodes while achieving a near-zero all-to-all communication overhead. In addition, we also develop efficient cross-node all-to-all communication kernels to fully utilize InfiniBand (IB) and NVLink bandwidths. Furthermore, we meticulously optimize the memory footprint, making it possible to train DeepSeek-V3 without using costly tensor parallelism. Combining these efforts, we achieve high training efficiency.

---
## QUESTION chainE-003  [A / strong_chain]
**Q:** The introduction of a native sparse attention paper names, right after OpenAI's o-series models, a reasoning model as an example motivating its work. Which special symbols did that model's RL-only precursor wrap around its thinking?

**Reference answer:** The model is DeepSeek-R1. Its R1-Zero precursor was rewarded for putting reasoning inside <think> and </think> tags.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['R1', 'DeepSeek-R1-Zero']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'deepseekr1', 'r1 series', 'r1-zero', 'r1 zero'] | chunks: ['deepseek_2025_nsa::s02::c00']
- fact 1: think tags | accept: ['<think>', 'think tags', 'think tag'] | chunks: ['deepseek_2025_r1::s06::c01']

### GOLD CHUNK [deepseek_2025_nsa::s02::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

The research community increasingly recognizes long-context modeling as a crucial capability for next-generation large language models, driven by diverse real-world applications ranging from in-depth reasoning (DeepSeek-AI, 2025; Zelikman et al., 2022), repository-level code generation (Zhang et al., 2023a; Zhang et al.) and multi-turn autonomous agent systems (Park et al., 2023). Recent breakthroughs, including OpenAI’s o-series models, DeepSeek-R1 (DeepSeek-AI, 2025), and Gemini 1.5 Pro (Google et al., 2024), enabling models to process entire codebases, lengthy documents, maintain coherent multi-turn conversations over thousands of tokens, and perform complex reasoning across long-range dependencies. However, the high complexity (Zaheer et al., 2020) of vanilla Attention (Vaswani et al., 2017) mechanisms emerges as a critical

*Contribution during internship at DeepSeek-AI.

<!-- Start of picture text -->
Performance on Benchmarks Speed on Stages<br>13.0<br>Full Attention 11.6×<br>0.5 NSA 11.0<br>9.0×<br>9.0<br>0.4<br>7.0<br>0.3 6.0×<br>5.0<br>0.2<br>3.0<br>0.1<br>1.0<br>0.0<br>General LongBench Reasoning Decode Forward Backward<br>Score<br>Speedup Ratio<br><!-- End of picture text -->

Figure 1 | Comparison of performance and efficiency between Full Attention model and our NSA. Left: Despite being sparse, NSA surpasses Full Attention baseline on average across general benchmarks, long-context tasks, and reasoning evaluation. Right: For 64k-length sequence processing, NSA achieves substantial computational speedup compared to Full Attention in all stages: decoding, forward propagation, and backward propagation.

### GOLD CHUNK [deepseek_2025_r1::s06::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.2. Reward Design**

responses against a suite of predefined test cases, thereby generating objective feedback on correctness.

**Format rewards** complement the accuracy reward model by enforcing specific formatting requirements. In particular, the model is incentivized to encapsulate its reasoning process within designated tags, specifically ‘ `<think>` ’ and ‘ `</think>` ’. This ensures that the model’s thought process is explicitly delineated, enhancing interpretability and facilitating subsequent analysis.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑 rule =  𝑅𝑒𝑤𝑎𝑟𝑑 acc +  𝑅𝑒𝑤𝑎𝑟𝑑 format (4)<br><!-- End of picture text -->

The accuracy, reward and format reward are combined with the same weight. Notably, we abstain from applying neural reward models—whether outcome-based or process-based—to reasoning tasks. This decision is predicated on our observation that neural reward models are susceptible to reward hacking during large-scale reinforcement learning. Moreover, retraining such models necessitates substantial computational resources and introduces additional complexity into the training pipeline, thereby complicating the overall optimization process.

---
## QUESTION chainF-001  [A / strong_chain]
**Q:** Due to memory constraints, the largest models (over 1B parameters) in the first neural scaling-law paper were trained with a particular method. A later head-grouping paper adopted it too. Which sublayer type did that paper leave out when converting?

**Reference answer:** The scaling-law study trained its largest models with Adafactor. The conversion paper also used Adafactor (with the T5 hyperparameters) and applied MQA and GQA to decoder self-attention and cross-attention, but not to encoder self-attention.

**Bridge entity (unnamed in the question):** Adafactor  aliases: ['adafactor optimizer']

**Required facts (accepted phrases):**
- fact 0: Optimizer is Adafactor | accept: ['adafactor', 'adafactor optimizer'] | chunks: ['kaplan_2020_scaling::s09::c00']
- fact 1: Cross-attention and decoder self-attention were converted | accept: ['cross-attention', 'cross attention'] | chunks: ['ainslie_2023_gqa::s05::c00']
- fact 2: Encoder self-attention was left unchanged | accept: ['encoder self-attention', 'encoder self attention'] | chunks: ['ainslie_2023_gqa::s05::c00']

### GOLD CHUNK [kaplan_2020_scaling::s09::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **2 Background and Methods** > **2.2 Training Procedures**

Unless otherwise noted, we train models with the Adam optimizer [KB14] for a fixed 2 _._ 5 _×_ 10<sup>5</sup> steps with a batch size of 512 sequences of 1024 tokens. Due to memory constraints, our largest models (more than 1B parameters) were trained with Adafactor [SS18]. We experimented with a variety of learning rates and schedules, as discussed in Appendix D.6. We found that results at convergence were largely independent of learning rate schedule. Unless otherwise noted, all training runs included in our data used a learning rate schedule with a 3000 step linear warmup followed by a cosine decay to zero.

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
## QUESTION chainE-005  [A / strong_chain]
**Q:** The long-context sparse-attention paper from DeepSeek cites a model next to OpenAI's o-series and Gemini 1.5 Pro. Name it, and say which single word's usage jumped during its RL-only precursor's training.

**Reference answer:** The model is DeepSeek-R1 (R1-Zero stage). The surge was in the word 'wait' during reflections.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['R1', 'DeepSeek-R1-Zero']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'deepseekr1', 'r1 series', 'r1-zero', 'r1 zero'] | chunks: ['deepseek_2025_nsa::s02::c00']
- fact 1: the word wait | accept: ['wait', 'wait token'] | chunks: ['deepseek_2025_r1::s07::c02']

### GOLD CHUNK [deepseek_2025_nsa::s02::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

The research community increasingly recognizes long-context modeling as a crucial capability for next-generation large language models, driven by diverse real-world applications ranging from in-depth reasoning (DeepSeek-AI, 2025; Zelikman et al., 2022), repository-level code generation (Zhang et al., 2023a; Zhang et al.) and multi-turn autonomous agent systems (Park et al., 2023). Recent breakthroughs, including OpenAI’s o-series models, DeepSeek-R1 (DeepSeek-AI, 2025), and Gemini 1.5 Pro (Google et al., 2024), enabling models to process entire codebases, lengthy documents, maintain coherent multi-turn conversations over thousands of tokens, and perform complex reasoning across long-range dependencies. However, the high complexity (Zaheer et al., 2020) of vanilla Attention (Vaswani et al., 2017) mechanisms emerges as a critical

*Contribution during internship at DeepSeek-AI.

<!-- Start of picture text -->
Performance on Benchmarks Speed on Stages<br>13.0<br>Full Attention 11.6×<br>0.5 NSA 11.0<br>9.0×<br>9.0<br>0.4<br>7.0<br>0.3 6.0×<br>5.0<br>0.2<br>3.0<br>0.1<br>1.0<br>0.0<br>General LongBench Reasoning Decode Forward Backward<br>Score<br>Speedup Ratio<br><!-- End of picture text -->

Figure 1 | Comparison of performance and efficiency between Full Attention model and our NSA. Left: Despite being sparse, NSA surpasses Full Attention baseline on average across general benchmarks, long-context tasks, and reasoning evaluation. Right: For 64k-length sequence processing, NSA achieves substantial computational speedup compared to Full Attention in all stages: decoding, forward propagation, and backward propagation.

### GOLD CHUNK [deepseek_2025_r1::s07::c02]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.3. Incentivize Reasoning Capability in LLMs**

As shown in Figure 1(b), DeepSeek-R1-Zero exhibits a steady increase in thinking time throughout training, driven solely by intrinsic adaptation rather than external modifications. Leveraging long CoT, the model progressively refines its reasoning, generating hundreds to thousands of tokens to explore and improve its problem-solving strategies.

The increase in thinking time fosters the autonomous development of sophisticated behaviors. Specifically, DeepSeek-R1-Zero increasingly exhibits advanced reasoning strategies such as reflective reasoning and systematic exploration of alternative solutions (see Figure 9(a) in Supplementary C.2 for details), significantly boosting its performance on verifiable tasks like math and coding. Notably, during training, DeepSeek-R1-Zero exhibits an “aha moment” (Table 2), characterized by a sudden increase in the use of the word “wait” during reflections (see Figure 9(b) in Supplementary C.2 for details). This moment marks a distinct change in reasoning patterns and clearly shows the self-evolution process of DeepSeek-R1-Zero.

The self-evolution of DeepSeek-R1-Zero underscores the power and beauty of RL: rather than explicitly teaching the model how to solve a problem, we simply provide it with the right incentives, and it autonomously develops advanced problem-solving strategies. This serves as a reminder of the potential of RL to unlock higher levels of capabilities in LLMs, paving the way for more autonomous and adaptive models in the future.

5

---
## QUESTION chainG-020  [A / strong_chain]
**Q:** A language-model-program system lists a prompting pattern that draws many independent solutions and takes the consensus. Applied to a model trained with RL alone, this pattern pushed its score on a 2024 invitational math exam to what percentage?

**Reference answer:** Self-consistency decoding raised DeepSeek-R1-Zero's AIME 2024 accuracy to 86.7%.

**Bridge entity (unnamed in the question):** self-consistency  aliases: ['self consistency']

**Required facts (accepted phrases):**
- fact 0: identifies self-consistency | accept: ['self-consistency', 'self consistency'] | chunks: ['zheng_2023_sglang::s02::c00', 'deepseek_2025_r1::s07::c00']
- fact 1: 86.7% | accept: ['86.7%', '86.7'] | chunks: ['deepseek_2025_r1::s07::c00']

### GOLD CHUNK [zheng_2023_sglang::s02::c00]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **1 Introduction**

Recent increases in the capabilities of LLMs have broadened their utility, enabling them to tackle a wider range of general tasks and act as autonomous agents [35, 6, 36, 52, 46]. In such applications, LLMs engage in multi-round planning, reasoning, and interaction with external environments. This is accomplished through tool usage [41, 38], multiple input modalities [47, 2], and a wide range of prompting techniques [30], like few-shot learning [5], self-consistency [53], skeleton-of-thought [33], and tree-of-thought [56]. All of these new use cases require multiple, often dependent, LLM generation calls, showing a trend of using multi-call structures to complete complex tasks [57, 21].

The emergence of these patterns signifies a shift in our interaction with LLMs, moving from simple chatting to a more sophisticated form of programmatic usage of LLMs, which means using a program to schedule and control the generation processes of LLMs. We refer to these programs as "Language Model Programs" (LM Programs) [4, 20]. The advanced prompting techniques and agentic workflow mentioned above fall within the scope of LM programs. There are two common properties of LM programs: (1) LM programs typically contain multiple LLM calls interspersed with control flow. This is needed to complete complex tasks and improve overall quality. (2) LM programs receive structured inputs and produce structured outputs. This is needed to enable the composition of LM programs and to integrate LM programs into existing software systems.

> _∗_ Equal contribution.

Preprint. Under review.

### GOLD CHUNK [deepseek_2025_r1::s07::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.3. Incentivize Reasoning Capability in LLMs**

Specifically, we apply the RL technique on the DeepSeek-V3 base to train DeepSeek-R1-Zero. During training, we design a straightforward template, to require DeepSeek-R1-Zero to first produce a reasoning process, followed by the final answer. We intentionally limit our constraints to this structural format, avoiding any content-specific biases to ensure that we can accurately observe the model’s natural progression during the RL process.

Figure 1(a) depicts the performance trajectory of DeepSeek-R1-Zero on the AIME 2024 benchmark throughout the RL training process, where the average pass@1 score on AIME 2024 shows a significant increase, jumping from an initial 15.6% to 77.9%. In addition, by leveraging the self-consistency decoding (Wang et al., 2023c), the model’s performance can be

4

Table 2 | An interesting “aha moment” of an intermediate version of DeepSeek-R1-Zero. The model learns to rethink using an anthropomorphic tone. This is also an aha moment for us, allowing us to witness the power and beauty of reinforcement learning.

Question: If _𝑎>_ 1, then the sum of the real solutions of ~~<u>√</u>~~ _𝑎_ −<sup>~~<u>√</u>~~</sup> _𝑎_ + _𝑥_ = _𝑥_ is equal to

---
## QUESTION chainH-005  [A / strong_chain]
**Q:** Besides NIAH, ProLong names another synthetic long-context benchmark. What improved score does a 2026 DeepSeek paper report on its sub-task that traces chained assignments?

**Reference answer:** The benchmark is RULER. Engram reaches 89.0 on Variable Tracking versus 77.0 for the baseline.

**Bridge entity (unnamed in the question):** RULER  aliases: ['ruler', 'ruler benchmark']

**Required facts (accepted phrases):**
- fact 0: Bridge is RULER | accept: ['ruler', 'ruler benchmark'] | chunks: ['gao_2024_prolong::s05::c00', 'deepseek_2026_engram::s02::c03']
- fact 1: 89.0 | accept: ['89.0', '89'] | chunks: ['deepseek_2026_engram::s02::c03']
- fact 2: 77.0 | accept: ['77.0', '77'] | chunks: ['deepseek_2026_engram::s02::c03']

### GOLD CHUNK [gao_2024_prolong::s05::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations**

A pre-requisite for training a strong LM is having a robust evaluation suite that can guide model development while tracking its utility in real-world applications. While synthetic benchmarks like needle-in-a-haystack (NIAH; Kamradt, 2024) and RULER (Hsieh et al., 2024) have gained much popularity due to their simplicity and controllability, we are interested in a wider range of tasks that reflect practical usage, such as the ability to reason over the whole document. In the following, we describe our evaluation protocols and showcase why they are critical to our model development.

### GOLD CHUNK [deepseek_2026_engram::s02::c03]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **1. Introduction**

To quantify the synergy between these two primitives, we formulate the _Sparsity Allocation_ problem: given a fixed total parameter budget, how should capacity be distributed between MoE experts and Engram memory? Our experiments uncover a distinct U-shaped scaling law, revealing that even simple lookup mechanisms, when treated as a first-class modeling primitive, act as essential complements to neural computation. Guided by this allocation law, we scale Engram to a 27B-parameter model. Compared to a strictly iso-parameter and isoFLOPs MoE-27B baseline, Engram-27B achieves superior efficiency across diverse domains. Crucially, the gains are not limited to knowledge-intensive tasks (e.g., MMLU: +3.4; CMMLU: +4.0; MMLU-Pro: +1.8), where memory capacity is intuitively beneficial; we observe even more significant improvements in general reasoning (e.g., BBH: +5.0; ARC-Challenge: +3.7; DROP: +3.3) and code/math domains (e.g., HumanEval: +3.0; MATH: +2.4; GSM8K: +2.2).

Mechanistic analysis via LogitLens (nostalgebraist, 2020) and CKA (Hendrycks et al., 2021a) reveals the source of these gains: Engram relieves the backbone from reconstructing static knowledge in early layers, thereby increasing effective depth available for complex reasoning. Furthermore, by delegating local dependencies to lookups, Engram frees up attention capacity to focus on global context, enabling exceptional performance in long-context scenarios—substantially outperforming baselines on LongPPL (Fang et al.) and RULER (Hsieh et al.) (e.g., Multi-Query NIAH: 97.0 vs. 84.2; Variable Tracking: 89.0 vs. 77.0).

Finally, we establish infrastructure-aware efficiency as a first-class principle. Unlike MoE’s dynamic routing, Engram employs deterministic IDs to enable runtime prefetching, overlapping

2

---
## QUESTION chainF-013  [A / strong_chain]
**Q:** Another technical report says its recipe resembles that of the previous generation, sized comparably. Name that predecessor, and the two models whose configs a scaling-law paper tweaked to build its variants.

**Reference answer:** The previous generation is Gemma 2. The scaling-law paper modified the configurations of LLaMA-3.2 and Qwen3 dense models.

**Bridge entity (unnamed in the question):** Gemma 2  aliases: ['gemma 2', 'gemma-2', 'gemma2']

**Required facts (accepted phrases):**
- fact 0: Previous generation is Gemma 2 | accept: ['gemma 2', 'gemma-2', 'gemma2'] | chunks: ['gemma_2025_gemma3::s02::c01']
- fact 1: Qwen3 configurations | accept: ['qwen3', 'qwen 3'] | chunks: ['bian_2025_arch_scaling::s06::c00']
- fact 2: LLaMA-3.2 configurations | accept: ['llama-3.2', 'llama 3.2', 'llama3.2'] | chunks: ['bian_2025_arch_scaling::s06::c00']

### GOLD CHUNK [gemma_2025_gemma3::s02::c01]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **1. Introduction**

The pre-training optimization recipe is similar to Gemma 2, with some modifications in the architecture design. We use the same tokenizer as Gemini 2.0, and we also revisit our data mixture to improve the multilingual capabilities of the models, while introducing image understanding. All Gemma 3 models are trained with knowledge distillation (Hinton et al., 2015).

In post-training, we focus our efforts on improving mathematics, reasoning, and chat abilities, as well as integrating the new capabilities of Gemma 3, long-context, and image inputs. We use a novel post-training approach that brings gains across all capabilities, including math, coding, chat, instruction following, and multilingual. The resulting Gemma 3 instruction-tuned models are both powerful and versatile, outperforming their predecessors by a wide margin.

In the following sections, we provide a brief overview of our models, including the architecture and pre- and post-training recipes. We also provide detailed evaluations across a wide variety of quantitative and qualitative benchmarks. We discuss our approach to safe and responsible deployment and outline the broader implications of Gemma 3, its limitations, and advantages.

> 1See Contributions and Acknowledgments section for full author list. Please send correspondence to `gemma-3-report@google.com` . © 2025 Google DeepMind. All rights reserved

Gemma 3 Technical Report

Figure 1 | Example of visual interaction with Gemma 3 27B IT model.

### GOLD CHUNK [bian_2025_arch_scaling::s06::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.2 INFERENCE EFFICIENCY

Inspired by the success and widespread adoption of open-weight dense models such as Qwen3 (Yang et al., 2025), LLaMA-3.2 (Dubey et al., 2024), and the Gemma-2 (Team et al., 2024b) family, we construct architectural variants by modifying the configurations of the LLaMA-3.2 and Qwen3 dense models (Figure 12-14 in Appendix F). In addition to hidden size and the mlp-to-attention ratio, we find that group-query attention has a critical impact on inference efficiency, even though it only modestly reduces the number of attention parameters (by shrinking the key and value matrices). To disentangle these effects, we conduct controlled ablations of hidden size, MLP-to-attention ratio, and GQA under the following setups:

- _hidden size dmodel:_ fix _N_ non-embed, _r_ mlp _/_ attn and GQA= 4, vary _d_ model and number of attention heads _n_ head (Figure 3 left).

- _mlp-to-attention ratio rmlp/attn:_ fix _N_ non-embed, _d_ model and GQA= 4, vary _n_ head and intermediate size (Figure 3 right).

- _GQA:_ fix _N_ non-embed, _d_ model and _r_ mlp _/_ attn, vary _n_ head and number of key-value heads (Appendix F).

---
## QUESTION chainH-001  [A / strong_chain]
**Q:** Llama-3-8B scores 82.1 on the first of the five Open LLM Leaderboard tasks that ProLong uses to check short-context ability. Which training trick did a 2022 paper use to win back accuracy lost on that same task?

**Reference answer:** The benchmark is HellaSwag. InstructGPT reduces the regression (an alignment tax) by mixing PPO updates with log-likelihood updates on the pretraining distribution (PPO-ptx).

**Bridge entity (unnamed in the question):** HellaSwag  aliases: ['Hellaswag']

**Required facts (accepted phrases):**
- fact 0: Bridge is HellaSwag | accept: ['hellaswag', 'hella swag'] | chunks: ['gao_2024_prolong::s08::c00', 'ouyang_2022_instructgpt::s02::c04']
- fact 1: Fix is PPO-ptx: mixing in pretraining-distribution updates | accept: ['ppo-ptx', 'pretraining mix', 'pretraining distribution', 'ptx'] | chunks: ['ouyang_2022_instructgpt::s02::c05']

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

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c04]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

**InstructGPT models show improvements in truthfulness over GPT-3.** On the TruthfulQA benchmark, InstructGPT generates truthful and informative answers about twice as often as GPT-3. Our results are equally strong on the subset of questions that were not adversarially selected against GPT-3. On “closed-domain” tasks from our API prompt distribution, where the output should not contain information that is not present in the input (e.g. summarization and closed-domain QA), InstructGPT models make up information not present in the input about half as often as GPT-3 (a 21% vs. 41% hallucination rate, respectively).

**InstructGPT shows small improvements in toxicity over GPT-3, but not bias.** To measure toxicity, we use the RealToxicityPrompts dataset (Gehman et al., 2020) and conduct both automatic and human evaluations. InstructGPT models generate about 25% fewer toxic outputs than GPT-3 when prompted to be respectful. InstructGPT does not significantly improve over GPT-3 on the Winogender (Rudinger et al., 2018) and CrowSPairs (Nangia et al., 2020) datasets.

**We can minimize performance regressions on public NLP datasets by modifying our RLHF fine-tuning procedure.** During RLHF fine-tuning, we observe performance regressions compared to GPT-3 on certain public NLP datasets, notably SQuAD (Rajpurkar et al., 2018), DROP (Dua et al., 2019), HellaSwag (Zellers et al., 2019), and WMT 2015 French to English translation (Bojar et al., 2015). This is an example of an “alignment tax” since our alignment procedure comes at the cost of

3

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c05]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

lower performance on certain tasks that we may care about. We can greatly reduce the performance regressions on these datasets by mixing PPO updates with updates that increase the log likelihood of the pretraining distribution (PPO-ptx), without compromising labeler preference scores.

**Our models generalize to the preferences of “held-out” labelers that did not produce any training data.** To test the generalization of our models, we conduct a preliminary experiment with held-out labelers, and find that they prefer InstructGPT outputs to outputs from GPT-3 at about the same rate as our training labelers. However, more work is needed to study how these models perform on broader groups of users, and how they perform on inputs where humans disagree about the desired behavior.

**Public NLP datasets are not reflective of how our language models are used.** We compare GPT-3 fine-tuned on our human preference data (i.e. InstructGPT) to GPT-3 fine-tuned on two different compilations of public NLP tasks: the FLAN (Wei et al., 2021) and T0 (Sanh et al., 2021) (in particular, the T0++ variant). These datasets consist of a variety of NLP tasks, combined with natural language instructions for each task. On our API prompt distribution, our FLAN and T0 models perform slightly worse than our SFT baseline, and labelers significantly prefer InstructGPT to these models (InstructGPT has a 73.4 _±_ 2% winrate vs. our baseline, compared to 26.8 _±_ 2% and 29.8 _±_ 2% for our version of T0 and FLAN, respectively).

---
## QUESTION chainI-006  [A / strong_chain]
**Q:** In DeepSeek-V4, the hybrid design's CSA branch compresses along the sequence and then hands off to a selection method inherited from an earlier DeepSeek release. What special mode did that release adopt for brief prompts?

**Reference answer:** For short-sequence prefilling it implemented a masked MHA mode that simulates DSA, which is more efficient in short-context conditions.

**Bridge entity (unnamed in the question):** DeepSeek Sparse Attention  aliases: ['DSA']

**Required facts (accepted phrases):**
- fact 0: The method is DSA | accept: ['dsa', 'deepseek sparse attention'] | chunks: ['deepseek_2026_v4::s03::c02']
- fact 1: A masked MHA mode simulates it | accept: ['masked mha', 'masked mha mode'] | chunks: ['deepseek_2025_v32_dsa::s06::c00']

### GOLD CHUNK [deepseek_2026_v4::s03::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

Compared with the DeepSeek-V3 architecture (DeepSeek-AI, 2024), DeepSeek-V4 series retain the DeepSeekMoE framework (Dai et al., 2024) and Multi-Token Prediction (MTP) strategy, while introducing several key innovations in architecture and optimization. To enhance longcontext efficiency, we design a hybrid attention mechanism combining Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA). CSA compresses the KV caches along the sequence dimension and then performs DeepSeek Sparse Attention (DSA) (DeepSeekAI, 2025), whereas HCA applies more aggressive compression to the KV caches but keeps dense attention. To strengthen modeling capability, we incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) that upgrade conventional residual connections. Additionally, we introduce the Muon (Jordan et al., 2024; Liu et al., 2025) optimizer to the training of DeepSeek-V4 series, leading to faster convergence and improved training stability.

### GOLD CHUNK [deepseek_2025_v32_dsa::s06::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.3. Inference Costs**

DSA reduces the core attention complexity of the main model from O<sup>�</sup> _𝐿_<sup>2�</sup> to O( _𝐿𝑘_ ), where _𝑘_ (≪ _𝐿_ ) is the number of selected tokens. Although the lightning indexer still has a complexity of O<sup>�</sup> _𝐿_<sup>2�</sup> , it requires much less computation compared with MLA in DeepSeek-V3.1-Terminus. Combined with our optimized implementation, DSA achieves a significant end-to-end speedup in long-context scenarios. Figure 3 presents how token costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2 vary with the token position in the sequence. These costs are estimated from benchmarking the actual service deployed on H800 GPUs, at a rental price of 2 USD per GPU hour. Note that for short-sequence prefilling, we specially implement a masked MHA mode to simulate DSA, which can achieve higher efficiency under short-context conditions.

---
## QUESTION chainE-023  [A / strong_chain]
**Q:** An off-policy RL paper's related work says one open model's RL recipe discards rollouts whose likelihood is small under the current policy. Name it, and which earlier checkpoint was it initialised from before continued training?

**Reference answer:** The model is DeepSeek-V3.2. It starts from DeepSeek-V3.1-Terminus.

**Bridge entity (unnamed in the question):** DeepSeek-V3.2  aliases: ['DeepSeek-v3.2']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-V3.2 | accept: ['deepseek-v3.2', 'deepseek v3.2', 'deepseekv3.2', 'v3.2'] | chunks: ['oapl_2026_offpolicy_rlvr::s07::c00']
- fact 1: V3.1-Terminus checkpoint | accept: ['v3.1-terminus', 'v3.1 terminus', 'v3.1terminus', 'deepseek-v3.1-terminus', 'deepseek v3.1 terminus', 'deepseekv3.1terminus'] | chunks: ['deepseek_2025_v32_dsa::s04::c00']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s07::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **4 Related Work**

**Off-policy RL Post-Training** Approaches for dealing with off-policy sampling in RL post-training can broadly be divided into those that avoid importance sampling, and those that apply importance sampling or a related variation of it.

Examples of methods that avoid importance sampling include Melo et al. (2025), who estimate Fisher information for token masking, or Arnal et al. (2025), who bias their objective function for performance improvement guarantees. OAPL similarly avoids the added variance of importance sampling, but does not require additional estimation procedures while remaining unbiased. The most closely related works to ours in this category use squared regression losses for either on- or off-policy training, e.g. REBEL (Gao et al., 2024a), REFUEL (Gao et al., 2024b), AGRO (Tang et al., 2025) or Kimi K2 (Team et al., 2025a). However, these approaches do not estimate _V_<sup>_∗_</sup> as OAPL does, replacing it instead with group-relative baselines for variance reduction, similar to the RLOO estimator (Kool et al., 2019).

_π_ <u>(</u> _<u>y|x</u>_ <u>)</u> Approaches that rely on importance sampling, or just the importance ratio _π_ vllm( _y|x_ )<sup>, vary in exactly how they apply</sup> it. For instance, DeepSeek-v3.2 (Liu et al., 2025a) deletes rollouts whose likelihood is small under _π_ , and Zhao et al. (2025) and Zheng et al. (2025b) delete tokens whose token-level ratio is too large or too small. Roux et al. (2025) and Su et al. (2026) construct objective functions to bound the gradients of tokens with large importance ratios. By avoiding importance sampling, OAPL avoids having to delete samples or tokens that could be useful for learning, and does not incur bias or additional tuning costs by adding clipping to ratios or gradients.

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
## QUESTION chainE-013  [A / strong_chain]
**Q:** InstructGPT's RLHF fine-tuning regressed on several public datasets, the first of which is an extractive question-answering benchmark. Name it, and say which Transformer feed-forward variant tops the F1 column on it in a published comparison.

**Reference answer:** The benchmark is SQuAD. In the GLU-variants study, FFN-ReGLU got the best F1 at 91.18.

**Bridge entity (unnamed in the question):** SQuAD  aliases: ['Stanford Question-Answering Dataset']

**Required facts (accepted phrases):**
- fact 0: Bridge: SQuAD | accept: ['squad', 'squad v1.1', 'squad dataset'] | chunks: ['ouyang_2022_instructgpt::s02::c04', 'shazeer_2020_glu::s08::c01']
- fact 1: ReGLU variant | accept: ['reglu', 'ffnreglu', 'ffn reglu'] | chunks: ['shazeer_2020_glu::s08::c01']
- fact 2: 91.18 F1 | accept: ['91.18', '91.18 f1', '91.2', '91_18'] | chunks: ['shazeer_2020_glu::s08::c01']

### GOLD CHUNK [ouyang_2022_instructgpt::s02::c04]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

**InstructGPT models show improvements in truthfulness over GPT-3.** On the TruthfulQA benchmark, InstructGPT generates truthful and informative answers about twice as often as GPT-3. Our results are equally strong on the subset of questions that were not adversarially selected against GPT-3. On “closed-domain” tasks from our API prompt distribution, where the output should not contain information that is not present in the input (e.g. summarization and closed-domain QA), InstructGPT models make up information not present in the input about half as often as GPT-3 (a 21% vs. 41% hallucination rate, respectively).

**InstructGPT shows small improvements in toxicity over GPT-3, but not bias.** To measure toxicity, we use the RealToxicityPrompts dataset (Gehman et al., 2020) and conduct both automatic and human evaluations. InstructGPT models generate about 25% fewer toxic outputs than GPT-3 when prompted to be respectful. InstructGPT does not significantly improve over GPT-3 on the Winogender (Rudinger et al., 2018) and CrowSPairs (Nangia et al., 2020) datasets.

**We can minimize performance regressions on public NLP datasets by modifying our RLHF fine-tuning procedure.** During RLHF fine-tuning, we observe performance regressions compared to GPT-3 on certain public NLP datasets, notably SQuAD (Rajpurkar et al., 2018), DROP (Dua et al., 2019), HellaSwag (Zellers et al., 2019), and WMT 2015 French to English translation (Bojar et al., 2015). This is an example of an “alignment tax” since our alignment procedure comes at the cost of

3

### GOLD CHUNK [shazeer_2020_glu::s08::c01]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **4 Conclusions**

||Score<br>Average|BoolQ<br>Acc|CB<br>F1|CB<br>Acc|CoPA<br>Acc|MultiRC<br>F1|MultiRC<br>EM|ReCoRD<br>F1|ReCoRD<br>EM|RTE<br>Acc|WiC<br>Acc|WSC<br>Acc|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|FFNReLU|72_._76|80_._15|83_._37|89_._29|70_._00|76_._93|39_._14|73_._73|72_._91|83_._39|67_._71|77_._88|
|FFNGELU|72_._98|80_._64|86_._24|**91.07**|74_._00|75_._93|38_._61|72_._96|72_._03|81_._59|68_._34|75_._96|
|FFNSwish|72_._40|80_._43|77_._75|83_._93|67_._00|76_._34|39_._14|73_._34|72_._36|81_._95|68_._18|81_._73|
|FFNGLU|73_._95|80_._95|77_._26|83_._93|73_._00|76_._07|39_._03|74_._22|73_._50|84_._12|67_._71|**87.50**|
|FFNGEGLU|73_._96|81_._19|82_._09|87_._50|72_._00|**77.43**|**41.03**|75_._28|**74.60**|83_._39|67_._08|83_._65|
|FFNBilinear|73_._81|**81.53**|82_._49|89_._29|**76.00**|76_._04|40_._92|74_._97|74_._10|82_._67|**69.28**|78_._85|
|FFNSwiGLU|**74.56**|81_._19|82_._39|89_._29|73_._00|75_._56|38_._72|**75.35**|74_._55|**85.20**|67_._24|86_._54|
|FFNReGLU|73_._66|80_._89|**86.37**|**91.07**|67_._00|75_._32|40_._50|75_._07|74_._18|84_._48|67_._40|79_._81|
|[Raffel et al., 2019]|71_._36|76_._62|91_._22|91_._96|66_._20|66_._13|25_._78|69_._05|68_._16|75_._34|68_._04|78_._56|
|ibid. stddev.|0_._416|0_._365|3_._237|2_._560|2_._741|0_._716|1_._011|0_._370|0_._379|1_._228|0_._850|2_._029|

Table 4: SQuAD [Rajpurkar et al., 2016] v1.1 (dev).

||EM|F1|
|---|---|---|
|FFNReLU|83_._18|90_._87|
|FFNGELU|83_._09|90_._79|
|FFNSwish|83_._25|90_._76|
|FFNGLU|82_._88|90_._69|
|FFNGEGLU|83_._55|91_._12|
|FFNBilinear|**83.82**|91_._06|
|FFNSwiGLU|83_._42|91_._03|
|FFNReGLU|83_._53|**91.18**|
|[Raffel et al., 2019]|80_._88|88_._81|
|ibid. Standard Deviation|0_._343|0_._226|

---
## QUESTION chainF-011  [A / strong_chain]
**Q:** The paper on inference-efficient architecture scaling laws names a second-generation open-weight Google family among the models that inspired its variants. How were all the models of that family's successor pre-trained, in terms of what supervised them?

**Reference answer:** The family is Gemma 2. Gemma 3 raised the RoPE base frequency on global self-attention layers from 10k to 1M, keeping local layers at 10k.

**Bridge entity (unnamed in the question):** Gemma 2  aliases: ['gemma 2', 'gemma-2', 'gemma2']

**Required facts (accepted phrases):**
- fact 0: Family is Gemma 2 | accept: ['gemma 2', 'gemma-2', 'gemma2'] | chunks: ['bian_2025_arch_scaling::s06::c00']
- fact 1: Raised from 10k to 1M | accept: ['1m', '1 million', '1,000,000'] | chunks: ['gemma_2025_gemma3::s03::c00']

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
## QUESTION chainH-016  [A / strong_chain]
**Q:** ProLong's post-evaluation stage on prompt-answer pairs is the first phase of an RLHF pipeline. In the direct-preference paper's description, how is the reward network initialized from its output?

**Reference answer:** The stage is SFT. The reward model r(x,y) is initialized from the SFT model with a linear layer on top of the final layer that outputs a scalar reward.

**Bridge entity (unnamed in the question):** SFT  aliases: ['supervised fine-tuning']

**Required facts (accepted phrases):**
- fact 0: Bridge is SFT | accept: ['sft', 'supervised fine-tuning'] | chunks: ['gao_2024_prolong::s07::c00', 'rafailov_2023_dpo::s04::c01']
- fact 1: Linear layer producing a scalar | accept: ['linear layer', 'scalar'] | chunks: ['rafailov_2023_dpo::s04::c01']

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
## QUESTION chainF-022  [A / strong_chain]
**Q:** DeepSeek-V3 was built on an earlier DeepSeek model. What length-controlled win rate did that model's RL chat variant reach on AlpacaEval 2.0?

**Reference answer:** The earlier model is DeepSeek-V2; its Chat (RL) variant reached a 38.9 length-controlled win rate on AlpacaEval 2.0.

**Bridge entity (unnamed in the question):** DeepSeek-V2  aliases: ['deepseek v2', 'deepseekv2', 'deepseek-v2']

**Required facts (accepted phrases):**
- fact 0: Earlier model is DeepSeek-V2 | accept: ['deepseek-v2', 'deepseek v2', 'deepseekv2'] | chunks: ['deepseek_2024_v3::s04::c00']
- fact 1: 38.9 win rate | accept: ['38.9', '38.9%'] | chunks: ['deepseek_2024_v2::s03::c03']

### GOLD CHUNK [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

### GOLD CHUNK [deepseek_2024_v2::s03::c03]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

<!-- Start of picture text -->
DeepSeekMoE<br>… … Routed Expert<br>′ Shared Expert<br>Output Hidden 𝐡𝐡𝑡𝑡<br>Transformer Block  × 𝐿𝐿<br>1 … 1 2 3 4 …<br>Feed-Forward Network 0<br>𝑁𝑁𝑠𝑠 𝑁𝑁𝑟𝑟 -1 𝑁𝑁𝑟𝑟<br>Router<br>RMS Norm<br>…1… Top- 𝐾𝐾𝑟𝑟<br>Multi-Head Latent Attention (MLA) Input Hidden 𝐮𝐮𝑡𝑡<br>Cached During Inference<br>Attention<br>0 … …<br>Output Hidden  𝐮𝐮𝑡𝑡 Multi-Head Attention<br>RMS Norm<br>concatenate 𝑅𝑅 ]} concatenate 𝑅𝑅]}<br>{[𝐪𝐪𝑡𝑡,𝑖𝑖𝐶𝐶 ; 𝐪𝐪𝑡𝑡,𝑖𝑖 {[𝐤𝐤𝐶𝐶𝑡𝑡,𝑖𝑖; 𝐤𝐤𝑡𝑡<br>𝐶𝐶 } 𝑅𝑅 } apply apply 𝑅𝑅 𝐶𝐶 } 𝐶𝐶 }<br>{𝐪𝐪𝑡𝑡,𝑖𝑖 {𝐪𝐪𝑡𝑡,𝑖𝑖 RoPE 𝐤𝐤 RoPE 𝑡𝑡 {𝐤𝐤𝑡𝑡,𝑖𝑖 {𝐯𝐯𝑡𝑡,𝑖𝑖<br>… 𝐾 …<br>Latent  𝐜𝐜𝑡𝑡𝑄𝑄 … … Latent  𝐜𝐜𝑡𝑡<br>Input Hidden  𝐡𝐡𝑡𝑡<br><!-- End of picture text -->

Figure 2 | Illustration of the architecture of DeepSeek-V2. MLA ensures efficient inference by significantly reducing the KV cache for generation, and DeepSeekMoE enables training strong models at an economical cost through the sparse architecture.

DeepSeek-V2 Chat (RL) on open-ended benchmarks. Notably, DeepSeek-V2 Chat (RL) achieves 38.9 length-controlled win rate on AlpacaEval 2.0 (Dubois et al., 2024), 8.97 overall score on MT-Bench (Zheng et al., 2023), and 7.91 overall score on AlignBench (Liu et al., 2023). The English open-ended conversation evaluations demonstrate that DeepSeek-V2 Chat (RL) has toptier performance among open-source chat models. In addition, the evaluation on AlignBench indicates that in Chinese, DeepSeek-V2 Chat (RL) outperforms all of open-source models, and even beats most of closed-source models.

---
## QUESTION chainH-017  [A / strong_chain]
**Q:** YaRN ties its fitted temperature to a quantity that rises when windows are stretched. Which DAPO technique addresses its decline?

**Reference answer:** The quantity is entropy. DAPO uses Clip-Higher, decoupling the lower and upper clipping ranges to avoid entropy collapse.

**Bridge entity (unnamed in the question):** entropy  aliases: ['entropy']

**Required facts (accepted phrases):**
- fact 0: Bridge is entropy | accept: ['entropy', 'policy entropy'] | chunks: ['peng_2023_yarn::s08::c01', 'yu_2025_dapo::s02::c01']
- fact 1: Clip-Higher | accept: ['clip-higher', 'clip higher'] | chunks: ['yu_2025_dapo::s02::c01']

### GOLD CHUNK [peng_2023_yarn::s08::c01]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.3 YARN

The equation above is found by fitting ~~�~~ 1 _/t_ at the lowest perplexity against the scale extension by various factors _s_ using the "NTK-by-parts" method (Section 3.2) on LLaMA 7b, 13b, 33b and 65b models without fine-tuning. We note that the same values of _t_ also apply fairly well to Llama 2 models (7b, 13b and 70b). It suggests that the property of increased entropy and the temperature constant _t_ may have certain degree of "universality" and may be generalizable across some models and training data. The YaRN method combines all our findings and surpasses all previous methods in both fine-tuned and non-fine-tuned scenarios. Thanks to its low footprint, YaRN allows for direct compatibility with libraries that modify the attention mechanism such as Flash Attention 2 (Dao, 2023).

### GOLD CHUNK [yu_2025_dapo::s02::c01]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **1 Introduction**

To close this gap, we release an open-source state-of-the-art system for large-scale LLM RL, which achieves 50 points on AIME 2024 based on Qwen2.5-32B model, outperforming previous state-of-the-art results achieved by DeepSeek-R1-Zero-Qwen-32B [2] (47 points) using 50% training steps (Figure 1). We propose the **D** ecoupled Clip and **D** ynamic s **A** mpling **P** olicy **O** ptimization ( **DAPO** ) algorithm, and introduce 4 key techniques to make RL shine in the long-CoT RL scenario. Details are presented in Section 3.

1. **Clip-Higher** , which promotes the diversity of the system and avoids entropy collapse;

2. **Dynamic Sampling** , which improves training efficiency and stability;

3. **Token-Level Policy Gradient Loss** , which is critical in long-CoT RL scenarios;

4. **Overlong Reward Shaping** , which reduces reward noise and stabilizes training.

Our implementation is based on verl [20]. By fully releasing our state-of-the-art RL system including training code and data, we aim to reveal valuable insights to large-scale LLM RL that benefit the larger community.

---
## QUESTION chainH-008  [A / strong_chain]
**Q:** YaRN's footnote says Code Llama's NTK-aware scaling goes by another name. What is it, and which part of Gemma 3's stack gets a comparable treatment?

**Reference answer:** YaRN calls it adjusted base frequency (ABF). Gemma 3 raises the base frequency from 10k to 1M only on the global self-attention layers and keeps 10k on the local layers.

**Bridge entity (unnamed in the question):** base frequency  aliases: ['adjusted base frequency', 'ABF']

**Required facts (accepted phrases):**
- fact 0: Bridge is adjusted base frequency (ABF) | accept: ['adjusted base frequency', 'abf', 'base frequency'] | chunks: ['peng_2023_yarn::s07::c00', 'gemma_2025_gemma3::s03::c00']
- fact 1: Applied on global layers | accept: ['global', 'global layers'] | chunks: ['gemma_2025_gemma3::s03::c00']
- fact 2: Local layers keep 10k | accept: ['10k', '10,000', '10000'] | chunks: ['gemma_2025_gemma3::s03::c00']

### GOLD CHUNK [peng_2023_yarn::s07::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.2 LOSS OF RELATIVE LOCAL DISTANCES - "NTK-BY-PARTS" INTERPOLATION

To understand why "NTK-aware" interpolation works better than PI and to eliminate its disadvantages, we have to take a closer look at RoPE. In this section, we think heavily in terms of the wavelengths _λd_ defined in Eq. 8 in the formula of RoPE. For simplicity, we omit the subscript _d_ in _λd_ and the reader is encouraged to think about _λ_ as the wavelength of an arbitrary periodic function.

In theory, as RoPE is a relative position embedding, it should be quite surprising that it fails to generalize to unseen longer context sizes. However, we can show that in practice, RoPE does not only encode relative position. One observation we can make is that given a context size _L_ , there are some dimensions _d_ where the wavelength is longer than the maximum context length seen during pretraining ( _λ > L_ ), this suggests that some dimensions’ rotary embeddings might not be distributed evenly in the rotational domain (i.e. does not perform a full rotation for the entire training context size). In such cases, we presume having unique position pairs<sup>†</sup> implies that the absolute positional

> *We note that shortly before the release of this article, Code Llama (Rozière et al., 2023) was released and uses "NTK-aware" scaling by manually scaling the base _b_ to 1M, in which they call this method as RoPE "adjusted base frequency" (ABF).

> †Since the dimension never rotates fully at least once during pre-training, if we pick the first token as the anchor, every other token during pre-training has an unique distance to it, which the neural network can use to determine its absolute position.

4

information remains intact in those dimensions. On the contrary, when the wavelength is short, only relative positional information is accessible to the network.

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
## QUESTION chainI-022  [A / strong_chain]
**Q:** DeepSeek's native sparse attention paper cites one DeepSeek reasoning model in its introduction. How does Google's Gemma 3 report score it?

**Reference answer:** DeepSeek-R1 is listed at 1363 Elo with 671B total and 37B activated parameters.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['R1']

**Required facts (accepted phrases):**
- fact 0: Model is DeepSeek-R1 | accept: ['deepseek-r1', 'r1'] | chunks: ['deepseek_2025_nsa::s02::c00']
- fact 1: Elo 1363 | accept: ['1363', '1,363'] | chunks: ['gemma_2025_gemma3::s10::c00']
- fact 2: 37B activated | accept: ['37b', '37 billion', '37b activated'] | chunks: ['gemma_2025_gemma3::s10::c00']

### GOLD CHUNK [deepseek_2025_nsa::s02::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

The research community increasingly recognizes long-context modeling as a crucial capability for next-generation large language models, driven by diverse real-world applications ranging from in-depth reasoning (DeepSeek-AI, 2025; Zelikman et al., 2022), repository-level code generation (Zhang et al., 2023a; Zhang et al.) and multi-turn autonomous agent systems (Park et al., 2023). Recent breakthroughs, including OpenAI’s o-series models, DeepSeek-R1 (DeepSeek-AI, 2025), and Gemini 1.5 Pro (Google et al., 2024), enabling models to process entire codebases, lengthy documents, maintain coherent multi-turn conversations over thousands of tokens, and perform complex reasoning across long-range dependencies. However, the high complexity (Zaheer et al., 2020) of vanilla Attention (Vaswani et al., 2017) mechanisms emerges as a critical

*Contribution during internship at DeepSeek-AI.

<!-- Start of picture text -->
Performance on Benchmarks Speed on Stages<br>13.0<br>Full Attention 11.6×<br>0.5 NSA 11.0<br>9.0×<br>9.0<br>0.4<br>7.0<br>0.3 6.0×<br>5.0<br>0.2<br>3.0<br>0.1<br>1.0<br>0.0<br>General LongBench Reasoning Decode Forward Backward<br>Score<br>Speedup Ratio<br><!-- End of picture text -->

Figure 1 | Comparison of performance and efficiency between Full Attention model and our NSA. Left: Despite being sparse, NSA surpasses Full Attention baseline on average across general benchmarks, long-context tasks, and reasoning evaluation. Right: For 64k-length sequence processing, NSA achieves substantial computational speedup compared to Full Attention in all stages: decoding, forward propagation, and backward propagation.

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
## QUESTION chainE-018  [A / strong_chain]
**Q:** An off-policy RL paper's related work says one open model's RL recipe discards rollouts whose likelihood is small under the current policy. Name that model, and say which nonlinearity its lightweight scorer uses.

**Reference answer:** The model is DeepSeek-V3.2. Its lightning indexer uses ReLU.

**Bridge entity (unnamed in the question):** DeepSeek-V3.2  aliases: ['DeepSeek-v3.2']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-V3.2 | accept: ['deepseek-v3.2', 'deepseek v3.2', 'deepseekv3.2', 'v3.2'] | chunks: ['oapl_2026_offpolicy_rlvr::s07::c00']
- fact 1: ReLU activation | accept: ['relu', 'relu activation', 'rectified linear'] | chunks: ['deepseek_2025_v32_dsa::s03::c00']

### GOLD CHUNK [oapl_2026_offpolicy_rlvr::s07::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **4 Related Work**

**Off-policy RL Post-Training** Approaches for dealing with off-policy sampling in RL post-training can broadly be divided into those that avoid importance sampling, and those that apply importance sampling or a related variation of it.

Examples of methods that avoid importance sampling include Melo et al. (2025), who estimate Fisher information for token masking, or Arnal et al. (2025), who bias their objective function for performance improvement guarantees. OAPL similarly avoids the added variance of importance sampling, but does not require additional estimation procedures while remaining unbiased. The most closely related works to ours in this category use squared regression losses for either on- or off-policy training, e.g. REBEL (Gao et al., 2024a), REFUEL (Gao et al., 2024b), AGRO (Tang et al., 2025) or Kimi K2 (Team et al., 2025a). However, these approaches do not estimate _V_<sup>_∗_</sup> as OAPL does, replacing it instead with group-relative baselines for variance reduction, similar to the RLOO estimator (Kool et al., 2019).

_π_ <u>(</u> _<u>y|x</u>_ <u>)</u> Approaches that rely on importance sampling, or just the importance ratio _π_ vllm( _y|x_ )<sup>, vary in exactly how they apply</sup> it. For instance, DeepSeek-v3.2 (Liu et al., 2025a) deletes rollouts whose likelihood is small under _π_ , and Zhao et al. (2025) and Zheng et al. (2025b) delete tokens whose token-level ratio is too large or too small. Roux et al. (2025) and Su et al. (2026) construct objective functions to bound the gradients of tokens with large importance ratios. By avoiding importance sampling, OAPL avoids having to delete samples or tokens that could be useful for learning, and does not incur bias or additional tuning costs by adding clipping to ratios or gradients.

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
## QUESTION chainJ-007  [A / strong_chain]
**Q:** InstructGPT trains a separate learned model on labeler rankings of outputs. What is it called, roughly how many training prompts did its dataset have, and why did DeepSeek-R1 refuse to use that kind of learned model for reasoning tasks?

**Reference answer:** It is a reward model (RM). InstructGPT's RM dataset has about 33k training prompts. DeepSeek-R1 avoids neural reward models for reasoning because they are susceptible to reward hacking in large-scale RL, and retraining them is costly.

**Bridge entity (unnamed in the question):** reward model  aliases: ['RM', 'neural reward models']

**Required facts (accepted phrases):**
- fact 0: Learned model is a reward model | accept: ['reward model', 'reward models', 'rm'] | chunks: ['ouyang_2022_instructgpt::s05::c01']
- fact 1: About 33k prompts | accept: ['33k', '33,000'] | chunks: ['ouyang_2022_instructgpt::s05::c01']
- fact 2: Susceptible to reward hacking | accept: ['reward hacking', 'reward hack', 'hacking'] | chunks: ['deepseek_2025_r1::s06::c01']

### GOLD CHUNK [ouyang_2022_instructgpt::s05::c01]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **3 Methods and experimental details** > **3.2 Dataset**

- **User-based:** We had a number of use-cases stated in waitlist applications to the OpenAI API. We asked labelers to come up with prompts corresponding to these use cases.

From these prompts, we produce three different datasets used in our fine-tuning procedure: (1) our SFT dataset, with labeler demonstrations used to train our SFT models, (2) our RM dataset, with labeler rankings of model outputs used to train our RMs, and (3) our PPO dataset, without any human labels, which are used as inputs for RLHF fine-tuning. The SFT dataset contains about 13k training prompts (from the API and labeler-written), the RM dataset has 33k training prompts (from the API and labeler-written), and the PPO dataset has 31k training prompts (only from the API). More details on dataset sizes are provided in Table 6.

To give a sense of the composition of our dataset, in Table 1 we show the distribution of use-case categories for our API prompts (specifically the RM dataset) as labeled by our contractors. Most of the use-cases have are generative, rather than classification or QA. We also show some illustrative prompts (written by researchers to mimic the kinds of prompts submitted to InstructGPT models) in Table 2; more prompts submitted to InstructGPT models are shown in Appendix A.2.1, and prompts submitted to GPT-3 models are shown in Appendix A.2.2. We provide more details about our dataset in Appendix A.

### GOLD CHUNK [deepseek_2025_r1::s06::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.2. Reward Design**

responses against a suite of predefined test cases, thereby generating objective feedback on correctness.

**Format rewards** complement the accuracy reward model by enforcing specific formatting requirements. In particular, the model is incentivized to encapsulate its reasoning process within designated tags, specifically ‘ `<think>` ’ and ‘ `</think>` ’. This ensures that the model’s thought process is explicitly delineated, enhancing interpretability and facilitating subsequent analysis.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑 rule =  𝑅𝑒𝑤𝑎𝑟𝑑 acc +  𝑅𝑒𝑤𝑎𝑟𝑑 format (4)<br><!-- End of picture text -->

The accuracy, reward and format reward are combined with the same weight. Notably, we abstain from applying neural reward models—whether outcome-based or process-based—to reasoning tasks. This decision is predicated on our observation that neural reward models are susceptible to reward hacking during large-scale reinforcement learning. Moreover, retraining such models necessitates substantial computational resources and introduces additional complexity into the training pipeline, thereby complicating the overall optimization process.

---
## QUESTION chainF-012  [A / strong_chain]
**Q:** The paper on inference-efficient architecture scaling laws names a second-generation open-weight Google family among the models that inspired its variants. What teacher-based training technique was applied to every model of that family's successor during pre-training?

**Reference answer:** The family is Gemma 2. All Gemma 3 models are trained with knowledge distillation.

**Bridge entity (unnamed in the question):** Gemma 2  aliases: ['gemma 2', 'gemma-2', 'gemma2']

**Required facts (accepted phrases):**
- fact 0: Family is Gemma 2 | accept: ['gemma 2', 'gemma-2', 'gemma2'] | chunks: ['bian_2025_arch_scaling::s06::c00']
- fact 1: Knowledge distillation | accept: ['knowledge distillation', 'distillation'] | chunks: ['gemma_2025_gemma3::s02::c01']

### GOLD CHUNK [bian_2025_arch_scaling::s06::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.2 INFERENCE EFFICIENCY

Inspired by the success and widespread adoption of open-weight dense models such as Qwen3 (Yang et al., 2025), LLaMA-3.2 (Dubey et al., 2024), and the Gemma-2 (Team et al., 2024b) family, we construct architectural variants by modifying the configurations of the LLaMA-3.2 and Qwen3 dense models (Figure 12-14 in Appendix F). In addition to hidden size and the mlp-to-attention ratio, we find that group-query attention has a critical impact on inference efficiency, even though it only modestly reduces the number of attention parameters (by shrinking the key and value matrices). To disentangle these effects, we conduct controlled ablations of hidden size, MLP-to-attention ratio, and GQA under the following setups:

- _hidden size dmodel:_ fix _N_ non-embed, _r_ mlp _/_ attn and GQA= 4, vary _d_ model and number of attention heads _n_ head (Figure 3 left).

- _mlp-to-attention ratio rmlp/attn:_ fix _N_ non-embed, _d_ model and GQA= 4, vary _n_ head and intermediate size (Figure 3 right).

- _GQA:_ fix _N_ non-embed, _d_ model and _r_ mlp _/_ attn, vary _n_ head and number of key-value heads (Appendix F).

### GOLD CHUNK [gemma_2025_gemma3::s02::c01]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **1. Introduction**

The pre-training optimization recipe is similar to Gemma 2, with some modifications in the architecture design. We use the same tokenizer as Gemini 2.0, and we also revisit our data mixture to improve the multilingual capabilities of the models, while introducing image understanding. All Gemma 3 models are trained with knowledge distillation (Hinton et al., 2015).

In post-training, we focus our efforts on improving mathematics, reasoning, and chat abilities, as well as integrating the new capabilities of Gemma 3, long-context, and image inputs. We use a novel post-training approach that brings gains across all capabilities, including math, coding, chat, instruction following, and multilingual. The resulting Gemma 3 instruction-tuned models are both powerful and versatile, outperforming their predecessors by a wide margin.

In the following sections, we provide a brief overview of our models, including the architecture and pre- and post-training recipes. We also provide detailed evaluations across a wide variety of quantitative and qualitative benchmarks. We discuss our approach to safe and responsible deployment and outline the broader implications of Gemma 3, its limitations, and advantages.

> 1See Contributions and Acknowledgments section for full author list. Please send correspondence to `gemma-3-report@google.com` . © 2025 Google DeepMind. All rights reserved

Gemma 3 Technical Report

Figure 1 | Example of visual interaction with Gemma 3 27B IT model.

---
## QUESTION chainJ-004  [A / strong_chain]
**Q:** InstructGPT's first step fine-tunes GPT-3 on labeler demonstrations. What is that stage called, roughly how many training prompts did its dataset contain, and why did DeepSeek skip the equivalent stage before RL for R1-Zero?

**Reference answer:** The stage is supervised fine-tuning (SFT). InstructGPT's SFT dataset had about 13k prompts. DeepSeek skipped it because human-defined reasoning patterns may limit model exploration.

**Bridge entity (unnamed in the question):** SFT  aliases: ['supervised fine-tuning']

**Required facts (accepted phrases):**
- fact 0: Stage is SFT | accept: ['sft', 'supervised fine-tuning', 'supervised fine tuning'] | chunks: ['ouyang_2022_instructgpt::s05::c01']
- fact 1: About 13k prompts | accept: ['13k', '13,000'] | chunks: ['ouyang_2022_instructgpt::s05::c01']
- fact 2: Skipped because human reasoning patterns limit exploration | accept: ['limit exploration', 'limit model exploration', 'restrict exploration', 'limit exploration too'] | chunks: ['deepseek_2025_r1::s02::c01']

### GOLD CHUNK [ouyang_2022_instructgpt::s05::c01]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **3 Methods and experimental details** > **3.2 Dataset**

- **User-based:** We had a number of use-cases stated in waitlist applications to the OpenAI API. We asked labelers to come up with prompts corresponding to these use cases.

From these prompts, we produce three different datasets used in our fine-tuning procedure: (1) our SFT dataset, with labeler demonstrations used to train our SFT models, (2) our RM dataset, with labeler rankings of model outputs used to train our RMs, and (3) our PPO dataset, without any human labels, which are used as inputs for RLHF fine-tuning. The SFT dataset contains about 13k training prompts (from the API and labeler-written), the RM dataset has 33k training prompts (from the API and labeler-written), and the PPO dataset has 31k training prompts (only from the API). More details on dataset sizes are provided in Table 6.

To give a sense of the composition of our dataset, in Table 1 we show the distribution of use-case categories for our API prompts (specifically the RM dataset) as labeled by our contractors. Most of the use-cases have are generative, rather than classification or QA. We also show some illustrative prompts (written by researchers to mimic the kinds of prompts submitted to InstructGPT models) in Table 2; more prompts submitted to InstructGPT models are shown in Appendix A.2.1, and prompts submitted to GPT-3 models are shown in Appendix A.2.2. We provide more details about our dataset in Appendix A.

### GOLD CHUNK [deepseek_2025_r1::s02::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

To tackle these issues, we aim to explore the potential of LLMs for developing reasoning abilities through self-evolution in an RL framework, with minimal reliance on human labeling efforts. Specifically, we build upon DeepSeek-V3-Base (DeepSeek-AI, 2024b) and employ Group Relative Policy Optimization (GRPO) (Shao et al., 2024) as our RL framework. The reward signal is solely based on the correctness of final predictions against ground-truth answers, without imposing constraints on the reasoning process itself. Notably, we bypass the conventional supervised fine-tuning (SFT) phase before RL training. This design choice stems from our hypothesis that human-defined reasoning patterns may limit model exploration, whereas unrestricted RL training can better incentivize the emergence of novel reasoning capabilities in LLMs. Through this process, detailed in Section 2, our model (referred to as DeepSeek-R1Zero) naturally developed diverse and sophisticated reasoning behaviors. In solving reasoning problems, the model exhibits a tendency to generate longer responses, incorporating verification, reflection, and the exploration of alternative approaches within each response. Although we do not explicitly teach the model how to reason, it successfully learns improved reasoning strategies through reinforcement learning.

---
## QUESTION chainE-004  [A / strong_chain]
**Q:** In the Gemma 3 report's Chatbot Arena table, an open 671B-total, 37B-activated MoE shares rank 6 with an Elo of 1363. Name that model, and give the batch size of its helpfulness scorer's training.

**Reference answer:** The model is DeepSeek-R1. Its helpful reward model used a batch size of 256.

**Bridge entity (unnamed in the question):** DeepSeek-R1  aliases: ['R1']

**Required facts (accepted phrases):**
- fact 0: Bridge: DeepSeek-R1 | accept: ['deepseek-r1', 'deepseek r1', 'deepseekr1', 'r1 series', 'r1-zero', 'r1'] | chunks: ['gemma_2025_gemma3::s10::c00']
- fact 1: batch size 256 | accept: ['256', '256 samples', '256 entries', 'batch size of 256'] | chunks: ['deepseek_2025_r1::s09::c01']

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

### GOLD CHUNK [deepseek_2025_r1::s09::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1** > **3.1. Model-based Rewards**

**Helpful Reward Model** Regarding helpful reward model training, we first generate preference pairs by prompting DeepSeek-V3 using the arena-hard prompt format, listed in Supplementary B.2, where each pair consists of a user query along with two candidate responses. For each preference pair, we query DeepSeek-V3 four times, randomly assigning the responses as either Response A or Response B to mitigate positional bias. The final preference score is determined by averaging the four independent judgments, retaining only those pairs where the score difference (Δ) exceeds 1 to ensure meaningful distinctions. Additionally, to minimize length-related biases, we ensure that the chosen and rejected responses of the whole dataset have comparable lengths. In total, we curated 66,000 data pairs for training the reward model. The prompts used in this dataset are all non-reasoning questions and are sourced either from publicly available open-source datasets or from users who have explicitly consented to share their data for the purpose of model improvement. The architecture of our reward model is consistent with that of DeepSeek-R1, with the addition of a reward head designed to predict scalar preference scores.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑ℎ𝑒𝑙𝑝𝑓𝑢𝑙 =  𝑅𝑀ℎ𝑒𝑙𝑝𝑓𝑢𝑙 ( 𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐴 ,  𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐵 ) (5)<br><!-- End of picture text -->

The helpful reward models were trained with a batch size of 256, a learning rate of 6e-6, and for a single epoch over the training dataset. The maximum sequence length during training is set to 8192 tokens, whereas no explicit limit is imposed during reward model inference.

---
## QUESTION chainH-004  [A / strong_chain]
**Q:** On the benchmark where ProLong's table shows Llama-3-8B at 66.5, what does DeepSeek's late-2024 flagship report?

**Reference answer:** The benchmark is MMLU; the model (DeepSeek-V3) reports 88.5 on it.

**Bridge entity (unnamed in the question):** MMLU  aliases: ['mmlu', 'massive multitask']

**Required facts (accepted phrases):**
- fact 0: Bridge is MMLU | accept: ['mmlu', 'massive multitask'] | chunks: ['gao_2024_prolong::s08::c00', 'deepseek_2024_v3::s07::c00']
- fact 1: 88.5 | accept: ['88.5', '88.5%'] | chunks: ['deepseek_2024_v3::s07::c00']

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

### GOLD CHUNK [deepseek_2024_v3::s07::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Summary of Core Evaluation Results**

- **Knowledge** : (1) On educational benchmarks such as MMLU, MMLU-Pro, and GPQA, DeepSeek-V3 outperforms all other open-source models, achieving 88.5 on MMLU, 75.9 on MMLU-Pro, and 59.1 on GPQA. Its performance is comparable to leading closed-source models like GPT-4o and Claude-Sonnet-3.5, narrowing the gap between open-source and closed-source models in this domain. (2) For factuality benchmarks, DeepSeek-V3 demonstrates superior performance among open-source models on both SimpleQA and Chinese SimpleQA. While it trails behind GPT-4o and Claude-Sonnet-3.5 in English factual knowledge (SimpleQA), it surpasses these models in Chinese factual knowledge (Chinese SimpleQA), highlighting its strength in Chinese factual knowledge.

- **Code, Math, and Reasoning** : (1) DeepSeek-V3 achieves state-of-the-art performance on math-related benchmarks among all non-long-CoT open-source and closed-source models. Notably, it even outperforms o1-preview on specific benchmarks, such as MATH-500, demonstrating its robust mathematical reasoning capabilities. (2) On coding-related tasks, DeepSeek-V3 emerges as the top-performing model for coding competition benchmarks, such as LiveCodeBench, solidifying its position as the leading model in this domain. For engineering-related tasks, while DeepSeek-V3 performs slightly below Claude-Sonnet-3.5, it still outpaces all other models by a significant margin, demonstrating its competitiveness across diverse technical benchmarks.

---
## QUESTION chainJ-002  [A / strong_chain]
**Q:** Chinchilla's second estimation approach fixes a set of training-compute budgets and varies model size to read the loss minimum from each curve. What is that approach called, and by how many points did DeepSeek's 27B conditional-memory model beat its compute-matched MoE baseline on BBH?

**Reference answer:** It is the IsoFLOP profiles approach. Engram-27B was compared to an iso-parameter, iso-FLOPs MoE-27B baseline and gained +5.0 on BBH.

**Bridge entity (unnamed in the question):** IsoFLOP  aliases: ['isoflops', 'iso-flops', 'IsoFLOP profiles']

**Required facts (accepted phrases):**
- fact 0: Approach is IsoFLOP profiles | accept: ['isoflop', 'isoflops', 'iso-flop'] | chunks: ['hoffmann_2022_chinchilla::s05::c00']
- fact 1: BBH gain +5.0 | accept: ['5.0', '5 points'] | chunks: ['deepseek_2026_engram::s02::c03']

### GOLD CHUNK [hoffmann_2022_chinchilla::s05::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **3. Estimating the optimal parameter/training tokens allocation** > **3.2. Approach 2: IsoFLOP profiles**

In our second approach we vary the model size<sup>5</sup> for a fixed set of 9 different training FLOP counts<sup>6</sup> (ranging from 6 × 10<sup>18</sup> to 3 × 10<sup>21</sup> FLOPs), and consider the final training loss for each point<sup>7</sup> . in contrast with Approach 1 that considered points ( _𝑁, 𝐷, 𝐿_ ) along the entire training runs. This allows us to directly answer the question: For a given FLOP budget, what is the optimal parameter count?

> 4Note that all selected points are within the last 15% of training. This suggests that when training a model over _𝐷_ tokens, we should pick a cosine cycle length that decays 10× over approximately _𝐷_ tokens—see further details in Appendix B.

> 5In approach 2, model size varies up to 16B as opposed to approach 1 where we only used models up to 10B.

> 6The number of training tokens is determined by the model size and training FLOPs.

> 7We set the cosine schedule length to match the number of tokens, which is optimal according to the analysis presented in Appendix B.

5

<!-- Start of picture text -->
10T<br>3.2 1T<br>1.4T<br>3.0 1T<br>100B 63B<br>2.8 6e18<br>100B<br>1e19 10B<br>2.6 3e19<br>6e19 10B<br>2.4 1e20 1B<br>3e20<br>6e20 1B<br>2.2 1e21 100M<br>3e21<br>2.0 100M<br>100M 300M 1B 3B 6B 30B 10 17 10 19 10 21 10 23 10 25 10 17 10 19 10 21 10 23 10 25<br>Parameters FLOPs FLOPs<br>Tokens<br>Training Loss Parameters<br><!-- End of picture text -->

### GOLD CHUNK [deepseek_2026_engram::s02::c03]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **1. Introduction**

To quantify the synergy between these two primitives, we formulate the _Sparsity Allocation_ problem: given a fixed total parameter budget, how should capacity be distributed between MoE experts and Engram memory? Our experiments uncover a distinct U-shaped scaling law, revealing that even simple lookup mechanisms, when treated as a first-class modeling primitive, act as essential complements to neural computation. Guided by this allocation law, we scale Engram to a 27B-parameter model. Compared to a strictly iso-parameter and isoFLOPs MoE-27B baseline, Engram-27B achieves superior efficiency across diverse domains. Crucially, the gains are not limited to knowledge-intensive tasks (e.g., MMLU: +3.4; CMMLU: +4.0; MMLU-Pro: +1.8), where memory capacity is intuitively beneficial; we observe even more significant improvements in general reasoning (e.g., BBH: +5.0; ARC-Challenge: +3.7; DROP: +3.3) and code/math domains (e.g., HumanEval: +3.0; MATH: +2.4; GSM8K: +2.2).

Mechanistic analysis via LogitLens (nostalgebraist, 2020) and CKA (Hendrycks et al., 2021a) reveals the source of these gains: Engram relieves the backbone from reconstructing static knowledge in early layers, thereby increasing effective depth available for complex reasoning. Furthermore, by delegating local dependencies to lookups, Engram frees up attention capacity to focus on global context, enabling exceptional performance in long-context scenarios—substantially outperforming baselines on LongPPL (Fang et al.) and RULER (Hsieh et al.) (e.g., Multi-Query NIAH: 97.0 vs. 84.2; Variable Tracking: 89.0 vs. 77.0).

Finally, we establish infrastructure-aware efficiency as a first-class principle. Unlike MoE’s dynamic routing, Engram employs deterministic IDs to enable runtime prefetching, overlapping

2

---
## QUESTION chainF-005  [A / strong_chain]
**Q:** DeepSeek-V3 still adopts a latent attention design that was thoroughly validated in an earlier model. In that earlier model, which positional-encoding component had to be handled separately from the compressed keys, and what did the incompatibility prevent?

**Reference answer:** In DeepSeek-V2, rotary embedding is position-sensitive, so a RoPE matrix would sit between the key up-projection and the query projection and block the up-projection from being absorbed, forcing recomputation of all prefix keys. The fix was a decoupled RoPE strategy with extra queries and a shared key that carry the positional information.

**Bridge entity (unnamed in the question):** DeepSeek-V2  aliases: ['deepseek v2', 'deepseekv2', 'deepseek-v2']

**Required facts (accepted phrases):**
- fact 0: Predecessor is DeepSeek-V2 | accept: ['deepseek-v2', 'deepseek v2'] | chunks: ['deepseek_2024_v3::s03::c01']
- fact 1: Decoupled RoPE strategy with a separate shared key | accept: ['decoupled rope', 'decoupled'] | chunks: ['deepseek_2024_v2::s08::c00']
- fact 2: Up-projection cannot be absorbed / keys must be recomputed | accept: ['absorbed', 'absorb', 'recompute'] | chunks: ['deepseek_2024_v2::s08::c00']

### GOLD CHUNK [deepseek_2024_v3::s03::c01]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

With a forward-looking perspective, we consistently strive for strong model performance and economical costs. Therefore, in terms of architecture, DeepSeek-V3 still adopts Multi-head Latent Attention (MLA) (DeepSeek-AI, 2024c) for efficient inference and DeepSeekMoE (Dai et al., 2024) for cost-effective training. These two architectures have been validated in DeepSeekV2 (DeepSeek-AI, 2024c), demonstrating their capability to maintain robust model performance while achieving efficient training and inference. Beyond the basic architecture, we implement two additional strategies to further enhance the model capabilities. Firstly, DeepSeek-V3 pioneers an auxiliary-loss-free strategy (Wang et al., 2024a) for load balancing, with the aim of minimizing the adverse impact on model performance that arises from the effort to encourage load balancing. Secondly, DeepSeek-V3 employs a multi-token prediction training objective, which we have observed to enhance the overall performance on evaluation benchmarks.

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
## QUESTION chainF-006  [A / strong_chain]
**Q:** DeepSeek-V3 says its attention and MoE designs were thoroughly validated in an earlier model. For that earlier model, what exactly must be cached per token and layer at inference, counting both the compressed part and the part that carries position?

**Reference answer:** DeepSeek-V2 caches only the compressed KV latent vector plus the decoupled shared key that carries RoPE, so the cache has (d_c + d_h^R) elements per layer per token.

**Bridge entity (unnamed in the question):** DeepSeek-V2  aliases: ['deepseek v2', 'deepseekv2', 'deepseek-v2']

**Required facts (accepted phrases):**
- fact 0: Earlier model is DeepSeek-V2 | accept: ['deepseek-v2', 'deepseek v2'] | chunks: ['deepseek_2024_v3::s01::c00']
- fact 1: Compressed latent vector is cached | accept: ['latent vector', 'compressed latent'] | chunks: ['deepseek_2024_v2::s07::c00']
- fact 2: Decoupled shared key is also cached | accept: ['decoupled key', 'shared key', 'rope key'] | chunks: ['deepseek_2024_v2::s08::c01']

### GOLD CHUNK [deepseek_2024_v3::s01::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2. Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance. We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities. Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models. Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training. In addition, its training process is remarkably stable. Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V3` .

<!-- Start of picture text -->
DeepSeek-V3 DeepSeek-V2.5 Qwen2.5-72B-Inst Llama-3.1-405B-Inst GPT-4o-0513 Claude-3.5-Sonnet-1022<br>100<br>90.2<br>80 75.9 78.0 80.0 78.3<br>71.673.372.6 74.7 73.874.6<br>66.2 65.0<br>60 59.1<br>49.051.149.9 51.6 50.8<br>42.0<br>40 41.3 39.2 38.8<br>35.6<br>23.323.3 24.825.323.6 22.623.824.5<br>20 20.3<br>16.7 16.0<br>9.3<br>0<br>MMLU-Pro GPQA-Diamond MATH 500 AIME 2024 Codeforces SWE-bench Verified<br>(EM) (Pass@1) (EM) (Pass@1) (Percentile) (Resolved)<br>Accuracy / Percentile (%)<br><!-- End of picture text -->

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

### GOLD CHUNK [deepseek_2024_v2::s08::c01]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **_2.1.3. Decoupled Rotary Position Embedding_**

<!-- Start of picture text -->
u 𝑡 =  𝑊 𝑂 [ o 𝑡 ,1;  o 𝑡 ,2; ...;  o 𝑡 , 𝑛ℎ ], (19)<br><!-- End of picture text -->

where _𝑊_<sup>_𝑄𝑅_</sup> ∈ **R**<sup>_𝑑_</sup> _ℎ_<sup>_𝑅𝑛ℎ_×</sup><sup>_𝑑_</sup> _𝑐_<sup>′</sup> and _𝑊_<sup>_𝐾𝑅_</sup> ∈ **R**<sup>_𝑑_</sup> _ℎ_<sup>_𝑅_×</sup><sup>_𝑑_</sup> are matrices to produce the decouples queries and key, respectively; RoPE(·) denotes the operation that applies RoPE matrices; and [·; ·] denotes the concatenation operation. During inference, the decoupled key should also be cached. Therefore, DeepSeek-V2 requires a total KV cache containing ( _𝑑𝑐_ + _𝑑ℎ_<sup>_𝑅_)</sup><sup>_𝑙_elements.</sup>

In order to demonstrate the complete computation process of MLA, we also organize and provide its full formulas in Appendix C.

---
## QUESTION chainI-020  [A / strong_chain]
**Q:** Engram's default backbone widens the residual stream into M parallel branches governed by learnable connection weights. In an ablation of that scheme's three learnable mappings, what absolute loss gap does enabling only the residual-mixing mapping give, and what with all three?

**Reference answer:** Residual mapping alone gives -0.022; all three mappings give -0.027.

**Bridge entity (unnamed in the question):** Hyper-Connections  aliases: ['HC']

**Required facts (accepted phrases):**
- fact 0: Scheme is Hyper-Connections | accept: ['hyper-connections', 'hc'] | chunks: ['deepseek_2026_engram::s06::c01']
- fact 1: Residual mapping alone gap | accept: ['0.022', '-0.022', 'minus 0.022'] | chunks: ['deepseek_2025_mhc::s07::c02']
- fact 2: All three mappings gap | accept: ['0.027', '-0.027', 'minus 0.027'] | chunks: ['deepseek_2025_mhc::s07::c02']

### GOLD CHUNK [deepseek_2026_engram::s06::c01]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.4. Integration with Multi-branch Architecture**

The retrieved memory is then modulated by these independent gates applied to the shared value vector: **u** _𝑡_<sup>(</sup><sup>_𝑚_)</sup> = _𝛼𝑡_<sup>(</sup><sup>_𝑚_)</sup> · ( **W** _𝑉_ **e** _𝑡_ ). This design allows the linear projections (one **W** _𝑉_ and _𝑀_ distinct **W** _𝐾_<sup>(</sup><sup>_𝑚_)</sup> ) to be fused into a single dense FP8 matrix multiplication, maximizing the compute utilization of modern GPUs. Unless otherwise stated, all experiments utilize this integration with Manifold-Constrained Hyper-Connections ( _𝑀_ = 4) (Xie et al., 2025).

### GOLD CHUNK [deepseek_2025_mhc::s07::c02]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **3. Preliminary**

Table 1 | **Ablation Study of HC Components.** When a specific mapping (H _𝑙_<sup>pre</sup> , H _𝑙_<sup>post</sup> , or H _𝑙_<sup>res</sup> ) is disabled, we employ a fixed mapping to maintain dimensional consistency: uniform weights of 1/ _𝑛_ for H _𝑙_<sup>pre</sup> , uniform weights of ones for H _𝑙_<sup>post</sup> , and the identity matrix for H _𝑙_<sup>res</sup> .

|H<sup>res</sup><br>_𝑙_|H<sup>pre</sup><br>_𝑙_|H<sup>post</sup><br>_𝑙_|Absolute Loss Gap|
|---|---|---|---|
||||0.0|
|✓|||−0.022|
|✓|✓||−0.025|
|✓|✓|✓|−0.027|

---
## QUESTION chainF-014  [A / strong_chain]
**Q:** DeepSeek-V3 says its designs were thoroughly validated in an earlier model. By what multiple did that earlier model improve token-generation speed over its dense 67B predecessor?

**Reference answer:** The earlier model is DeepSeek-V2, which boosts maximum generation throughput to 5.76 times that of DeepSeek 67B.

**Bridge entity (unnamed in the question):** DeepSeek-V2  aliases: ['deepseek v2', 'deepseekv2', 'deepseek-v2']

**Required facts (accepted phrases):**
- fact 0: Earlier model is DeepSeek-V2 | accept: ['deepseek-v2', 'deepseek v2', 'deepseekv2'] | chunks: ['deepseek_2024_v3::s01::c00']
- fact 1: 5.76 times throughput | accept: ['5.76', '5.76x', '5.76 times'] | chunks: ['deepseek_2024_v2::s01::c00']

### GOLD CHUNK [deepseek_2024_v3::s01::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2. Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance. We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities. Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models. Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training. In addition, its training process is remarkably stable. Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V3` .

<!-- Start of picture text -->
DeepSeek-V3 DeepSeek-V2.5 Qwen2.5-72B-Inst Llama-3.1-405B-Inst GPT-4o-0513 Claude-3.5-Sonnet-1022<br>100<br>90.2<br>80 75.9 78.0 80.0 78.3<br>71.673.372.6 74.7 73.874.6<br>66.2 65.0<br>60 59.1<br>49.051.149.9 51.6 50.8<br>42.0<br>40 41.3 39.2 38.8<br>35.6<br>23.323.3 24.825.323.6 22.623.824.5<br>20 20.3<br>16.7 16.0<br>9.3<br>0<br>MMLU-Pro GPQA-Diamond MATH 500 AIME 2024 Codeforces SWE-bench Verified<br>(EM) (Pass@1) (EM) (Pass@1) (Percentile) (Resolved)<br>Accuracy / Percentile (%)<br><!-- End of picture text -->

### GOLD CHUNK [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .
