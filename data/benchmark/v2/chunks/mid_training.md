# Pillar: mid_training

## [gao_2024_prolong::s00::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: Abstract & Introduction

How to Train Long-Context Language Models (Effectively)

## [gao_2024_prolong::s01::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)**

**Tianyu Gao**<sup>_∗_</sup> **Alexander Wettig**<sup>_∗_</sup> **Howard Yen Danqi Chen** Princeton Language and Intelligence, Princeton University _{_ tianyug,awettig,hyen,danqic _}_ @cs.princeton.edu

## [gao_2024_prolong::s02::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **Abstract**

We study continued training and supervised fine-tuning (SFT) of a language model (LM) to make effective use of long-context information. We first establish a reliable evaluation protocol to guide model development— instead of perplexity or simple needle-in-a-haystack (NIAH) tests, we use a broad set of long-context downstream tasks, and we evaluate models after SFT as this better reveals long-context abilities. Supported by our robust evaluations, we run thorough experiments to decide the data mix for continued pre-training, the instruction tuning dataset, and many other design choices such as position extrapolation. We find that (1) code repositories and books are excellent sources of long data, but it is crucial to combine them with high-quality short-context data; (2) training with a sequence length beyond the evaluation length boosts long-context performance; (3) for SFT, using only short instruction datasets yields strong performance on long-context tasks. Our final model, **ProLong-8B** , which is initialized from Llama-3 and trained on 40B tokens, demonstrates state-of-the-art longcontext performance among similarly sized models at a length of 128K. ProLong outperforms Llama-3.1-8B-Instruct on the majority of long-context tasks despite using only 5% as many tokens during long-context training. Additionally, ProLong can effectively process up to 512K tokens, one of the longest context windows of publicly available LMs.<sup>1</sup>

## [gao_2024_prolong::s03::c00]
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

## [gao_2024_prolong::s04::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **1 Introduction**

The ability of language models (LMs) to process extremely long inputs (for example, 128K tokens) has enabled new applications, such as book summarization or learning new tasks on the fly from many examples. However, adapting LMs to process long contexts is challenging from an infrastructure and data perspective, and many design decisions are not well understood by open-source practitioners.

While many works have focused on extending the context length of pre-trained LMs with minimal training (Chen et al., 2023; Peng et al., 2024, _inter alia_ ), the above methods fail to solve even the simple needle-in-a-haystack (NIAH; Kamradt, 2024) task and it is necessary to continue LLM training on billions of tokens of long documents to learn this task robustly. Frontier open-source models, such as Llama-3.1 (Dubey et al., 2024) and Jamba (Lenz et al., 2024), also employ a long-context continued training stage, followed by supervised finetuning (SFT) on instruction data. We adopt the same setting and study continued training and SFT of a pre-trained LM for effective long-context use.

## [gao_2024_prolong::s04::c01]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **1 Introduction**

We first establish a reliable evaluation protocol to provide a meaningful signal for model development. Most existing works rely on either perplexity or NIAH for ablating training recipes. We demonstrate that neither is robust for guiding the development and opt for a broad range of downstream applications, such as retrieval-augmented generation (RAG), long-document summarization, and many-shot in-context learning (ICL). Importantly, we also conduct our evaluations after performing SFT, even for all our ablation runs on continued pre-training. We observe that, on some long-context tasks, performance gains only emerge after SFT, which means that best design choices can differ before and after SFT. We also check if the base model’s short-context performance is preserved.

Guided by our evaluation protocol, we run comprehensive experiments with Llama-38B (8K original context window; Dubey et al., 2024) to study each component of long-context continued training, including data mixture, data and length scaling, supervised fine-tuning, and many other design choices such as cross-document attention masking and position extrapolation. Many of our findings are surprising or contradictory to existing claims, for example, (1) training only on long data hurts long-context performance, (2) training on longer sequences than the evaluation length helps, and (3) SFT on only short instruction data is sufficient for good long-context performance. We outline our main takeaways and the structure of the paper in the takeaway box at the beginning of this section.

## [gao_2024_prolong::s04::c02]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **1 Introduction**

Our final model, **ProLong** , achieves the best performance at a 128K context length among 10B-parameter models, while taking only 5% of the data budget compared to Llama-3.1’s long-context training (Dubey et al., 2024). ProLong has a maximum context length of 512K tokens, making it one of the longest-context LMs available.<sup>2</sup>

## [gao_2024_prolong::s05::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations**

A pre-requisite for training a strong LM is having a robust evaluation suite that can guide model development while tracking its utility in real-world applications. While synthetic benchmarks like needle-in-a-haystack (NIAH; Kamradt, 2024) and RULER (Hsieh et al., 2024) have gained much popularity due to their simplicity and controllability, we are interested in a wider range of tasks that reflect practical usage, such as the ability to reason over the whole document. In the following, we describe our evaluation protocols and showcase why they are critical to our model development.

## [gao_2024_prolong::s06::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations** > **2.1 Evaluating on diverse and realistic tasks**

We first make the decision to use HELMET (Yen et al., 2025) as our evaluation suite, as it is one of the most comprehensive long-context benchmarks. For fast iteration, we only use a subset of HELMET tasks for model development:

> 2Throughout the paper, we use binary prefixes K= 210, M=220, and B=230.

2

How to Train Long-Context Language Models (Effectively)

- **Recall** : Given a JSON file with random key-values pairs, retrieve the value for a key.

- • **RAG** : Answer a question given retrieved Wikipedia documents ( _NQ_ , _HotPotQA_ , _PopQA_ ). • **Re-ranking** : Produce top-10 rankings from a shuffled list of documents ( _MSMARCO_ ).

- **ICL** : Learn classification tasks from many in-context examples, where the #classes ranges from 6 to 151; average of 5 datasets ( _TREC coarse/fine_ , _NLU_ , _Banking77_ , _Clinc-150_ ).

- **QA** : Answer a question given a full-length book ( _NarrativeQA)._

- **Summarization** : Summarize long legal documents ( _Multi-LexSum_ ).

Overall, these diverse tasks reflect a range of long-context abilities including recall, reasoning, learning from context, and robustness to noisy inputs. Yen et al. (2025) also show that HELMET produces model performance trends that are more consistent with human perceptions unlike other long-context benchmarks. We evaluate the final model’s generalization using the remaining HELMET tasks, which were not involved in its development, and also report the final performance on other long-context benchmarks such as RULER (Hsieh et al., 2024) and ∞Bench (Zhang et al., 2024a) in §B.8.

## [gao_2024_prolong::s06::c01]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations** > **2.1 Evaluating on diverse and realistic tasks**

We showcase the importance of a robust evaluation suite in Table 1. As a predecessor of our work, Fu et al. (2024) only consider needle-in-ahaystack (NIAH) and perplexity during model development; evaluations on 3 tasks from HELMET reveal major short-comings of their models despite perfect NIAH scores. We also see how NIAH and even the HELMET recall task become saturated for strong models (Llama-3.1-8B vs. 70B) while other task categories continue to detect differences in their long-context abilities.

Table 1: HELMET offers a more holistic long-context evaluation. We reproduce Fu et al. (2024) on Llama-3-8B with SFT. We report the instruct Llama versions.

|||H|ELM|ET|
|---|---|---|---|---|
|Models|NIAH|Recall|RAG|Re-rank|
|Fu et al.(2024)|100|95.8|52.1|23.1|
|Llama-3.1-8B|100|99.4|56.3|37.0|
|Llama-3.1-70B|100|100|62.1|49.2|

We offer more details about the HELMET evaluation, including its careful choice of metrics, in §A.1. If not otherwise specified, we average the performance for each category over all datasets and over evaluation lengths of 32K and 64K; for the final long-context score, we macro-average all categories.

## [gao_2024_prolong::s06::c02]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations** > **2.1 Evaluating on diverse and realistic tasks**

**Why not perplexity?** Besides synthetic recall tasks, many previous works rely on perplexity (PPL) for evaluating long-context extensions of LMs (Chen et al., 2023; Fu et al., 2024; Lu et al., 2024), which is commonly measured on the PG19 books dataset (Rae et al., 2020). We use the ablation experiment from §3.2 to showcase why perplexity is not an indicative metric for developing long-context models. The experiment studies how the ratio of long documents affects the performance. We report both our evaluation and the perplexity measured on the last 32K tokens of 64K-length documents from PG19. As shown in Figure 1, while using more long data continues to improve PPL, it is clear that using 100% long data significantly hurts downstream long-context performance.

<!-- Start of picture text -->
PPL on PG19↓ Long Task Avg.↑<br>8.2 56<br>7.5 48<br>20 40 60 80100 20 40 60 80100<br>Long-Context Data (%)<br><!-- End of picture text -->

Figure 1: Making design decisions based on perplexity (PPL) is not optimal for longcontext downstream tasks.

## [gao_2024_prolong::s07::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations** > **2.2 Evaluating after supervised fine-tuning**

Supervised fine-tuning (SFT; Ouyang et al., 2022) is an additional training stage that finetunes the model on a small amount of natural-language instructions and corresponding responses; it enables a base LM to address user queries in a chat format and has become a standard step for producing frontier LMs. Here, we consider the difference between evaluating a model _before_ or _after_ SFT.

In preliminary experiments, we continue training Llama-3-8B-Base on 5B-token subsets from the data mix by Fu et al. (2024). The mix is based on SlimPajama (Soboleva et al., 2023) and upsamples long documents to constitute roughly 70% of tokens, while retaining the

3

How to Train Long-Context Language Models (Effectively)

original domain proportions. Then we conduct SFT on several intermediate checkpoints with UltraChat (Ding et al., 2023).

We show the benchmarking results before and after SFT in Figure 2. Long-context evaluation shows clearer signals when it is conducted after SFT: (1) SFT shows that the model continues to improve with more training tokens on RAG and re-ranking, while the improvement is less clear or does not exist when evaluated before SFT. (2) SFT enables evaluation on realistic applications like QA and summarization, which require instruction following and would otherwise fail completely. We also note that the variance from two random training runs is not substantially higher after the additional SFT phase. Therefore, unless otherwise specified, we report the long-context performance _after_ SFT.

<!-- Start of picture text -->
Before SFT After SFT<br>RAG Re-rank<br>53 26<br>45 15<br>1 2 3 4 5 1 2 3 4 5<br>#Training Tokens (B)<br><!-- End of picture text -->

## [gao_2024_prolong::s07::c01]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations** > **2.2 Evaluating after supervised fine-tuning**

Figure 2: Some long-context improvements are only observed when evaluating after SFT. We report the mean and std over two training runs.

We dive deeper into supervised fine-tuning in §5 and explore different training datasets, as well as the use of synthetic long instruction data. However, we find that simply fine-tuning on UltraChat remains a surprisingly competitive choice.

## [gao_2024_prolong::s08::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **2 Guiding Model Development With Meaningful Evaluations** > **2.3 Checking that short-context performance is preserved**

Long-context abilities should not come at the expense of short-context performance, particularly since short-context evaluations cover a wider range of capabilities, e.g., world knowledge, commonsense, and mathematical reasoning. However, short-context evaluation has largely been neglected by previous long-context research. We report on 5 tasks from the the Open LLM Leaderboard (Beeching et al., 2023): HellaSwag (Zellers et al., 2019), MMLU (Hendrycks et al., 2021), ARC-challenge (Clark et al., 2018), WinoGrande (Sakaguchi et al., 2021), and GSM8K (Cobbe et al., 2021). We evaluate short-context performance _before_ SFT, since this allows for a direct comparison to the base model which was used as initialization for the long-context training.

**Previous techniques deteriorate short-context performance.** We show in Table 2 that both trainingfree position extrapolation, as well as fine-tuning with an existing long data mixture (Fu et al., 2024) do not preserve the strong performance of Llama-3-8B on standard short-context tasks. This motivates us to find data sources which retain the initial model’s strong short-context performance.

Table 2: Applying position extrapolation (PE) to Llama-3-8B by changing the RoPE frequency base (§B.1) or fine-tuning it on a long-context SlimPajama mixture (Fu et al., 2024; Soboleva et al., 2023) deteriorates the performance of this top-shelf pre-trained LM on short-context tasks.

||HSwag|MMLU|ARC-c|WG|GSM8K|
|---|---|---|---|---|---|
|_Llama-3-8B_|82.1|66.5|59.4|77.1|44.7|
|+ PE|81.5|64.7|58.1|75.5|40.1|
|+ SlimPajama|81.0|63.1|57.8|75.1|40.6|

## [gao_2024_prolong::s09::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **3 Long-Context Data Curation**

The quality and composition of training data has been found to be the most important factor for LM pre-training (Penedo et al., 2023; Wettig et al., 2024; Li et al., 2024a) and is therefore a primary focus of our study. To make data decisions, we perform ablation experiments: we continue to train Llama-3-8B-Base for 5B tokens with a maximum length of 64K tokens and evaluate according to §2. See §A.4 for more details of our ablation setting.

We aim to boost the long-context task performance while preserving the short-context performance of the original model. Starting from the intuition that the data should be a mixture of long and short documents, we study these choices separately. In our ablations,

4

How to Train Long-Context Language Models (Effectively)

the long data is comprised of single-document chunks of 64K tokens, whereas for the short data, we construct batches by packing documents until we reach 64K tokens per sequence.

## [gao_2024_prolong::s10::c00]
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

## [gao_2024_prolong::s10::c01]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **3 Long-Context Data Curation** > **3.1 Code repositories and books are good sources of long-context data**

|Long Data (60%)|||Long-<br>|Conte<br>|xt<br>|||Short-Context<br>|
|---|---|---|---|---|---|---|---|---|
||Recall|RAG|Re-rank|ICL|QA|Summ.|Avg.|Avg.|
|CommonCrawl|84.1|53.3|28.1|67.5|**35.2**|37.0|50.9|66.5|
|ArXiv|90.3|51.8|28.0|68.0|33.7|36.7|51.4|67.5|
|Books|94.9|**53.9**|**30.7**|**72.2**|33.2|**37.7**|53.8|65.5|
|Code Repos|**99.2**|**53.8**|29.0|61.2|34.7|36.2|52.3|65.9|
|Books/Repos/ArXiv 1:1:1|98.3|53.9|29.4|66.9|35.5|35.5|53.3|66.9|
|<br>Books/Repos 1:1|96.0|54.9|29.4|73.9|35.7|37.9|**54.6**|65.5|

## [gao_2024_prolong::s11::c00]
Paper: How to Train Long-Context Language Models (Effectively) (ProLong) (2024) | Section: **How to Train Long-Context Language Models (Effectively)** > **3 Long-Context Data Curation** > **3.2 Training only on long data hurts long-context performance**

The ratio between short/long data is another crucial factor for downstream performance. Prior work either trains only on long data (Peng et al., 2024) or adds some short training data (Yen et al., 2024; Fu et al., 2024). However, we are the first to systematically study the impact of short/long ratio.

Figure 3 shows that short task performance monotonically decreases as the long data increases. The trends for long-context vary by tasks and are further complicated by SFT: On tasks like recall and RAG, the performance before SFT prefers high proportions of long data, while the performance after SFT drastically deteriorates with more long data. We hypothesize that specializing the model only on long data makes it a poor initialization for generic SFT—highlighting the importance of evaluating checkpoints after SFT (§2.2). While some long-context tasks benefit from more long data consistently (ICL) or show no clear pattern (re-ranking), the best average performance is achieved at 60% long data and 40% short data, which we adopt for our final ProLong model.

5

How to Train Long-Context Language Models (Effectively)

<!-- Start of picture text -->
Before SFT After SFT<br>Recall RAG Re-rank ICL Long Task Avg. Short Task Avg.<br>100 57 32 84 56 68<br>Llama-3-8B<br>80 42 20 69 48 62<br>20 40 60 80 100 20 40 60 80 100 20 40 60 80 100 20 40 60 80 100 20 40 60 80 100 20 40 60 80 100<br>Long-Context Data (%)<br>Scores (%)<br><!-- End of picture text -->

Figure 3: Impact of short/long data ratio. All models are trained on books/repos long data and our ShortMix for 5B tokens. More long data initially improves long-context performance, but then becomes impairing. More long data also consistently degrades the short-context performance.

## [peng_2023_yarn::s00::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS

**Bowen Peng**<sup>**†**1</sup> **Jeffrey Quesnelle**<sup>**†**1</sup> **Honglu Fan**<sup>23</sup> **Enrico Shippole** 1Nous Research 2EleutherAI 3University of Geneva

ABSTRACT

Rotary Position Embeddings (RoPE) have been shown to effectively encode positional information in transformer-based language models. However, these models fail to generalize past the sequence length they were trained on. We present YaRN (Yet another RoPE extensioN method), a compute-efficient method to extend the context window of such models, requiring 10x less tokens and 2.5x less training steps than previous methods. Using YaRN, we show that LLaMA models can effectively utilize and extrapolate to context lengths much longer than their original pre-training would allow, while also surpassing previous the state-of-the-art at context window extension. In addition, we demonstrate that YaRN exhibits the capability to extrapolate beyond the limited context of a fine-tuning dataset. Code is available at https://github.com/jquesnelle/yarn.

## [peng_2023_yarn::s01::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 1 INTRODUCTION

Transformer-based Large Language Models(Vaswani et al., 2017) (LLMs) have become the nearubiquitous choice for many natural language processing (NLP) tasks where long-range abilities such as _in-context learning_ (ICL) has been crucial.

In performing the NLP tasks, the maximal length of the sequences (the _context window_ ) determined by its training processes has been one of the major limits of a pretrained LLM. Being able to dynamically extend the context window via a small amount of fine-tuning (or without fine-tuning) has become more and more desirable. To this end, the position encodings of transformers are the center of the discussions.

The original Transformer architecture used an absolute sinusoidal position encoding, which was later improved to a learnable absolute position encoding (Gehring et al., 2017). Since then, relative positional encoding schemes (Shaw et al., 2018) have further increased the performance of Transformers. Currently, the most popular relative positional encodings are _T5 Relative Bias_ (Roberts et al., 2019), _RoPE_ (Su et al., 2022), _XPos_ (Sun et al., 2022), and _ALiBi_ (Press et al., 2022).

One reoccurring limitation with positional encodings is the inability to generalize past the context window seen during training. While some methods such as ALiBi are able to do limited generalization, none are able to generalize to sequences significantly longer than their pre-trained length (Kazemnejad et al., 2023).

## [peng_2023_yarn::s01::c01]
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

## [peng_2023_yarn::s01::c02]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 1 INTRODUCTION

YaRN reaches state-of-the-art performances in context window extensions after fine-tuning on less than _∼_ 0.1% of the original pre-training data. In the meantime, by combining with the inference-time technique called Dynamic Scaling, the Dynamic-YaRN allows for more than 2x context window extension without any fine-tuning.

## [peng_2023_yarn::s02::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 2 BACKGROUND AND RELATED WORK > 2.1 ROTARY POSITION EMBEDDINGS

The basis of our work is the Rotary Position Embedding (RoPE) introduced in (Su et al., 2022). We work on a hidden layer where the set of hidden neurons are denoted by _D_ . Given a sequence of vectors **_x_** 1 _, · · · ,_ **_x_** _L ∈_ R<sup>_|D|_</sup> , following the notation of (Su et al., 2022), the attention layer first converts the vectors into the query vectors and the key vectors:

<!-- Start of picture text -->
q m =  fq ( x m, m )  ∈ R |D| , k n =  fk ( x n, n )  ∈ R |D| . (1)<br><!-- End of picture text -->

Next, the attention weights are calculated as

<!-- Start of picture text -->
m k n<br>softmax( q T ) , (2)<br>� |D|<br><!-- End of picture text -->

where **_q_** _m,_ **_k_** _n_ are considered as column vectors so that **_q_** _m_<sup>_T_</sup><sup>**_k_**</sup><sup>_n_is simply the Euclidean inner product.</sup> In RoPE, we first assume that _|D|_ is even and identify the embedding space and the hidden states as complex vector spaces:

<!-- Start of picture text -->
R |D| ∼ = C |D|/ 2<br><!-- End of picture text -->

where the inner product **_q_**<sup>_T_</sup> **_k_** becomes the real part of the standard Hermitian inner product Re( **_q_**<sup>_∗_</sup> **_k_** ). More specifically, the isomorphisms interleave the real part and the complex part

<!-- Start of picture text -->
�( x m )1 , · · · ,  ( x m ) |D| � �→ �( x m )1 +  i ( x m )2 , · · · ,  (( x m ) |D|− 1 +  i ( x m ) |D| )� , (3)<br>�( q m )1 , · · · ,  ( q m ) |D| � �→ �( q m )1 +  i ( q m )2 , · · · ,  (( q m ) |D|− 1 +  i ( q m ) |D| )� . (4)<br><!-- End of picture text -->

To convert embeddings **_x_** _m,_ **_x_** _n_ into query and key vectors, we are first given R-linear operators

<!-- Start of picture text -->
W q,  W k : R |D| → R |D| .<br><!-- End of picture text -->

2

## [peng_2023_yarn::s02::c01]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 2 BACKGROUND AND RELATED WORK > 2.1 ROTARY POSITION EMBEDDINGS

Let **_θ_** = diag( _θ_ 1 _, · · · , θ|D|/_ 2). In complex coordinates, we define

<!-- Start of picture text -->
f W  ( x m, m,  θ ) =  e im θ W x m, (5)<br><!-- End of picture text -->

for any linear operator **_W_** . The functions _fq, fk_ in RoPE are given by

<!-- Start of picture text -->
fq =  f W q , fk =  f W k . (6)<br><!-- End of picture text -->

where _θd_ = _b_<sup>_−_2</sup><sup>_d/|D|_</sup> and _b_ = 10000. This way, RoPE associates each (complex-valued) hidden neuron with a separate frequency _θd_ . The benefit of doing so is that the dot product between the query vector and the key vector only depends on the relative distance _m − n_ .

In later discussions, a context length interpolation usually aims to modify the equation Eq. 5. To set up a uniform convention for these discussions, note that a modification _f_ **_W_**<sup>_′_can take the following</sup> form:

<!-- Start of picture text -->
f W ′ ( x m, m,  θ ) =  f W ( x m, g ( m ) ,  h ( θ )) , (7)<br><!-- End of picture text -->

where _g_ ( _m_ ) is a map between real numbers and **_h_** ( **_θ_** ) acts on the entries of the diagonal matrix **_θ_** uniformly by diag( _h_ ( _θ_ 1) _, · · · , h_ ( _θ|D|/_ 2)) according to a function _h_ . _g_ and _h_ are method-dependent functions.

In the subsequent sections, when we introduce a new interpolation method of the form Eq. 7, we only specify the functions _g_ ( _m_ ) and _h_ ( _θd_ ).

## [peng_2023_yarn::s03::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 2 BACKGROUND AND RELATED WORK > 2.2 ADDITIONAL NOTATIONS

Given the pretrained maximal context length _L_ , our goal is to extend it to _L_<sup>_′_</sup> _> L_ either with or without finetuning. We introduce the notion of _scale factor s_ defined by _s_ =<sup>_<u>L</u>_</sup> _L_<sup>_′_.</sup>

For the convenience of some discussions, we also introduce _wavelength λd_ associated with the _d_ -th hidden dimension of RoPE as follows:

<!-- Start of picture text -->
2 d<br>λd = 2 π = 2 πb |D| . (8)<br>θd<br><!-- End of picture text -->

The wavelength describes the length of tokens needed in order for the rotary position embedding at dimension _d_ to perform a full rotation (2 _π_ ).

## [peng_2023_yarn::s04::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 2 BACKGROUND AND RELATED WORK > 2.3 RELATED WORK

Position Interpolation (PI) is one of the earlier works extending context lengths of RoPE proposed by Chen et al. (2023), and concurrently kaiokendev (2023). Under the notation of Eq. 7, it is setting

<!-- Start of picture text -->
g ( m ) =  s · m, h ( θ ) =  θ , (9)<br><!-- End of picture text -->

where _s_ is the scale factor<sup>_<u>L</u>_</sup> _L_<sup>_′_.We include some details in Appendix A.1.</sup>

ReRoPE (Su, 2023) also aims to extend the context size of existing models pre-trained with RoPE, and claims "infinite" context length without needing any fine-tuning. This claim is backed by a monotonically decreasing loss with increasing context length up to 16k on the Llama 2 13B model. It achieves context extension by modifying the attention mechanism and thus is not purely an embedding interpolation method. Since it is currently not compatible with Flash Attention 2 (Dao, 2023) and requires two attention passes during inference, we do not consider it for comparison.

Concurrently with our work, LM-Infinite (Han et al., 2023) proposes similar ideas to YaRN, but focuses on "on-the-fly" length generalization for non-fine-tuned models. Since they also modify the attention mechanism of the models, it is not an embedding interpolation method and is not immediately compatible with Flash Attention 2.

3

## [peng_2023_yarn::s05::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY

Whereas PI stretches all RoPE dimensions equally, we find that the theoretical interpolation bound described by PI (Chen et al., 2023) is insufficient at predicting the complex dynamics between RoPE and the LLM’s internal embeddings. In the following subsections, we describe the main issues with PI we have individually identified and solved, so as to give the readers the context, origin and justifications of each method which we use in concert to obtain the full YaRN method.

## [peng_2023_yarn::s06::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.1 LOSS OF HIGH FREQUENCY INFORMATION - "NTK-AWARE" INTERPOLATION

If we look at rotary position embeddings (RoPE) only from an information encoding perspective, it was shown in (Tancik et al., 2020), using Neural Tangent Kernel (NTK) theory, that deep neural networks have trouble learning high frequency information if the input dimension is low and the corresponding embeddings lack high frequency components. Here we can see the similarities: a token’s positional information is one-dimensional, and RoPE expands it to an n-dimensional complex vector embedding. RoPE closely resembles Fourier Features (Tancik et al., 2020) in many aspects, as it is possible to define RoPE as a special 1D case of a Fourier Feature.

In the case of Positional Interpolation (PI), as we strech all dimensions equally by a factor _s_ , it removes the high frequency components of RoPE. This degradation is worsened as the scaling factor _s_ grows, and at some point, the network will not be able to recover. Previous fine-tunes (kaiokendev, 2023) (Chen et al., 2023) (Together.ai, 2023) (Quesnelle et al., 2023) using PI were only able to achieve a scaling factor of roughly _s_ = 8 before the LLM’s outputs starts to degrade, even after fine-tuning.

In order to alleviate this issue, the "NTK-aware" interpolation was developed in (bloc97, 2023a). Instead of scaling every dimension of RoPE equally by a factor _s_ , we spread out the interpolation pressure across multiple dimensions by scaling high frequencies less and low frequencies more. One can obtain such a transformation in many ways, but the simplest would be to perform a base change on the value of _θ_ . The details are described in the Appendix A.2 and the method has seen some open-source adoptions<sup>*</sup> .

## [peng_2023_yarn::s06::c01]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.1 LOSS OF HIGH FREQUENCY INFORMATION - "NTK-AWARE" INTERPOLATION

One main issue of this "NTK-aware" scaling is that it is very difficult to determine what optimal base should be used for an intended context extension by _s_ times. The best base to use for "NTK-aware" interpolation usually has to be found empirically, which significantly increases the difficulty and cost of obtaining a successful fine-tuned model. Despite its limitations, the observations from the NTK theory is valid and the following idea is still maintained and executed in a different way in the "NTK-by-parts" interpolation introduced in the next section.

## [peng_2023_yarn::s07::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.2 LOSS OF RELATIVE LOCAL DISTANCES - "NTK-BY-PARTS" INTERPOLATION

To understand why "NTK-aware" interpolation works better than PI and to eliminate its disadvantages, we have to take a closer look at RoPE. In this section, we think heavily in terms of the wavelengths _λd_ defined in Eq. 8 in the formula of RoPE. For simplicity, we omit the subscript _d_ in _λd_ and the reader is encouraged to think about _λ_ as the wavelength of an arbitrary periodic function.

In theory, as RoPE is a relative position embedding, it should be quite surprising that it fails to generalize to unseen longer context sizes. However, we can show that in practice, RoPE does not only encode relative position. One observation we can make is that given a context size _L_ , there are some dimensions _d_ where the wavelength is longer than the maximum context length seen during pretraining ( _λ > L_ ), this suggests that some dimensions’ rotary embeddings might not be distributed evenly in the rotational domain (i.e. does not perform a full rotation for the entire training context size). In such cases, we presume having unique position pairs<sup>†</sup> implies that the absolute positional

> *We note that shortly before the release of this article, Code Llama (Rozière et al., 2023) was released and uses "NTK-aware" scaling by manually scaling the base _b_ to 1M, in which they call this method as RoPE "adjusted base frequency" (ABF).

> †Since the dimension never rotates fully at least once during pre-training, if we pick the first token as the anchor, every other token during pre-training has an unique distance to it, which the neural network can use to determine its absolute position.

4

information remains intact in those dimensions. On the contrary, when the wavelength is short, only relative positional information is accessible to the network.

## [peng_2023_yarn::s07::c01]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.2 LOSS OF RELATIVE LOCAL DISTANCES - "NTK-BY-PARTS" INTERPOLATION

Given these observations, we can see that it is important to not touch the dimensions that only encode relative positional information, as they are crucial for the network to distinguish the relative order of nearby tokens. Meanwhile, dimensions that only encode absolute positional information should always be interpolated, as larger distances will be out of distribution. Instead of arbitrarily changing the base in "NTK-aware" interpolation (which basically does something similar to what is described here), we can formulate an explicit and targeted interpolation method that takes in account all of the above.

In other words,

- if the wavelength _λ_ is much smaller than the context size _L_ , we do not interpolate;

- if the wavelength _λ_ is equal to or bigger than the context size _L_ , we want to only interpolate and avoid any extrapolation (unlike the previous "NTK-aware" method);

- dimensions in-between can have a bit of both, similar to the "NTK-aware" interpolation.

As a result, it is more convenient to introduce the ratio _r_ =<sup>_<u>L</u>_</sup> _λ_<sup>between the original context size</sup><sup>_L_and</sup> the wavelength _λ_ . This ratio represents the number of rotations a certain RoPE dimension makes given a fixed pretrained context length _L_ . In the _d_ -th hidden state, the ratio _r_ depends on _d_ in the following way:

<!-- Start of picture text -->
L<br>=<br>r ( d ) = L 2 d (10)<br>λd 2 πb |D| .<br><!-- End of picture text -->

## [peng_2023_yarn::s07::c02]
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

## [peng_2023_yarn::s08::c00]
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

## [peng_2023_yarn::s08::c01]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.3 YARN

The equation above is found by fitting ~~�~~ 1 _/t_ at the lowest perplexity against the scale extension by various factors _s_ using the "NTK-by-parts" method (Section 3.2) on LLaMA 7b, 13b, 33b and 65b models without fine-tuning. We note that the same values of _t_ also apply fairly well to Llama 2 models (7b, 13b and 70b). It suggests that the property of increased entropy and the temperature constant _t_ may have certain degree of "universality" and may be generalizable across some models and training data. The YaRN method combines all our findings and surpasses all previous methods in both fine-tuned and non-fine-tuned scenarios. Thanks to its low footprint, YaRN allows for direct compatibility with libraries that modify the attention mechanism such as Flash Attention 2 (Dao, 2023).

## [peng_2023_yarn::s09::c00]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.4 DYNAMIC SCALING - "DYNAMIC NTK" INTERPOLATION

In a lot of use cases, multiple forward-passes are performed with varying sequence lengths from 1 to the maximal context size. A typical example is the autoregressive generation where the sequence lengths increment by 1 after each step. There are two ways of applying an interpolation method that uses a scale factor _s_ (including PI, "NTK-aware", "NTK-by-parts" and YaRN):

1. Throughout the whole inference cycle, the embedding layer is fixed including the scale factor _s_ = _L_<sup>_′_</sup> _/L_ where _L_<sup>_′_</sup> is the fixed number of extended context size.

2. In each forward-pass, the position embedding updates the scale factor _s_ = max(1 _, l_<sup>_′_</sup> _/L_ ) where _l_<sup>_′_</sup> is the sequence length of the current sequence.

The problem of (1) is that the model may experience a performance discount at a length less than _L_ and an abrupt degradation when the sequence length is longer than _L_<sup>_′_</sup> . But by doing Dynamic Scaling as (2), it allows the model to gracefully degrade instead of immediately breaking when hitting the trained context limit _L_<sup>_′_</sup> . We call this inference-time method the Dynamic Scaling method. When it is combined with "NTK-aware" interpolation, we call it "Dynamic NTK" interpolation. It first appeared in public as a reddit post in (emozilla, 2023).

One notable fact is that the "Dynamic NTK" interpolation works exceptionally well on models pretrained on _L_ without any finetuning ( _L_<sup>_′_</sup> = _L_ ). This is supported by the experiment in Appendix B.7.

## [peng_2023_yarn::s09::c01]
Paper: YaRN: Efficient Context Window Extension of Large Language Models (2023) | Section: YARN: EFFICIENT CONTEXT WINDOW EXTENSION OF LARGE LANGUAGE MODELS > 3 METHODOLOGY > 3.4 DYNAMIC SCALING - "DYNAMIC NTK" INTERPOLATION

Often in the repeated forward-passes, the kv-caching (Chen, 2022) is applied so that we can reuse the previous key-value vectors and improve the overall efficiency. We point out that in some implementations when the rotary position embeddings are cached, some care has to be taken in order to modify it for Dynamic Scaling with kv-caching. The correct implementation should cache the kv-embeddings before applying rotary position embeddings, as the RoPE of every token changes when _s_ changes.

6
