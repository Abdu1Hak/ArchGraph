# Pillar: architecture

## [ainslie_2023_gqa::s00::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **Joshua Ainslie**<sup>_∗_</sup> **, James Lee-Thorp**<sup>_∗_</sup> **, Michiel de Jong**<sup>_∗_</sup><sup>**_†_**</sup> **Yury Zemlyanskiy** , **Federico Lebrón** , **Sumit Sanghai**

Google Research

## [ainslie_2023_gqa::s01::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **Abstract**

Multi-query attention (MQA), which only uses a single key-value head, drastically speeds up decoder inference. However, MQA can lead to quality degradation, and moreover it may not be desirable to train a separate model just for faster inference. We (1) propose a recipe for uptraining existing multi-head language model checkpoints into models with MQA using 5% of original pre-training compute, and (2) introduce grouped-query attention (GQA), a generalization of multi-query attention which uses an intermediate (more than one, less than number of query heads) number of key-value heads. We show that uptrained GQA achieves quality close to multi-head attention with comparable speed to MQA.

## [ainslie_2023_gqa::s02::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **1 Introduction**

Autoregressive decoder inference is a severe bottleneck for Transformer models due to the memory bandwidth overhead from loading decoder weights and all attention keys and values at every decoding step (Shazeer, 2019; Pope et al., 2022; de Jong et al., 2022). The memory bandwidth from loading keys and values can be sharply reduced through _multi-query attention_ (Shazeer, 2019), which uses multiple query heads but single key and value heads.

However, multi-query attention (MQA) can lead to quality degradation and training instability, and it may not be feasible to train separate models optimized for quality and inference. Moreover, while some language models already use multiquery attention, such as PaLM (Chowdhery et al., 2022), many do not, including publicly available language models such as T5 (Raffel et al., 2020) and LLaMA (Touvron et al., 2023).

This work contains two contributions for faster inference with large language models. First, we

> _∗_ Equal contribution.

> _†_ University of Southern California. Work done at Google Research.

show that language model checkpoints with multihead attention (MHA) can be _uptrained_ (Komatsuzaki et al., 2022) to use MQA with a small fraction of original training compute. This presents a cost-effective method to obtain fast multi-query as well as high-quality MHA checkpoints.

Second, we propose grouped-query attention (GQA), an interpolation between multi-head and multi-query attention with single key and value heads _per subgroup of query heads_ . We show that uptrained GQA achieves quality close to multihead attention while being almost as fast as multiquery attention.

## [ainslie_2023_gqa::s03::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.1 Uptraining**

Generating a multi-query model from a multi-head model takes place in two steps: first, converting the checkpoint, and second, additional pre-training to allow the model to adapt to its new structure. Figure 1 shows the process for converting a multi-head checkpoint into a multi-query checkpoint. The projection matrices for key and value heads are mean pooled into single projection matrices, which we find works better than selecting a single key and value head or randomly initializing new key and value heads from scratch.

Figure 1: Overview of conversion from multi-head to multi-query attention. Key and value projection matrices from all heads are mean pooled into a single head.

The converted checkpoint is then pre-trained for

Figure 2: Overview of grouped-query method. Multi-head attention has H query, key, and value heads. Multi-query attention shares single key and value heads across all query heads. Grouped-query attention instead shares single key and value heads for each _group_ of query heads, interpolating between multi-head and multi-query attention.

a small proportion _α_ of its original training steps on the same pre-training recipe.

## [ainslie_2023_gqa::s04::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.2 Grouped-query attention**

Grouped-query attention divides query heads into _G groups_ , each of which shares a single key head and value head. GQA-G refers to grouped-query with _G_ groups. GQA-1, with a single group and therefore single key and value head, is equivalent to MQA, while GQA-H, with groups equal to number of heads, is equivalent to MHA. Figure 2 shows a comparison of grouped-query attention and multihead/multi-query attention. When converting a multi-head checkpoint to a GQA checkpoint, we construct each group key and value head by meanpooling all the original heads within that group.

An intermediate number of groups leads to an interpolated model that is higher quality than MQA but faster than MHA, and, as we will show, represents a favorable trade-off. Going from MHA to MQA reduces _H_ key and value heads to a single key and value head, reducing the size of the key-value cache and therefore amount of data that needs to be loaded by a factor of _H_ . However, larger models generally scale the number of heads, such that multi-query attention represents a more aggressive cut in both memory bandwidth and capacity. GQA lets us keep the same proportional decrease in bandwidth and capacity as model size increases.

Moreover, larger models suffer relatively less from memory bandwidth overhead from attention, as the KV-cache scales with model dimension while model FLOPs and parameters scale with the square of model dimension. Finally, standard sharding for large models replicates the single key and value head by the number of model partitions (Pope

et al., 2022); GQA removes the waste from such partitioning. Therefore, we expect GQA to present a particularly good trade-off for larger models.

## [ainslie_2023_gqa::s04::c01]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **2 Method** > **2.2 Grouped-query attention**

We note that GQA is not applied to the encoder self-attention layers; encoder representations are computed in parallel, and memory bandwidth is therefore generally not the primary bottleneck.

## [ainslie_2023_gqa::s05::c00]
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

## [ainslie_2023_gqa::s05::c01]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **3 Experiments** > **3.1 Experimental setup**

Table 1: Inference time and average dev set performance comparison of T5 Large and XXL models with multi-head attention, and 5% uptrained T5-XXL models with multi-query and grouped-query attention on summarization datasets CNN/Daily Mail, arXiv, PubMed, MediaSum, and MultiNews, translation dataset WMT, and questionanswering dataset TriviaQA.

translation dataset WMT 2014 English-to-German; and question answering dataset TriviaQA (Joshi et al., 2017). We do not evaluate on popular classification benchmarks such as GLUE (Wang et al., 2019) as autoregressive inference is less applicable for those tasks.

**Fine-tuning** For fine-tuning, we use a constant learning rate of 0.001, batch size 128, and dropout rate 0.1 for all tasks. CNN/Daily Mail and WMT use input length of 512 and output length 256. Other summarization datasets use input length 2048 and output length 512. Finally, TriviaQA uses input length 2048 and output length 32. We train until convergence and select the checkpoint with the highest dev performance. We use greedy decoding for inference.

**Timing** We report time per sample per TPUv4 chip, as measured by xprof (Google, 2020). For timing experiments we use 8 TPUs with the largest batch size that fits up to 32 per TPU, and parallelization optimized separately for each model.

<!-- Start of picture text -->
MHA-XXL<br>GQA-XXL<br>47<br>46 . 5<br>MQA-XXL<br>46<br>MHA-Large<br>0 0 . 5 1 1 . 5<br>Time per sample (ms)<br>Performance<br><!-- End of picture text -->

## [ainslie_2023_gqa::s05::c02]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **3 Experiments** > **3.1 Experimental setup**

Figure 3: **Uptrained MQA yields a favorable tradeoff compared to MHA with higher quality and faster speed than MHA-Large, and GQA achieves even better performance with similar speed gains and comparable quality to MHA-XXL.** Average performance on all tasks as a function of average inference time per sample for T5-Large and T5-XXL with multihead attention, and 5% uptrained T5-XXL with MQA and GQA-8 attention.

## [ainslie_2023_gqa::s06::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **3 Experiments** > **3.2 Main results**

Figure 3 shows average performance over all datasets as a function of average inference time for MHA T5-Large and T5-XXL, and uptrained MQA and GQA-8 XXL models with uptraining proportion _α_ = 0 _._ 05. We see that a larger uptrained MQA model provides a favorable tradeoff relative to MHA models, with higher quality and faster inference than MHA-Large. Moreover, GQA achieves significant additional quality gains, achieving performance close to MHA-XXL with speed close to MQA. Table 1 contains full results for all datasets.

## [ainslie_2023_gqa::s07::c00]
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

## [ainslie_2023_gqa::s07::c01]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **3 Experiments** > **3.3 Ablations**

<!-- Start of picture text -->
57<br>56<br>MHA<br>GQA<br>55<br>MQA<br>54<br>0 0 . 02 0 . 04 0 . 06 0 . 08 0 . 1<br>Uptraining proportion  α<br>Performance<br><!-- End of picture text -->

Figure 5: Performance as a function of uptraining proportion for T5 XXL models with MQA and GQA-8.

**Number of groups** Figure 6 demonstrates the effect of the number of GQA groups on inference speed. For larger models the memory bandwidth overhead from the KV cache is less constraining (Shazeer, 2019), while the reduction in key-value size is sharper due to the increased number of heads. As a result, increasing the number of groups from MQA only results in modest slowdowns initially, with increasing cost as we move closer to MHA. We selected 8 groups as a favorable middle ground.

## [ainslie_2023_gqa::s08::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **4 Related Work**

This work is focused on achieving a better tradeoff between decoder quality and inference time through reducing the memory bandwidth overhead (Williams et al., 2009) from loading keys and values. Shazeer (2019) first proposed reducing this overhead through multi-query attention. Follow-up work showed that multi-query attention

is especially helpful for long inputs (Pope et al., 2022; de Jong et al., 2022). Rabe (2023) independently developed GQA with public implementation. Other works have explored grouping attention heads for computational efficiency (Park et al., 2020; Luo et al., 2022; Ni et al., 2023) without focusing specifically on key-value heads, which determine memory bandwidth overhead.

A number of other methods have been proposed to reduce memory bandwidth overhead from keys and values, as well as parameters. Flash attention (Dao et al., 2022) structures the attention computation to avoid materializing the quadratic attention scores, reducing memory and speeding up training. Quantization (Dettmers et al., 2022; Frantar et al., 2022) reduces the size of weights and activations, including keys and values, by lowering precision. Model distillation (Hinton et al., 2015; Gou et al., 2021) instead reduces model size at a given precision, using data generated from the larger model to finetune the smaller model. Layersparse cross-attention (de Jong et al., 2022) eliminates most cross-attention layers which make up the primary expense for longer inputs. Speculative sampling (Chen et al., 2023; Leviathan et al., 2022) ameliorates the memory bandwidth bottleneck by proposing multiple tokens with a smaller model which are then scored in parallel by a larger model.

## [ainslie_2023_gqa::s08::c01]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **4 Related Work**

Finally, the uptraining procedure we propose is inspired by Komatsuzaki et al. (2022), which uptrains standard T5 checkpoints into sparsely activated Mixture-of-Experts models.

## [ainslie_2023_gqa::s09::c00]
Paper: GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023) | Section: **GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints** > **5 Conclusion**

Language models are expensive for inference primarily due to the memory bandwidth overhead from loading keys and values. Multi-query attention reduces this overhead at the cost of decreased model capacity and quality. We propose to convert multi-head attention models to multi-query models with a small fraction of original pre-training compute. Moreover, we introduce grouped-query attention, an interpolation of multi-query and multi-head attention that achieves quality close to multi-head at comparable speed to multi-query attention.

## [deepseek_2024_v2::s00::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model**

DeepSeek-AI

```
research@deepseek.com
```

## [deepseek_2024_v2::s01::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

We present DeepSeek-V2, a strong Mixture-of-Experts (MoE) language model characterized by economical training and efficient inference. It comprises 236B total parameters, of which 21B are activated for each token, and supports a context length of 128K tokens. DeepSeek-V2 adopts innovative architectures including Multi-head Latent Attention (MLA) and DeepSeekMoE. MLA guarantees efficient inference through significantly compressing the Key-Value (KV) cache into a latent vector, while DeepSeekMoE enables training strong models at an economical cost through sparse computation. Compared with DeepSeek 67B, DeepSeek-V2 achieves significantly stronger performance, and meanwhile saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We pretrain DeepSeek-V2 on a high-quality and multi-source corpus consisting of 8.1T tokens, and further perform Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) to fully unlock its potential. Evaluation results show that, even with only 21B activated parameters, DeepSeek-V2 and its chat versions still achieve top-tier performance among open-source models. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V2` .

## [deepseek_2024_v2::s01::c01]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract**

<!-- Start of picture text -->
Training Costs (K GPU Hours/T Tokens)<br>80 DeepSeek-V2 Mixtral 8x22B LLaMA 3 70B DeepSeek 67B<br>Command R+<br>75 DBRX Qwen1.5 72B DeepSeek-V2 saving 42.5% oftraining costs<br>DeepSeek 67B 0 50 100 150 200 250 300<br>Qwen1.5 32B Grok-1<br>KV Cache for Generation (KB/Token)<br>70<br>Mixtral 8x7B<br>LLaMA 2 70B DeepSeek 67B<br>Command R<br>65 LLaMA 3 8B reducing KV cache by 93.3%<br>LLaMA 1 65B DeepSeek-V2<br>LLaMA 2 34B<br>Mistral 7B LLaMA 1 Family 0 100 200 300 400<br>60 LLaMA 2 Family<br>LLaMA 3 Family Maximum Generation Throughput (Tokens/Sec)<br>Mixtral Family<br>LLaMA 1 33B Command R Family DeepSeek 67B<br>55 Qwen1.5 Family<br>LLaMA 2 13B 576% of maximum throughput<br>DeepSeek-V2<br>0 20 40 60 80 100<br>Activated Parameters (Billions) 0 10000 20000 30000 40000 50000<br>(a) (b)<br>Performance (MMLU)<br><!-- End of picture text -->

Figure 1 | (a) MMLU accuracy vs. activated parameters, among different open-source models. (b) Training costs and inference efficiency of DeepSeek 67B (Dense) and DeepSeek-V2.

## [deepseek_2024_v2::s02::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **Contents**

|**1**|**Intr**|**oductio**|**n**|**4**|
|---|---|---|---|---|
|**2**|**Arc**|**hitectur**|**e**|**6**|
||2.1|Multi-|Head Latent Attention: Boosting Inference Efficiency . . . . . . . . . . .|. .<br>6|
|||2.1.1|Preliminaries: Standard Multi-Head Attention . . . . . . . . . . . . . .|. .<br>6|
|||2.1.2|Low-Rank Key-Value Joint Compression<br>. . . . . . . . . . . . . . . . .|. .<br>7|
|||2.1.3|Decoupled Rotary Position Embedding . . . . . . . . . . . . . . . . . .|. .<br>8|
|||2.1.4|Comparison of Key-Value Cache . . . . . . . . . . . . . . . . . . . . . .|. .<br>8|
||2.2|DeepS|eekMoE: Training Strong Models at Economical Costs . . . . . . . . . .|. .<br>9|
|||2.2.1|Basic Architecture<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>9|
|||2.2.2|Device-Limited Routing . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>9|
|||2.2.3|Auxiliary Loss for Load Balance<br>. . . . . . . . . . . . . . . . . . . . . .|. .<br>10|
|||2.2.4|Token-Dropping Strategy . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>11|
|**3**|**Pre-**|**Trainin**|**g**|**11**|
||3.1|Experi|mental Setups . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>11|
|||3.1.1|Data Construction<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>11|
|||3.1.2|Hyper-Parameters<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>12|
|||3.1.3|Infrastructures<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>12|
|||3.1.4|Long Context Extension . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>13|
||3.2|Evalu|ations<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>13|
|||3.2.1|Evaluation Benchmarks . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>13|
|||3.2.2|Evaluation Results . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>14|
|||3.2.3|Training and Inference Efficiency . . . . . . . . . . . . . . . . . . . . . .|. .<br>16|
|**4**|**Alig**|**nment**||**16**|
||4.1|Super|vised Fine-Tuning<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>16|
||4.2|Reinfo|rcement Learning . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>17|
||4.3|Evalu|ation Results<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>18|
||4.4|Discus|sion . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. .<br>20|
|**5**|**Con**|**clusion**|**, Limitation, and Future Work**|**21**|
|**A **|**Con**|**tributi**|**ons and Acknowledgments**|**27**|
|**B**|**Dee**|**pSeek-**|**V2-Lite: A 16B Model Equipped with MLA and DeepSeekMoE**|**29**|

## [deepseek_2024_v2::s02::c01]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **Contents**

2

||B.1<br>Model Description<br>. . . . . . . . . . . . . . . . . . . . . . . . .|. . . . . . . . . . .<br>29|
|---|---|---|
||B.2<br>Performance Evaluation . . . . . . . . . . . . . . . . . . . . . .|. . . . . . . . . . .<br>30|
|**C **|**Full Formulas of MLA**|**31**|
|**D **|**Ablation of Attention Mechanisms**|**31**|
||D.1 Ablation of MHA, GQA, and MQA . . . . . . . . . . . . . . . .|. . . . . . . . . . .<br>31|
||D.2 Comparison Between MLA and MHA . . . . . . . . . . . . . .|. . . . . . . . . . .<br>31|
|**E**|**Discussion About Pre-Training Data Debiasing**|**32**|
|**F**|**Additional Evaluations on Math and Code**|**32**|
|**G **|**Evaluation Formats**|**33**|

3

## [deepseek_2024_v2::s03::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

In the past few years, Large Language Models (LLMs) (Anthropic, 2023; Google, 2023; OpenAI, 2022, 2023) have undergone rapid development, offering a glimpse into the dawn of Artificial General Intelligence (AGI). In general, the intelligence of an LLM tends to improve as the number of parameters increases, allowing it to exhibit emergent capabilities across various tasks (Wei et al., 2022). However, the improvement comes at the cost of larger computing resources for training and a potential decrease in inference throughput. These constraints present significant challenges that impede the widespread adoption and utilization of LLMs. In order to tackle this problem, we introduce DeepSeek-V2, a strong open-source Mixture-of-Experts (MoE) language model, characterized by economical training and efficient inference through an innovative Transformer architecture. It is equipped with a total of 236B parameters, of which 21B are activated for each token, and supports a context length of 128K tokens.

## [deepseek_2024_v2::s03::c01]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

We optimize the attention modules and Feed-Forward Networks (FFNs) within the Transformer framework (Vaswani et al., 2017) with our proposed **Multi-head Latent Attention (MLA)** and **DeepSeekMoE** . (1) In the context of attention mechanisms, the Key-Value (KV) cache of the Multi-Head Attention (MHA) (Vaswani et al., 2017) poses a significant obstacle to the inference efficiency of LLMs. Various approaches have been explored to address this issue, including Grouped-Query Attention (GQA) (Ainslie et al., 2023) and Multi-Query Attention (MQA) (Shazeer, 2019). However, these methods often compromise performance in their attempt to reduce the KV cache. In order to achieve the best of both worlds, we introduce MLA, an attention mechanism equipped with low-rank key-value joint compression. Empirically, MLA achieves superior performance compared with MHA, and meanwhile significantly reduces the KV cache during inference, thus boosting the inference efficiency. (2) For Feed-Forward Networks (FFNs), we follow the DeepSeekMoE architecture (Dai et al., 2024), which adopts fine-grained expert segmentation and shared expert isolation for higher potential in expert specialization. The DeepSeekMoE architecture demonstrates great advantages compared with conventional MoE architectures like GShard (Lepikhin et al., 2021), enabling us to train strong models at an economical cost. As we employ expert parallelism during training, we also devise supplementary mechanisms to control communication overheads and ensure load balance. By combining these two techniques, DeepSeek-V2 features strong performance (Figure 1(a)), economical training costs, and efficient inference throughput (Figure 1(b)), simultaneously.

## [deepseek_2024_v2::s03::c02]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

We construct a high-quality and multi-source pre-training corpus consisting of 8.1T tokens. Compared with the corpus used in DeepSeek 67B (our previous release) (DeepSeek-AI, 2024), this corpus features an extended amount of data, especially Chinese data, and higher data quality. We first pretrain DeepSeek-V2 on the full pre-training corpus. Then, we collect 1.5M conversational sessions, which encompass various domains such as math, code, writing, reasoning, safety, and more, to perform Supervised Fine-Tuning (SFT) for DeepSeek-V2 Chat (SFT). Finally, we follow DeepSeekMath (Shao et al., 2024) to employ Group Relative Policy Optimization (GRPO) to further align the model with human preference and produce DeepSeek-V2 Chat (RL).

We evaluate DeepSeek-V2 on a wide range of benchmarks in English and Chinese, and compare it with representative open-source models. Evaluation results show that even with only 21B activated parameters, DeepSeek-V2 still achieves top-tier performance among open-source models and becomes the strongest open-source MoE language model. Figure 1(a) highlights that, on MMLU, DeepSeek-V2 achieves top-ranking performance with only a small number of activated parameters. In addition, as shown in Figure 1(b), compared with DeepSeek 67B, DeepSeek-V2 saves 42.5% of training costs, reduces the KV cache by 93.3%, and boosts the maximum generation throughput to 5.76 times. We also evaluate DeepSeek-V2 Chat (SFT) and

4

## [deepseek_2024_v2::s03::c03]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

<!-- Start of picture text -->
DeepSeekMoE<br>… … Routed Expert<br>′ Shared Expert<br>Output Hidden 𝐡𝐡𝑡𝑡<br>Transformer Block  × 𝐿𝐿<br>1 … 1 2 3 4 …<br>Feed-Forward Network 0<br>𝑁𝑁𝑠𝑠 𝑁𝑁𝑟𝑟 -1 𝑁𝑁𝑟𝑟<br>Router<br>RMS Norm<br>…1… Top- 𝐾𝐾𝑟𝑟<br>Multi-Head Latent Attention (MLA) Input Hidden 𝐮𝐮𝑡𝑡<br>Cached During Inference<br>Attention<br>0 … …<br>Output Hidden  𝐮𝐮𝑡𝑡 Multi-Head Attention<br>RMS Norm<br>concatenate 𝑅𝑅 ]} concatenate 𝑅𝑅]}<br>{[𝐪𝐪𝑡𝑡,𝑖𝑖𝐶𝐶 ; 𝐪𝐪𝑡𝑡,𝑖𝑖 {[𝐤𝐤𝐶𝐶𝑡𝑡,𝑖𝑖; 𝐤𝐤𝑡𝑡<br>𝐶𝐶 } 𝑅𝑅 } apply apply 𝑅𝑅 𝐶𝐶 } 𝐶𝐶 }<br>{𝐪𝐪𝑡𝑡,𝑖𝑖 {𝐪𝐪𝑡𝑡,𝑖𝑖 RoPE 𝐤𝐤 RoPE 𝑡𝑡 {𝐤𝐤𝑡𝑡,𝑖𝑖 {𝐯𝐯𝑡𝑡,𝑖𝑖<br>… 𝐾 …<br>Latent  𝐜𝐜𝑡𝑡𝑄𝑄 … … Latent  𝐜𝐜𝑡𝑡<br>Input Hidden  𝐡𝐡𝑡𝑡<br><!-- End of picture text -->

Figure 2 | Illustration of the architecture of DeepSeek-V2. MLA ensures efficient inference by significantly reducing the KV cache for generation, and DeepSeekMoE enables training strong models at an economical cost through the sparse architecture.

DeepSeek-V2 Chat (RL) on open-ended benchmarks. Notably, DeepSeek-V2 Chat (RL) achieves 38.9 length-controlled win rate on AlpacaEval 2.0 (Dubois et al., 2024), 8.97 overall score on MT-Bench (Zheng et al., 2023), and 7.91 overall score on AlignBench (Liu et al., 2023). The English open-ended conversation evaluations demonstrate that DeepSeek-V2 Chat (RL) has toptier performance among open-source chat models. In addition, the evaluation on AlignBench indicates that in Chinese, DeepSeek-V2 Chat (RL) outperforms all of open-source models, and even beats most of closed-source models.

## [deepseek_2024_v2::s03::c04]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **1. Introduction**

In order to facilitate further research and development on MLA and DeepSeekMoE, we also release DeepSeek-V2-Lite, a smaller model equipped with MLA and DeepSeekMoE, for the open-source community. It has a total of 15.7B parameters, where 2.4B are activated for each token. Detailed descriptions about DeepSeek-V2-Lite can be found in Appendix B.

In the rest of this paper, we first provide a detailed description of the model architecture of DeepSeek-V2 (Section 2). Subsequently, we introduce our pre-training endeavors, including the training data construction, hyper-parameter settings, infrastructures, long context extension, and the evaluation of model performance and efficiency (Section 3). Following this, we demonstrate our efforts in alignment, encompassing Supervised Fine-Tuning (SFT), Reinforcement

5

Learning (RL), the evaluation results, and other discussion (Section 4). Finally, we summarize the conclusion, deliberate on the current limitations of DeepSeek-V2, and outline our future work (Section 5).

## [deepseek_2024_v2::s04::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture**

By and large, DeepSeek-V2 is still in the Transformer architecture (Vaswani et al., 2017), where each Transformer block consists of an attention module and a Feed-Forward Network (FFN). However, for both the attention module and the FFN, we design and employ innovative architectures. For attention, we design MLA, which utilizes low-rank key-value joint compression to eliminate the bottleneck of inference-time key-value cache, thus supporting efficient inference. For FFNs, we adopt the DeepSeekMoE architecture (Dai et al., 2024), a high-performance MoE architecture that enables training strong models at an economical cost. An illustration of the architecture of DeepSeek-V2 is presented in Figure 2, and we will introduce the details of MLA and DeepSeekMoE in this section. For other tiny details (e.g., layer normalization and the activation function in FFNs), unless specifically stated, DeepSeek-V2 follows the settings of DeepSeek 67B (DeepSeek-AI, 2024).

## [deepseek_2024_v2::s05::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **2.1. Multi-Head Latent Attention: Boosting Inference Efficiency**

Conventional Transformer models usually adopts Multi-Head Attention (MHA) (Vaswani et al., 2017), but during generation, its heavy Key-Value (KV) cache will become the bottleneck that limit the inference efficiency. In order to reduce the KV cache, Multi-Query Attention (MQA) (Shazeer, 2019) and Grouped-Query Attention (GQA) (Ainslie et al., 2023) are proposed. They require a smaller magnitude of KV cache, but their performance does not match MHA (we provide the ablation of MHA, GQA and MQA in Appendix D.1).

For DeepSeek-V2, we design an innovative attention mechanism called Multi-head Latent Attention (MLA). Equipped with low-rank key-value joint compression, MLA achieves better performance than MHA, but requires a significantly smaller amount of KV cache. We introduce its architecture in the following, and also provide a comparison between MLA and MHA in Appendix D.2.

## [deepseek_2024_v2::s06::c00]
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

## [deepseek_2024_v2::s06::c01]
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

## [deepseek_2024_v2::s07::c00]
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

## [deepseek_2024_v2::s07::c01]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **_2.1.2. Low-Rank Key-Value Joint Compression_**

where **c** _𝑡_<sup>_𝑄_</sup> ∈ **R**<sup>_𝑑_</sup> _𝑐_<sup>′</sup> is the compressed latent vector for queries; _𝑑𝑐_<sup>′(≪</sup><sup>_𝑑ℎ𝑛ℎ_)denotesthequery</sup> compression dimension; and _𝑊_<sup>_𝐷𝑄_</sup> ∈ **R**<sup>_𝑑_</sup> _𝑐_<sup>′×</sup><sup>_𝑑_</sup> , _𝑊_<sup>_𝑈𝑄_</sup> ∈ **R**<sup>_𝑑ℎ𝑛ℎ_×</sup><sup>_𝑑_</sup> _𝑐_<sup>′</sup> are the down-projection and upprojection matrices for queries, respectively.

## [deepseek_2024_v2::s08::c00]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **_2.1.3. Decoupled Rotary Position Embedding_**

Following DeepSeek 67B (DeepSeek-AI, 2024), we intend to use the Rotary Position Embedding (RoPE) (Su et al., 2024) for DeepSeek-V2. However, RoPE is incompatible with low-rank KV compression. To be specific, RoPE is position-sensitive for both keys and queries. If we apply RoPE for the keys **k**<sup>_𝐶_</sup> _𝑡_<sup>,</sup><sup>_𝑊𝑈𝐾_in Equation 10 will be coupled with a position-sensitive RoPE matrix.</sup> In this way, _𝑊_<sup>_𝑈𝐾_</sup> cannot be absorbed into _𝑊_<sup>_𝑄_</sup> any more during inference, since a RoPE matrix related to the currently generating token will lie between _𝑊_<sup>_𝑄_</sup> and _𝑊_<sup>_𝑈𝐾_</sup> and matrix multiplication does not obey a commutative law. As a result, we must recompute the keys for all the prefix tokens during inference, which will significantly hinder the inference efficiency.

As a solution, we propose the decoupled RoPE strategy that uses additional multi-head queries **q** _𝑡_<sup>_𝑅_</sup> , _𝑖_<sup>∈</sup><sup>**R**</sup><sup>_𝑑_</sup> _ℎ_<sup>_𝑅_</sup> and a shared key **k** _𝑡_<sup>_𝑅_∈</sup><sup>**R**</sup><sup>_𝑑_</sup> _ℎ_<sup>_𝑅_</sup> to carry RoPE, where _𝑑ℎ_<sup>_𝑅_denotestheper-head</sup> dimension of the decoupled queries and key. Equipped with the decoupled RoPE strategy, MLA performs the following computation:

<!-- Start of picture text -->
[ q 𝑡 𝑅 ,1 ;  q 𝑡 𝑅 ,2 ; ...;  q 𝑡 𝑅 , 𝑛ℎ ] =  q 𝑡 𝑅 = RoPE( 𝑊 𝑄𝑅 c 𝑡 𝑄 ), (14)<br>k 𝑡 𝑅 = RoPE( 𝑊 𝐾𝑅 h 𝑡 ), (15)<br><!-- End of picture text -->

<!-- Start of picture text -->
q 𝑡 , 𝑖 = [ q 𝐶 𝑡 , 𝑖 ;  q 𝑡 𝑅 , 𝑖 ], (16)<br>k 𝑡 , 𝑖 = [ k 𝐶 𝑡 , 𝑖 ;  k 𝑡 𝑅 ], (17)<br><!-- End of picture text -->

<!-- Start of picture text -->
q 𝑇 𝑡 , 𝑖 k 𝑗 , 𝑖<br>o 𝑡 , 𝑖 = ∑︁ 𝑡 Softmax 𝑗 ( ) v 𝐶 𝑗 , 𝑖 , (18)<br>𝑗 =1 √ 𝑑ℎ +  𝑑ℎ 𝑅<br><!-- End of picture text -->

## [deepseek_2024_v2::s08::c01]
Paper: DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model (MLA) (2024) | Section: **DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model** > **Abstract** > **2. Architecture** > **_2.1.3. Decoupled Rotary Position Embedding_**

<!-- Start of picture text -->
u 𝑡 =  𝑊 𝑂 [ o 𝑡 ,1;  o 𝑡 ,2; ...;  o 𝑡 , 𝑛ℎ ], (19)<br><!-- End of picture text -->

where _𝑊_<sup>_𝑄𝑅_</sup> ∈ **R**<sup>_𝑑_</sup> _ℎ_<sup>_𝑅𝑛ℎ_×</sup><sup>_𝑑_</sup> _𝑐_<sup>′</sup> and _𝑊_<sup>_𝐾𝑅_</sup> ∈ **R**<sup>_𝑑_</sup> _ℎ_<sup>_𝑅_×</sup><sup>_𝑑_</sup> are matrices to produce the decouples queries and key, respectively; RoPE(·) denotes the operation that applies RoPE matrices; and [·; ·] denotes the concatenation operation. During inference, the decoupled key should also be cached. Therefore, DeepSeek-V2 requires a total KV cache containing ( _𝑑𝑐_ + _𝑑ℎ_<sup>_𝑅_)</sup><sup>_𝑙_elements.</sup>

In order to demonstrate the complete computation process of MLA, we also organize and provide its full formulas in Appendix C.

## [deepseek_2025_mhc::s00::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections**

Zhenda Xie*<sup>†</sup> , Yixuan Wei*, Huanqi Cao*, Chenggang Zhao, Chengqi Deng, Jiashi Li, Damai Dai, Huazuo Gao, Jiang Chang, Kuai Yu, Liang Zhao, Shangyan Zhou, Zhean Xu, Zhengyan Zhang, Wangding Zeng, Shengding Hu, Yuqing Wang, Jingyang Yuan, Lean Wang, Wenfeng Liang

## [deepseek_2025_mhc::s01::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract**

Recently, studies exemplified by Hyper-Connections (HC) have extended the ubiquitous residual connection paradigm established over the past decade by expanding the residual stream width and diversifying connectivity patterns. While yielding substantial performance gains, this diversification fundamentally compromises the identity mapping property intrinsic to the residual connection, which causes severe training instability and restricted scalability, and additionally incurs notable memory access overhead. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Empirical experiments demonstrate that _m_ HC is effective for training at scale, offering tangible performance improvements and superior scalability. We anticipate that _m_ HC, as a flexible and practical extension of HC, will contribute to a deeper understanding of topological architecture design and suggest promising directions for the evolution of foundational models.

<!-- Start of picture text -->
x!"# x!"# x!"#<br>h'(&)! h'(&)!<br>Post Mapping Post Mapping<br>ℋ!'(&) 𝒫ℳ$%#&(ℋ!'(&))<br>h(,)! h(,)!<br>Layer ℱ Layer ℱ Layer ℱ<br>h$%&! h*+! h$%&! h*+!<br>Res Mapping Pre Mapping Res Mapping Pre Mapping<br>ℋ!$%& ℋ!'$% 𝒫ℳ!"#(ℋ!$%&) 𝒫ℳ $!" (ℋ!'$%)<br>x!<br>x! x!<br>(a) Residual Connection (b) Hyper-Connections (HC) (c) Manifold-Constrained HC ( m HC)<br><!-- End of picture text -->

## [deepseek_2025_mhc::s01::c01]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract**

Figure 1 | **Illustrations of Residual Connection Paradigms.** This figure compares the structural design of (a) standard Residual Connection, (b) Hyper-Connections (HC), and (c) our proposed **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ). Unlike the unconstrained HC, _m_ HC focuses on optimizing the residual connection space by projecting the matrices onto a constrained manifold to ensure stability.

*Core contributors.<sup>†</sup> Corresponding author: xie.zhenda@deepseek.com

## [deepseek_2025_mhc::s02::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **Contents**

|**1**|**Intr**|**oduction**|**3**|
|---|---|---|---|
|**2**|**Rel**|**ated Works**|**4**|
||2.1|Micro Design<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . . . .<br>4|
||2.2|Macro Design . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . . . .<br>5|
|**3**|**Prel**|**iminary**|**5**|
||3.1|Numerical Instability . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . . . .<br>6|
||3.2|System Overhead . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . . . .<br>7|
|**4**|**Met**|**hod**|**8**|
||4.1|Manifold-Constrained Hyper-Connections<br>. . . . . . . . . . . . . . .|. . . . . . .<br>8|
||4.2|Parameterization and Manifold Projection . . . . . . . . . . . . . . . .|. . . . . . .<br>9|
||4.3|Efficient Infrastructure Design . . . . . . . . . . . . . . . . . . . . . . .|. . . . . . .<br>9|
|||4.3.1<br>Kernel Fusion . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . . . .<br>9|
|||4.3.2<br>Recomputing . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . . . .<br>10|
|||4.3.3<br>Overlapping Communication in DualPipe<br>. . . . . . . . . . .|. . . . . . .<br>11|
|**5**|**Exp**|**eriments**|**12**|
||5.1|Experimental Setup . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . . . .<br>12|
||5.2|Main Results . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . . . .<br>12|
||5.3|Scaling Experiments<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . . . .<br>13|
||5.4|Stability Analysis . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . . . .<br>14|
|**6**|**Con**|**clusion and Outlook**|**15**|
|**A **|**App**|**endix**|**19**|
||A.1|Detailed Model Specifications and Hyper-parameters. . . . . . . . . .|. . . . . . .<br>19|

## [deepseek_2025_mhc::s02::c01]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **Contents**

2

## [deepseek_2025_mhc::s03::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

Deep neural network architectures have undergone rapid evolution since the introduction of ResNets (He et al., 2016a). As illustrated in Fig. 1(a), the structure of a single-layer can be formulated as follows:

<!-- Start of picture text -->
x 𝑙 +1 =  x 𝑙 + F ( x 𝑙 , W 𝑙 ), (1)<br><!-- End of picture text -->

where **x** _𝑙_ and **x** _𝑙_ +1 denote the _𝐶_ -dimensional input and output of the _𝑙_ -th layer, respectively, and F represents the residual function. Although the residual function F has evolved over the past decade to include various operations such as convolution, attention mechanisms, and feed forward networks, the paradigm of the residual connection has maintained its original form. Accompanying the progression of Transformer (Vaswani et al., 2017) architecture, this paradigm has currently established itself as a fundamental design element in large language models (LLMs) (Brown et al., 2020; Liu et al., 2024b; Touvron et al., 2023).

This success is primarily attributed to the concise form of the residual connection. More importantly, early research (He et al., 2016b) revealed that the identity mapping property of the residual connection maintains stability and efficiency during large-scale training. By recursively extending the residual connection across multiple layers, Eq. (1) yields:

<!-- Start of picture text -->
𝐿 −1<br>x 𝐿 =  x 𝑙 + F ( x 𝑖 , W 𝑖 ), (2)<br>∑︁<br>𝑖 = 𝑙<br><!-- End of picture text -->

where _𝐿_ and _𝑙_ correspond to deeper and shallower layers, respectively. The term identity mapping refers to the component **x** _𝑙_ itself, which emphasizes the property that the signal from the shallower layer maps directly to the deeper layer without any modification.

## [deepseek_2025_mhc::s03::c01]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

Recently, studies exemplified by Hyper-Connections (HC) (Zhu et al., 2024) have introduced a new dimension to the residual connection and empirically demonstrated its performance potential. The single-layer architecture of HC is illustrated in Fig. 1(b). By expanding the width of the residual stream and enhancing connection complexity, HC significantly increases topological complexity without altering the computational overhead of individual units regarding FLOPs. Formally, single-layer propagation in HC is defined as:

<!-- Start of picture text -->
x 𝑙 +1 = H 𝑙 res x 𝑙 + H 𝑙 post ⊤ F (H 𝑙 pre x 𝑙 , W 𝑙 ), (3)<br><!-- End of picture text -->

where **x** _𝑙_ and **x** _𝑙_ +1 denote the input and output of the _𝑙_ -th layer, respectively. Unlike the formulation in Eq. (1), the feature dimension of **x** _𝑙_ and **x** _𝑙_ +1 is expanded from _𝐶_ to _𝑛_ × _𝐶_ , where _𝑛_ is the expansion rate. The term H _𝑙_<sup>res</sup> ∈ **R**<sup>_𝑛_×</sup><sup>_𝑛_</sup> represents a learnable mapping that mixes features within the residual stream. Also as a learnable mapping, H _𝑙_<sup>pre</sup> ∈ **R**<sup>1×</sup><sup>_𝑛_</sup> aggregates features from the _𝑛𝐶_ -dim stream into a _𝐶_ -dim layer input, and conversely, H _𝑙_<sup>post</sup> ∈ **R**<sup>1×</sup><sup>_𝑛_</sup> maps the layer output back onto the stream.

## [deepseek_2025_mhc::s03::c02]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

However, as the training scale increases, HC introduces potential risks of instability. The primary concern is that the unconstrained nature of HC compromises the identity mapping property when the architecture extends across multiple layers. In architectures comprising multiple parallel streams, an ideal identity mapping serves as a conservation mechanism. It ensures that the average signal intensity across streams remains invariant during both forward and backward propagation. Recursively extending HC to multiple layers via Eq. (3) yields:

<!-- Start of picture text -->
𝐿 −1 𝐿 −1− 𝑖<br>x 𝐿 = � H 𝐿 res − 𝑖 x 𝑙 + ∑︁ �� � H 𝐿 res − 𝑗 �� H 𝑖 post ⊤ F (H 𝑖 pre x 𝑖 , W 𝑖 ), (4)<br>� 𝐿𝑖 =−1 𝑙 � 𝑖 = 𝑙 � 𝑗 =1 �<br><!-- End of picture text -->

3

## [deepseek_2025_mhc::s03::c03]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

where _𝐿_ and _𝑙_ represent a deeper layer and a shallower layer, respectively. In contrast to Eq. (2), the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>in HC fails to preserve the global mean of the features.This</sup> discrepancy leads to unbounded signal amplification or attenuation, resulting in instability during large-scale training. A further consideration is that, while HC preserves computational efficiency in terms of FLOPs, the hardware efficiency concerning memory access costs for the widened residual stream remains unaddressed in the original design. These factors collectively restrict the practical scalability of HC and hinder its application in large-scale training. To address these challenges, we propose **Manifold-Constrained Hyper-Connections** ( **_m_ HC** ), as shown in Fig. 1(c), a general framework that projects the residual connection space of HC onto a specific manifold to restore the identity mapping property, while incorporating rigorous infrastructure optimization to ensure efficiency. Specifically, _m_ HC utilizes the Sinkhorn-Knopp algorithm (Sinkhorn and Knopp, 1967) to entropically project H _𝑙_<sup>res</sup> onto the Birkhoff polytope. This operation effectively constrains the residual connection matrices within the manifold that is constituted by doubly stochastic matrices. Since the row and column sums of these matrices equal to 1, the operation H _𝑙_<sup>res</sup> **x** _𝑙_ functions as a convex combination of the input features. This characteristic facilitates a well-conditioned signal propagation where the feature mean is conserved, and the signal norm is strictly regularized, effectively mitigating the risk of vanishing or exploding signals. Furthermore, due to the closure of matrix multiplication for doubly stochastic matrices, the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>retains this conservation property.</sup> Consequently, _m_ HC effectively maintains the stability of identity mappings between arbitrary depths. To ensure efficiency, we employ kernel fusion and develop mixed precision kernels utilizing TileLang (Wang et al., 2025). Furthermore, we mitigate the memory footprint through selective recomputing and carefully overlap communication within the DualPipe schedule (Liu et al., 2024b).

## [deepseek_2025_mhc::s03::c04]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **1. Introduction**

Extensive experiments on language model pretraining demonstrate that _m_ HC exhibits exceptional stability and scalability while maintaining the performance advantages of HC. Inhouse large-scale training indicates that _m_ HC supports training at scale and introduces only a 6.7% additional time overhead when expansion rate _𝑛_ = 4.

## [deepseek_2025_mhc::s04::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **2. Related Works**

Architectural advancements in deep learning can be primarily classified into _micro-design_ and _macro-design_ . Micro-design concerns the internal architecture of computational blocks, specifying how features are processed across spatial, temporal, and channel dimensions. In contrast, macro-design establishes the inter-block topological structure, thereby dictating how feature representations are propagated, routed, and merged across distinct layers.

## [deepseek_2025_mhc::s05::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **2. Related Works** > **2.1. Micro Design**

Driven by parameter sharing and translation invariance, convolution initially dominated the processing of structured signals. While subsequent variations such as depthwise separable (Chollet, 2017) and grouped convolutions (Xie et al., 2017) optimized efficiency, the advent of Transformers (Vaswani et al., 2017) established Attention and Feed-Forward Networks (FFNs) as the fundamental building blocks of modern architecture. Attention mechanisms facilitate global information propagation, while FFNs enhance the representational capacity of individual features. To balance performance with the computational demands of LLMs, attention mechanisms have evolved towards efficient variants such as Multi-Query Attention (MQA) (Shazeer, 2019), Grouped-Query Attention (GQA) (Ainslie et al., 2023), and Multi-Head Latent Attention

4

(MLA) (Liu et al., 2024a). Simultaneously, FFNs have been generalized into sparse computing paradigms via Mixture-of-Experts (MoE) (Fedus et al., 2022; Lepikhin et al., 2020; Shazeer et al., 2017), allowing for massive parameter scaling without proportional computational costs.

## [deepseek_2025_mhc::s06::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **2. Related Works** > **2.2. Macro Design**

Macro-design governs the global topology of the network (Srivastava et al., 2015). Following ResNet (He et al., 2016a), architectures such as DenseNet (Huang et al., 2017) and FractalNet (Larsson et al., 2016) aimed to enhance performance by increasing topological complexity through dense connectivity and multi-path structures, respectively. Deep Layer Aggregation (DLA) (Yu et al., 2018) further extended this paradigm by recursively aggregating features across various depths and resolutions.

## [deepseek_2025_mhc::s06::c01]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **2. Related Works** > **2.2. Macro Design**

More recently, the focus of macro-design has shifted toward expanding the width of the residual stream (Chai et al., 2020; Fang et al., 2023; Heddes et al., 2025; Mak and Flanigan, 2025; Menghani et al., 2025; Pagliardini et al., 2024; Xiao et al., 2025; Xie et al., 2023; Zhu et al., 2024). Hyper-Connections (HC) (Zhu et al., 2024) introduced learnable matrices to modulate connection strengths among features at varying depths, while the Residual Matrix Transformer (RMT) (Mak and Flanigan, 2025) replaced the standard residual stream with an outer-product memory matrix to facilitate feature storage. Similarly, MUDDFormer (Xiao et al., 2025) employs multiway dynamic dense connections to optimize cross-layer information flow. Despite their potential, these approaches compromise the inherent identity mapping property of the residual connection, thereby introducing instability and hindering scalability. Furthermore, they incur significant memory access overhead due to expanded feature widths. Building upon HC, the proposed _m_ HC restricts the residual connection space onto a specific manifold to restore the identity mapping property, while also incorporating rigorous infrastructure optimizations to ensure efficiency. This approach enhances stability and scalability while maintaining the topological benefits of expanded connections.

## [deepseek_2025_mhc::s07::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **3. Preliminary**

We first establish the notation used in this work. In the HC formulation, the input to the _𝑙_ -th layer, **x** _𝑙_ ∈ **R**<sup>1×</sup><sup>_𝐶_</sup> , is expanded by a factor of _𝑛_ to construct a hidden matrix **x** _𝑙_ = ( **x**<sup>⊤</sup> _𝑙_ ,0<sup>,</sup><sup>_. . ._,</sup><sup>**x**⊤</sup> _𝑙_ , _𝑛_ −1<sup>)⊤∈</sup><sup>**R**</sup><sup>_𝑛_×</sup><sup>_𝐶_</sup> which can be viewed as _𝑛_ -stream residual. This operation effectively broadens the width of the residual stream. To govern the read-out, write-in, and updating processes of this stream, HC introduces three learnable linear mappings—H _𝑙_<sup>pre</sup> , H _𝑙_<sup>post</sup> ∈ **R**<sup>1×</sup><sup>_𝑛_</sup> , and H _𝑙_<sup>res</sup> ∈ **R**<sup>_𝑛_×</sup><sup>_𝑛_</sup> . These mappings modify the standard residual connection shown in Eq. (1), resulting in the formulation given in Eq. (3).

In the HC formulation, learnable mappings are composed of two parts of coefficients: the input-dependent one and the global one, referred to as dynamic mappings and static mappings, respectively. Formally, HC computes the coefficients as follows:

<!-- Start of picture text -->
x ˜ 𝑙 = RMSNorm( x 𝑙 )<br>H 𝑙 pre =  𝛼 pre 𝑙 · tanh( 𝜃𝑙 pre x ˜ ⊤ 𝑙 ) +  b pre 𝑙 (5)<br>H 𝑙 post =  𝛼 post 𝑙 · tanh( 𝜃𝑙 post x ˜ ⊤ 𝑙 ) +  b post 𝑙<br>H 𝑙 res =  𝛼 res 𝑙 · tanh( 𝜃𝑙 res x ˜ ⊤ 𝑙 ) +  b res 𝑙 ,<br><!-- End of picture text -->

where RMSNorm(·) (Zhang and Sennrich, 2019) is applied to the last dimension, and the scalars _𝛼_<sup>pre</sup> _𝑙_ , _𝛼_<sup>post</sup> _𝑙_ and _𝛼_<sup>res</sup> _𝑙_ ∈ **R** are learnable gating factors initialized to small values. The dynamic

5

## [deepseek_2025_mhc::s07::c01]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **3. Preliminary**

mappings are derived via linear projections parameterized by _𝜃𝑙_<sup>pre</sup> , _𝜃𝑙_<sup>post</sup> ∈ **R**<sup>1×</sup><sup>_𝐶_</sup> and _𝜃𝑙_<sup>res</sup> ∈ **R**<sup>_𝑛_×</sup><sup>_𝐶_</sup> , while the static mappings are represented by learnable biases **b**<sup>pre</sup> _𝑙_ , **b**<sup>post</sup> _𝑙_ ∈ **R**<sup>1×</sup><sup>_𝑛_</sup> and **b**<sup>res</sup> _𝑙_ ∈ **R**<sup>_𝑛_×</sup><sup>_𝑛_</sup> .

It is worth noting that the introduction of these mappings—H _𝑙_<sup>pre</sup> , H _𝑙_<sup>post</sup> , and H _𝑙_<sup>res</sup> —incurs negligible computational overhead, as the typical expansion rate _𝑛_ , e.g. 4, is much smaller than the input dimension _𝐶_ . With this design, HC effectively decouples the information capacity of the residual stream from the layer’s input dimension, which is strongly correlated with the model’s computational complexity (FLOPs). Consequently, HC offers a new avenue for scaling by adjusting the residual stream width, complementing the traditional scaling dimensions of model FLOPs and training data size discussed in pre-training scaling laws (Hoffmann et al., 2022).

Although HC necessitates three mappings to manage the dimensional mismatch between the residual stream and the layer input, preliminary experiments presented in Tab. 1 indicate that the residual mapping H _𝑙_<sup>res</sup> yields the most significant performance gain. This finding underscores the critical importance of effective information exchange within the residual stream.

## [deepseek_2025_mhc::s07::c02]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **3. Preliminary**

Table 1 | **Ablation Study of HC Components.** When a specific mapping (H _𝑙_<sup>pre</sup> , H _𝑙_<sup>post</sup> , or H _𝑙_<sup>res</sup> ) is disabled, we employ a fixed mapping to maintain dimensional consistency: uniform weights of 1/ _𝑛_ for H _𝑙_<sup>pre</sup> , uniform weights of ones for H _𝑙_<sup>post</sup> , and the identity matrix for H _𝑙_<sup>res</sup> .

|H<sup>res</sup><br>_𝑙_|H<sup>pre</sup><br>_𝑙_|H<sup>post</sup><br>_𝑙_|Absolute Loss Gap|
|---|---|---|---|
||||0.0|
|✓|||−0.022|
|✓|✓||−0.025|
|✓|✓|✓|−0.027|

## [deepseek_2025_mhc::s08::c00]
Paper: mHC: Manifold-Constrained Hyper-Connections (2025) | Section: **_m_ HC: Manifold-Constrained Hyper-Connections** > **Abstract** > **3. Preliminary** > **3.1. Numerical Instability**

While the residual mapping H _𝑙_<sup>res</sup> is instrumental for performance, its sequential application poses a significant risk to numerical stability. As detailed in Eq. (4), when HC is extended across multiple layers, the effective signal propagation from layer _𝑙_ to _𝐿_ is governed by the composite mapping<sup>�</sup> _𝑖_<sup>_𝐿_</sup> =<sup>−</sup> 1<sup>_𝑙_H</sup> _𝐿_<sup>res</sup> − _𝑖_<sup>.Since the learnable mapping H</sup> _𝑙_<sup>res</sup> is unconstrained, this composite mapping inevitably deviates from the identity mapping. Consequently, the signal magnitude is prone to explosion or vanishing during both the forward pass and backpropagation. This phenomenon undermines the fundamental premise of residual learning, which relies on unimpeded signal flow, thereby destabilizing the training process in deeper or larger-scale models.

## [deepseek_2025_nsa::s00::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention**

Jingyang Yuan<sup>∗1,2</sup> , Huazuo Gao<sup>1</sup> , Damai Dai<sup>1</sup> , Junyu Luo<sup>2</sup> , Liang Zhao<sup>1</sup> , Zhengyan Zhang<sup>1</sup> , Zhenda Xie<sup>1</sup> , Y. X. Wei<sup>1</sup> , Lean Wang<sup>1</sup> , Zhiping Xiao<sup>3</sup> , Yuqing Wang<sup>1</sup> , Chong Ruan<sup>1</sup> , Ming Zhang<sup>2</sup> , Wenfeng Liang<sup>1</sup> , Wangding Zeng<sup>1</sup>

> 1 **DeepSeek-AI**

> 2 **Key Laboratory for Multimedia Information Processing, School of Computer Science, Peking University, PKU-Anker LLM Lab**

> 3 **University of Washington**

**`{yuanjy, mzhang_cs}@pku.edu.cn` ,** **`{zengwangding, wenfeng.liang}@deepseek.com`**

## [deepseek_2025_nsa::s01::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract**

Long-context modeling is crucial for next-generation language models, yet the high computational cost of standard attention mechanisms poses significant computational challenges. Sparse attention offers a promising direction for improving efficiency while maintaining model capabilities. We present NSA, a Natively trainable Sparse Attention mechanism that integrates algorithmic innovations with hardware-aligned optimizations to achieve efficient long-context modeling. NSA employs a dynamic hierarchical sparse strategy, combining coarse-grained token compression with fine-grained token selection to preserve both global context awareness and local precision. Our approach advances sparse attention design with two key innovations: (1) We achieve substantial speedups through arithmetic intensity-balanced algorithm design, with implementation optimizations for modern hardware. (2) We enable end-to-end training, reducing pretraining computation without sacrificing model performance. As shown in Figure 1, experiments show the model pretrained with NSA maintains or exceeds Full Attention models across general benchmarks, long-context tasks, and instruction-based reasoning. Meanwhile, NSA achieves substantial speedups over Full Attention on 64k-length sequences across decoding, forward propagation, and backward propagation, validating its efficiency throughout the model lifecycle.

## [deepseek_2025_nsa::s02::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

The research community increasingly recognizes long-context modeling as a crucial capability for next-generation large language models, driven by diverse real-world applications ranging from in-depth reasoning (DeepSeek-AI, 2025; Zelikman et al., 2022), repository-level code generation (Zhang et al., 2023a; Zhang et al.) and multi-turn autonomous agent systems (Park et al., 2023). Recent breakthroughs, including OpenAI’s o-series models, DeepSeek-R1 (DeepSeek-AI, 2025), and Gemini 1.5 Pro (Google et al., 2024), enabling models to process entire codebases, lengthy documents, maintain coherent multi-turn conversations over thousands of tokens, and perform complex reasoning across long-range dependencies. However, the high complexity (Zaheer et al., 2020) of vanilla Attention (Vaswani et al., 2017) mechanisms emerges as a critical

*Contribution during internship at DeepSeek-AI.

<!-- Start of picture text -->
Performance on Benchmarks Speed on Stages<br>13.0<br>Full Attention 11.6×<br>0.5 NSA 11.0<br>9.0×<br>9.0<br>0.4<br>7.0<br>0.3 6.0×<br>5.0<br>0.2<br>3.0<br>0.1<br>1.0<br>0.0<br>General LongBench Reasoning Decode Forward Backward<br>Score<br>Speedup Ratio<br><!-- End of picture text -->

Figure 1 | Comparison of performance and efficiency between Full Attention model and our NSA. Left: Despite being sparse, NSA surpasses Full Attention baseline on average across general benchmarks, long-context tasks, and reasoning evaluation. Right: For 64k-length sequence processing, NSA achieves substantial computational speedup compared to Full Attention in all stages: decoding, forward propagation, and backward propagation.

## [deepseek_2025_nsa::s02::c01]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

latency bottleneck as sequence length increases. Theoretical estimates indicate that attention computation with softmax architectures accounts for 70–80% of total latency when decoding 64k-length contexts, underscoring the urgent need for more efficient attention mechanisms.

A natural approach to efficient long-context modeling is to take advantage of the inherent sparsity of softmax attention (Ge et al., 2023; Jiang et al., 2023), where selectively computing critical query-key pairs can significantly reduce computational overhead while preserving performance. Recent advances demonstrate this potential through diverse strategies: KV-cache eviction methods (Li et al., 2024; Zhang et al., 2023b; Zhou et al., 2024), blockwise KV-cache selection methods (Gao et al., 2024; Tang et al., 2024; Xiao et al., 2024a), and sampling, clustering or hashing-based selection methods (Chen et al., 2024b; Desai et al., 2024; Liu et al., 2024). Despite these promising strategies, existing sparse attention methods often fall short in practical deployments. Many approaches fail to achieve speedups comparable to their theoretical gains; moreover, most methods lack effective training-time support to fully exploit the sparsity patterns of attention.

## [deepseek_2025_nsa::s02::c02]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

To address these limitations, the deployment of effective sparse attention must tackle two key challenges: (1) **_Hardware-aligned inference speedup_** : Converting theoretical computation reductions into actual speed improvements requires hardware-friendly algorithm design during both prefilling and decoding stages to mitigate memory access and hardware scheduling bottlenecks; (2) **_Training-aware algorithm design_** : Enabling end-to-end computation with trainable operators to reduce training costs while maintaining model performance. These requirements are crucial for real-world applications to achieve fast long-context inference or training. When considering both aspects, existing methods still exhibit a noticeable gap.

To achieve more effective and efficient sparse attention, we present NSA, a Natively trainable Sparse Attention architecture that integrates hierarchical token modeling. As shown in Figure 2, NSA reduces per-query computation by organizing keys and values into temporal blocks and processing them through three attention paths: compressed coarse-grained tokens, selectively retained fine-grained tokens, and sliding windows for local contextual information. Then

2

<!-- Start of picture text -->
Native Sparse Attention Mechanism<br>Split to Continuous Blocks<br>Compressed Attention Mask<br>Compress Selection<br>Compression<br>Sliding Selected Attention Mask<br>Compressed Attention Selected Attention Sliding Attention<br>Sliding Attention Mask<br>Output Output Output<br>Gated Output Attention Score Query Token Activated Token Evicted Token Ignored Token<br>...<br>Concat<br>Top-n Selection<br><!-- End of picture text -->

## [deepseek_2025_nsa::s02::c03]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

Figure 2 | Overview of NSA’s architecture. Left: The framework processes input sequences through three parallel attention branches: For a given query, preceding keys and values are processed into compressed attention for coarse-grained patterns, selected attention for important token blocks, and sliding attention for local context. Right: Visualization of different attention patterns produced by each branch. Green areas indicate regions where attention scores need to be computed, while white areas represent regions that can be skipped.

we implement specialized kernels to maximize its practical efficiency. NSA introduces two core innovations corresponding to the key requirements above: (1) Hardware-aligned system: Optimize blockwise sparse attention for Tensor Core utilization and memory access, ensuring balanced arithmetic intensity. (2) Training-aware design: Enable stable end-to-end training through efficient algorithms and backward operators. This optimization enables NSA to support both efficient deployment and end-to-end training.

## [deepseek_2025_nsa::s02::c04]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **1. Introduction**

We evaluate NSA through comprehensive experiments on real-world language corpora. Pretraining on a 27B-parameter transformer backbone with 260B tokens, we assess NSA’s performance across general language evaluations, long-context evaluations, and chain-of-thought reasoning evaluation. We further compare the kernel speed on A100 GPUs with optimized Triton (Tillet et al., 2019) implementations. Experimental results demonstrate that NSA achieves comparable or superior performance to full attention baseline, while outperforming existing sparse attention approaches. Additionally, NSA delivers substantial speedups across decoding, forward, and backward stages compared to Full Attention, with the speedup ratio increasing for longer sequences. These results validate that our hierarchical sparse attention design effectively balances model capability and computational efficiency.

## [deepseek_2025_nsa::s03::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **2. Rethinking Sparse Attention Methods**

Modern sparse attention methods have made significant strides in reducing the theoretical computational complexity of transformer models. However, most approaches predominantly apply sparsity during inference while retaining a pretrained Full Attention backbone, potentially introducing architectural bias that limits their ability to fully exploit sparse attention’s advantages. Before introducing our native sparse architecture, we systematically analyze these limitations through two critical lenses.

## [deepseek_2025_nsa::s04::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **2. Rethinking Sparse Attention Methods** > **2.1. The Illusion of Efficient Inference**

Despite achieving sparsity in attention computation, many methods fail to achieve corresponding reductions in inference latency, primarily due to two challenges:

3

**Phase-Restricted Sparsity.** Methods such as H2O (Zhang et al., 2023b) apply sparsity during autoregressive decoding while requiring computationally intensive pre-processing (e.g. attention map calculation, index building) during prefilling. In contrast, approaches like MInference (Jiang et al., 2024) focus solely on prefilling sparsity. These methods fail to achieve acceleration across all inference stages, as at least one phase remains computational costs comparable to Full Attention. The phase specialization reduces the speedup ability of these methods in prefilling-dominated workloads like book summarization and code completion, or decoding-dominated workloads like long chain-of-thought (Wei et al., 2022) reasoning.

## [deepseek_2025_nsa::s04::c01]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **2. Rethinking Sparse Attention Methods** > **2.1. The Illusion of Efficient Inference**

**Incompatibility with Advanced Attention Architecture.** Some sparse attention methods fail to adapt to modern decoding efficient architectures like Mulitiple-Query Attention (MQA) (Shazeer, 2019) and Grouped-Query Attention (GQA) (Ainslie et al., 2023), which significantly reduced the memory access bottleneck during decoding by sharing KV across multiple query heads. For instance, in approaches like Quest (Tang et al., 2024), each attention head independently selects its KV-cache subset. Although it demonstrates consistent computation sparsity and memory access sparsity in Multi-Head Attention (MHA) models, it presents a different scenario in models based on architectures like GQA, where the memory access volume of KV-cache corresponds to the union of selections from all query heads within the same GQA group. This architectural characteristic means that while these methods can reduce computation operations, the required KV-cache memory access remains relatively high. This limitation forces a critical choice: while some sparse attention methods reduce computation, their scattered memory access pattern conflicts with efficient memory access design from advanced architectures.

These limitations arise because many existing sparse attention methods focus on KV-cache reduction or theoretical computation reduction, but struggle to achieve significant latency reduction in advanced frameworks or backends. This motivates us to develop algorithms that combine both advanced architectural and hardware-efficient implementation to fully leverage sparsity for improving model efficiency.

## [deepseek_2025_nsa::s05::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **2. Rethinking Sparse Attention Methods** > **2.2. The Myth of Trainable Sparsity**

Our pursuit of native trainable sparse attention is motivated by two key insights from analyzing inference-only approaches: (1) **_Performance Degradation_** : Applying sparsity post-hoc forces models to deviate from their pretrained optimization trajectory. As demonstrated by Chen et al. (2024b), top 20% attention can only cover 70% of the total attention scores, rendering structures like retrieval heads in pretrained models vulnerable to pruning during inference. (2) **_Training Efficiency Demands_** : Efficient handling of long-sequence training is crucial for modern LLM development. This includes both pretraining on longer documents to enhance model capacity, and subsequent adaptation phases such as long-context fine-tuning and reinforcement learning. However, existing sparse attention methods primarily target inference, leaving the computational challenges in training largely unaddressed. This limitation hinders the development of more capable long-context models through efficient training. Additionally, efforts to adapt existing sparse attention for training also expose challenges:

**Non-Trainable Components.** Discrete operations in methods like ClusterKV (Liu et al., 2024) (includes k-means clustering) and MagicPIG (Chen et al., 2024b) (includes SimHash-based selecting) create discontinuities in the computational graph. These non-trainable components prevent gradient flow through the token selection process, limiting the model’s ability to learn optimal sparse patterns.

**Inefficient Back-propagation.** Some theoretically trainable sparse attention methods suffer

4

## [deepseek_2025_nsa::s05::c01]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **2. Rethinking Sparse Attention Methods** > **2.2. The Myth of Trainable Sparsity**

from practical training inefficiencies. Token-granular selection strategy used in approaches like HashAttention (Desai et al., 2024) leads to the need to load a large number of individual tokens from the KV cache during attention computation. This non-contiguous memory access prevents efficient adaptation of fast attention techniques like FlashAttention, which rely on contiguous memory access and blockwise computation to achieve high throughput. As a result, implementations are forced to fall back to low hardware utilization, significantly degrading training efficiency.

## [deepseek_2025_nsa::s06::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **2. Rethinking Sparse Attention Methods** > **2.3. Native Sparsity as an Imperative**

These limitations in inference efficiency and training viability motivate our fundamental redesign of sparse attention mechanisms. We propose NSA, a natively sparse attention framework that addresses both computational efficiency and training requirements. In the following sections, we detail the algorithmic design and operator implementation of NSA.

## [deepseek_2025_nsa::s07::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **3. Methodology**

Our technical approach spans algorithm design and kernel optimization. In the following subsections, we first introduce the background of our methodology. Then we present the overall framework of NSA, followed by its key algorithmic components. Finally, we detail our hardware-optimized kernel design that maximizes practical efficiency.

## [deepseek_2025_nsa::s08::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **3. Methodology** > **3.1. Background**

**Attention Mechanism** is widely used in language modeling where each query token **q** _𝑡_ computes relevance scores against all preceding keys **k** : _𝑡_ to generate a weighted sum of values **v** : _𝑡_ . Formally, for an input sequence of length _𝑡_ , the attention operation is defined as:

<!-- Start of picture text -->
o 𝑡 = Attn � q 𝑡 ,  k : 𝑡 ,  v : 𝑡 � (1)<br><!-- End of picture text -->

where Attn denotes the attention function:

<!-- Start of picture text -->
q ⊤ 𝑡 k 𝑖<br>𝛼𝑡 , 𝑖 v 𝑖<br>Attn � q 𝑡 ,  k : 𝑡 ,  v : 𝑡 � = ∑︁ 𝑡 , 𝛼𝑡 , 𝑖 = 𝑒 √ 𝑑𝑘 . (2)<br>𝑖 =1 � 𝑡𝑗 =1 𝛼𝑡 , 𝑗<br><!-- End of picture text -->

Here, _𝛼𝑡_ , _𝑖_ represents the attention weight between **q** _𝑡_ and **k** _𝑖_ , and _𝑑𝑘_ is the feature dimension of keys. As sequence length increases, attention computation becomes increasingly dominant in the overall computational cost, presenting significant challenges for long-context processing.

**Arithmetic Intensity** is the ratio of compute operations to memory accesses. It intrinsically shapes algorithm optimization on hardware. Each GPU has a critical arithmetic intensity determined by its peak compute capability and memory bandwidth, calculated as the ratio of these two hardware limits. For computation tasks, arithmetic intensity above this critical threshold becomes compute-bound (limited by GPU FLOPS), while below it becomes memorybound (limited by memory bandwidth).

## [deepseek_2025_nsa::s08::c01]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **3. Methodology** > **3.1. Background**

Specifically for causal self-attention mechanism, during training and prefilling phases, batched matrix multiplications and attention computations exhibit high arithmetic intensity, making these stages compute-bound on modern accelerators. In contrast, auto-regressive decoding becomes memory-bandwidth constrained because it generates one token per forward pass while requiring loading the entire key-value cache, resulting in low arithmetic intensity.

5

This leads to different optimization goals — reducing computation cost during training and prefilling, while reducing memory access during decoding.

## [deepseek_2025_nsa::s09::c00]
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

## [deepseek_2025_nsa::s10::c00]
Paper: Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention (NSA) (2025) | Section: **Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention** > **Abstract** > **3. Methodology** > **3.3. Algorithm Design**

In this subsection, we introduce the design of our remapping strategies _𝑓𝐾_ and _𝑓𝑉_ : token compression, token selection, and sliding window.

## [deepseek_2025_v32_dsa::s00::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models**

DeepSeek-AI

```
research@deepseek.com
```

## [deepseek_2025_v32_dsa::s01::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract**

We introduce DeepSeek-V3.2, a model that harmonizes high computational efficiency with superior reasoning and agent performance. The key technical breakthroughs of DeepSeek-V3.2 are as follows: **(1) DeepSeek Sparse Attention (DSA)** : We introduce DSA, an efficient attention mechanism that substantially reduces computational complexity while preserving model performance in long-context scenarios. **(2) Scalable Reinforcement Learning Framework** : By implementing a robust reinforcement learning protocol and scaling post-training compute, DeepSeek-V3.2 performs comparably to GPT-5. Notably, our high-compute variant, DeepSeek-V3.2-Speciale, surpasses GPT-5 and exhibits reasoning proficiency on par with Gemini-3.0-Pro, achieving gold-medal performance in both the 2025 International Mathematical Olympiad (IMO) and the International Olympiad in Informatics (IOI). **(3) Large-Scale Agentic Task Synthesis Pipeline** : To integrate reasoning into tool-use scenarios, we developed a novel synthesis pipeline that systematically generates training data at scale. This methodology facilitates scalable agentic post-training, yielding substantial improvements in generalization and instruction-following robustness within complex, interactive environments.

## [deepseek_2025_v32_dsa::s01::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract**

<!-- Start of picture text -->
DeepSeek-V3.2-Speciale DeepSeek-V3.2-Thinking GPT-5-High Claude-4.5-Sonnet Gemini-3.0-Pro<br>100 96.093.1 94.6 95.0 99.2 97.5 3000<br>90.2 2701 2708<br>87.0 88.3<br>2537 84.7  85.4<br>2500<br>80 79.2 2386 80.380.2<br>73.174.9 77.2 76.2<br>2000<br>60<br>54.2<br>1480 1500<br>46.4<br>42.8<br>40 37.7 35.2 35.2 38.6 36.4<br>30.6 1000<br>29.0<br>25.1 26.3<br>20<br>13.7 500<br>0 0<br>AIME 2025 HMMT 2025 HLE Codeforces SWE Terminal 2 Tool<br>(Pass@1) (Pass@1) (Pass@1) (Rating) Verified Bench 2.0 Bench Decathlon<br>(Resolved) (Acc) (Pass@1) (Pass@1)<br>Reasoning Capabilities Agentic Capabilities<br>Codeforces Rating<br>Accuracy / Pass@1 (%)<br><!-- End of picture text -->

Figure 1 | Benchmark of DeepSeek-V3.2 and its counterparts. For HMMT 2025, we report the February competition, consistent with the baselines. For HLE, we report the text-only subset.

## [deepseek_2025_v32_dsa::s02::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **1. Introduction**

The release of reasoning models (DeepSeek-AI, 2025; OpenAI, 2024a) marked a pivotal moment in the evolution of Large Language Models (LLMs), catalyzing a substantial leap in overall performance across the verifiable fields. Since this milestone, the capabilities of LLMs have advanced rapidly. However, a distinct divergence has emerged in the past months. While the open-source community (MiniMax, 2025; MoonShot, 2025; Qwen, 2025; ZhiPu-AI, 2025) continues to make strides, the performance trajectory of closed-source proprietary models (Anthropic, 2025b; DeepMind, 2025a; OpenAI, 2025) has accelerated at a significantly steeper rate. Consequently, rather than converging, the performance gap between closed-source and opensource models appears to be widening, with proprietary systems demonstrating increasingly superior capabilities in complex tasks.

Through our analysis, we identify three critical deficiencies that limit the capability of opensource models in complex tasks. First, architecturally, the predominant reliance on vanilla attention (Vaswani et al., 2017) mechanisms severely constrains efficiency for long sequences. This inefficiency poses a substantial obstacle to both scalable deployment and effective posttraining. Second, regarding resource allocation, open-source models suffer from insufficient computational investment during the post-training phase, limiting their performance on hard tasks. Finally, in the context of AI agents, open-source models demonstrate a marked lag in generalization and instruction-following capabilities compared to their proprietary counterparts (EvalSys, 2025; Li et al., 2025; Luo et al., 2025), hindering their effectiveness in real deployment.

## [deepseek_2025_v32_dsa::s02::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **1. Introduction**

To address these critical limitations, we first introduce DSA, a highly efficient attention mechanism designed to substantially reduce computational complexity. This architecture effectively addresses the efficiency bottleneck, preserving model performance even in longcontext scenarios. Second, we develop a stable and scalable RL protocol that allows for significant computational expansion during the post-training phase. Notably, this framework allocates a post-training computational budget exceeding 10% of the pre-training cost, unlocking advanced capabilities. Thirdly, we propose a novel pipeline to foster generalizable reasoning in tool-use scenarios. First, we implement a cold-start phase utilizing the DeepSeek-V3 (DeepSeek-AI, 2024) methodology to unify reasoning and tool-use within single trajectories. Subsequently, we advance to large-scale agentic task synthesis, where we generate over 1,800 distinct environments and 85,000 complex prompts. This extensive synthesized data drives the RL process, significantly enhancing the model’s generalization and instruction-following capability in the agent context.

## [deepseek_2025_v32_dsa::s02::c02]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **1. Introduction**

DeepSeek-V3.2 achieves similar performance with Kimi-k2-thinking and GPT-5 across multiple reasoning benchmarks. Furthermore, DeepSeek-V3.2 significantly advances the agentic capabilities of open models, demonstrating exceptional proficiency on the long-tail agent tasks introduced in EvalSys (2025); Li et al. (2025); Luo et al. (2025). DeepSeek-V3.2 emerges as a highly cost-efficient alternative in agent scenarios, significantly narrowing the performance gap between open and frontier proprietary models while incurring substantially lower costs. Notably, with the aim of pushing the boundaries of open models in the reasoning domain, we relaxed the length constraints to develop DeepSeek-V3.2-Speciale. As a result, DeepSeek-V3.2Speciale achieves performance parity with the leading closed-source system, Gemini-3.0-Pro (DeepMind, 2025b). It shows gold-medal performance in the IOI 2025, ICPC World Final 2025, IMO 2025, and CMO 2025.

2

## [deepseek_2025_v32_dsa::s03::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

DeepSeek-V3.2 uses exactly the same architecture as DeepSeek-V3.2-Exp. Compared with DeepSeek-V3.1-Terminus, the last version of DeepSeek-V3.1, the only architectural modification of DeepSeek-V3.2 is the introduction of DeepSeek Sparse Attention (DSA) through continued training.

**Prototype of DSA.** The prototype of DSA primarily consists of two components: a lightning indexer and a fine-grained token selection mechanism.

The **lightning indexer** computes the index score _𝐼𝑡_ , _𝑠_ between the query token **h** _𝑡_ ∈ **R**<sup>_𝑑_</sup> and a preceding token **h** _𝑠_ ∈ **R**<sup>_𝑑_</sup> , determining which tokens to be selected by the query token:

<!-- Start of picture text -->
𝐻 𝐼<br>𝐼𝑡 , 𝑠 = ∑︁ 𝑤𝑡 𝐼 , 𝑗 · ReLU � q 𝑡 𝐼 , 𝑗 ·  k 𝑠 𝐼 � , (1)<br>𝑗 =1<br><!-- End of picture text -->

where _𝐻_<sup>_𝐼_</sup> denotes the number of indexer heads; **q** _𝑡_<sup>_𝐼_</sup> , _𝑗_<sup>∈</sup><sup>**R**</sup><sup>_𝑑𝐼_and</sup><sup>_𝑤_</sup> _𝑡_<sup>_𝐼_</sup> , _𝑗_<sup>∈</sup><sup>**R**are derived from the</sup> query token **h** _𝑡_ ; and **k** _𝑠_<sup>_𝐼_∈</sup><sup>**R**</sup><sup>_𝑑𝐼_is derived from the preceding token</sup><sup>**h**</sup><sup>_𝑠_.We choose ReLU as the</sup> activation function for throughput consideration. Given that the lightning indexer has a small number of heads and can be implemented in FP8, its computational efficiency is remarkable.

Given the index scores { _𝐼𝑡_ , _𝑠_ } for each query token **h** _𝑡_ , our **fine-grained token selection mechanism** retrieves only the key-value entries { **c** _𝑠_ } corresponding to the top-k index scores. Then, the attention output **u** _𝑡_ is computed by applying the attention mechanism between the query token **h** _𝑡_ and the sparsely selected key-value entries { **c** _𝑠_ }:

## [deepseek_2025_v32_dsa::s03::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.1. DeepSeek Sparse Attention**

<!-- Start of picture text -->
u 𝑡 = Attn � h 𝑡 , � c 𝑠 �� 𝐼𝑡 , 𝑠 ∈ Top-k� 𝐼𝑡 ,:���. (2)<br><!-- End of picture text -->

**Instantiate DSA Under MLA.** For the consideration of continued training from DeepSeekV3.1-Terminus, we instantiate DSA based on MLA (DeepSeek-AI, 2024) for DeepSeek-V3.2. At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency (Yuan et al., 2025). Therefore, we implement DSA based on the MQA (Shazeer, 2019) mode of MLA<sup>1</sup> , where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token. The DSA architecture based on MLA is illustrated in Figure 2. We also provide an open-source implementation of DeepSeek-V3.2<sup>2</sup> to specify the details unambiguously.

## [deepseek_2025_v32_dsa::s04::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **_2.1.1. Continued Pre-Training_**

Starting from a base checkpoint of DeepSeek-V3.1-Terminus, whose context length has been extended to 128K, we perform continued pre-training followed by post-training to create DeepSeekV3.2.

The continued pre-training of DeepSeek-V3.2 consists of two training stages. For both stages, the distribution of training data is totally aligned with the 128K long context extension data used for DeepSeek-V3.1-Terminus.

> 1We illustrate the difference between the MQA and MHA modes of MLA in Appendix A.

> 2 `https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference`

3

<!-- Start of picture text -->
···  ···<br>Output Hidden  𝐮𝐮𝑡𝑡 ·· ·<br>𝐶𝐶 }<br>{𝐨𝐨𝑡𝑡,𝑖𝑖 {𝐨𝐨𝑡𝑡,𝑖𝑖}<br>Multi-Query Attention (Core Attention)<br>···<br>Top-k Selector<br>𝑅𝑅 ]} concatenate<br>{[𝐪𝐪𝑡𝑡,𝑖𝑖𝐴𝐴 ; 𝐪𝐪𝑡𝑡,𝑖𝑖<br>Lightning<br>𝐴𝐴 } ··· 𝑅𝑅 concatenate ]} ··· Indexer<br>{𝐪𝐪𝑡𝑡,𝑖𝑖 {[𝐜𝐜𝑡𝑡𝐾 𝐾 ; 𝐤𝐤𝑡𝑡<br>𝑅𝑅 }<br>apply RoPE 𝐾 ···<br>{𝐪𝐪𝑡𝑡,𝑖𝑖<br>𝐶𝐶 } partially 𝐼𝐼 } partially 𝐼𝐼 𝐼𝐼 }<br>{𝐪𝐪𝑡𝑡,𝑖𝑖 apply RoPE 𝑅𝑅 {𝑤𝑤𝑡𝑡,𝑗𝑗<br>··· 𝐤𝐤𝑡𝑡 𝐜𝐜𝑡𝑡 apply RoPE {𝐪𝐪𝑡𝑡,𝑗𝑗 apply RoPE 𝐤𝐤𝑡𝑡<br>𝑄𝑄<br>𝐜𝐜𝑡𝑡 ···  ···<br>Input Hidden  𝐡𝐡𝑡𝑡<br>Figure 2 | Attention architecture of DeepSeek-V3.2, where DSA is instantiated under MLA. The | Attention architecture of DeepSeek-V3.2, where DSA is instantiated under MLA. The Attention architecture of DeepSeek-V3.2, where DSA is instantiated under MLA. The<br><!-- End of picture text -->

Figure 2 | Attention architecture of DeepSeek-V3.2, where DSA is instantiated under MLA. The | Attention architecture of DeepSeek-V3.2, where DSA is instantiated under MLA. The Attention architecture of DeepSeek-V3.2, where DSA is instantiated under MLA. The green part illustrates how DSA selects the top-k key-value entries according to the indexer.

## [deepseek_2025_v32_dsa::s04::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **_2.1.1. Continued Pre-Training_**

**Dense Warm-up Stage.** We first use a short warm-up stage to initialize the lightning indexer. In this stage, we keep dense attention and freeze all model parameters except for the lightning indexer. To align the indexer outputs with the main attention distribution, for the _𝑡_ -th query token, we first aggregate the main attention scores by summing across all attention heads. This sum is then L1-normalized along the sequence dimension to produce a target distribution _𝑝𝑡_ ,: ∈ **R**<sup>_𝑡_</sup> . Based on _𝑝𝑡_ ,:, we set a KL-divergence loss as the training objective of the indexer:

<!-- Start of picture text -->
L 𝐼 = ∑︁ D KL � 𝑝𝑡 ,: �� Softmax� 𝐼𝑡 ,:��. (3)<br>𝑡<br><!-- End of picture text -->

For warm-up, we use a learning rate of 10<sup>−3</sup> . We train the indexer for only 1000 steps, with each step consisting of 16 sequences of 128K tokens, resulting in a total of 2.1B tokens.

**Sparse Training Stage.** Following indexer warm-up, we introduce the fine-grained token selection mechanism and optimize all model parameters to adapt the model to the sparse pattern of DSA. In this stage, we also keep aligning the indexer outputs to the main attention distribution, but considering only the selected token set S _𝑡_ = � _𝑠_ �� _𝐼𝑡_ , _𝑠_ ∈ Top-k� _𝐼𝑡_ ,:��:

<!-- Start of picture text -->
L 𝐼 = ∑︁ D KL � 𝑝𝑡 ,S 𝑡 �� Softmax� 𝐼𝑡 ,S 𝑡 ��. (4)<br>𝑡<br><!-- End of picture text -->

## [deepseek_2025_v32_dsa::s04::c02]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **_2.1.1. Continued Pre-Training_**

It is worth noting that we detach the indexer input from the computational graph for separate optimization. The training signal of the indexer is from only L<sup>_𝐼_</sup> , while the optimization of the main model is according to only the language modeling loss. In this sparse training stage, we use a learning rate of 7.3 × 10<sup>−6</sup> , and select 2048 key-value tokens for each query token. We train both the main model and the indexer for 15000 steps, with each step consisting of 480 sequences of 128K tokens, resulting in a total of 943.7B tokens.

4

## [deepseek_2025_v32_dsa::s05::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.2. Parity Evaluation**

**Standard Benchmark** In September 2025, we evaluate DeepSeek-V3.2-Exp on a suite of benchmarks, which focus on diverse capabilities, and compare it with DeepSeek-V3.1-Terminus showing similar performance. While DeepSeek V3.2 Exp significantly improves computational efficiency on long sequences, we do not observe substantial performance degradation compared with DeepSeek-V3.1-Terminus, on both short- and long-context tasks.

**Human Preference** Given that direct human preference assessments are inherently susceptible to bias, we employ ChatbotArena as an indirect evaluation framework to approximate user preferences for the newly developed base models. Both DeepSeek-V3.1-Terminus and DeepSeek-V3.2-Exp share an identical post-training strategy, and their Elo scores, obtained from evaluations conducted on 10 November 2025, are closely matched. These results suggest that the new base model achieves performance on par with the previous iteration, despite incorporating a sparse attention mechanism.

**Long Context Eval** Following the release of DeepSeek-V3.2-Exp, several independent long-context evaluations were conducted using previously unseen test sets. A representative benchmark is AA-LCR<sup>3</sup> , in which DeepSeek-V3.2-Exp scores four points higher than DeepSeek-V3.1Terminus in reasoning mode. In the Fiction.liveBench evaluation<sup>4</sup> , DeepSeek-V3.2-Exp consistently outperforms DeepSeek-V3.1-Terminus across multiple metrics. This evidence indicates the base checkpoint of DeepSeek-V3.2-Exp does not regress on long context tasks.

## [deepseek_2025_v32_dsa::s06::c00]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **2. DeepSeek-V3.2 Architecture** > **2.3. Inference Costs**

DSA reduces the core attention complexity of the main model from O<sup>�</sup> _𝐿_<sup>2�</sup> to O( _𝐿𝑘_ ), where _𝑘_ (≪ _𝐿_ ) is the number of selected tokens. Although the lightning indexer still has a complexity of O<sup>�</sup> _𝐿_<sup>2�</sup> , it requires much less computation compared with MLA in DeepSeek-V3.1-Terminus. Combined with our optimized implementation, DSA achieves a significant end-to-end speedup in long-context scenarios. Figure 3 presents how token costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2 vary with the token position in the sequence. These costs are estimated from benchmarking the actual service deployed on H800 GPUs, at a rental price of 2 USD per GPU hour. Note that for short-sequence prefilling, we specially implement a masked MHA mode to simulate DSA, which can achieve higher efficiency under short-context conditions.

## [deepseek_2025_v32_dsa::s07::c00]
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

## [deepseek_2025_v32_dsa::s07::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **3. Post-Training**

pre-trained DeepSeek-V3.2 base checkpoint. In addition to writing tasks and general questionanswering, our framework encompasses six specialized domains: mathematics, programming, general logical reasoning, general agentic tasks, agentic coding, and agentic search, with all the domains supporting both thinking and non-thinking modes. Each specialist is trained with largescale Reinforcement Learning (RL) computing. Furthermore, we employ different models to generate training data for long chain-of-thought reasoning (thinking mode) and direct response generation (non-thinking mode). Once the specialist models are prepared, they are used to produce the domain-specific data for the final checkpoint. Experimental results demonstrate that models trained on the distilled data achieve performance levels only marginally below those of domain-specific specialists, with the performance gap being effectively eliminated through subsequent RL training.

**Mixed RL Training** For DeepSeek-V3.2, we still adopt Group Relative Policy Optimization (GRPO) (DeepSeek-AI, 2025; Shao et al., 2024) as the RL training algorithm. As DeepSeekV3.2-Exp, we merge reasoning, agent, and human alignment training into one RL stage. This approach effectively balances performance across diverse domains while circumventing the catastrophic forgetting issues commonly associated with multi-stage training paradigms. For reasoning and agent tasks, we employ rule-based outcome reward, length penalty, and language consistency reward. For general tasks, we employ a generative reward model where each prompt has its own rubrics for evaluation.

## [deepseek_2025_v32_dsa::s07::c02]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **3. Post-Training**

**DeepSeek-V3.2 and DeepSeek-V3.2-Speciale** DeepSeek-V3.2 integrates reasoning, agent, and human alignment data distilled from specialists, undergoing thousands of steps of continued RL training to reach the final checkpoints. To investigate the potential of extended thinking, we also developed an experimental variant, DeepSeek-V3.2-Speciale. This model was trained exclusively on reasoning data with a reduced length penalty during RL. Additionally, we incorporated the dataset and reward method from DeepSeekMath-V2 (Shao et al., 2025) to enhance capabilities in mathematical proofs.

We would like to highlight our efforts in how to create a stable recipe to scale up RL compute in Section 3.1, and how to integrate thinking into agentic tasks in Section 3.2

6

## [deepseek_2025_v32_dsa::s08::c00]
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

## [deepseek_2025_v32_dsa::s08::c01]
Paper: DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models (DSA) (2025) | Section: **DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models** > **Abstract** > **3. Post-Training** > **3.1. Scaling GRPO**

<!-- Start of picture text -->
D KL � 𝜋𝜃 ( 𝑜𝑖 , 𝑡 ) �� 𝜋 ref( 𝑜𝑖 , 𝑡 )� = 𝜋𝜃 ( 𝑜𝑖 , 𝑡 | 𝑞 ,  𝑜𝑖 , <𝑡 ) . (7)<br>𝜋 old( 𝑜𝑖 , 𝑡 | 𝑞 ,  𝑜𝑖 , <𝑡 ) � 𝜋𝜋 ref 𝜃 (( 𝑜𝑜𝑖 , 𝑖𝑡 , 𝑡 || 𝑞𝑞 ,,  𝑜 𝑜𝑖 , 𝑖<𝑡 , <𝑡 )) − log 𝜋 𝜋 ref 𝜃 ( ( 𝑜 𝑜 𝑖 , 𝑖 𝑡 , 𝑡 | | 𝑞 𝑞 , ,  𝑜  𝑜 𝑖 , 𝑖 <𝑡 , <𝑡 ) ) − 1 �<br><!-- End of picture text -->

As a direct result of this adjustment, the gradient of this KL estimator becomes unbiased, which eliminates systematic estimation errors, thereby facilitating stable convergence. This contrasts sharply with the original K3 estimator, particularly when the sampled tokens have substantially lower probabilities under the current policy than the reference policy, i.e., _𝜋𝜃_ ≪ _𝜋_ ref. In such cases, the gradient of the K3 estimator assigns disproportionately large, unbounded weights to maximize the likelihood of these tokens, resulting in noisy gradient updates that accumulate to degrade sample quality in subsequent iterations and lead to unstable training dynamics. In practice, we find that different domains benefit from varying strengths of KL regularization. For certain domains, such as mathematics, applying a relatively weak KL penalty or even omitting it entirely can yield improved performance.

**Off-Policy Sequence Masking** To improve the efficiency of RL systems, we typically generate a large batch of rollout data, which is subsequently split into multiple mini-batches for several gradient update steps. This practice inherently introduces off-policy behavior. Additionally, inference frameworks used for efficient data generation are often highly optimized, which may differ in implementation details from training frameworks. Such training-inference inconsistency

7

## [deepseek_2026_engram::s00::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models**

Xin Cheng<sup>1,2∗</sup> , Rui Tian<sup>2∗</sup> , Wangding Zeng<sup>2</sup> , Damai Dai<sup>2</sup> , Qinyu Chen<sup>2</sup> , Bingxuan Wang<sup>2</sup> , Zhenda Xie<sup>2</sup> , Kezhao Huang<sup>2</sup> , Xingkai Yu<sup>2</sup> Chengqi Deng<sup>2</sup> , Shangyan Zhou<sup>2</sup> , Chenggang Zhao<sup>2</sup> , Zhewen Hao<sup>2</sup> Yukun Li<sup>2</sup> , Han Zhang<sup>2</sup> , Zhengyan Zhang<sup>2</sup> , Yixuan Wei<sup>2</sup> , M.Y Xu<sup>2</sup> Huishuai Zhang<sup>1</sup> , Dongyan Zhao<sup>1</sup> , Wenfeng Liang<sup>2</sup>

> 1 **Peking University** 2 **DeepSeek-AI**

**{zhanghuishuai, zhaody}@pku.edu.cn**

**{chengxin, tianr22, zengwangding, damai.dai}@deepseek.com**

## [deepseek_2026_engram::s01::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract**

While Mixture-of-Experts (MoE) scales capacity via conditional computation, Transformers lack a native primitive for knowledge lookup, forcing them to inefficiently simulate retrieval through computation. To address this, we introduce conditional memory as a complementary sparsity axis, instantiated via **Engram** , a module that modernizes classic _𝑁_ -gram embedding for O(1) lookup. By formulating the _Sparsity Allocation_ problem, we uncover a U-shaped scaling law that optimizes the trade-off between neural computation (MoE) and static memory (Engram). Guided by this law, we scale Engram to 27B parameters, achieving superior performance over a strictly iso-parameter and iso-FLOPs MoE baseline. Most notably, while the memory module is expected to aid knowledge retrieval (e.g., MMLU +3.4; CMMLU +4.0), we observe even larger gains in general reasoning (e.g., BBH +5.0; ARC-Challenge +3.7) and code/math domains (HumanEval +3.0; MATH +2.4). Mechanistic analyses reveal that Engram relieves the backbone’s early layers from static reconstruction, effectively deepening the network for complex reasoning. Furthermore, by delegating local dependencies to lookups, it frees up attention capacity for global context, substantially boosting long-context retrieval (e.g., MultiQuery NIAH: 84.2 → 97.0). Finally, Engram establishes infrastructure-aware efficiency: its deterministic addressing enables runtime prefetching from host memory, incurring negligible overhead. We envision conditional memory as an indispensable modeling primitive for nextgeneration sparse models. Code available at: `https://github.com/deepseek-ai/Engram` .

## [deepseek_2026_engram::s02::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **1. Introduction**

Sparsity is a recurring design principle for intelligent systems, spanning from biological neural circuits (Lennie, 2003; Olshausen and Field, 1997) to modern Large Language Models (LLMs). Currently, this principle is primarily realized through Mixture-of-Experts (MoE) (Dai et al., 2024; Shazeer et al., 2017), which scales capacity via conditional computation. Owing to its ability to drastically increase model size without proportional increases in compute, MoE has become the de facto standard for frontier models (Comanici et al., 2025; Guo et al., 2025; Kimi, 2025).

*Equal contribution.

## [deepseek_2026_engram::s02::c01]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **1. Introduction**

Despite the success of this conditional computation paradigm, the intrinsic heterogeneity of linguistic signals suggests significant room for _structural optimization_ . Specifically, language modeling entails two qualitatively different sub-tasks: compositional reasoning and knowledge retrieval. While the former demands deep, dynamic computation, a substantial portion of text—such as named entities and formulaic patterns—is local, static, and highly stereotyped (Constant et al., 2017; Erman, 2000). The effectiveness of classical _𝑁_ -gram models (Brants et al., 2007; Liu et al., 2024b; Nguyen, 2024) in capturing such local dependencies implies that these regularities are naturally represented as computationally inexpensive lookups. Since standard Transformers (Vaswani et al., 2017) lack a native knowledge lookup primitive, current LLMs are forced to **simulate retrieval through computation** . For instance, resolving a common multi-token entity requires consuming multiple early layers of attention and feed-forward networks (Ghandeharioun et al., 2024; Jin et al., 2025) (see Table 3). This process essentially amounts to an expensive runtime reconstruction of a static lookup table, wasting valuable sequential depth on trivial operations that could otherwise be allocated to higher-level reasoning.

## [deepseek_2026_engram::s02::c02]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **1. Introduction**

To align model architecture with this linguistic duality, we advocate for a complementary axis of sparsity: conditional memory. Whereas conditional computation sparsely activates parameters to process dynamic logic (Bengio et al., 2013; Shazeer et al., 2017), conditional memory relies on sparse lookup operations to retrieve static embeddings for fixed knowledge. As a preliminary exploration of this paradigm, we revisit _𝑁_ -gram embeddings (Bojanowski et al., 2017) as a canonical instantiation: local context serves as a key to index a massive embedding table via constant-time O(1) lookups (Huang et al., 2025a; Pagnoni et al., 2025; Tito Svenstrup et al., 2017; Yu et al., 2025). Our investigation reveals that, perhaps surprisingly, this static retrieval mechanism can serve as an ideal complement to modern MoE architecture—but only if it is properly designed. In this paper, we propose **Engram** , a conditional memory module grounded in the classic _𝑁_ -gram structure but equipped with modern adaptations such as tokenizer compression, multi-head hashing, contextualized gating, and multi-branch integration (detailed in Section 2).

## [deepseek_2026_engram::s02::c03]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **1. Introduction**

To quantify the synergy between these two primitives, we formulate the _Sparsity Allocation_ problem: given a fixed total parameter budget, how should capacity be distributed between MoE experts and Engram memory? Our experiments uncover a distinct U-shaped scaling law, revealing that even simple lookup mechanisms, when treated as a first-class modeling primitive, act as essential complements to neural computation. Guided by this allocation law, we scale Engram to a 27B-parameter model. Compared to a strictly iso-parameter and isoFLOPs MoE-27B baseline, Engram-27B achieves superior efficiency across diverse domains. Crucially, the gains are not limited to knowledge-intensive tasks (e.g., MMLU: +3.4; CMMLU: +4.0; MMLU-Pro: +1.8), where memory capacity is intuitively beneficial; we observe even more significant improvements in general reasoning (e.g., BBH: +5.0; ARC-Challenge: +3.7; DROP: +3.3) and code/math domains (e.g., HumanEval: +3.0; MATH: +2.4; GSM8K: +2.2).

Mechanistic analysis via LogitLens (nostalgebraist, 2020) and CKA (Hendrycks et al., 2021a) reveals the source of these gains: Engram relieves the backbone from reconstructing static knowledge in early layers, thereby increasing effective depth available for complex reasoning. Furthermore, by delegating local dependencies to lookups, Engram frees up attention capacity to focus on global context, enabling exceptional performance in long-context scenarios—substantially outperforming baselines on LongPPL (Fang et al.) and RULER (Hsieh et al.) (e.g., Multi-Query NIAH: 97.0 vs. 84.2; Variable Tracking: 89.0 vs. 77.0).

Finally, we establish infrastructure-aware efficiency as a first-class principle. Unlike MoE’s dynamic routing, Engram employs deterministic IDs to enable runtime prefetching, overlapping

2

## [deepseek_2026_engram::s02::c04]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **1. Introduction**

communication with computation. Empirical results show that offloading a 100B-parameter table to host memory incurs negligible overhead ( _<_ 3%). This demonstrates that Engram effectively bypasses GPU memory constraints, facilitating aggressive parameter expansion.

<!-- Start of picture text -->
Conv<br>MoE Scaled Dot Product<br>Linear Linear<br>Attention<br>Concat<br>h<br>2-Gram Embedding 3-Gram Embedding<br>Engram<br>h<br>Hash Hash<br>Transformer Block<br>the Great Alexander the Great<br>Vocab Embedding<br>Input Hidden<br>Only Alexander the Great could tame the horse Bucephalus .<br><!-- End of picture text -->

Figure 1 | **The Engram Architecture.** The module augments the backbone by retrieving static _𝑁_ - gram memory and fusing it with dynamic hidden states via context-aware gating. This module is applied only to specific layers to decouple memory from compute, leaving the standard input embedding and un-embedding module intact.

## [deepseek_2026_engram::s03::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.1. Overview**

As shown in Figure 1, Engram is a conditional memory module designed to augment the Transformer backbone by structurally separating static pattern storage from dynamic computation. Formally, given an input sequence _𝑋_ = ( _𝑥_ 1, _. . ._ , _𝑥𝑇_ ) and hidden states **H**<sup>(</sup><sup>_ℓ_)</sup> ∈ **R**<sup>_𝑇_×</sup><sup>_𝑑_</sup> at layer _ℓ_ , the module processes each position _𝑡_ in two functional phases: **retrieval and fusion** . First, as detailed in Section 2.2, we extract and compress suffix _𝑁_ -grams to deterministically retrieve static embedding vectors via hashing. Subsequently, in Section 2.3, these retrieved embeddings are dynamically modulated by the current hidden state and refined via a lightweight convolution. Finally, we discuss the integration with multi-branch architectures in Section 2.4 and the system-level design in Section 2.5.

## [deepseek_2026_engram::s04::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.2. Sparse Retrieval via Hashed** _𝑁_ **-grams**

The first phase maps local contexts to static memory entries, involving tokenizer compression and retrieving embeddings via deterministic hashing.

3

**Tokenizer Compression** While _𝑁_ -gram models typically operate directly on tokenizer outputs, standard subword tokenizers prioritize _lossless reconstruction_ , often assigning disjoint IDs to semantically equivalent terms (e.g., `Apple` vs. `␣apple` ) (Kudo and Richardson, 2018; Li et al., 2023b). To maximize semantic density, we implement a vocabulary projection layer. Specifically, we pre-compute a surjective function P : _𝑉_ → _𝑉_<sup>′</sup> that collapses raw token IDs into canonical identifiers based on normalized textual equivalence (using NFKC (Whistler, 2025), lowercasing, etc.). In practice, this process achieves a 23% reduction in the effective vocabulary size for a 128k tokenizer (see Appendix C). Formally, for a token at position _𝑡_ , we map its raw ID _𝑥𝑡_ to a canonical ID _𝑥𝑡_<sup>′= P(</sup><sup>_𝑥𝑡_)to form the suffix</sup><sup>_𝑁_-gram</sup><sup>_𝑔𝑡_,</sup><sup>_𝑛_= (</sup><sup>_𝑥_</sup> _𝑡_<sup>′</sup> − _𝑛_ +1<sup>,</sup><sup>_. . ._,</sup><sup>_𝑥_</sup> _𝑡_<sup>′).</sup>

**Multi-Head Hashing.** Directly parameterizing the combinatorial space of all possible _𝑁_ -grams is intractable. Following Tito Svenstrup et al. (2017), we adopt a hashing-based approach. To mitigate collisions, we employ _𝐾_ distinct hash heads for each _𝑁_ -gram order _𝑛_ . Each head _𝑘_ maps the compressed context to an index within an embedding table **E** _𝑛_ , _𝑘_ (of prime size _𝑀𝑛_ , _𝑘_ ) via a deterministic function _𝜑𝑛_ , _𝑘_ :

<!-- Start of picture text -->
𝑧𝑡 , 𝑛 , 𝑘 ≜ 𝜑𝑛 , 𝑘 ( 𝑔𝑡 , 𝑛 ), e 𝑡 , 𝑛 , 𝑘 =  E 𝑛 , 𝑘 [ 𝑧𝑡 , 𝑛 , 𝑘 ]. (1)<br><!-- End of picture text -->

## [deepseek_2026_engram::s04::c01]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.2. Sparse Retrieval via Hashed** _𝑁_ **-grams**

In practice, _𝜑𝑛_ , _𝑘_ is implemented as a lightweight multiplicative-XOR hash. We construct the final memory vector **e** _𝑡_ ∈ **R**<sup>_𝑑_mem</sup> by concatenating all retrieved embeddings:

<!-- Start of picture text -->
𝑁 𝐾<br>e 𝑡 ≜ ∥ ∥ e 𝑡 , 𝑛 , 𝑘 . (2)<br>𝑛 =2 𝑘 =1<br><!-- End of picture text -->

## [deepseek_2026_engram::s05::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.3. Context-aware Gating**

The retrieved embeddings **e** _𝑡_ serve as context-independent priors. Being static, however, they inherently lack contextual adaptability and may suffer from noise due to hash collisions or polysemy (Haber and Poesio, 2024). To enhance expressivity and resolve this ambiguity, we employ a context-aware gating mechanism inspired by Attention (Bahdanau et al., 2015; Vaswani et al., 2017). Specifically, we utilize the current hidden state **h** _𝑡_ —which has aggregated global context via preceding attention layers—as a dynamic Query, while the retrieved memory **e** _𝑡_ serves as the source for both Key and Value projections:

<!-- Start of picture text -->
k 𝑡 =  W 𝐾 e 𝑡 , v 𝑡 =  W 𝑉 e 𝑡 (3)<br><!-- End of picture text -->

where **W** _𝐾_ , **W** _𝑉_ are learnable projection matrices. To ensure gradient stability (Dehghani et al., 2023), we apply RMSNorm (Zhang and Sennrich, 2019) to the Query and Key before computing the scalar gate _𝛼𝑡_ ∈(0, 1):

<!-- Start of picture text -->
𝛼𝑡 =  𝜎 . (4)<br>� RMSNorm( h 𝑡 ) √ ⊤ 𝑑 RMSNorm( k 𝑡 ) �<br><!-- End of picture text -->

The gated output is defined as **v** ˜ _𝑡_ = _𝛼𝑡_ · **v** _𝑡_ . This design enforces semantic alignment: if the retrieved memory **e** _𝑡_ contradicts the current context **h** _𝑡_ , the gate _𝛼𝑡_ tends toward zero, effectively suppressing the noise.

Finally, to expand the receptive field and enhance the model’s non-linearity, we introduce a short, depthwise causal convolution (Gu et al., 2022; Peng et al., 2023). Let **V**<sup>˜</sup> ∈ **R**<sup>_𝑇_×</sup><sup>_𝑑_</sup> denote the sequence of gated values. Using a kernel size _𝑤_ (set to 4), dilation _𝛿_ (set to the max _𝑁_ -gram order) and SiLU activation (Elfwing et al., 2018), the final output **Y** is computed as:

## [deepseek_2026_engram::s05::c01]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.3. Context-aware Gating**

<!-- Start of picture text -->
Y  = SiLU � Conv1D(RMSNorm( V ˜ )) � + V ˜ , (5)<br><!-- End of picture text -->

4

<!-- Start of picture text -->
Transformer Block<br>MoE MoE with Engram<br>Transformer Block<br>Attention Attention<br>Transformer Block<br>with Engram Offloaded<br>Engram<br>(Memory Hierarchy)<br>Engram All2All Engram Transformer Block<br>Vocab Embedding<br>Transformer Block<br>On Device On Host<br>Vocab Embedding Computation Communication<br>Input IDs Input IDs<br>(a) Engram at training (b) Engram at inference<br><!-- End of picture text -->

Figure 2 | **System implementation of Engram.** (a) Training Phase: The massive embedding tables are sharded across available GPUs. An All-to-All communication primitive is employed to retrieve active embedding rows across devices. (b) Inference Phase: Engram tables are offloaded to host memory. By exploiting the deterministic retrieval logic, the host asynchronously prefetches and transfers embeddings, overlapping communication with the on-device computation of preceding Transformer blocks.

The Engram module is integrated into the backbone via a residual connection: **H**<sup>(</sup><sup>_ℓ_)</sup> ← **H**<sup>(</sup><sup>_ℓ_)</sup> + **Y** , followed by the standard Attention and MoE. Crucially, Engram is not applied to every layer; its specific placement is optimized to balance modeling effectiveness against the system-level latency constraints detailed in Section 2.5.

## [deepseek_2026_engram::s06::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.4. Integration with Multi-branch Architecture**

In this work, rather than standard single-stream connections (He et al., 2016), we adopt the advanced multi-branch architecture as our default backbone, chosen for its superior modeling capabilities (Larsson et al., 2017; Szegedy et al., 2015; Xie et al., 2025; Zhu et al., 2025). A defining characteristic of this architecture is the expansion of the residual stream into _𝑀_ parallel branches, where information flow is modulated by learnable connection weights.

Although the Engram module is inherently topology-agnostic, adapting it to this multibranch framework necessitates structural optimization to balance efficiency and expressivity. Specifically, we implement a parameter-sharing strategy: a single sparse embedding table and a Value projection matrix **W** _𝑉_ are shared across all _𝑀_ branches, whereas _𝑀_ distinct Key projection matrices { **W** _𝐾_<sup>(</sup><sup>_𝑚_)</sup> } _𝑚_<sup>_𝑀_</sup> =1<sup>areemployedtoenablebranch-specificgatingbehaviors.Forthe</sup><sup>_𝑚_-th</sup> branch with hidden state **h** _𝑡_<sup>(</sup><sup>_𝑚_)</sup> , the branch-specific gating signal is computed as:

<!-- Start of picture text -->
RMSNorm( h 𝑡 ( 𝑚 ) ) ⊤ RMSNorm( W 𝐾 ( 𝑚 ) e 𝑡 )<br>𝛼𝑡 ( 𝑚 ) =  𝜎 . (6)<br>� √ 𝑑 �<br><!-- End of picture text -->

5

## [deepseek_2026_engram::s06::c01]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.4. Integration with Multi-branch Architecture**

The retrieved memory is then modulated by these independent gates applied to the shared value vector: **u** _𝑡_<sup>(</sup><sup>_𝑚_)</sup> = _𝛼𝑡_<sup>(</sup><sup>_𝑚_)</sup> · ( **W** _𝑉_ **e** _𝑡_ ). This design allows the linear projections (one **W** _𝑉_ and _𝑀_ distinct **W** _𝐾_<sup>(</sup><sup>_𝑚_)</sup> ) to be fused into a single dense FP8 matrix multiplication, maximizing the compute utilization of modern GPUs. Unless otherwise stated, all experiments utilize this integration with Manifold-Constrained Hyper-Connections ( _𝑀_ = 4) (Xie et al., 2025).

## [deepseek_2026_engram::s07::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.5. System Efficiency: Decoupling Compute and Memory**

Scaling model parameters is often constrained by the limited capacity of GPU high-bandwidth memory (HBM). However, unlike MoE which relies on runtime hidden states for dynamic routing, Engram employs a deterministic retrieval mechanism based solely on input token IDs, naturally decoupling parameter storage from computation. This predictability facilitates specialized optimization strategies for both training and inference, as illustrated in Figure 2.

During training, to accommodate large-scale embedding tables, we employ standard model parallelism by sharding the tables across available GPUs. An All-to-All communication primitive is used to gather active rows in the forward pass and dispatch gradients in the backward pass, enabling the total memory capacity to scale linearly with the number of accelerators.

During inference, this deterministic nature enables a prefetch-and-overlap strategy. Since memory indices are known prior to the forward pass, the system can asynchronously retrieve embeddings from abundant host memory via PCIe. To effectively mask communication latency, the Engram module is placed at specific layers within the backbone, leveraging the computation of preceding layers as a buffer to prevent GPU stalls. This necessitates a hardware-algorithm codesign strategy: while placing Engram deeper extends the compute window available for hiding latency, our ablation in Section 6.2 shows that modeling performance favors early intervention to offload local pattern reconstruction. Therefore, the optimal placement must simultaneously satisfy both modeling and system latency constraints.

## [deepseek_2026_engram::s07::c01]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **2. Architecture** > **2.5. System Efficiency: Decoupling Compute and Memory**

Furthermore, natural language _𝑁_ -grams inherently follow a Zipfian distribution (Chao and Zipf, 1950; Piantadosi, 2014), where a small fraction of patterns accounts for the vast majority of memory accesses. This statistical property motivates a Multi-Level Cache Hierarchy: frequently accessed embeddings can be cached in faster storage tiers (e.g., GPU HBM or Host DRAM), while the long tail of rare patterns resides in slower, high-capacity media (e.g., NVMe SSD). This stratification allows Engram to scale to massive memory capacities with minimal impact on effective latency.

## [deepseek_2026_engram::s08::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **3. Scaling Laws and Sparsity Allocation**

Engram, as an instantiation of conditional memory, is structurally complementary to the conditional computation provided by MoE experts. This section investigates the scaling properties of this duality and how to optimally allocate sparse capacity. Specifically, two key questions drive our research:

1. **Allocation under Finite Constraints.** When total parameters and training compute are fixed (Iso-parameter and Iso-FLOPs), how should we split the sparse capacity between MoE experts and Engram embeddings?

2. **Infinite Memory Regime.** Considering the non-scaling O(1) overhead of Engram, if the memory budget is relaxed or scaled aggressively, what scaling behavior does Engram exhibit by itself?

6

<!-- Start of picture text -->
1.0<br>1.745 1.830 Pure MoE<br>1.81<br>1.740 1.825 1.80 0.8<br>1.735 1.820 1.79<br>Pure MoE<br>0.6<br>1.730 1.815 1.78<br>1.725 1.77<br>1.810 0.4<br>1.720 1.76<br>1.805<br>1.715 1.75 0.2<br>6e20 1.800 Engram<br>1.710 2e20 1.74 OverEncoding<br>1.795 0.0<br>40% 50% 60% 70% 80% 90% 100% 10 6 10 7<br>Allocation Ratio ( ρ ) Number of Embedding Slots (Log Scale)<br>Validation Loss Validation Loss Validation Loss<br><!-- End of picture text -->

Figure 3 | **Sparsity allocation and Engram scaling.** Left: Validation loss across allocation ratios _𝜌_ . Two compute budgets are shown (2e20 and 6e20 FLOPs). Both regimes exhibit a U-shape, with hybrid allocation surpassing Pure MoE. Right: Scaling behavior in the infinite-memory regime. Validation loss exhibits a log-linear trend with respect to the number of embeddings.

## [deepseek_2026_engram::s09::c00]
Paper: Conditional Memory via Scalable Lookup: A New Axis of Sparsity for LLMs (Engram) (2026) | Section: **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models** > **Abstract** > **3. Scaling Laws and Sparsity Allocation** > **3.1. Optimal Allocation Ratio Between MoE and Engram**

**Compute-matched formulation.** We analyze the trade-off using three parameter metrics:

- _𝑃_ tot: total trainable parameters, excluding vocabulary embedding and LM head.

- _𝑃_ act: activated parameters per token. This quantity determines the training cost (FLOPs).

- _𝑃_ sparse ≜ _𝑃_ tot − _𝑃_ act: the _inactive_ parameters, which represents the “free” parameter budget available for scaling model size without incurring computational cost (e.g., unselected experts or unretrieved embeddings).

We keep _𝑃_ tot and _𝑃_ act fixed within each FLOPs budget, so that models have the same number of parameters and the same per-token FLOPs. For MoE, _𝑃_ act is determined by the top- _𝑘_ selected experts, while the parameters of non-selected experts contribute to _𝑃_ sparse. For Engram, only a constant number of slots are retrieved per token, so scaling the number of embedding slots increases _𝑃_ tot without increasing per-token FLOPs.

**Allocation ratio.** We define the allocation ratio _𝜌_ ∈[0, 1] as the fraction of the inactiveparameter budget assigned to MoE expert capacity:

<!-- Start of picture text -->
𝑃 MoE (sparse) =  𝜌𝑃 sparse, 𝑃 Engram = (1 − 𝜌 )  𝑃 sparse. (7)<br><!-- End of picture text -->

Intuitively:

- _𝜌_ = 1 corresponds to a pure MoE model (all inactive parameters are routed experts).

- _𝜌<_ 1 reduces the number of routed experts and reallocates the freed parameters to Engram embedding slots.

**Experimental protocol.** We evaluate this trade-off at two compute regimes and maintain a constant sparsity ratio _𝑃_ tot/ _𝑃_ act ≈ 10 across both settings:

- _𝐶_ = 2 × 10<sup>20</sup> FLOPs: _𝑃_ tot ≈ 5.7B and _𝑃_ act = 568M. The baseline ( _𝜌_ = 1) has a total of 106 experts.

## [deepseek_2026_v4::s00::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence**

DeepSeek-AI

```
research@deepseek.com
```

## [deepseek_2026_v4::s01::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract**

We present a preview version of DeepSeek-V4 series, including two strong Mixture-ofExperts (MoE) language models — DeepSeek-V4-Pro with 1.6T parameters (49B activated) and DeepSeek-V4-Flash with 284B parameters (13B activated) — both supporting a context length of one million tokens. DeepSeek-V4 series incorporate several key upgrades in architecture and optimization: (1) a hybrid attention architecture that combines Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA) to improve long-context efficiency; (2) ManifoldConstrained Hyper-Connections ( _m_ HC) that enhance conventional residual connections; (3) and the Muon optimizer for faster convergence and greater training stability. We pre-train both models on more than 32T diverse and high-quality tokens, followed by a comprehensive post-training pipeline that unlocks and further enhances their capabilities. DeepSeek-V4-ProMax, the maximum reasoning effort mode of DeepSeek-V4-Pro, redefines the state-of-the-art for open models, outperforming its predecessors in core tasks. Meanwhile, DeepSeek-V4 series are highly efficient in long-context scenarios. In the one-million-token context setting, DeepSeekV4-Pro requires only 27% of single-token inference FLOPs and 10% of KV cache compared with DeepSeek-V3.2. This enables us to routinely support one-million-token contexts, thereby making long-horizon tasks and further test-time scaling more feasible. The model checkpoints are available at `https://huggingface.co/collections/deepseek-ai/deepseek-v4` .

## [deepseek_2026_v4::s01::c01]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract**

<!-- Start of picture text -->
1.2<br>DeepSeek-V3.2<br>1.0 DeepSeek-V4-Pro<br>DeepSeek-V4-Flash<br>100 DeepSeek-V4-Pro-Max Claude-Opus-4.6-Max GPT-5.4-xHigh Gemini-3.1-Pro-High 0.8 3.7× lower<br>90.285.9 89.1 320631683052 0.6<br>80 75.6 78.1 80.680.880.6 75.1 0.4 9.8× lower<br>67.9 68.5<br>65.4 0.2<br>60 57.9<br>51.8 54.6 0.0<br>46.245.3 44.4 47.2 48.8 0 256Token Position (K)512 768 1024<br>40 37.740.039.8<br>50<br>DeepSeek-V3.2<br>20 40 DeepSeek-V4-Pro<br>DeepSeek-V4-Flash<br>30<br>9.5× smaller<br>0<br>SimpleQA HLE Apex Codeforces SWE Terminal Toolathlon<br>Verified (Pass@1) Shortlist (Rating) Verified Bench 2.0 (Pass@1) 20 13.7× smaller<br>(Pass@1) (Pass@1) (Resolved) (Acc)<br>Knowledge & Reasoning Agentic Capabilities 10<br>0<br>0 256 512 768 1024<br>Sequence Length (K)<br>Single-Token FLOPs (T)<br>Accuracy / Pass@1 (%)<br>Accumulated KV Cache (GB)<br><!-- End of picture text -->

Figure 1 | **Left** : benchmark performance of DeepSeek-V4-Pro-Max and its counterparts. **Right** : inference FLOPs and KV cache size of DeepSeek-V4 series and DeepSeek-V3.2.

## [deepseek_2026_v4::s02::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **Contents**

|**1**<br>**Intr**|**oducti**|**on**|**4**|
|---|---|---|---|
|**2**<br>**Arc**|**hitectu**|**re**|**6**|
|2.1|Desig|ns Inherited from DeepSeek-V3 . . . . . . . . . . . . . . . . . . . . . . . . . .|7|
|2.2|Manif|old-Constrained Hyper-Connections<br>. . . . . . . . . . . . . . . . . . . . . .|7|
|2.3|Hybri|d Attention with CSA and HCA . . . . . . . . . . . . . . . . . . . . . . . . .|9|
||2.3.1|Compressed Sparse Attention . . . . . . . . . . . . . . . . . . . . . . . . . .|9|
||2.3.2|Heavily Compressed Attention . . . . . . . . . . . . . . . . . . . . . . . . .|11|
||2.3.3|Other Details<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|12|
||2.3.4|Efficiency Discussion . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|13|
|2.4|Muon|Optimizer<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|14|
|**3**<br>**Gen**|**eral In**|**frastructures**|**15**|
|3.1|Fine-|Grained Communication-Computation Overlap in Expert Parallelism . . . .|15|
|3.2|Flexib  i|le and Efficient Kernel Development with TileLang . . . . . . . . . . . . . .|16|
|3.3|High-|Performance Batch-Invariant and Deterministic Kernel Libraries . . . . . .|18|
|3.4|Traini|ng Framework<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|19|
||3.4.1|Efficient Implementation of Muon . . . . . . . . . . . . . . . . . . . . . . .|19|
||3.4.2|Cost-Effective and Memory-Efficient Implementation of_m_HC . . . . . . .|20|
||3.4.3|Contextual Parallelism for Long-Context Attention<br>. . . . . . . . . . . . .|20|
||3.4.4|Extended Automatic Differentiation for Flexible Activation Checkpointing|21|
|3.5|Infere|nce Framework . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|21|
||3.5.1|KV Cache Structure and Management . . . . . . . . . . . . . . . . . . . . .|21|
||3.5.2|On-Disk KV Cache Storage . . . . . . . . . . . . . . . . . . . . . . . . . . .|23|
|**4**<br>**Pre-**|**Trainin**|**g**|**24**|
|4.1|Data|Construction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|24|
|4.2|Pre-Tr|aining Setups . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|24|
||4.2.1|Model Setups . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|24|
||4.2.2|Training Setups . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|25|
||4.2.3|Mitigating Training Instability<br>. . . . . . . . . . . . . . . . . . . . . . . . .|26|
|4.3|Evalu|ations<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|27|
||4.3.1|Evaluation Benchmarks . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|27|
||4.3.2|Evaluation Results . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|27|

## [deepseek_2026_v4::s02::c01]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **Contents**

2

## [deepseek_2026_v4::s02::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **Contents**

|**5**|**Post**|**-Traini**|**ng**|**28**|
|---|---|---|---|---|
||5.1|Post-T|raining Pipeline<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>28|
|||5.1.1|Specialist Training<br>. . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>28|
|||5.1.2|On-Policy Distillation<br>. . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>32|
||5.2|Post-T|raining Infrastructures<br>. . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>33|
|||5.2.1|FP4 Quantization-Aware Training<br>. . . . . . . . . . . . . . . . . .|. . . . .<br>33|
|||5.2.2|Efficient Teacher Scheduling for Full-Vocabulary OPD<br>. . . . . .|. . . . .<br>34|
|||5.2.3|Preemptible and Fault-Tolerant Rollout Service<br>. . . . . . . . . .|. . . . .<br>34|
|||5.2.4|Scaling RL Framework for Million-Token Context . . . . . . . . .|. . . . .<br>35|
|||5.2.5|Sandbox Infrastructure for Agentic AI . . . . . . . . . . . . . . . .|. . . . .<br>35|
||5.3|Stand|ard Benchmark Evaluation<br>. . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>36|
|||5.3.1|Evaluation Setup . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>36|
|||5.3.2|Evaluation Results . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>37|
||5.4|Perfor|mance on Real-World Tasks<br>. . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>41|
|||5.4.1|Chinese Writing . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>41|
|||5.4.2|Search<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>42|
|||5.4.3|White-Collar Task . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>42|
|||5.4.4|Code Agent . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>44|
|**6**|**Con**|**clusion**|**, Limitations, and Future Directions**|**44**|
|**A **|**Aut**|**hor Lis**|**t and Acknowledgment**|**54**|
||A.1|Autho|r List . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>54|
||A.2|Ackno|wledgment . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . . .<br>55|
|**B**|**Eval**|**uation**|**Details**|**55**|

## [deepseek_2026_v4::s02::c03]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **Contents**

3

## [deepseek_2026_v4::s03::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

The emergence of reasoning models (DeepSeek-AI, 2025; OpenAI, 2024c) has established a new paradigm of test-time scaling, driving substantial performance gains for Large Language Models (LLMs). However, this scaling paradigm is fundamentally constrained by the quadratic computational complexity of the vanilla attention mechanism (Vaswani et al., 2017), which creates a prohibitive bottleneck for ultra-long contexts and reasoning processes. Concurrently, the emergence of long-horizon scenarios and tasks — from complex agentic workflows to massive cross-document analysis — has also made efficient support for ultra-long contexts critical for future progress. While recent open-source efforts (Bai et al., 2025a; DeepSeek-AI, 2024; MiniMax, 2025; Qwen, 2025) have advanced general capabilities, this core architectural inefficiency in handling ultra-long sequences remains a key impediment, limiting further gains from test-time scaling and hindering further exploration into long-horizon scenarios and tasks.

## [deepseek_2026_v4::s03::c01]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

In order to break the efficiency barrier in ultra-long contexts, we develop the DeepSeek-V4 series, including the preview versions of DeepSeek-V4-Pro with 1.6T parameters (49B activated) and DeepSeek-V4-Flash with 284B parameters (13B activated). Through architectural innovations, DeepSeek-V4 series achieve a dramatic leap in computational efficiency for processing ultra-long sequences. This breakthrough enables efficient support for a context length of one million tokens, ushering in a new era of million-length contexts for next-generation LLMs. We believe our capability to efficiently handle ultra-long sequences unlocks the next frontier of test-time scaling, paves the way for deeper research into long-horizon tasks, and establishes a necessary foundation for exploring future paradigms like online learning.

## [deepseek_2026_v4::s03::c02]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

Compared with the DeepSeek-V3 architecture (DeepSeek-AI, 2024), DeepSeek-V4 series retain the DeepSeekMoE framework (Dai et al., 2024) and Multi-Token Prediction (MTP) strategy, while introducing several key innovations in architecture and optimization. To enhance longcontext efficiency, we design a hybrid attention mechanism combining Compressed Sparse Attention (CSA) and Heavily Compressed Attention (HCA). CSA compresses the KV caches along the sequence dimension and then performs DeepSeek Sparse Attention (DSA) (DeepSeekAI, 2025), whereas HCA applies more aggressive compression to the KV caches but keeps dense attention. To strengthen modeling capability, we incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) that upgrade conventional residual connections. Additionally, we introduce the Muon (Jordan et al., 2024; Liu et al., 2025) optimizer to the training of DeepSeek-V4 series, leading to faster convergence and improved training stability.

## [deepseek_2026_v4::s03::c03]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

To enable efficient training and inference for DeepSeek-V4 series as well as productive development, we introduce several infrastructure optimizations. First, we design and implement a single fused kernel for MoE modules that fully overlaps computation, communication, and memory access. Second, we employ TileLang (Wang et al., 2026), a Domain-Specific Language (DSL) to balance development productivity and runtime efficiency. Third, we provide efficient batch-invariant and deterministic kernel libraries to ensure bitwise reproducibility across training and inference. Fourth, for the training framework, we extend the autograd framework with tensor-level checkpointing for fine-grained recomputation control; and we enhance training efficiency with a hybrid ZeRO strategy for the Muon optimizer, cost-effective _m_ HC implementations via recomputation and fused kernels, and two-stage contextual parallelism to manage compressed attention. Fifth, for the inference framework, we design a heterogeneous KV cache structure with on-disk storage strategies to enable efficient shared-prefix reuse. In addition, during the post-training stage, we incorporate FP4 quantization-aware training for MoE expert weights and the indexer QK path to reduce memory and computation.

4

## [deepseek_2026_v4::s03::c04]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

By employing hybrid CSA and HCA, along with precision optimizations on computation and storage, DeepSeek-V4 series achieve significantly lower inference FLOPs and a substantially reduced KV cache size compared with DeepSeek-V3.2, especially in long-context settings. The right part of Figure 1 demonstrates the estimated single-token inference FLOPs and accumulated KV cache size of DeepSeek-V3.2 and DeepSeek-V4 series. In the scenario of 1M-token context, even DeepSeek-V4-Pro, which has a larger number of activated parameters, attains only 27% of the single-token FLOPs (measured in equivalent FP8 FLOPs) and 10% of the KV cache size relative to DeepSeek-V3.2. Furthermore, DeepSeek-V4-Flash, with its smaller number of activated parameters, pushes efficiency even further: in the 1M-token context setting, it achieves only 10% of the single-token FLOPs and 7% of the KV cache size compared with DeepSeek-V3.2. Additionally, for DeepSeek-V4 series, the routed expert parameters utilize FP4 precision. While the peak FLOPs for FP4 × FP8 operations are currently the same as FP8 × FP8 on existing hardware, they can theoretically be implemented to be 1/3 more efficient on future hardware, which will further enhance the efficiency of DeepSeek-V4 series.

## [deepseek_2026_v4::s03::c05]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction**

During pre-training, we train DeepSeek-V4-Flash on 32T tokens and DeepSeek-V4-Pro on 33T tokens, respectively. After pre-training, these two models can natively and efficiently support 1M-length contexts. In our internal evaluations, DeepSeek-V4-Flash-Base already surpasses DeepSeek-V3.2-Base across a majority of benchmarks with its more parameter-efficient design. DeepSeek-V4-Pro-Base further extends this advantage to set a new performance standard among DeepSeek foundation models, achieving comprehensive superiority across reasoning, coding, long-context, and world knowledge tasks.

The post-training pipeline of DeepSeek-V4 series features a two-stage paradigm: the independent cultivation of domain-specific experts, followed by unified model consolidation via on-policy distillation (Gu et al., 2024; Lu and Lab, 2025). Initially, for each target domain — such as mathematics, coding, agent, and instruction following — a separate expert model is trained independently. The base model first undergoes Supervised Fine-Tuning (SFT) on high-quality, domain-specific data to establish foundational capabilities. Subsequently, Reinforcement Learning (RL) is applied using Group Relative Policy Optimization (GRPO) (DeepSeek-AI, 2025), which further optimizes the model for domain-aligned behaviors guided by reward models tailored to specific success criteria. This phase yields a diverse set of specialized experts, each excelling in its respective field. Finally, to integrate these distinct proficiencies, a single unified model is trained through on-policy distillation, wherein the unified model acts as the student learning to optimize the reverse KL loss with teacher models.

## [deepseek_2026_v4::s04::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction** > **Summary of Core Evaluation Results**

- **Knowledge** : In assessments of broad world knowledge, DeepSeek-V4-Pro-Max, the maximum reasoning effort mode of DeepSeek-V4-Pro, significantly outperforms leading opensource models on the SimpleQA (OpenAI, 2024d) and Chinese-SimpleQA (He et al., 2024) benchmarks. Regarding educational knowledge — evaluated via MMLU-Pro (Wang et al., 2024b), HLE (Phan et al., 2025), and GPQA (Rein et al., 2023) — DeepSeek-V4-Pro-Max shows a marginal lead over its open-source counterparts. DeepSeek-V4-Pro-Max has significantly closed the gap with the leading proprietary model, Gemini-3.1-Pro, despite still trailing it in these knowledge-based evaluations.

- **Reasoning** : Through the expansion of reasoning tokens, DeepSeek-V4-Pro-Max demonstrates superior performance relative to GPT-5.2 and Gemini-3.0-Pro on standard reasoning benchmarks. Nevertheless, its performance falls marginally short of GPT-5.4 and Gemini3.1-Pro, suggesting a developmental trajectory that trails state-of-the-art frontier models by approximately 3 to 6 months. Furthermore, DeepSeek-V4-Flash-Max achieves comparable

5

<!-- Start of picture text -->
MTP Modules MTP Loss<br>Prediction Head LM Loss<br>Transformer Block  × 𝐿𝐿<br>Post-Block Mixing<br>DeepSeekMoE<br>Residual Mixing<br>Pre-Block Mixing<br>Post-Block Mixing<br>CSA / HCA<br>Residual Mixing<br>Pre-Block Mixing<br>Embedding<br>Input Tokens<br><!-- End of picture text -->

Figure 2 | Overall architecture of DeepSeek-V4 series. We use hybrid CSA (Compressed Sparse Attention) and HCA (Heavily Compressed Attention) for attention layers, DeepSeekMoE for feed-forward layers, and strengthen conventional residual connections with _m_ HC.

## [deepseek_2026_v4::s04::c01]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **1. Introduction** > **Summary of Core Evaluation Results**

- performance to GPT-5.2 and Gemini-3.0-Pro, establishing itself as a highly cost-effective architecture for complex reasoning tasks.

- **Agent** : On public benchmarks, DeepSeek-V4-Pro-Max is on par with leading open-source models, such as Kimi-K2.6 and GLM-5.1, but slightly worse than frontier closed models. In our internal evaluation, DeepSeek-V4-Pro-Max outperforms Claude Sonnet 4.5 and approaches the level of Opus 4.5.

- **Long-Context** : DeepSeek-V4-Pro-Max delivers strong results on synthetic and real use cases with a 1-million-token context window, surpassing even Gemini-3.1-Pro on academic benchmarks.

- **DeepSeek-V4-Pro v.s. DeepSeek-V4-Flash** : DeepSeek-V4-Flash-Max exhibits lower performance in knowledge evaluations due to its smaller parameter scale. However, it achieves comparable results on reasoning tasks when allocated a larger thinking budget. In agent evaluations, while DeepSeek-V4-Flash-Max matches the performance of DeepSeek-V4-Pro-Max on several benchmarks, it still trails its larger counterpart on more complex, high-difficulty tasks.

## [deepseek_2026_v4::s05::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **2. Architecture**

Overall, DeepSeek-V4 series retain the Transformer (Vaswani et al., 2017) architecture and MultiToken Prediction (MTP) modules (DeepSeek-AI, 2024; Gloeckle et al., 2024), while introducing several key upgrades over DeepSeek-V3: (1) firstly, we introduce the Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) to strengthen conventional residual connections;

6

(2) secondly, we design a hybrid attention architecture, which greatly improves long-context efficiency through Compressed Sparse Attention and Heavily Compressed Attention. (3) thirdly, we employ Muon (Jordan et al., 2024; Liu et al., 2025) as the optimizer. For the Mixture-ofExperts (MoE) components, we still adopt the DeepSeekMoE (Dai et al., 2024) architecture, with only minor adjustments from DeepSeek-V3. The Multi-Token Prediction (MTP) (DeepSeek-AI, 2024; Gloeckle et al., 2024; Li et al., 2024; Qi et al., 2020) configuration remains identical to that of DeepSeek-V3. All other unspecified details follow the settings established in DeepSeekV3 (DeepSeek-AI, 2024). Figure 2 illustrates the overall architecture of DeepSeek-V4, and the details are described below.

## [deepseek_2026_v4::s06::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **2. Architecture** > **2.1. Designs Inherited from DeepSeek-V3**

**Mixture-of-Experts.** As previous DeepSeek-series models (DeepSeek-AI, 2024; DeepSeek-AI, 2024), DeepSeek-V4 series also adopt the DeepSeekMoE paradigm (Dai et al., 2024) for FeedForward Networks (FFNs), which sets fine-grained routed experts and shared experts. Different from DeepSeek-V3, we change the activation function that computes the affinity scores from Sigmoid(·) into Sqrt(Softplus(·)). For load balancing, we also employ the auxiliary-loss-free strategy (DeepSeek-AI, 2024; Wang et al., 2024a), augmented by a slight sequence-wise balance loss that prevents extreme imbalance within individual sequences. For DeepSeek-V4, we remove the constraint on the number of routing target nodes, and carefully redesign the parallelism strategy to maintain training efficiency. Furthermore, compared with DeepSeek-V3, we replace the dense FFN layers in the initial several Transformer blocks with MoE layers that employ Hash routing (Roller et al., 2021). The Hash routing strategy determines the target experts of each token according to a predefined hash function with regard to the input token ID.

**Multi-Token Prediction.** As DeepSeek-V3, DeepSeek-V4 series also set MTP modules and objectives. Given that the MTP strategy has been validated in DeepSeek-V3, we adopt the same strategy for DeepSeek-V4 series without modification.

## [deepseek_2026_v4::s07::c00]
Paper: DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence (CSA + HCA + mHC) (2026) | Section: **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence** > **Abstract** > **2. Architecture** > **2.2. Manifold-Constrained Hyper-Connections**

As shown in Figure 2, DeepSeek-V4 series incorporate Manifold-Constrained Hyper-Connections ( _m_ HC) (Xie et al., 2026) to strengthen the conventional residual connections between adjacent Transformer blocks. Compared with naive Hyper-Connections (HC) (Zhu et al., 2025), the core idea of _m_ HC is to constrain the residual mapping onto a specific manifold, and thus enhance the stability of signal propagation across layers while preserving model expressivity. This subsection briefly introduces the standard HC and describes how we design _m_ HC for stable training.

**Standard Hyper-Connections.** The standard HC expands the width of the residual stream by a factor of _𝑛_ hc. Specifically, the shape of the residual stream is expanded from **R**<sup>_𝑑_</sup> to **R**<sup>_𝑛_hc×</sup><sup>_𝑑_</sup> , where _𝑑_ is the hidden size of the actual layer input. Let _𝑋𝑙_ = [ **x** _𝑙_ ,1; _. . ._ ; **x** _𝑙_ , _𝑛_ hc]<sup>_𝑇_</sup> ∈ **R**<sup>_𝑛_hc×</sup><sup>_𝑑_</sup> be the residual state before the _𝑙_ -th layer. HC introduces three linear mappings: an input mapping _𝐴𝑙_ ∈ **R**<sup>1×</sup><sup>_𝑛_hc</sup> , a residual transformation _𝐵𝑙_ ∈ **R**<sup>_𝑛_hc×</sup><sup>_𝑛_hc</sup> , and an output mapping _𝐶𝑙_ ∈ **R**<sup>_𝑛_hc×1</sup> . The update of the residual state is then formulated as:

<!-- Start of picture text -->
𝑋𝑙 +1 = 𝐵𝑙 𝑋𝑙 +  𝐶𝑙 F 𝑙 ( 𝐴𝑙 𝑋𝑙 ), (1)<br><!-- End of picture text -->

where F _𝑙_ denotes the _𝑙_ -th layer (e.g., an MoE layer), whose input and output shapes are both **R**<sup>_𝑑_</sup> . Note that the actual layer input _𝐴𝑙 𝑋𝑙_ ∈ **R**<sup>_𝑑_</sup> is also _𝑑_ -dimensional, so the expanded residual

7

## [gemma_2025_gemma3::s00::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: Abstract & Introduction

_2025-03-12_

## [gemma_2025_gemma3::s01::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report**

**Gemma Team, Google DeepMind**<sup>1</sup>

**We introduce Gemma 3, a multimodal addition to the Gemma family of lightweight open models, ranging in scale from 1 to 27 billion parameters. This version introduces vision understanding abilities, a wider coverage of languages and longer context – at least 128K tokens. We also change the architecture of the model to reduce the KV-cache memory that tends to explode with long context. This is achieved by increasing the ratio of local to global attention layers, and keeping the span on local attention short. The Gemma 3 models are trained with distillation and achieve superior performance to Gemma 2 for both pre-trained and instruction finetuned versions. In particular, our novel post-training recipe significantly improves the math, chat, instruction-following and multilingual abilities, making Gemma34B-IT competitive with Gemma2-27B-IT and Gemma3-27B-IT comparable to Gemini-1.5-Pro across benchmarks. We release all our models to the community.**

## [gemma_2025_gemma3::s02::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **1. Introduction**

We present the newest version of Gemma open language models (Gemma Team, 2024a), codesigned with the family of Gemini frontier models (Gemini Team, 2023). This new version comes in sizes comparable to Gemma 2 (Gemma Team, 2024b), with the addition of a 1B model. These models are designed to run on standard consumer-grade hardware such as phones, laptops, and high-end GPUs. This version comes with several new abilities to the Gemma family; namely, multimodality, long context, and multilinguality, while preserving or surpassing the performance of prior versions.

In terms of multimodality, most Gemma 3 models are compatible with a tailored version of the SigLIP vision encoder (Zhai et al., 2023). The language models treat images as a sequence of soft tokens encoded by SigLIP. We reduce the inference cost of image processing by condensing the vision embeddings into a fixed size of 256 vectors. The encoder works at a fixed resolution and we take inspiration from LLaVA (Liu et al., 2024) to enable flexible resolutions with a Pan and Scan (P&S) method.

The second main architectural improvement is an increase in context size to 128K tokens, without reducing performance. A challenge with long context is the memory explosion of the KV cache during inference. To reduce this issue, we interleave multiple local layers between each global

layer, and assign a smaller span of only 1024 tokens to the local layers. Therefore, only the global layers attend to long context, and we have 1 global for every 5 local layers.

## [gemma_2025_gemma3::s02::c01]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **1. Introduction**

The pre-training optimization recipe is similar to Gemma 2, with some modifications in the architecture design. We use the same tokenizer as Gemini 2.0, and we also revisit our data mixture to improve the multilingual capabilities of the models, while introducing image understanding. All Gemma 3 models are trained with knowledge distillation (Hinton et al., 2015).

In post-training, we focus our efforts on improving mathematics, reasoning, and chat abilities, as well as integrating the new capabilities of Gemma 3, long-context, and image inputs. We use a novel post-training approach that brings gains across all capabilities, including math, coding, chat, instruction following, and multilingual. The resulting Gemma 3 instruction-tuned models are both powerful and versatile, outperforming their predecessors by a wide margin.

In the following sections, we provide a brief overview of our models, including the architecture and pre- and post-training recipes. We also provide detailed evaluations across a wide variety of quantitative and qualitative benchmarks. We discuss our approach to safe and responsible deployment and outline the broader implications of Gemma 3, its limitations, and advantages.

> 1See Contributions and Acknowledgments section for full author list. Please send correspondence to `gemma-3-report@google.com` . © 2025 Google DeepMind. All rights reserved

Gemma 3 Technical Report

Figure 1 | Example of visual interaction with Gemma 3 27B IT model.

## [gemma_2025_gemma3::s03::c00]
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

## [gemma_2025_gemma3::s04::c00]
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

## [gemma_2025_gemma3::s05::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **2. Model Architecture** > **2.2. Pre-training**

We follow a similar recipe as in Gemma 2 for pre-training with knowledge distillation.

**Training data.** We pre-train our models on a slightly larger token budget than Gemma 2, i.e., we train on 14T tokens for Gemma 3 27B, 12T for the 12B version, 4T for the 4B, and 2T tokens for the 1B. The increase in tokens accounts for the mix of images and text used during pretraining. We also increase the amount of multilingual data to improve language coverage. We add both monolingual and parallel data, and we handle the imbalance in language representation using a strategy inspired by Chung et al. (2023).

**Tokenizer.** We use the same tokenizer as Gemini 2.0: a SentencePiece tokenizer with split digits, preserved whitespace, and byte-level encodings (Kudo and Richardson, 2018). The resulting vocabulary has 262k entries. This tokenizer is more balanced for non-English languages.

**Filtering.** We use filtering techniques that reduce the risk of unwanted or unsafe utterances and remove certain personal information and other sensitive data. We decontaminate evaluation sets from our pre-training data mixture, and reduce the risk of recitation by minimizing the proliferation of sensitive outputs. We also apply a quality reweighing step inspired by Sachdeva et al. (2024) to reduce occurrences of low quality data.

**Distillation.** We sample 256 logits per token, weighted by teacher probabilities. The student learns the teacher’s distribution within these samples via cross-entropy loss. The teacher’s target distribution is set to zero probability for nonsampled logits, and renormalized.

Table 3 | Memory footprints (in GB) comparison between raw (bfloat16) and quantized checkpoints for weights and KV caching (+KV) at 32,768 context size, quantized in 8 bits.

## [gemma_2025_gemma3::s06::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **2. Model Architecture** > **2.3. Quantization Aware Training**

Along with the raw checkpoints, we also provide quantized versions of our models in different standard formats. These versions are obtained by finetuning each model for a small number of steps, typically 5,000, using Quantization Aware Training (QAT) (Jacob et al., 2018). We use probabilities from the non-quantized checkpoint as targets, and adapt the data to match the pretraining and post-training distributions. Based on the most popular open source quantization inference engines (e.g. llama.cpp), we focus on three weight representations: per-channel int4, per-block int4, and switched fp8. In Table 3, we report the memory filled by raw and quantized models for each weight representation with and without a KV-cache for a sequence of 32k tokens.

## [gemma_2025_gemma3::s07::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **2. Model Architecture** > **2.4. Compute Infrastructure**

We train our models with TPUv4, TPUv5e, and TPUv5p as outlined in Table 2. Each model configuration is optimized to minimize training step time. For the vision encoder, we pre-compute the embeddings for each image and directly train with the embeddings, adding no cost to the training of the language models.

The optimizer state is sharded using an implementation of ZeRO-3 (Ren et al., 2021). For multi-pod training, we perform a data replica re-

3

Gemma 3 Technical Report

|**Context**<br>**Formatting**|
|---|
|User turn<br>`<start_of_turn>user`|
|Model turn<br>`<start_of_turn>model`|
|End of turn<br>`<end_of_turn>`|
|**Example of discussion:**|
|**User:**`Who are you?`<br>**Model:**`My name is Gemma!`<br>**User:**`What is 2+2?`<br>**Model:**`2+2=4.`|
|**Model input:**|
|`[BOS]<start_of_turn>user`<br>`Who are you?<end_of_turn>`<br>`<start_of_turn>model`<br>`My name is Gemma!<end_of_turn>`<br>`<start_of_turn>user`<br>`What is 2+2?<end_of_turn>`<br>`<start_of_turn>model`|
|**Model output:**|
|`2+2=4.<end_of_turn>`|

Table 4 | Formatting for Gemma IT models. Explicitly add the `[BOS]` token after tokenization, or use the `add_bos=True` option in the tokenizer. _Do not tokenize the text "[BOS]"_ .

duction over the data center network, using the Pathways approach of Barham et al. (2022). We use the ‘single controller’ programming paradigm of Jax (Roberts et al., 2023) and Pathways (Barham et al., 2022), along with the GSPMD partitioner (Xu et al., 2021) and the MegaScale XLA compiler (XLA, 2019).

## [gemma_2025_gemma3::s07::c01]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **2. Model Architecture** > **2.4. Compute Infrastructure**

following, and multilingual abilities, while minimizing model harmfulness. This includes learning from weight averaged reward models (Ramé et al., 2024b) trained with human feedback data, code execution feedback (Gehring et al., 2024), and ground-truth rewards for solving math problems (DeepSeek-AI, 2025; Lambert et al., 2024).

**Data filtering.** We carefully optimize the data used in post-training to maximize model performance. We filter examples that show certain personal information, unsafe or toxic model outputs, mistaken self-identification data, and duplicated examples. Including subsets of data that encourage better in-context attribution, hedging, and refusals to minimize hallucinations also improves performance on factuality metrics, without degrading model performance on other metrics.

**[BOS] token.** For both PT and IT models, text starts with a `[BOS]` token, that needs to be added explicitly since the text “[BOS]” does not map to the `[BOS]` token. For instance, Flax has an option, `add_bos=True` , to add this token automatically when tokenizing. An example of the formatting for an IT model is shown in Table 4,

**PT versus IT Formatting.** All models share the same tokenizer, with some control tokens dedicated to IT formatting. A key difference is that PT models output a `<eos>` token at the end of generation, while IT models output a `<end_of_turn>` at the end of the generation, as shown for IT in Table 4. Fine-tuning either model type thus also requires adding their respective end tokens.

## [gemma_2025_gemma3::s08::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **3. Instruction-Tuning**

Pre-trained models are turned into instructiontuned models with an improved post-training approach compared to our prior recipe (see Table 6).

**Techniques.** Our post-training approach relies on an improved version of knowledge distillation (Agarwal et al., 2024; Anil et al., 2018; Hinton et al., 2015) from a large IT teacher, along with a RL finetuning phase based on improved versions of BOND (Sessa et al., 2024), WARM (Ramé et al., 2024b), and WARP (Ramé et al., 2024a).

**Reinforcement learning objectives.** We use a variety of reward functions to improve helpfulness, math, coding, reasoning, instruction-

## [gemma_2025_gemma3::s09::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **4. Evaluation of final models**

In this section, we evaluate the IT models over a series of automated benchmarks and human evaluations across a variety of domains, as well as static benchmarks such as MMLU.

## [gemma_2025_gemma3::s10::c00]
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

## [gemma_2025_gemma3::s10::c01]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **4. Evaluation of final models** > **4.1. LMSYS Chatbot Arena**

Table 5 | Evaluation of Gemma 3 27B IT model in the Chatbot Arena (Chiang et al., 2024). All the models are evaluated against each other through blind side-by-side evaluations by human raters. Each model is attributed a score, based on the Elo rating system. _Gemma-3-27B-IT numbers are preliminary results received on March 8, 2025_ .

IT (1338) is among the top 10 best models, with a score above other non-thinking open models, such as DeepSeek-V3 (1318), LLaMA 3 405B (1257), and Qwen2.5-70B (1257), which are much larger models. Finally, the Elo of Gemma 3 is significantly higher than Gemma 2, at 1220. Note that Elo scores do not take into account visual abilities, which none of the aforementioned models have.

## [gemma_2025_gemma3::s11::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **4. Evaluation of final models** > **4.2. Standard benchmarks**

follow third-party static leaderboards for a fairer comparison across models. We include additional evaluations of our models on other benchmarks in the appendix.

## [gemma_2025_gemma3::s12::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **5. Ablations**

In this section, we focus on the impact of our architecture changes, as well as some of the vision abilities new to this model.

In Table 6, we show the performance of our final models across a variety of benchmarks compared to our previous model iteration, and Gemini 1.5. We do not compare directly with external models that often report their own evaluation settings, since running them in our setting does not guarantee a fair comparison. We encourage the reader to

## [gemma_2025_gemma3::s13::c00]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **5. Ablations** > **5.1. Pre-training ability probing**

We use several standard benchmarks as probes during pre-training to ensure our models capture general abilities, and in Figure 2, we compare the quality of pre-trained models from Gemma 2 and 3 across these general abilities, namely, science,

5

Gemma 3 Technical Report

||Gemin|i 1.5|Gemi|ni 2.0|G|emma|2||Gem|ma 3||
|---|---|---|---|---|---|---|---|---|---|---|---|
||Flash|Pro|Flash|Pro|2B|9B|27B|1B|4B|12B|27B|
|MMLU-Pro|67.3|75.8|77.6|79.1|15.6|46.8|56.9|14.7|43.6|60.6|67.5|
|LiveCodeBench|30.7|34.2|34.5|36.0|1.2|10.8|20.4|1.9|12.6|24.6|29.7|
|Bird-SQL (dev)|45.6|54.4|58.7|59.3|12.2|33.8|46.7|6.4|36.3|47.9|54.4|
|GPQA Diamond|51.0|59.1|60.1|64.7|24.7|28.8|34.3|19.2|30.8|40.9|42.4|
|SimpleQA|8.6|24.9|29.9|44.3|2.8|5.3|9.2|2.2|4.0|6.3|10.0|
|FACTS Grounding|82.9|80.0|84.6|82.8|43.8|62.0|62.4|36.4|70.1|75.8|74.9|
|Global MMLU-Lite|73.7|80.8|83.4|86.5|41.9|64.8|68.6|34.2|54.5|69.5|75.1|
|MATH|77.9|86.5|90.9|91.8|27.2|49.4|55.6|48.0|75.6|83.8|89.0|
|HiddenMath|47.2|52.0|63.5|65.2|1.8|10.4|14.8|15.8|43.0|54.5|60.3|
|MMMU (val)|62.3|65.9|71.7|72.7|-|-|-|-|48.8|59.6|64.9|

Table 6 | Performance of instruction fine-tuned (IT) models compared to Gemini 1.5, Gemini 2.0, and Gemma 2 on zero-shot benchmarks across different abilities.

Figure 2 | Summary of the performance of different pre-trained models from Gemma 2 and 3 across general abilities. These plots are meant to give a simplified summary and details are in the appendix.

## [gemma_2025_gemma3::s13::c01]
Paper: Gemma 3 Technical Report (Interleaved Local/Global Attention & QK-Norm) (2025) | Section: **Gemma 3 Technical Report** > **5. Ablations** > **5.1. Pre-training ability probing**

code, factuality, multilinguality, reasoning, and vision. The details of the performance across the different public benchmarks used in these plots are summarized in the appendix. Overall, we see that the new versions improve in most categories, despite the addition of vision. We particularly focus on multilinguality in this version, and this directly impacts the quality of our models. However, despite the use of decontamination techniques, there is always a risk of contamination of these probes (Mirzadeh et al., 2024), making more definitive conclusions harder to assess.

<!-- Start of picture text -->
0.1 2B<br>9B<br>0.0<br>0.1<br>1:1 3:1 5:1 7:1<br>Local:Global<br> Perplexity<br><!-- End of picture text -->

Figure 3 | **Impact of Local:Global ratio** on the perplexity on a validation set. The impact is minimal, even with 7-to-1 local to global. This ablation is run with text-only models.

## [kimi_2026_attnres::s00::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS

TECHNICAL REPORT OF ATTENTION RESIDUALS

## [kimi_2026_attnres::s01::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **Kimi Team**

� `https://github.com/MoonshotAI/Attention-Residuals`

## [kimi_2026_attnres::s02::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **ABSTRACT**

Residual connections [12] with PreNorm [60] are standard in modern LLMs, yet they accumulate all layer outputs with fixed unit weights. This uniform aggregation causes uncontrolled hidden-state growth with depth, progressively diluting each layer’s contribution [27]. We propose _Attention Residuals (AttnRes)_ , which replaces this fixed accumulation with softmax attention over preceding layer outputs, allowing each layer to selectively aggregate earlier representations with learned, inputdependent weights. To address the memory and communication overhead of attending over all preceding layer outputs for large-scale model training, we introduce _Block AttnRes_ , which partitions layers into blocks and attends over block-level representations, reducing the memory footprint while preserving most of the gains of full AttnRes. Combined with cache-based pipeline communication and a two-phase computation strategy, Block AttnRes becomes a practical drop-in replacement for standard residual connections with minimal overhead.

Scaling law experiments confirm that the improvement is consistent across model sizes, and ablations validate the benefit of content-dependent depth-wise selection. We further integrate AttnRes into the Kimi Linear architecture [69] (48B total / 3B activated parameters) and pre-train on 1.4T tokens, where AttnRes mitigates PreNorm dilution, yielding more uniform output magnitudes and gradient distribution across depth, and improves downstream performance across all evaluated tasks.

## [kimi_2026_attnres::s02::c01]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **ABSTRACT**

<!-- Start of picture text -->
Output Output Output<br>w α w α<br>MoE<br>MoE K V w<br>w α Q MoE α<br>w<br>Attention Attention w<br>Attention α<br>w α<br>MoE MoE AttnRes Op  ( α ) MoE w α<br>w α<br>Attention w<br>Attention Attention α<br>w α Block  n -1<br>...<br>... Block  n -2<br>· ··<br>Embedding Embedding Embedding<br>(a) Standard Residuals (b) Full Attention Residuals (c) Block Attention Residuals<br><!-- End of picture text -->

Figure 1: Overview of Attention Residuals. **(a)** Standard Residuals: standard residual connections with uniform additive accumulation. **(b)** Full AttnRes: each layer selectively aggregates all previous layer outputs via learned attention weights. **(c)** Block AttnRes: layers are grouped into blocks, reducing memory from _O_ ( _Ld_ ) to _O_ ( _Nd_ ).

Attention Residuals

TECHNICAL REPORT

## [kimi_2026_attnres::s03::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **1 Introduction**

Standard residual connections [12] are the _de facto_ building block of modern LLMs [35, 51, 9]. The update **_h_** _l_ = **_h_** _l−_ 1 + _fl−_ 1( **_h_** _l−_ 1) is widely understood as a _gradient highway_ that lets gradients bypass transformations via identity mappings, enabling stable training at depth. Yet residuals also play a second role that has received less attention. Unrolling the recurrence shows that every layer receives the same uniformly-weighted sum of all prior layer outputs; residuals define how information aggregates across depth. Unlike sequence mixing and expert routing, which now employ learnable input-dependent weighting [53, 20, 9], this depth-wise aggregation remains governed by fixed unit weights, with no mechanism to selectively emphasize or suppress individual layer contributions.

In practice, PreNorm [60] has become the dominant paradigm, yet its unweighted accumulation causes hidden-state magnitudes to grow as _O_ ( _L_ ) with depth, progressively diluting each layer’s relative contribution [27]. Early-layer information is buried and cannot be selectively retrieved; empirically, a significant fraction of layers can be pruned with minimal loss [11]. Recent efforts such as scaled residual paths [54] and multi-stream recurrences [72] remain bound to the additive recurrence, while methods that do introduce cross-layer access [36, 56] are difficult to scale. The situation parallels the challenges that recurrent neural networks (RNNs) faced over the sequence dimension before attention mechanism provided an alternative.

## [kimi_2026_attnres::s03::c01]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **1 Introduction**

We observe a formal duality between depth-wise accumulation and the sequential recurrence in RNNs. Building on this duality, we propose **Attention Residuals (AttnRes)** , which replaces the fixed accumulation **_h_** _l_ =<sup>�</sup> _i_<sup>**_v_**</sup><sup>_i_</sup> with **_h_** _l_ =<sup>�</sup> _i_<sup>_αi→l·_</sup><sup>**_v_**</sup><sup>_i_,where</sup><sup>_αi→l_are softmax attention weights computed from a single learned pseudo-query</sup> **_w_** _l ∈_ R<sup>_d_</sup> per layer. This lightweight mechanism enables selective, content-aware retrieval across depth with only one _d_ -dimensional vector per layer. Indeed, standard residual connections and prior recurrence-based variants can all be shown to perform depth-wise _linear_ attention; AttnRes generalizes them to depth-wise softmax attention, completing for depth the same linear-to-softmax transition that proved transformative over sequences (§6.2, §6.1).

In standard training, Full AttnRes adds negligible overhead, since the layer outputs it requires are already retained for backpropagation. At scale, however, activation recomputation and pipeline parallelism are routinely employed, and these activations must now be explicitly preserved and communicated across pipeline stages. We introduce _Block AttnRes_ to maintain efficiency in this regime: layers are partitioned into _N_ blocks, each reduced to a single representation via standard residuals, with cross-block attention applied only over the _N_ block-level summaries. This brings both memory and communication down to _O_ ( _Nd_ ), and together with infrastructure optimizations (§4), Block AttnRes serves as a drop-in replacement for standard residual connections with marginal training cost and negligible inference latency overhead.

## [kimi_2026_attnres::s03::c02]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **1 Introduction**

Scaling law experiments confirm that AttnRes consistently outperforms the baseline across compute budgets, with Block AttnRes matching the loss of a baseline trained with 1 _._ 25 _×_ more compute. We further integrate AttnRes into the Kimi Linear architecture [69] (48B total / 3B activated parameters) and pre-train on 1.4T tokens. Analysis of the resulting training dynamics reveals that AttnRes mitigates PreNorm dilution, with output magnitudes remaining bounded across depth and gradient norms distributing more uniformly across layers. On downstream benchmarks, our final model improves over the baseline across all evaluated tasks.

## [kimi_2026_attnres::s04::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **1 Introduction** > **Contributions**

- **Attention Residuals.** We propose AttnRes, which replaces fixed residual accumulation with learned softmax attention over depth, and its scalable variant Block AttnRes that reduces memory and communication from _O_ ( _Ld_ ) to _O_ ( _Nd_ ). Through a unified structured-matrix analysis, we show that standard residuals and prior recurrence-based variants correspond to depth-wise _linear_ attention, while AttnRes performs depth-wise softmax attention.

- **Infrastructure for scale.** We develop system optimizations that make Block AttnRes practical and efficient at scale, including cross-stage caching that eliminates redundant transfers under pipeline parallelism and a two-phase inference strategy that amortizes cross-block attention via online softmax [31]. The resulting training overhead is marginal, and the inference latency overhead is less than 2% on typical inference workloads.

- **Comprehensive evaluation and analysis.** We validate AttnRes through scaling law experiments, component ablations, and downstream benchmarks on a 48B-parameter model pre-trained on 1.4T tokens, demonstrating consistent improvements over standard residual connections. Training dynamics analysis further reveals that AttnRes mitigates PreNorm dilution, yielding bounded hidden-state magnitudes and more uniform gradient distribution across depth.

2

Attention Residuals

TECHNICAL REPORT

## [kimi_2026_attnres::s05::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **2 Motivation**

**Notation.** Consider a batch of input sequences with shape _B × T × d_ , where _B_ is the batch size, _T_ is the sequence length, and _d_ is the hidden dimension. For clarity, we write formulas for a single token: **_h_** _l ∈_ R<sup>_d_</sup> denotes the hidden state entering layer _l_ , where _l ∈{_ 1 _, . . . , L}_ is the layer index and _L_ is the total number of layers. The token embedding is **_h_** 1. The function _fl_ represents the transformation applied by layer _l_ . In Transformer models, we treat each self-attention or MLP as an individual _layer_ .

## [kimi_2026_attnres::s06::c00]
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

## [kimi_2026_attnres::s06::c01]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **2 Motivation** > **2.1 Training Deep Networks via Residuals**

where **_g_** _l ∈_ [0 _,_ 1]<sup>_d_</sup> interpolates between the transformation and the identity path. More generally, both are instances of a weighted recurrence **_h_** _l_ = _αl ·_ **_h_** _l−_ 1 + _βl · fl−_ 1( **_h_** _l−_ 1), with residual setting _αl_ = _βl_ =1 and Highway setting _αl_ =1 _−_ **_g_** _l, βl_ = **_g_** _l_ .

**Limitations.** Whether fixed or gated, both approaches share a fundamental constraint: each layer can only access its immediate input **_h_** _l−_ 1, a single compressed state that conflates all earlier layer outputs, rather than the individual outputs themselves. This entails several limitations: (1) _no selective access_ : different layer types (e.g., attention vs. MLP) receive the same aggregated state, despite potentially benefiting from different weightings; (2) _irreversible loss_ : information lost through aggregation cannot be selectively recovered in deeper layers; and (3) _output growth_ : later layers learn increasingly larger outputs to gain influence over the accumulated residual, which can destabilize training. These limitations motivate a mechanism that lets each layer selectively aggregate information from all preceding layers.

## [kimi_2026_attnres::s07::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **3 Attention Residuals: A Unified View of Time and Depth**

The limitations discussed above are reminiscent of similar bottlenecks in sequence modeling, suggesting that we seek similar solutions for the depth dimension.

**The Duality of Time and Depth.** Like RNNs over time, residual connections compress all prior information into a single state **_h_** _l_ over depth. For sequence modeling, the Transformer improved upon RNNs by replacing recurrence with attention [3, 52], allowing each position to selectively access all previous positions with data-dependent weights. We propose the same methodology for depth:

<!-- Start of picture text -->
l− 1<br>h l =  α 0 →l ·  h 1 + � αi→l · fi ( h i ) (1)<br>i =1<br><!-- End of picture text -->

where _αi→l_ are layer-specific attention weights satisfying<sup>�</sup><sup>_l_</sup> _i_<sup>_−_</sup> =0<sup>1</sup><sup>_αi→l_= 1.Unlike sequence length (which can reach</sup> millions of tokens), network depth is typically modest ( _L <_ 1000), making _O_ ( _L_<sup>2</sup> ) attention over depth computationally feasible. We call this approach _Attention Residuals_ , abbreviated as _AttnRes_ .

3

Attention Residuals

TECHNICAL REPORT

## [kimi_2026_attnres::s08::c00]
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

## [kimi_2026_attnres::s08::c01]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **3 Attention Residuals: A Unified View of Time and Depth** > **3.1 Full Attention Residuals**

**Overhead.** The _O_ ( _Ld_ ) memory overlaps entirely with the activations already retained for backpropagation, so Full AttnRes introduces no additional memory overhead in vanilla training. At scale, however, activation recomputation and pipeline parallelism are widely adopted: layer outputs that would otherwise be freed and recomputed must now be kept alive for all subsequent layers, and under pipeline parallelism each must further be transmitted across stage boundaries. Both the memory and communication overhead then grow as _O_ ( _Ld_ ).

**Blockwise optimization.** A deliberate design choice in Full AttnRes is that the _pseudo_ -query **_w_** _l_ is a learned parameter decoupled from the layer’s forward computation. This independence means that attention weights for any group of layers can be computed in parallel without waiting for their sequential outputs, and in particular permits grouping the _L_ layers into _N_ blocks of _S_ layers each and batching the attention computation within each block, reducing per-layer memory I/O from _O_ ( _Ld_ ) to _O_ (( _S_ + _N_ ) _d_ ) (we defer the detailed two-phase strategy to §4). Under current distributed training regimes, however, the dominant cost is not local memory bandwidth but cross-stage communication under pipeline parallelism: every layer output must still be transmitted between stages, and this _O_ ( _Ld_ ) communication overhead cannot be alleviated by local batching. This motivates the Block AttnRes variant introduced below, which reduces the number of cross-stage representations from _L_ to _N_ . We anticipate that future interconnect improvements will make the full _O_ ( _Ld_ ) communication practical, fully realizing the potential of Full AttnRes.

## [kimi_2026_attnres::s09::c00]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **3 Attention Residuals: A Unified View of Time and Depth** > **3.2 Block Attention Residuals**

We propose _Block Attention Residuals_ , which partitions the _L_ layers into _N_ blocks: within each block, the layer outputs are reduced to a single representation via summation, and across blocks, we apply full attention over only _N_ block-level representations and the token embedding. This reduces both memory and communication overhead from _O_ ( _Ld_ ) to _O_ ( _Nd_ ).

**Intra-Block Accumulation.** Specifically, we divide the _L_ layers into _N_ blocks of _S_ = _L/N_ layers each, assuming _L_ is divisible by _N_ ; otherwise, the last block contains the remaining _L_ mod _N_ layers. Let _Bn_ denote the set of layer indices in block _n_ ( _n_ = 1 _, . . . , N_ ). To form a block, we sum all of its layer outputs:

<!-- Start of picture text -->
b n = � fj ( h j ) (5)<br>j∈Bn<br><!-- End of picture text -->

We further denote **_b_**<sup>_i_</sup> _n_<sup>as the partial sum over the first</sup><sup>_i_layers in</sup><sup>_Bn_, so that</sup><sup>**_b_**</sup><sup>_n_=</sup><sup>**_b_**</sup><sup>_S_</sup> _n_<sup>.When</sup><sup>_L_is not divisible by</sup><sup>_N_,</sup> the final partial sum is taken as the last block’s representation. As in Full AttnRes, the RMSNorm inside _ϕ_ prevents magnitude differences between complete blocks and partial sums from biasing the attention weights.

4

Attention Residuals

TECHNICAL REPORT

## [kimi_2026_attnres::s09::c01]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **3 Attention Residuals: A Unified View of Time and Depth** > **3.2 Block Attention Residuals**

```
1defblock_attn_res(blocks:list[Tensor],partial_block:Tensor,proj:Linear,norm:RMSNorm)->Tensor:
2"""
3Inter-blockattention:attendoverblockreps+partialsum.
4blocks:
5Ntensorsofshape[B,T,D]:completedblockrepresentationsforeachpreviousblock
6partial_block:
7[B,T,D]:intra-blockpartialsum(b_n^i)
8"""
9V=torch.stack(blocks+[partial_block])#[N+1,B,T,D]
10K=norm(V)
11logits=torch.einsum('d,nbtd->nbt',proj.weight.squeeze(),K)
12h=torch.einsum('nbt,nbtd->btd',logits.softmax(0),V)
13returnh
14
15defforward(self,blocks:list[Tensor],hidden_states:Tensor)->tuple[list[Tensor],Tensor]:
16partial_block=hidden_states
17#applyblockattnresbeforeattn
18#blocksalreadyincludetokenembedding
19h=block_attn_res(blocks,partial_block,self.attn_res_proj,self.attn_res_norm)
20
21#ifreachesblockboundary,startnewblock
22#block_sizecountsATTN+MLP;eachtransformerlayerhas2
23ifself.layer_number%(self.block_size//2)==0:
24blocks.append(partial_block)
25partial_block=None
26
27#self-attentionlayer
28attn_out=self.attn(self.attn_norm(h))
29partial_block=partial_block+attn_outifpartial_blockisnotNoneelseattn_out
30
31#applyblockattnresbeforeMLP
32h=block_attn_res(blocks,partial_block,self.mlp_res_proj,self.mlp_res_norm)
33
34#MLPlayer
35mlp_out=self.mlp(self.mlp_norm(h))
36partial_block=partial_block+mlp_out
37
38returnblocks,partial_block
```

Figure 2: PyTorch-style pseudo code for Block Attention Residuals. `block_attn_res` computes softmax attention over block representations using a learned pseudo-query **_w_** _l_ ; `forward` is a single-layer pass that maintains `partial_block` ( **_b_** _n_<sup>_i_, intra-block</sup> residual) and `blocks` ([ **_b_** 0 _, . . . ,_ **_b_** _n−_ 1], inter-block history).

## [kimi_2026_attnres::s09::c02]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **3 Attention Residuals: A Unified View of Time and Depth** > **3.2 Block Attention Residuals**

**Inter-Block Attention.** In Full AttnRes, the input to layer _l_ is computed by attending over all outputs up to _fl−_ 1( **_h_** _l−_ 1). The block-wise variant replaces these individual outputs with block representations, defining **_b_** 0 = **_h_** 1 so that the token embedding is always included as a source. For the _i_ -th layer in block _n_ , the value matrix is:

<!-- Start of picture text -->
if  i  = 1 (first layer of block  n )<br>V  = (6)<br>�[[ bb 00 ,,  b b 11 , . . . ,, . . . ,  b b nn−− 11 , ] ⊤  b i n − 1 ] ⊤ if  i ≥ 2 (subsequent layers)<br><!-- End of picture text -->

Keys and attention weights follow Eq. 3 and Eq. 2. The input of the very first layer of the network is the token embeddings, i.e. **_b_** 0 = **_h_** 1. In each block, the first layer receives the previous block representations and the token embeddings, and the subsequent layers additionally attend to the partial sum **_b_**<sup>_i_</sup> _n_<sup>_−_1</sup> . The final output layer aggregates all _N_ block representations. Fig. 2 provides PyTorch-style pseudocode for Block AttnRes.

**Efficiency.** Since each layer now attends over _N_ block representations rather than _L_ individual outputs, memory reduces from _O_ ( _L_ ) to _O_ ( _N_ ) and computation from _O_ ( _L_<sup>2</sup> ) to _O_ ( _N_<sup>2</sup> ). The block count _N_ interpolates between two extremes: _N_ = _L_ recovers Full AttnRes, while _N_ = 1 reduces to standard residual connections with the embedding isolated as **_b_** 0. Empirically, we find that _N ≈_ 8 recovers most of the benefit across model scales, requiring only eight stored hidden states per token (see § 5).

## [kimi_2026_attnres::s09::c03]
Paper: Attention Residuals (AttnRes) (2026) | Section: ATTENTION RESIDUALS > **3 Attention Residuals: A Unified View of Time and Depth** > **3.2 Block Attention Residuals**

Beyond memory and computation, the block structure also benefits inference latency: block boundaries define the dispatch granularity for the blockwise optimization described in §3, and the fixed block count _N_ bounds the KV cache size. The parallel inter-block results are merged with the sequential intra-block partial sums via online softmax [31], preserving exact equivalence (§4).

## [shazeer_2019_mqa::s00::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need**

Noam Shazeer Google noam@google.com

November 7, 2019

## [shazeer_2019_mqa::s01::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **Abstract**

Multi-head attention layers, as used in the Transformer neural sequence model, are a powerful alternative to RNNs for moving information across and between sequences. While training these layers is generally fast and simple, due to parallelizability across the length of the sequence, incremental inference (where such paralleization is impossible) is often slow, due to the memory-bandwidth cost of repeatedly loading the large "keys" and "values" tensors. We propose a variant called multi-query attention, where the keys and values are shared across all of the different attention "heads", greatly reducing the size of these tensors and hence the memory bandwidth requirements of incremental decoding. We verify experimentally that the resulting models can indeed be much faster to decode, and incur only minor quality degradation from the baseline.

## [shazeer_2019_mqa::s02::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **1 Introduction**

The Transformer neural sequence model [Vaswani et al., 2017] has emerged as a popular alternative to recurrent sequence models. Transformer relies on attention layers to communicate information between and across sequences. One major challenge with Transformer is the speed of incremental inference. As we will discuss, the speed of incremental Transformer inference on modern computing hardware is limited by the memory bandwidth necessary to reload the large "keys" and "values" tensors which encode the state of the attention layers. In the following sections, we will review the multi-head-attention layers used by Transformer, provide a performance analysis, and propose an architectural variation (multi-query attention) which greatly improves inference speed with only minor quality degradation.

## [shazeer_2019_mqa::s03::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **2 Background: Neural Attention**

Neural Attention, introduced by [Bahdanau et al., 2014], is a powerful tool for manipulating variable-length representations. A neural attention function takes a single query-vector _q_ and a set of _m_ different (key-vector, value-vector) pairs (represented by the matrices _K_ and _V_ ), and produces an output vector _y_ . The output _y_ is computed as a weighted sum of the different value vectors, where the weights are derived by comparing the query to the keys.

## [shazeer_2019_mqa::s04::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **2 Background: Neural Attention** > **2.1 Dot-Product Attention**

The following code describes a common formulation, where the weights are computed as the softmax of the dot-products of the query with the different keys.

1

def DotProductAttention ( q , K, V ) : " " " Dot−Product Attention on one query . Args : q : a vector with shape [ k ] K: a matrix with shape [m, k ] V: a matrix with shape [m, v ] Returns : y : a vector with shape [ v ] " " " l o g i t s = t f . einsum ( "k ,mk−>m" , q , K) weights = t f . softmax ( l o g i t s ) return t f . einsum ( "m,mv−>v" , weights , V)

Our code samples use **einsum** notation, as defined in TensorFlow and numpy, for generalized contractions between tensors of arbitrary dimension. In this notation, an equation names the dimensions of the input and output Tensors. The computation is numerically equivalent to broadcasting each input to have the union of all dimensions, multiplying component-wise, and summing across all dimensions not in the desired output shape.

## [shazeer_2019_mqa::s05::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **2 Background: Neural Attention** > **2.2 Multi-head Attention**

The "Transformer" seuqence-to-sequence model [Vaswani et al., 2017] uses _h_ different attention layers (heads) in parallel, which the authors refer to as "Multi-head attention". The query vectors for the _h_ different layers are derived from _h_ different learned linear projections _Pq_ of an input vector _x_ . Similarly, the keys and values are derived from _h_ different learned linear projections _Pk, Pv_ of a collection _M_ of _m_ different input vectors. The outputs of the _h_ layers are themselves passed through different learned linear projections _Po_ , then summed. For simplicity, we give the input and output vectors identical dimensionality _d_ . The The computation can be expressed as follows:

def MultiheadAttention ( x , M, P_q, P_k, P_v, P_o ) : " " " Multi−head Attention on one query . Args : x : a vector with shape [ d ] M: a matrix with shape [m, d ] P_q: a tensor with shape [ h , d , k ] P_k: a tensor with shape [ h , d , k ] P_v: a tensor with shape [ h , d , v ] P_o: a tensor with shape [ h , d , v ] Returns : y : a vector with shape [ d ] " " " q = t f . einsum ( "d , hdk−>hk " , x , P_q) K = t f . einsum ( "md, hdk−>hmk" , M, P_k) V = t f . einsum ( "md, hdv−>hmv" , M, P_v) l o g i t s = t f . einsum ( "hk ,hmk−>hm" , q , K) weights = t f . softmax ( l o g i t s ) o = t f . einsum ( "hm,hmv−>hv " , weights , V) y = t f . einsum ( "hv , hdv−>d" , o , P_o) return y

Note: [Vaswani et al., 2017] include a constant scaling factor on the logits. We omit this in our code, as it can be folded into the linear projections _Pq_ or _Pk_ .

2

## [shazeer_2019_mqa::s06::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **2 Background: Neural Attention** > **2.3 Multi-head Attention (Batched)**

In practice, it is far more efficient to batch together multiple queries. The code below adds two types of batching. First, we generate queries from _n_ different positions in a sequence. These queries all interact with the same keys and values. In addition, we process a batch of _b_ different non-interacting sequences at once. Following [Vaswani et al., 2017], in an autoregressive model, we can prevent backward-information-flow by adding a "mask" to the logits containing the value −∞ in the illegal positions.

def MultiheadAttentionBatched( X, M, mask , P_q, P_k, P_v, P_o ) : " " " Multi−head Attention . Args : X: a tensor with shape [ b , n , d ] M: a tensor with shape [ b , m, d ] mask : a tensor with shape [ b , h , n , m] P_q: a tensor with shape [ h , d , k ] P_k: a tensor with shape [ h , d , k ] P_v: a tensor with shape [ h , d , v ] P_o: a tensor with shape [ h , d , v ] Returns : Y: a tensor with shape [ b , n , d ] " " " Q = t f . einsum ( "bnd , hdk−>bhnk " , X, P_q) K = t f . einsum ( "bmd, hdk−>bhmk" , M, P_k) V = t f . einsum ( "bmd, hdv−>bhmv" , M, P_v) l o g i t s = t f . einsum ( "bhnk , bhmk−>bhnm" , Q, K) weights = t f . softmax ( l o g i t s + mask ) O = t f . einsum ( "bhnm,bhmv−>bhnv " , weights , V) Y = t f . einsum ( "bhnv , hdv−>bnd" , O, P_o) return Y

## [shazeer_2019_mqa::s07::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **2 Background: Neural Attention** > **2.3 Multi-head Attention (Batched)** > **2.3.1 Performance Analysis of Batched Multi-head Attention**

To simplify the performance analysis, we will make several simplifying assumptions:

- _m_ = _n_

- _k_ = _v_ = _h_<sup>_d_,assuggestedby[Vaswanietal.,2017]</sup>

- _n_ ≤ _d_

The total number of arithmetic operations is Θ( _bnd_<sup>2</sup> ). (Since the complexity of each of the tf.einsum operations above is _O_ ( _bnd_<sup>2</sup> ) given the simplifying assumptions.

The total size of memory to be accessed is equal to the sum of the sizes of all the tensors involved: _O_ ( _bnd_ + _bhn_<sup>2</sup> + _d_<sup>2</sup> ). The first term is due to _X_ , _M_ , _Q_ , _K_ , _V_ , _O_ and _Y_ , the second term due to the logits and weights, and the third term due to the projection tensors _Pq_ , _Pk_ , _Pv_ and _Po_ .

Dividing the two, we find that the ratio of memory access to arithmetic operations is _O_ ( _k_<sup>1+</sup> _bn_<sup>1).This low</sup> ratio is necessary for good performance on modern GPU/TPU hardware, where the computational capacity can be two orders of magnitude higher than the memory bandwidth.

## [shazeer_2019_mqa::s08::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **2 Background: Neural Attention** > **2.4 Multihead Attention (Incremental)**

In some settings, data dependencies make it is impossible to process queries from multiple positions in parallel. An example is a self-attention layer in an autoregressive language model such as Transformer [Vaswani et al., 2017]. The queries produced at each position attend to key-value pairs produced at all positions up to and including that position. During training, the ground-truth target sequence is known, and we can use an

3

efficient parallel implementation similar to that in section 2.3. However, when generating from the trained model, the output of the self-attention layer at a particular position affects the token that is generated at the next position, which in turn affects the input to that layer at the next position. This prevents parallel computation. Code for incrementally computing this self-attention layer is shown below.

## [shazeer_2019_mqa::s08::c01]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **2 Background: Neural Attention** > **2.4 Multihead Attention (Incremental)**

def MultiheadSelfAttentionIncremental ( x , prev_K , prev_V , P_q , P_k , P_v , P_o ) : " " " Multi−head Self −Attention ( one step ) . Args : x : a tensor with shape [ b , d ] prev_K : tensor with shape [ b , h , m, k ] prev_V : tensor with shape [ b , h , m, v ] P_q: a tensor with shape [ h , d , k ] P_k: a tensor with shape [ h , d , k ] P_v: a tensor with shape [ h , d , v ] P_o: a tensor with shape [ h , d , v ] Returns : y : a tensor with shape [ b , d ] new_K: tensor with shape [ b , h , m+1, k ] new_V: tensor with shape [ b , h , m+1, v ] " " " q = t f . einsum ( "bd , hdk−>bhk " , x , P_q) new_K = t f . concat ( [ prev_K , t f . expand_dims ( t f . einsum ( "bd , hdk−>bhk " , M, P_k) , a xis =2)] , a xis =2) new_V = t f . concat ( [ prev_V , t f . expand_dims ( t f . einsum ( "bd , hdv−>bhv " , M, P_v) , a xis =2)] , a xis =2) l o g i t s = t f . einsum ( "bhk , bhmk−>bhm" , q , new_K) weights = t f . softmax ( l o g i t s ) o = t f . einsum ( "bhm, bhmv−>bhv " , weights , new_V) y = t f . einsum ( "bhv , hdv−>bd" , O, P_o) return y , new_K, new_V

## [shazeer_2019_mqa::s09::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **2 Background: Neural Attention** > **2.4 Multihead Attention (Incremental)** > **2.4.1 Performance Analysis**

We make the same simplifying assumptions as in section 2.3.1.

Across _n_ calls, the total number of arithmetic operations is again Θ( _bnd_<sup>2</sup> ).

Across _n_ calls, the total amount of memory access is Θ( _bn_<sup>2</sup> _d_ + _nd_<sup>2</sup> ), the first term due to _K_ and _V_ and the second term due to _Pq_ , _Pk_ , _Pv_ and _Po_ .

Dividing the memory by the computations, we find that the ratio of memory access to arithmetic operations is Θ(<sup>_n_</sup> _d_<sup>+1</sup> _b_<sup>).When</sup><sup>_n_≈</sup><sup>_d_or</sup><sup>_b_≈1,theratioiscloseto1,causingmemorybandwidthtobeamajor</sup> performance bottleneck on modern computing hardware. In order to make incremental generation efficient, we must reduce both of these terms to be ≪ 1. The<sup>1</sup> _b_<sup>term istheeasier one-wecan justusealarger batch</sup> size, memory size permitting.

Reducing the<sup>_n_</sup> _d_<sup>term is harder.This term is related to the expense of reloading at each step the</sup><sup>_K_and</sup><sup>_V_</sup> tensors representing the memory which have size _bhmk_ = _bn_<sup>2</sup> . One solution is to limit the sequence length _n_ . Another is to reduce the number of positions being attended-to, either by attending to a local neighborhood, or by otherwise compressing the number of memory positions, as in [Liu et al., 2018], [Zhang et al., 2018], [Povey et al., 2018]. In this paper we present an orthogonal approach to reducing the size of the _K_ and _V_ tensors - namely removing their "heads" dimension, while maintaining the "heads" dimension in the queries.

4

## [shazeer_2019_mqa::s10::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **3 Multi-Query Attention**

We introduce **multi-query Attention** as a variation of multi-head attention as described in [Vaswani et al., 2017]. Multi-head attention consists of multiple attention layers (heads) in parallel with different linear transformations on the queries, keys, values and outputs. Multi-query attention is identical except that the different heads share a single set of keys and values. The code for (incremental) multi-query (self) attention is identical to the code listed above for multi-head attention, except that we remove the letter "h" from the tf.einsum equations where it represents the "heads" dimension of _K_ , _V_ , _Pk_ , or _Pv_ .

def MultiqueryAttentionBatched ( X, M, mask , P_q, P_k, P_v, P_o ) : " " " Multi−Query Attention . Args : X: a tensor with shape [ b , n , d ] M: a tensor with shape [ b , m, d ] mask : a tensor with shape [ b , h , n , m] P_q: a tensor with shape [ h , d , k ] P_k: a tensor with shape [ d , k ] P_v: a tensor with shape d , v ] P_o: a tensor with shape [ h , d , v ] Returns : Y: a tensor with shape [ b , n , d ] " " " Q = t f . einsum ( "bnd , hdk−>bhnk " , X, P_q) K = t f . einsum ( "bmd, dk−>bmk" , M, P_k) V = t f . einsum ( "bmd, dv−>bmv" , M, P_v) l o g i t s = t f . einsum ( "bhnk ,bmk−>bhnm" , Q, K) weights = t f . softmax ( l o g i t s + mask ) O = t f . einsum ( "bhnm,bmv−>bhnv " , weights , V) Y = t f . einsum ( "bhnv , hdv−>bnd" , O, P_o) return Y

5

## [shazeer_2019_mqa::s10::c01]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **3 Multi-Query Attention**

def MultiquerySelfAttentionIncremental ( x , prev_K , prev_V , P_q , P_k , P_v , P_o ) : " " " Multi−query Self −Attention ( one step ) . Args : x : a tensor with shape [ b , d ] prev_K : tensor with shape [ b , m, k ] prev_V : tensor with shape [ b , m, v ] P_q: a tensor with shape [ h , d , k ] P_k: a tensor with shape [ d , k ] P_v: a tensor with shape [ d , v ] P_o: a tensor with shape [ h , d , v ] Returns : y : a tensor with shape [ b , d ] new_K: tensor with shape [ b , m+1, k ] new_V: tensor with shape [ b , m+1, v ] " " " q = t f . einsum ( "bd , hdk−>bhk " , x , P_q) K = t f . concat ( [ prev_K , t f . expand_dims ( t f . einsum ( "bd , dk−>bk " , M, P_k) , a xis =2)] , a xis =2) V = t f . concat ( [ prev_V , t f . expand_dims ( t f . einsum ( "bd , dv−>bv " , M, P_v) , a xis =2)] , a xis =2) l o g i t s = t f . einsum ( "bhk ,bmk−>bhm" , q , K) weights = t f . softmax ( l o g i t s ) o = t f . einsum ( "bhm,bmv−>bhv " , weights , V) y = t f . einsum ( "bhv , hdv−>bd" , O, P_o) return y , K, V

## [shazeer_2019_mqa::s11::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **3 Multi-Query Attention** > **3.1 Performance Analysis for Incremental Multi-Query Attention**

We make the same simplifying assumptions as in section 2.3.1.

Across _n_ calls, the total number of arithmetic operations is again Θ( _bnd_<sup>2</sup> ).

Across _n_ calls, the total amount of memory access is Θ( _bnd_ + _bn_<sup>2</sup> _k_ + _nd_<sup>2</sup> ), the first term due to _x_ , _q_ , _o_ and _y_ , the second term due to _K_ and _V_ and the third term due to _Pq_ , _Pk_ , _Pv_ , _Po_ .

Dividing the memory by the computations, we find that the ratio of memory access to arithmetic operations is Θ( _d_<sup>1+</sup> _dh_<sup>_n_+1</sup> _b_<sup>).Wehavereducedtheoffensive</sup><sup>_n_</sup> _d_<sup>byafactorof</sup><sup>_h_.Theoretically,givenlargebatch</sup> size _b_ , this should dramatically improve performance of incremental generation. In our experimental section, we will show that the performance gains are real and that model quality remains high.

## [shazeer_2019_mqa::s12::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.1 Experimental Setup**

Following [Vaswani et al., 2017], we evaluate on the WMT 2014 English-German translation task. As a baseline, we use an encoder-decoder Transformer model with 6 layers, using _dmodel_ = 1024 _dff_ = 4096, _h_ = 8, _dk_ = _dv_ = 128, learned positional embeddings, and weight-sharing between the token-embedding and output layers. The baseline model and all variations have 211 million parameters. All models were trained for 100,000 steps ( 20 epochs). Each training batch consisted of 128 examples, each of which consisted of a 256-token input sequence and a 256-token target sequence (multiple training sentences were concatenated together to reach this length). Models were trained on a 32-core TPUv3 cluster, with each model taking about 2 hours to train. We used an implementation from the tensor2tensor and mesh-tensorflow libraries.

6

The configurations used can be found at [to be added before publication] , including details about learning rates, dropout, label smoothing, etc.

In our "multi-query" model, we replace all of the attention layers in the model to multi-query attention. This includes the encoder-self-attention, decoder-self-attention and encoder-decoder-attention layers. We widen the feed-forward hidden layers from 4096 to 5440 to make the total parameter-count equal to that of the baseline.

To demonstrate that local-attention and multi-query attention are orthogonal, we also trained "local" versions of the baseline and multi-query models, where the decoder-self-attention layers (but not the other attention layers) restrict attention to the current position and the previous 31 positions.

## [shazeer_2019_mqa::s12::c01]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.1 Experimental Setup**

A simpler alternative way to reduce the sizes of _K_ and _V_ is to reduce the number of heads _h_ and/or to reduce the dimensionalities _k_ and _v_ of the keys and values. We trained several such models for comparison, again widening the feed-forward hidden layers to make the total parameter-count equal to that of the baseline.

We preformed a similar set of experiments using "transformer-decoder" language models on the BillionWord Language Modeling Benchmark [Chelba et al., 2013]. For the baseline, we use a model with 6 layers, _dmodel_ = 1024 _dff_ = 8192, _h_ = 8, _dk_ = _dv_ = 128. The total parameter count is 192 million for the baseline and for all variations. We trained for 136K steps (10 epochs) at a batch size of 64K tokens. Again, we used a 32-core TPUv3 cluster for approximately 3 hours to train each model.

## [shazeer_2019_mqa::s13::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.2 Model Quality**

Table 1 shows results for the machine-translation experiments. We decoded the dev set using greedy maximum-likelihood decoding and computed BLEU score with sacrebleu "sacrebleu -t wmt13 -l en-de -tok intl". We also list per-subword-token perplexity on the dev set. According to both of these metrics, the multi-query attention model seems to be slightly worse than the baseline, but much closer than any of the alternatives involving decreasing _h_ , _dk_ and _dv_ .

We validated the results by decoding the test set using both greedy decoding and beam search (beam 4, _α_ = 0 _._ 6), and evaluated with sacrebleu "sacrebleu -t wmt14 -l en-de -tok intl". Again, the multiquery model performed similarly to the baseline, and actually had the highest BLEU score (28.5) with beam-4 decoding.

Table 3 shows results for the billion-word language modeling benchmark. Models were evaluated by perword (not per-subword-token) perplexity on the dev set. The results paint a similar picture to the translation results. The multi-query attention model was slightly worse than the baseline, but significantly better than any of the alternatives involving decreasing _h_ , _dk_ and _dv_ .

## [shazeer_2019_mqa::s14::c00]
Paper: Fast Transformer Decoding: One Write-Head is All You Need (MQA) (2019) | Section: **Fast Transformer Decoding: One Write-Head is All You Need** > **4 Experiments and Results** > **4.3 Speed**

Table 2 shows training and inference times for the various models. Both training and inference speeds were evaluated on one TPUv2 (8 cores). A training step (consisting of 32,768 input tokens and 32,768 target tokens, as described above) took 433ms for the base model and 425ms for the multi-query model. Dividing by 32,768, we find that the training time is 13.2 _µs_ per (input-token + target-token), as listed in Table 2.

We ran incremental greedy inference on a batch of 1024 sequences (128 per core) using a source-sequence length of 128 tokens and a target sequence length of 128.<sup>1</sup> For the baseline model, the encoder part of the model took 222ms and each incremental step of the decoder took 47ms. Dividing by the respective numbers of tokens, we find that the amortized inference time is 1 _._ 7 _µs_ per token for the encoder and a much larger 46 _µs_ per token for the decoder, as listed in Table 2. For the multi-query model, the encoder took 195ms and the decoder took 3.9ms per step, for amortized per-token costs of 1 _._ 5 _µs_ and 3 _._ 8 _µs_ respectively. Table 2 shows these values as well as similar results for beam-search.

> 1Due to system limitations requiring fixed shapes, we used padding and masking in our decoder-self-attention implementation. The memory tensors were thus padded to the maximum length (128), or to the window-size (32) in the case of local attention. Each decoding step thus took the same amount of time. An alternative implementation of incrementally growing the tensors could save time near the beginning of the sequence.

7

Table 1: WMT14 EN-DE Results.

## [shazeer_2020_glu::s00::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > Noam Shazeer

Google

noam@google.com

February 14, 2020

## [shazeer_2020_glu::s01::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > Noam Shazeer > **Abstract**

Gated Linear Units [Dauphin et al., 2016] consist of the component-wise product of two linear projections, one of which is first passed through a sigmoid function. Variations on GLU are possible, using different nonlinear (or even linear) functions in place of sigmoid. We test these variants in the feedforward sublayers of the Transformer [Vaswani et al., 2017] sequence-to-sequence model, and find that some of them yield quality improvements over the typically-used ReLU or GELU activations.

## [shazeer_2020_glu::s02::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **1 Introduction**

The Transformer [Vaswani et al., 2017] sequence-to-sequence model alternates between multi-head attention, and what it calls "position-wise feed-forward networks" (FFN). The FFN takes a vector _x_ (the hidden representation at a particular position in the sequence) and passes it through two learned linear transformations, (represented by the matrices _W_ 1 and _W_ 2 and bias vectors _b_ 1 and _b_ 2). A rectified-linear (ReLU) [Glorot et al., 2011] activation function applied between the two linear transformations.

<!-- Start of picture text -->
FFN( x, W 1 , W 2 , b 1 , b 2) = max(0 , xW 1 +  b 1) W 2 +  b 2 (1)<br><!-- End of picture text -->

<!-- Start of picture text -->
Following the T5 codebase [Raffel et al., 2019] 1 , we use a version with no bias:<br><!-- End of picture text -->

<!-- Start of picture text -->
FFNReLU( x, W 1 , W 2) = max( xW 1 ,  0) W 2 (2)<br><!-- End of picture text -->

Subsequent work has proposed replacing the ReLU with other nonlinear activation functions such as Gaussian Error Linear Units, GELU( _x_ ) = _x_ Φ( _x_ ) [Hendrycks and Gimpel, 2016], and Swish _β_ ( _x_ ) = _xσ_ ( _βx_ ) [Ramachandran et al., 2017].

<!-- Start of picture text -->
FFNGELU( x, W 1 , W 2) = GELU( xW 1) W 2<br>(3)<br>FFNSwish( x, W 1 , W 2) = Swish1( xW 1) W 2<br><!-- End of picture text -->

## [shazeer_2020_glu::s03::c00]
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

## [shazeer_2020_glu::s04::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **3 Experiments on Text-to-Text Transfer Transformer (T5)**

We test the FFN variants we have described on the transfer-learning setup from [Raffel et al., 2019]. An encoder-decoder transformer model [Vaswani et al., 2017] is trained on a denoising objective of predicting missing text segments, and subsequently fine-tuned on various language understanding tasks.

## [shazeer_2020_glu::s05::c00]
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

## [shazeer_2020_glu::s06::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **3 Experiments on Text-to-Text Transfer Transformer (T5)** > **3.2 Pre-Training and Perplexity Results**

Identically to [Raffel et al., 2019], we pre-train for 524,288 steps on the span-filling objective on the C4 dataset. Each training batch consists of 128 examples, each of which has an input of 512 tokens and an output of 114 tokens, the output containing multiple spans of tokens which were deleted from the input<sup>2</sup> . Similarly to [Raffel et al., 2019], we use the Adafactor optimizer [Shazeer and Stern, 2018] and an inversesquare-root learning-rate schedule. We also decay the learning rate linearly for the final 10 percent of the training steps. Our main departure from [Raffel et al., 2019] is that we use no dropout during pre-training. We find this to produce superior results. We compute the log-perplexity on the training objective on a heldout shard of C4, which we believe to be a good indicator of model quality. For each model architecture, we also trained four models for a shorter period (65,536 steps) to measure inter-run variability. The results are listed in table 1. The GEGLU and SwiGLU variants produce the best perplexities.

## [shazeer_2020_glu::s07::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **3 Experiments on Text-to-Text Transfer Transformer (T5)** > **3.3 Fine-Tuning**

We then fine-tune each fully-trained model once on an examples-proportional mixture of the Stanford Question-Answering Dataset (SQuAD) [Rajpurkar et al., 2016] and all the language understanding tasks in the GLUE [Wang et al., 2018] and SuperGlue [Wang et al., 2019] benchmarks.<sup>3</sup> Fine-tuning consists of 131072 steps with a learning rate of 10<sup>−3</sup> . As in training, the input sequences for each step have a combined length of approximately 65,536 tokens. Following [Raffel et al., 2019], we use a dropout rate of 0 _._ 1 on the layer outputs, feed-forward hidden-layers and attention weights. The embedding matrices are fixed during fine-tuning.

Tables 2, 3 and 4 show results on the development sets. For each task, we report the best score of any of the checkpoints recorded during fine-tuning. While the results are noisy, the new GLU-variants perform best on most of the tasks. For comparison, at the bottom of each of the tables we list the reuslts from [Raffel et al., 2019]. The model is identical to our FFNReLU model. Their results are notably worse, which we believe was caused by their use of dropout during pre-training. Also listed are the inter-run standard deviations measured by [Raffel et al., 2019].

Table 2: GLUE Language-Understanding Benchmark [Wang et al., 2018] (dev).

## [shazeer_2020_glu::s07::c01]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **3 Experiments on Text-to-Text Transfer Transformer (T5)** > **3.3 Fine-Tuning**

||Score<br>Average|CoLA<br>MCC|SST-2<br>Acc|MRPC<br>F1|MRPC<br>Acc|STSB<br>PCC|STSB<br>SCC|QQP<br>F1|QQP<br>Acc|MNLIm<br>Acc|MNLImm<br>Acc|QNLI<br>Acc|RTE<br>Acc|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|FFNReLU|83_._80|51_._32|94_._04|**93.08**|**90.20**|89_._64|89_._42|89_._01|91_._75|85_._83|86_._42|92_._81|80_._14|
|FFNGELU|83_._86|53_._48|94_._04|92_._81|**90.20**|89_._69|89_._49|88_._63|91_._62|85_._89|86_._13|92_._39|80_._51|
|FFNSwish|83_._60|49_._79|93_._69|92_._31|89_._46|89_._20|88_._98|88_._84|91_._67|85_._22|85_._02|92_._33|81_._23|
|FFNGLU|84_._20|49_._16|94_._27|92_._39|89_._46|89_._46|89_._35|88_._79|91_._62|86_._36|86_._18|92_._92|**84.12**|
|FFNGEGLU|84_._12|53_._65|93_._92|92_._68|89_._71|90_._26|90_._13|89_._11|91_._85|86_._15|86_._17|92_._81|79_._42|
|FFNBilinear|83_._79|51_._02|**94.38**|92_._28|89_._46|90_._06|89_._84|88_._95|91_._69|**86.90**|**87.08**|92_._92|81_._95|
|FFNSwiGLU|84_._36|51_._59|93_._92|92_._23|88_._97|**90.32**|**90.13**|**89.14**|**91.87**|86_._45|86_._47|**92.93**|83_._39|
|FFNReGLU|**84.67**|**56.16**|**94.38**|92_._06|89_._22|89_._97|89_._85|88_._86|91_._72|86_._20|86_._40|92_._68|81_._59|
|[Raffel et al., 2019]|83_._28|53_._84|92_._68|92_._07|88_._92|88_._02|87_._94|88_._67|91_._56|84_._24|84_._57|90_._48|76_._28|
|ibid. stddev.|0_._235|1_._111|0_._569|0_._729|1_._019|0_._374|0_._418|0_._108|0_._070|0_._291|0_._231|0_._361|1_._393|

## [shazeer_2020_glu::s08::c00]
Paper: GLU Variants Improve Transformer (SwiGLU) (2020) | Section: **GLU Variants Improve Transformer** > **4 Conclusions**

We have extended the GLU family of layers and proposed their use in Transformer. In a transfer-learning setup, the new variants seem to produce better perplexities for the de-noising objective used in pre-training, as well as better results on many downstream language-understanding tasks. These architectures are simple to implement, and have no apparent computational drawbacks. We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence.

> 2Each training step took approximately 0.15 seconds on a 32-core TPUv2 cluster.

> 3This departs from [Raffel et al., 2019], who fine-tuned separately on the different tasks. We chose one fine-tuning run for simplicity.

3

Table 3: SuperGLUE Language-Understanding Benchmark [Wang et al., 2019] (dev).

## [shazeer_2020_glu::s08::c01]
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

## [su_2021_rope::s00::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: Abstract & Introduction

ROFORMER: ENHANCED TRANSFORMER WITH ROTARY POSITION EMBEDDING

**Jianlin Su Yu Lu Shengfeng Pan** Zhuiyi Technology Co., Ltd. Zhuiyi Technology Co., Ltd. Zhuiyi Technology Co., Ltd. Shenzhen Shenzhen Shenzhen `bojonesu@wezhuiyi.com julianlu@wezhuiyi.com nickpan@wezhuiyi.com` **Ahmed Murtadha Bo Wen Yunfeng Liu** Zhuiyi Technology Co., Ltd. Zhuiyi Technology Co., Ltd. Zhuiyi Technology Co., Ltd. Shenzhen Shenzhen Shenzhen `mengjiayi@wezhuiyi.com brucewen@wezhuiyi.com glenliu@wezhuiyi.com`

November 9, 2023

## [su_2021_rope::s01::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **ABSTRACT**

Position encoding recently has shown effective in the transformer architecture. It enables valuable supervision for dependency modeling between elements at different positions of the sequence. In this paper, we first investigate various methods to integrate positional information into the learning process of transformer-based language models. Then, we propose a novel method named Rotary Position Embedding(RoPE) to effectively leverage the positional information. Specifically, the proposed RoPE encodes the absolute position with a rotation matrix and meanwhile incorporates the explicit relative position dependency in self-attention formulation. Notably, RoPE enables valuable properties, including the flexibility of sequence length, decaying inter-token dependency with increasing relative distances, and the capability of equipping the linear self-attention with relative position encoding. Finally, we evaluate the enhanced transformer with rotary position embedding, also called RoFormer, on various long text classification benchmark datasets. Our experiments show that it consistently overcomes its alternatives. Furthermore, we provide a theoretical analysis to explain some experimental results. RoFormer is already integrated into Huggingface: `https://huggingface.co/docs/transformers/model_doc/roformer` .

**_Keywords_** Pre-trained Language Models _·_ Position Information Encoding _·_ Pre-training _·_ Natural Language Processing.

## [su_2021_rope::s02::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **1 Introduction**

The sequential order of words is of great value to natural language understanding. Recurrent neural networks (RRNs) based models encode tokens’ order by recursively computing a hidden state along the time dimension. Convolution neural networks (CNNs) based models (CNNs) Gehring et al. [2017] were typically considered position-agnostic, but recent work Islam et al. [2020] has shown that the commonly used padding operation can implicitly learn position information. Recently, the pre-trained language models (PLMs), which were built upon the transformer Vaswani et al. [2017], have achieved the state-of-the-art performance of various natural language processing (NLP) tasks, including context representation learning Devlin et al. [2019], machine translation Vaswani et al. [2017], and language modeling Radford et al. [2019], to name a few. Unlike, RRNs and CNNs-based models, PLMs utilize the self-attention mechanism to semantically capture the contextual representation of a given corpus. As a consequence, PLMs achieve a significant improvement in terms of parallelization over RNNs and improve the modeling ability of longer intra-token relations compared to CNNs<sup>1</sup> .

1A stack of multiple CNN layers can also capture longer intra-token relation, here we only consider single layer setting.

RoFormer

## [su_2021_rope::s02::c01]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **1 Introduction**

It is noteworthy that the self-attention architecture of the current PLMs has shown to be position-agnostic Yun et al. [2020]. Following this claim, various approaches have been proposed to encode the position information into the learning process. On one side, generated absolute position encoding through a pre-defined function Vaswani et al. [2017] was added to the contextual representations, while a trainable absolute position encoding Gehring et al. [2017], Devlin et al. [2019], Lan et al. [2020], Clark et al. [2020], Radford et al. [2019], Radford and Narasimhan [2018]. On the other side, the previous work Parikh et al. [2016], Shaw et al. [2018], Huang et al. [2018], Dai et al. [2019], Yang et al. [2019], Raffel et al. [2020], Ke et al. [2020], He et al. [2020], Huang et al. [2020] focuses on relative position encoding, which typically encodes the relative position information into the attention mechanism. In addition to these approaches, the authors of Liu et al. [2020] have proposed to model the dependency of position encoding from the perspective of Neural ODE Chen et al. [2018a], and the authors of Wang et al. [2020] have proposed to model the position information in complex space. Despite the effectiveness of these approaches, they commonly add the position information to the context representation and thus render them unsuitable for the linear self-attention architecture.

## [su_2021_rope::s02::c02]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **1 Introduction**

In this paper, we introduce a novel method, namely Rotary Position Embedding(RoPE), to leverage the positional information into the learning process of PLMS. Specifically, RoPE encodes the absolute position with a rotation matrix and meanwhile incorporates the explicit relative position dependency in self-attention formulation. Note that the proposed RoPE is prioritized over the existing methods through valuable properties, including the sequence length flexibility, decaying inter-token dependency with increasing relative distances, and the capability of equipping the linear self-attention with relative position encoding. Experimental results on various long text classification benchmark datasets show that the enhanced transformer with rotary position embedding, namely RoFormer, can give better performance compared to baseline alternatives and thus demonstrates the efficacy of the proposed RoPE.

In brief, our contributions are three-folds as follows:

- We investigated the existing approaches to the relative position encoding and found that they are mostly built based on the idea of the decomposition of adding position encoding to the context representations. We introduce a novel method, namely Rotary Position Embedding(RoPE), to leverage the positional information into the learning process of PLMS. The key idea is to encode relative position by multiplying the context representations with a rotation matrix with a clear theoretical interpretation.

- We study the properties of RoPE and show that it decays with the relative distance increased, which is desired for natural language encoding. We kindly argue that previous relative position encoding-based approaches are not compatible with linear self-attention.

## [su_2021_rope::s02::c03]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **1 Introduction**

- We evaluate the proposed RoFormer on various long text benchmark datasets. Our experiments show that it consistently achieves better performance compared to its alternatives. Some experiments with pre-trained language models are available on GitHub: `https://github.com/ZhuiyiTechnology/roformer` .

The remaining of the paper is organized as follows. We establish a formal description of the position encoding problem in self-attention architecture and revisit previous works in Section **(2)** . We then describe the rotary position encoding (RoPE) and study its properties in Section **(3)** . We report experiments in Section **(4)** . Finally, we conclude this paper in Section **(5)** .

## [su_2021_rope::s03::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **2 Background and Related Work** > **2.1 Preliminary**

Let S _N_ = _{wi}_<sup>_N_</sup> _i_ =1<sup>be a sequence of</sup><sup>_N_input tokens with</sup><sup>_wi_being the</sup><sup>_ith_element.The corresponding word embedding</sup> of S _N_ is denoted as E _N_ = _{_ **_x_** _i}_<sup>_N_</sup> _i_ =1<sup>, where</sup><sup>**_x_**</sup><sup>_i∈_R</sup><sup>_d_is the d-dimensional word embedding vector of token</sup><sup>_wi_without</sup> position information. The self-attention first incorporates position information to the word embeddings and transforms them into queries, keys, and value representations.

<!-- Start of picture text -->
q m =  fq ( x m, m )<br>k n =  fk ( x n, n ) (1)<br>v n =  fv ( x n, n ) ,<br><!-- End of picture text -->

where **_q_** _m,_ **_k_** _n_ and **_v_** _n_ incorporate the _m_<sup>_th_</sup> and _n_<sup>_th_</sup> positions through _fq, fk_ and _fv_ , respectively. The query and key values are then used to compute the attention weights, while the output is computed as the weighted sum over the value

2

RoFormer

representation.

<!-- Start of picture text -->
exp( q m ⊺ √ k d n )<br>am,n =<br>� Nj =1 exp( q √ m ⊺ d k j ) (2)<br>N<br>o m = � am,n v n<br>n =1<br><!-- End of picture text -->

The existing approaches of transformer-based position encoding mainly focus on choosing a suitable function to form Equation (1).

## [su_2021_rope::s04::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **2 Background and Related Work** > **2.2 Absolute position embedding**

A typical choice of Equation (1) is

<!-- Start of picture text -->
ft : t∈{q,k,v} ( x i, i ) :=  W  t : t∈{q,k,v} ( x i  +  p i ) , (3)<br><!-- End of picture text -->

where **_p_** _i ∈_ R<sup>_d_</sup> is a d-dimensional vector depending of the position of token **_x_** _i_ . Previous work Devlin et al. [2019], Lan et al. [2020], Clark et al. [2020], Radford et al. [2019], Radford and Narasimhan [2018] introduced the use of a set of trainable vectors **_p_** _i ∈{_ **_p_** _t}_<sup>_L_</sup> _t_ =1<sup>, where</sup><sup>_L_is the maximum sequence length.The authors of Vaswani et al. [2017] have</sup> proposed to generate **_p_** _i_ using the sinusoidal function.

<!-- Start of picture text -->
= sin( k/ 10000 2 t/d )<br>(4)<br>� pp i,i, 22 tt +1 = cos( k/ 10000 2 t/d )<br><!-- End of picture text -->

in which **_p_** _i,_ 2 _t_ is the 2 _t_<sup>_th_</sup> element of the d-dimensional vector **_p_** _i_ . In the next section, we show that our proposed RoPE is related to this intuition from the sinusoidal function perspective. However, instead of directly adding the position to the context representation, RoPE proposes to incorporate the relative position information by multiplying with the sinusoidal functions.

## [su_2021_rope::s05::c00]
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

## [su_2021_rope::s05::c01]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **2 Background and Related Work** > **2.3 Relative position embedding**

It is noteworthy that the position information in the value term is removed by setting _fv_ ( **_x_** _j_ ) := **_W_** _v_ **_x_** _j_ . Later work Raffel et al. [2020], He et al. [2020], Ke et al. [2020], Huang et al. [2020] followed these settings by only encoding the relative position information into the attention weights. However, the authors of Raffel et al. [2020] reformed Equation (6) as:

<!-- Start of picture text -->
q ⊺ m k n =  x ⊺ m W  ⊺ q W  k x n +  bi,j (8)<br><!-- End of picture text -->

where _bi,j_ is a trainable bias. The authors of Ke et al. [2020] investigated the middle two terms of Equation (6) and found little correlations between absolute positions and words. The authors of Raffel et al. [2020] proposed to model a pair of words or positions using different projection matrices.

<!-- Start of picture text -->
q ⊺ m k n =  x ⊺ m W  ⊺ q W  k x n +  p m ⊺ U ⊺ q U k p n +  bi,j (9)<br><!-- End of picture text -->

3

RoFormer

The authors of He et al. [2020] argued that the relative positions of two tokens could only be fully modeled using the middle two terms of Equation (6). As a consequence, the absolute position embeddings **_p_** _m_ and **_p_** _n_ were simply replaced with the relative position embeddings **_p_** ˜ _m−n_ :

<!-- Start of picture text -->
q ⊺ m k n =  x ⊺ m W  ⊺ q W  k x n +  x m ⊺ W  ⊺ q W  k p ˜ m−n + ˜ p m ⊺ −n W  ⊺ q W  k x n (10)<br><!-- End of picture text -->

## [su_2021_rope::s05::c02]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **2 Background and Related Work** > **2.3 Relative position embedding**

A comparison of the four variants of the relative position embeddings Radford and Narasimhan [2018] has shown that the variant similar to Equation (10) is the most efficient among the other three. Generally speaking, all these approaches attempt to modify Equation (6) based on the decomposition of Equation (3) under the self-attention settings in Equation (2), which was originally proposed in Vaswani et al. [2017]. They commonly introduced to directly add the position information to the context representations. Unlikely, our approach aims to derive the relative position encoding from Equation (1) under some constraints. Next, we show that the derived approach is more interpretable by incorporating relative position information with the rotation of context representations.

## [su_2021_rope::s06::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **3 Proposed approach**

In this section, we discuss the proposed rotary position embedding (RoPE). We first formulate the relative position encoding problem in Section **(3.1)** , we then derive the RoPE in Section **(3.2)** and investigate its properties in Section **(3.3)** .

## [su_2021_rope::s07::c00]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **3 Proposed approach** > **3.1 Formulation**

Transformer-based language modeling usually leverages the position information of individual tokens through a selfattention mechanism. As can be observed in Equation (2), **_q_**<sup>⊺</sup> _m_<sup>**_k_**</sup><sup>_n_typically enables knowledge conveyance between</sup> tokens at different positions. In order to incorporate relative position information, we require the inner product of query **_q_** _m_ and key **_k_** _n_ to be formulated by a function _g_ , which takes only the word embeddings **_x_** _m_ , **_x_** _n_ , and their relative position _m − n_ as input variables. In other words, we hope that the inner product encodes position information only in the relative form:

<!-- Start of picture text -->
⟨fq ( x m, m ) , fk ( x n, n ) ⟩ =  g ( x m,  x n, m − n ) . (11)<br><!-- End of picture text -->

The ultimate goal is to find an equivalent encoding mechanism to solve the functions _fq_ ( **_x_** _m, m_ ) and _fk_ ( **_x_** _n, n_ ) to conform the aforementioned relation.

## [su_2021_rope::s08::c00]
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

## [su_2021_rope::s09::c00]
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

## [su_2021_rope::s09::c01]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **3 Proposed approach** > **3.2.2 General form**

In contrast to the additive nature of position embedding method adopted in the previous works, i.e., Equations (3) to (10), our approach is multiplicative. Moreover, RoPE naturally incorporates relative position information through rotation matrix product instead of altering terms in the expanded formulation of additive position encoding when applied with self-attention.

<!-- Start of picture text -->
θ1 mθ1<br>Constant x'2<br>x2<br>(x1, x2)<br>(x'1, x'2)<br>Query / Key x'1 x1 Position Encoded Query / Key<br>m<br>d=2 Position<br>θ1 θ2 θd/2-1 θd/2<br>Enhanced 1<br>Transformer 2<br>with 3<br>Rotary 4<br>Position 5<br>Embedding 6<br>Query / Key Position Position Encoded Query / Key<br><!-- End of picture text -->

Figure 1: Implementation of Rotary Position Embedding(RoPE).

## [su_2021_rope::s10::c00]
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

## [su_2021_rope::s10::c01]
Paper: RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE) (2021) | Section: **3 Proposed approach** > **3.3 Properties of RoPE**

where _ϕ_ ( _·_ ) _, φ_ ( _·_ ) are usually non-negative functions. The authors of Katharopoulos et al. [2020] have proposed _ϕ_ ( _x_ ) = _φ_ ( _x_ ) = elu( _x_ )+1 and first computed the multiplication between keys and values using the associative property of matrix multiplication. A softmax function is used in Shen et al. [2021] to normalize queries and keys separately before the inner product, which is equivalent to _ϕ_ ( **_q_** _i_ ) = softmax( **_q_** _i_ ) and _ϕ_ ( **_k_** _j_ ) = exp( **_k_** _j_ ). For more details about linear attention, we encourage readers to refer to original papers. In this section, we focus on discussing incorporating RoPE with Equation (18). Since RoPE injects position information by rotation, which keeps the norm of hidden representations unchanged, we can combine RoPE with linear attention by multiplying the rotation matrix with the outputs of the non-negative functions.

<!-- Start of picture text -->
� Nn =1 � R d Θ ,m ϕ ( q m ) �⊺� R d Θ ,n φ ( k n ) � v n<br>Attention( Q ,  K ,  V ) m = . (19)<br>� Nn =1 ϕ ( q m )⊺ φ ( k n )<br><!-- End of picture text -->

It is noteworthy that we keep the denominator unchanged to avoid the risk of dividing zero, and the summation in the numerator could contain negative terms. Although the weights for each value **_v_** _i_ in Equation (19) are not strictly probabilistic normalized, we kindly argue that the computation can still model the importance of values.

## [vaswani_2017_transformer::s00::c00]
Paper: Attention Is All You Need (2017) | Section: Abstract & Introduction

Provided proper attribution is provided, Google hereby grants permission to reproduce the tables and figures in this paper solely for use in journalistic or scholarly works.

## [vaswani_2017_transformer::s01::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need**

**Ashish Vaswani**<sup>_∗_</sup> **Noam Shazeer**<sup>_∗_</sup> **Niki Parmar**<sup>_∗_</sup> **Jakob Uszkoreit**<sup>_∗_</sup> Google Brain Google Brain Google Research Google Research `avaswani@google.com noam@google.com nikip@google.com usz@google.com`

**Llion Jones**<sup>_∗_</sup> **Aidan N. Gomez**<sup>_∗†_</sup> **Łukasz Kaiser**<sup>_∗_</sup> Google Research University of Toronto Google Brain `llion@google.com aidan@cs.toronto.edu lukaszkaiser@google.com`

**Illia Polosukhin**<sup>_∗‡_</sup> `illia.polosukhin@gmail.com`

## [vaswani_2017_transformer::s02::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **Abstract**

The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. Our model achieves 28.4 BLEU on the WMT 2014 Englishto-German translation task, improving over the existing best results, including ensembles, by over 2 BLEU. On the WMT 2014 English-to-French translation task, our model establishes a new single-model state-of-the-art BLEU score of 41.8 after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models from the literature. We show that the Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data.

## [vaswani_2017_transformer::s02::c01]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **Abstract**

> _∗_ Equal contribution. Listing order is random. Jakob proposed replacing RNNs with self-attention and started the effort to evaluate this idea. Ashish, with Illia, designed and implemented the first Transformer models and has been crucially involved in every aspect of this work. Noam proposed scaled dot-product attention, multi-head attention and the parameter-free position representation and became the other person involved in nearly every detail. Niki designed, implemented, tuned and evaluated countless model variants in our original codebase and tensor2tensor. Llion also experimented with novel model variants, was responsible for our initial codebase, and efficient inference and visualizations. Lukasz and Aidan spent countless long days designing various parts of and implementing tensor2tensor, replacing our earlier codebase, greatly improving results and massively accelerating our research.

> _†_ Work performed while at Google Brain.

> _‡_ Work performed while at Google Research.

31st Conference on Neural Information Processing Systems (NIPS 2017), Long Beach, CA, USA.

## [vaswani_2017_transformer::s03::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **1 Introduction**

Recurrent neural networks, long short-term memory [13] and gated recurrent [7] neural networks in particular, have been firmly established as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation [35, 2, 5]. Numerous efforts have since continued to push the boundaries of recurrent language models and encoder-decoder architectures [38, 24, 15].

Recurrent models typically factor computation along the symbol positions of the input and output sequences. Aligning the positions to steps in computation time, they generate a sequence of hidden states _ht_ , as a function of the previous hidden state _ht−_ 1 and the input for position _t_ . This inherently sequential nature precludes parallelization within training examples, which becomes critical at longer sequence lengths, as memory constraints limit batching across examples. Recent work has achieved significant improvements in computational efficiency through factorization tricks [21] and conditional computation [32], while also improving model performance in case of the latter. The fundamental constraint of sequential computation, however, remains.

Attention mechanisms have become an integral part of compelling sequence modeling and transduction models in various tasks, allowing modeling of dependencies without regard to their distance in the input or output sequences [2, 19]. In all but a few cases [27], however, such attention mechanisms are used in conjunction with a recurrent network.

## [vaswani_2017_transformer::s03::c01]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **1 Introduction**

In this work we propose the Transformer, a model architecture eschewing recurrence and instead relying entirely on an attention mechanism to draw global dependencies between input and output. The Transformer allows for significantly more parallelization and can reach a new state of the art in translation quality after being trained for as little as twelve hours on eight P100 GPUs.

## [vaswani_2017_transformer::s04::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **2 Background**

The goal of reducing sequential computation also forms the foundation of the Extended Neural GPU [16], ByteNet [18] and ConvS2S [9], all of which use convolutional neural networks as basic building block, computing hidden representations in parallel for all input and output positions. In these models, the number of operations required to relate signals from two arbitrary input or output positions grows in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet. This makes it more difficult to learn dependencies between distant positions [12]. In the Transformer this is reduced to a constant number of operations, albeit at the cost of reduced effective resolution due to averaging attention-weighted positions, an effect we counteract with Multi-Head Attention as described in section 3.2.

Self-attention, sometimes called intra-attention is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence. Self-attention has been used successfully in a variety of tasks including reading comprehension, abstractive summarization, textual entailment and learning task-independent sentence representations [4, 27, 28, 22].

End-to-end memory networks are based on a recurrent attention mechanism instead of sequencealigned recurrence and have been shown to perform well on simple-language question answering and language modeling tasks [34].

## [vaswani_2017_transformer::s04::c01]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **2 Background**

To the best of our knowledge, however, the Transformer is the first transduction model relying entirely on self-attention to compute representations of its input and output without using sequencealigned RNNs or convolution. In the following sections, we will describe the Transformer, motivate self-attention and discuss its advantages over models such as [17, 18] and [9].

## [vaswani_2017_transformer::s05::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture**

Most competitive neural sequence transduction models have an encoder-decoder structure [5, 2, 35]. Here, the encoder maps an input sequence of symbol representations ( _x_ 1 _, ..., xn_ ) to a sequence of continuous representations **z** = ( _z_ 1 _, ..., zn_ ). Given **z** , the decoder then generates an output sequence ( _y_ 1 _, ..., ym_ ) of symbols one element at a time. At each step the model is auto-regressive [10], consuming the previously generated symbols as additional input when generating the next.

2

Figure 1: The Transformer - model architecture.

The Transformer follows this overall architecture using stacked self-attention and point-wise, fully connected layers for both the encoder and decoder, shown in the left and right halves of Figure 1, respectively.

## [vaswani_2017_transformer::s06::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.1 Encoder and Decoder Stacks**

**Encoder:** The encoder is composed of a stack of _N_ = 6 identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, positionwise fully connected feed-forward network. We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is LayerNorm( _x_ + Sublayer( _x_ )), where Sublayer( _x_ ) is the function implemented by the sub-layer itself. To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension _d_ model = 512.

**Decoder:** The decoder is also composed of a stack of _N_ = 6 identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack. Similar to the encoder, we employ residual connections around each of the sub-layers, followed by layer normalization. We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position _i_ can depend only on the known outputs at positions less than _i_ .

## [vaswani_2017_transformer::s07::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.2 Attention**

An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum

3

## [vaswani_2017_transformer::s08::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > Scaled Dot-Product Attention

Multi-Head Attention

Figure 2: (left) Scaled Dot-Product Attention. (right) Multi-Head Attention consists of several attention layers running in parallel.

of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key.

## [vaswani_2017_transformer::s09::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.2.1 Scaled Dot-Product Attention**

We call our particular attention "Scaled Dot-Product Attention" (Figure 2). The input consists of queries and keys of dimension _dk_ , and values of dimension _dv_ . We compute the dot products of the query with all keys, divide each by<sup>_~~√~~_</sup> _dk_ , and apply a softmax function to obtain the weights on the values.

In practice, we compute the attention function on a set of queries simultaneously, packed together into a matrix _Q_ . The keys and values are also packed together into matrices _K_ and _V_ . We compute the matrix of outputs as:

<!-- Start of picture text -->
Attention( Q, K, V  ) = softmax( QK T ) V (1)<br>√ dk<br><!-- End of picture text -->

The two most commonly used attention functions are additive attention [2], and dot-product (multiplicative) attention. Dot-product attention is identical to our algorithm, except for the scaling factor of _~~√~~_ <u>1</u> _dk_<sup>.Additive attention computes the compatibility function using a feed-forward network with</sup> a single hidden layer. While the two are similar in theoretical complexity, dot-product attention is much faster and more space-efficient in practice, since it can be implemented using highly optimized matrix multiplication code.

While for small values of _dk_ the two mechanisms perform similarly, additive attention outperforms dot product attention without scaling for larger values of _dk_ [3]. We suspect that for large values of _dk_ , the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients<sup>4</sup> . To counteract this effect, we scale the dot products by <u>1</u> _~~√~~ dk_<sup>.</sup>

## [vaswani_2017_transformer::s10::c00]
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

## [vaswani_2017_transformer::s11::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.2.3 Applications of Attention in our Model**

The Transformer uses multi-head attention in three different ways:

- In "encoder-decoder attention" layers, the queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder. This allows every position in the decoder to attend over all positions in the input sequence. This mimics the typical encoder-decoder attention mechanisms in sequence-to-sequence models such as [38, 2, 9].

- The encoder contains self-attention layers. In a self-attention layer all of the keys, values and queries come from the same place, in this case, the output of the previous layer in the encoder. Each position in the encoder can attend to all positions in the previous layer of the encoder.

- Similarly, self-attention layers in the decoder allow each position in the decoder to attend to all positions in the decoder up to and including that position. We need to prevent leftward information flow in the decoder to preserve the auto-regressive property. We implement this inside of scaled dot-product attention by masking out (setting to _−∞_ ) all values in the input of the softmax which correspond to illegal connections. See Figure 2.

## [vaswani_2017_transformer::s12::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.3 Position-wise Feed-Forward Networks**

In addition to attention sub-layers, each of the layers in our encoder and decoder contains a fully connected feed-forward network, which is applied to each position separately and identically. This consists of two linear transformations with a ReLU activation in between.

<!-- Start of picture text -->
FFN( x ) = max(0 , xW 1 +  b 1) W 2 +  b 2 (2)<br><!-- End of picture text -->

While the linear transformations are the same across different positions, they use different parameters from layer to layer. Another way of describing this is as two convolutions with kernel size 1. The dimensionality of input and output is _d_ model = 512, and the inner-layer has dimensionality _dff_ = 2048.

## [vaswani_2017_transformer::s13::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.4 Embeddings and Softmax**

Similarly to other sequence transduction models, we use learned embeddings to convert the input tokens and output tokens to vectors of dimension _d_ model. We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities. In our model, we share the same weight matrix between the two embedding layers and the pre-softmax linear transformation, similar to [30]. In the embedding layers, we multiply those weights by<sup>_~~√~~_</sup> _d_ model.

5

Table 1: Maximum path lengths, per-layer complexity and minimum number of sequential operations for different layer types. _n_ is the sequence length, _d_ is the representation dimension, _k_ is the kernel size of convolutions and _r_ the size of the neighborhood in restricted self-attention.

|Layer Type|Complexity per Layer|Sequential<br>Operations|Maximum Path Length|
|---|---|---|---|
|Self-Attention|_O_(_n_<sup>2</sup> _· d_)|_O_(1)|_O_(1)|
|Recurrent|_O_(_n · d_<sup>2</sup>)|_O_(_n_)|_O_(_n_)|
|Convolutional|_O_(_k · n · d_<sup>2</sup>)|_O_(1)|_O_(_logk_(_n_))|
|Self-Attention (restricted)|_O_(_r · n · d_)|_O_(1)|_O_(_n/r_)|

## [vaswani_2017_transformer::s14::c00]
Paper: Attention Is All You Need (2017) | Section: **Attention Is All You Need** > **3 Model Architecture** > **3.5 Positional Encoding**

Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence. To this end, we add "positional encodings" to the input embeddings at the bottoms of the encoder and decoder stacks. The positional encodings have the same dimension _d_ model as the embeddings, so that the two can be summed. There are many choices of positional encodings, learned and fixed [9].

In this work, we use sine and cosine functions of different frequencies:

<!-- Start of picture text -->
PE ( pos, 2 i ) =  sin ( pos/ 10000 2 i/d model )<br>PE ( pos, 2 i +1) =  cos ( pos/ 10000 2 i/d model )<br><!-- End of picture text -->

where _pos_ is the position and _i_ is the dimension. That is, each dimension of the positional encoding corresponds to a sinusoid. The wavelengths form a geometric progression from 2 _π_ to 10000 _·_ 2 _π_ . We chose this function because we hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset _k_ , _PEpos_ + _k_ can be represented as a linear function of _PEpos_ .

We also experimented with using learned positional embeddings [9] instead, and found that the two versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version because it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training.

## [xiong_2020_preln::s00::c00]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: Abstract & Introduction

**On Layer Normalization in the Transformer Architecture**

**Ruibin Xiong**<sup>_†_</sup><sup>*****1 2</sup> **Yunchang Yang**<sup>*****3</sup> **Di He**<sup>4 5</sup> **Kai Zheng**<sup>4</sup> **Shuxin Zheng**<sup>5</sup> **Chen Xing**<sup>6</sup> **Huishuai Zhang**<sup>5</sup> **Yanyan Lan**<sup>1 2</sup> **Liwei Wang**<sup>4 3</sup> **Tie-Yan Liu**<sup>5</sup>

## [xiong_2020_preln::s01::c00]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **1. Introduction**

The Transformer is widely used in natural language processing tasks. To train a Transformer however, one usually needs a carefully designed learning rate warm-up stage, which is shown to be crucial to the final performance but will slow down the optimization and bring more hyperparameter tunings. In this paper, we first study theoretically why the learning rate warm-up stage is essential and show that the location of layer normalization matters. Specifically, we prove with mean field theory that at initialization, for the original-designed Post-LN Transformer, which places the layer normalization between the residual blocks, the expected gradients of the parameters near the output layer are large. Therefore, using a large learning rate on those gradients makes the training unstable. The warm-up stage is practically helpful for avoiding this problem. On the other hand, our theory also shows that if the layer normalization is put inside the residual blocks (recently proposed as Pre-LN Transformer), the gradients are well-behaved at initialization. This motivates us to remove the warm-up stage for the training of Pre-LN Transformers. We show in our experiments that Pre-LN Transformers without the warm-up stage can reach comparable results with baselines while requiring significantly less training time and hyper-parameter tuning on a wide range of applications.

## [xiong_2020_preln::s01::c01]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **1. Introduction**

*Equal contribution _†_ Works done while interning at Microsoft Research Asia<sup>1</sup> CAS Key Laboratory of Network Data Science and Technology, Institute of Computing Technolog, Chinese Academy of Sciences<sup>2</sup> University of Chinese Academy of Sciences<sup>3</sup> Center for Data Science, Peking University, Beijing Institute of Big Data Research<sup>4</sup> Key Laboratory of Machine Perception, MOE, School of EECS, Peking University<sup>5</sup> Microsoft Research 6College of Computer Science, Nankai University. Correspondence to: Shuxin Zheng <shuxin.zheng@microsoft.com>, Di He <dihe@microsoft.com>.

_Proceedings of the 37_<sup>_th_</sup> _International Conference on Machine Learning_ , Vienna, Austria, PMLR 108, 2020. Copyright 2020 by the author(s).

The Transformer (Vaswani et al., 2017) is one of the most commonly used neural network architectures in natural language processing. Layer normalization (Lei Ba et al., 2016) plays a key role in Transformer’s success. The originally designed Transformer places the layer normalization between the residual blocks, which is usually referred to as the Transformer with Post-Layer Normalization (Post-LN) (Wang et al., 2019). This architecture has achieved state-of-the-art performance in many tasks including language modeling (Dai et al., 2019; Al-Rfou et al., 2018) and machine translation (Dehghani et al., 2018; Edunov et al., 2018). Unsupervised pre-trained models based on the Post-LN Transformer architecture also show impressive performance in many downstream tasks (Radford et al., 2019; Devlin et al., 2018; Yang et al., 2019b).

## [xiong_2020_preln::s01::c02]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **1. Introduction**

Despite its great success, people usually need to deal with the optimization of the Post-LN Transformer more carefully than convolutional networks or other sequence-to-sequence models (Popel & Bojar, 2018). In particular, to train the model from scratch, any gradient-based optimization approach requires a learning rate warm-up stage (Vaswani et al., 2017; Liu et al., 2019a): the optimization starts with an extremely small learning rate, and then gradually increases it to a pre-defined maximum value in a pre-defined number of iterations. Such a warm-up stage not only slows down the optimization process but also brings more hyperparameter tunings. Popel & Bojar (2018) has shown that the final model performance is quite sensitive to the value of the maximum learning rate and the number of warm-up iterations. Tuning such sensitive hyper-parameters is costly in training large-scale models, e.g., BERT (Devlin et al., 2018) or XLNet (Yang et al., 2019b).

In this paper, we try to alleviate this problem by finding ways to safely remove the learning rate warm-up stage. As the warm-up stage happens in the first several iterations, we investigate the optimization behavior at initialization using mean field theory (Lee et al., 2017; Xiao et al., 2018; Yang et al., 2019a; Yang, 2019; Lee et al., 2019; Zhang et al., 2019). According to our theoretical analysis, when putting the layer normalization between the residual blocks, the expected gradients of the parameters near the output layer

**On Layer Normalization in the Transformer Architecture**

_Figure 1._ (a) Post-LN Transformer layer; (b) Pre-LN Transformer layer.

## [xiong_2020_preln::s01::c03]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **1. Introduction**

are large. Therefore, without the warm-up stage, directly using a large learning rate to those parameters can make the optimization process unstable. Using a warm-up stage and training the model with small learning rates practically avoid this problem. Extensive experiments are provided to support our theoretical findings.

Our theory also shows that the layer normalization plays a crucial role in controlling the gradient scales. This motivates us to investigate whether there are some other ways of positioning the layer normalization that lead to well-behaved gradients. In particular, we study another variant, the Transformer with Pre-Layer Normalization (Pre-LN) (Baevski & Auli, 2018; Child et al., 2019; Wang et al., 2019). The Pre-LN Transformer puts the layer normalization inside the residual connection and equips with an additional _final-layer normalization_ before prediction (Please see Figure 1 for the differences between the two variants of the Transformer architectures). We show that at initialization, the gradients are well-behaved without any exploding or vanishing for the Pre-LN Transformer both theoretically and empirically.

## [xiong_2020_preln::s01::c04]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **1. Introduction**

Given the gradients are well-behaved in the Pre-LN Transformer, it is natural to consider removing the learning rate warm-up stage during training. We conduct a variety of experiments, including IWSLT14 German-English translation, WMT14 English-German translation, and BERT pretraining tasks. We show that, in all tasks, the learning rate warm-up stage can be safely removed, and thus, the number of hyper-parameter is reduced. Furthermore, we observe that the loss decays faster for the Pre-LN Transformer model. It can achieve comparable final performances but use much less training time. This is particularly important for training large-scale models on large-scale datasets.

Our contributions are summarized as follows:

Transformer and the Pre-LN Transformer, using mean field theory. By studying the gradients at initialization, we provide evidence to show why the learning rate warm-up stage is essential in training the Post-LN Transformer.

_•_ We are the first to show that the learning-rate warm-up stage can be removed for the Pre-LN Transformer, which eases the hyperparameter tuning. We further show that by using proper learning rate schedulers, the training time can be largely reduced on a wide range of applications.

## [xiong_2020_preln::s02::c00]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **2. Related work**

Gradient descent-based methods (Kingma & Ba, 2014; Zeiler, 2012; Duchi et al., 2011; Tieleman & Hinton, 2012) are popularly used in optimizing deep neural networks. For convolutional neural networks and recurrent neural networks, a relatively large learning rate is usually set in the beginning, and then decreased along with the optimization process (He et al., 2016; 2017; Sutskever et al., 2014; Gehring et al., 2017; He et al., 2019). The learning rate warm-up stage has only been shown essential in dealing with some very specific problems, e.g., the large-batch training. Goyal et al. (2017); He et al. (2019); You et al. (2018) showed that a learning rate warm-up stage is preferred when training neural networks with extremely large batch sizes.

However, the learning rate warm-up stage is essential and critical when optimizing the Transformer models in a majority of scenarios (Vaswani et al., 2017; Devlin et al., 2018; Dai et al., 2019; Radford et al., 2019; Lu et al., 2019). Popel & Bojar (2018) investigated the influence of different warmup strategies for the optimization of the Post-LN Transformer model and found that without or with relatively less warm-up iterations, the optimization diverges. The PreLN Transformer has been proposed in several recent works (Baevski & Auli, 2018; Child et al., 2019; Wang et al., 2019) to alleviate some optimization issues when training deeper models, but the troublesome warm-up stage still remains in their training pipelines.

## [xiong_2020_preln::s02::c01]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **2. Related work**

(Liu et al., 2019a) claimed that the benefit of the warm-up stage comes from reducing the variance for the adaptive learning rate in the Adam optimizer (Kingma & Ba, 2014). They proposed to rectify the variance of adaptive learning rate by a new variant of Adam called RAdam. However, we find that not only for Adam, the learning rate warm-up stage also helps quite a lot for other optimizers. This may indicate that Adam is not the prerequisite for the necessity of the warm-up stage. In a concurrent and independent work, Nguyen & Salazar (2019) also empirically observed that the Pre-LN Transformer can be trained without learning rate warm-up stage. Our work provides a more comprehensive study regrading this with a theoretical analysis.

- We investigate two Transformer variants, the Post-LN

**On Layer Normalization in the Transformer Architecture**

## [xiong_2020_preln::s03::c00]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.1. Transformer with Post-Layer Normalization**

The Transformer architecture usually consists of stacked Transformer layers (Vaswani et al., 2017; Devlin et al., 2018), each of which takes a sequence of vectors as input and outputs a new sequence of vectors with the same shape. A Transformer layer has two sub-layers: the (multi-head) self-attention sub-layer and the position-wise feed-forward network sub-layer. Residual connection (He et al., 2016) and layer normalization (Lei Ba et al., 2016) are applied for both sub-layers individually. We first introduce each component of the Transformer layer and then present the entire architecture.

**Self-attention sub-layer** An attention function can be formulated as querying an entry with key-value pairs (Vaswani et al., 2017). The self-attention sub-layer uses scaled dot-product attention, which is defined as: Attention( _Q, K, V_ ) = softmax(<sup>_<u>Q</u>_</sup> _~~√~~_<sup>_K_</sup> _d_<sup>_T_)</sup><sup>_V_, where</sup><sup>_d_is the di-</sup> mensionality of the hidden representations, and _Q_ (Query), _K_ (Key), _V_ (Value) are specified as the hidden representations of the previous layer. The multi-head variant of the self-attention sub-layer is popularly used which allows the model to jointly attend to information from different representation sub-spaces, and is defined as

Multi-head( _Q, K, V_ ) = Concat(head1 _, · · · ,_ head _H_ ) _W_<sup>_O_</sup>

<!-- Start of picture text -->
head k = Attention( QWk Q, KW K k , V W V k ) ,<br><!-- End of picture text -->

## [xiong_2020_preln::s03::c01]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.1. Transformer with Post-Layer Normalization**

where _Wk_<sup>_Q_</sup> _∈_ R<sup>_d×dK_</sup> _, Wk_<sup>_K_</sup> _∈_ R<sup>_d×dK_</sup> _, Wk_<sup>_V_</sup> _∈_ R<sup>_d×dV_</sup> _,_ and _W_<sup>_O_</sup> _∈_ R<sup>_HdV ×d_</sup> are project parameter matrices, _H_ is the number of heads. _dK_ and _dV_ are the dimensionalities of Key and Value. Without any confusion, given a sequence of vectors ( _x_ 1 _, ..., xn_ ), we use MultiHeadAtt( _xi,_ [ _x_ 1 _, x_ 2 _, · · · , xn_ ]) as the multi-head self-attention mechanism on position _i_ which considers the attention from _xi_ to the entire sequence, i.e., MultiHeadAtt( _xi,_ [ _x_ 1 _, x_ 2 _, · · · , xn_ ]) = Multi-head( _xi,_ [ _x_ 1 _, . . . , xn_ ] _,_ [ _x_ 1 _, . . . , xn_ ]).

**Position-wise FFN sub-layer** In addition to the selfattention sub-layer, each Transformer layer contains a fully connected network, which is applied to each position separately and identically. This sub-layer is a two-layer feedforward network with a ReLU activation function. Given a sequence of vectors _h_ 1 _, ..., hn_ , the computation of a position-wise FFN sub-layer on any _hi_ is defined as:

FFN( _hi_ ) = ReLU( _hiW_<sup>1</sup> + _b_<sup>1</sup> ) _W_<sup>2</sup> + _b_<sup>2</sup> _,_

where _W_<sup>1</sup> , _W_<sup>2</sup> , _b_<sup>1</sup> and _b_<sup>2</sup> are parameters.

**Residual connection and layer normalization** Besides the two sub-layers described above, the residual connection

## [xiong_2020_preln::s03::c02]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.1. Transformer with Post-Layer Normalization**

and layer normalization are also key components to the Transformer. For any vector _v_ , the layer normalization is computed as LayerNorm( _v_ ) = _γ_<sup>_v−_</sup> _σ_<sup>_<u>µ</u>_</sup> + _β_ , in which _µ, σ_ are the mean and standard deviation of the elements in _v_ , i.e., _µ_ = _d_<sup><u>1</u></sup> � _dk_ =1<sup>_vk_and</sup><sup>_σ_2=</sup> _d_<sup><u>1</u></sup> � _dk_ =1<sup>(</sup><sup>_vk −µ_)2.Scale</sup><sup>_γ_</sup> and bias vector _β_ are parameters.

Different orders of the sub-layers, residual connection and layer normalization in a Transformer layer lead to variants of Transformer architectures. One of the original and most popularly used architecture for the Transformer and BERT (Vaswani et al., 2017; Devlin et al., 2018) follows “selfattention (FFN) sub-layer _→_ residual connection _→_ layer normalization”, which we call the Transformer with PostLayer normalization (Post-LN Transformer), as illustrated in Figure 1.

**Post-LN Transformer** Denote _xl,i_ as the input of the _l_ -th Transformer layer at position _i_ , where _xl,i_ is a real-valued vector of dimension _d_ , _i_ = 1 _,_ 2 _, ..., n_ , _l_ = 1 _,_ 2 _, ..., L_ . _n_ is the length of the sequence and _L_ is the number of layers. For completeness, we define _x_ 0 _,i_ as the input embedding at position _i_ which is usually a combination of word embedding and positional embedding. The computations inside the _l_ -th layer are composed of several steps, and we use super-scripts on _x_ to present the input(output) of different steps as in Table 1 (left), where _W_<sup>1</sup><sup>_,l_</sup> , _W_<sup>2</sup><sup>_,l_</sup> , _b_<sup>1</sup><sup>_,l_</sup> and _b_<sup>2</sup><sup>_,l_</sup> are parameters of the FFN sub-layer in the _l_ -th layer.

## [xiong_2020_preln::s04::c00]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.2. The learning rate warm-up stage**

We are interested in the _learning rate warm-up_ stage in the optimization of the Post-LN Transformer. Different from the optimization of many other architectures in which the learning rate starts from a relatively large value and then decays (Bahdanau et al., 2017; Dauphin et al., 2017), a learning rate warm-up stage for the Post-LN Transformer seems **critical** (Popel & Bojar, 2018). We denote the learning rate of the _t_ -th iteration as lr( _t_ ) and the maximum learning rate during training as lr _max_ . Given a predefined time frame _T_ warmup, the learning rate scheduler for the first _T_ warmup iterations (Vaswani et al., 2018) is defined as

<!-- Start of picture text -->
t<br>lr( t ) = lr max, t ≤ T warmup . (1)<br>T warmup<br><!-- End of picture text -->

After this warm-up stage, the learning rate will be set by classical learning rate schedulers, such as the linear decay, the inverse square-root decay, or forced decay at particular iterations. We conduct experiments to show that this learning rate warm-up stage is essential for training Post-LN Transformer models.

**Experimental setting** We conduct experiments on the IWSLT14 German-to-English (De-En) machine translation

**On Layer Normalization in the Transformer Architecture**

_Table 1._ Post-LN Transformer v.s. Pre-LN Transformer

## [xiong_2020_preln::s04::c01]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.2. The learning rate warm-up stage**

<!-- Start of picture text -->
Post-LN Transformer Pre-LN Transformer<br>x post, l,i 1 = MultiHeadAtt( x post l,i ,  [ xpost l, 1 , · · · , xpost l,n ]) x pre, l,i 1 = LayerNorm( x pre l,i )<br>x post, l,i 2 =  x post l,i +  x post, l,i 1 x pre, l,i 2 = MultiHeadAtt( x pre, l,i 1 ,  [ x pre, l, 1 1 , · · · , x pre, l,n 1 ])<br>x post, l,i 3 = LayerNorm( x post, l,i 2 ) x pre, l,i 3 =  x pre l,i +  xpre, l,i 2<br>x post, l,i 4 = ReLU( x post, l,i 3 W 1 ,l +  b 1 ,l ) W 2 ,l +  b 2 ,l x pre, l,i 4 = LayerNorm( x pre, l,i 3 )<br>x post, l,i 5 =  x post, l,i 3 +  x post, l,i 4 xl,i pre, 5 = ReLU( x pre, l,i 4 W 1 ,l +  b 1 ,l ) W 2 ,l +  b 2 ,l<br>x post l +1 ,i = LayerNorm( xpost, l,i 5 ) x pre l +1 ,i =  xpre, l,i 5 +  xl,i pre, 3<br>Final LayerNorm: x pre F inal,i ← LayerNorm( x L pre +1 ,i )<br>10 10<br>30 30<br>8 8<br>20 20<br>6 6<br>10 10<br>4 4<br>0 0<br>1 3 5 7 9 11 13 15 1 3 5 7 9 11 13 15 1 3 5 7 9 11 13 15 1 3 5 7 9 11 13 15<br>Epochs Epochs Epochs Epochs<br>lrmax = 1e 3, w/o warm-up lrmax = 5e 4, w/o warm-up lrmax = 1e 3, w/o warm-up lrmax = 5e 3, w/o warm-up<br>lrmax = 1e 3, Twarmup = 500 lrmax = 5e 4, Twarmup = 500 lrmax = 1e 3, Twarmup = 4000 lrmax = 5e 3, Twarmup = 4000<br>lrmax = 1e 3, Twarmup = 4000 lrmax = 5e 4, Twarmup = 4000<br>(a) Loss/BLEU on the IWSLT14 De-En task (Adam) (b) Loss/BLEU on the IWSLT14 De-En task (SGD)<br>BLEU BLEU<br>Validation Loss Validation Loss<br><!-- End of picture text -->

_Figure 2._ Performances of the models optimized by Adam and SGD on the IWSLT14 De-En task.

## [xiong_2020_preln::s04::c02]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.2. The learning rate warm-up stage**

task. We mainly investigate two aspects: whether the learning rate warm-up stage is essential and whether the final model performance is sensitive to the value of _T_ warmup. To study the first aspect, we train the model with the Adam optimizer (Kingma & Ba, 2014) and the vanilla SGD optimizer (Ruder, 2016) respectively. For both optimziers, we check whether the warm-up stage can be removed. We follow Vaswani et al. (2017) to set hyper-parameter _β_ to be (0 _._ 9 _,_ 0 _._ 98) in Adam. We also test different lr _max_ for both optimizers. For Adam, we set lr _max_ = 5 _e_<sup>_−_4</sup> or 1 _e_<sup>_−_3</sup> , and for SGD, we set lr _max_ = 5 _e_<sup>_−_3</sup> or 1 _e_<sup>_−_3</sup> . When the warm-up stage is used, we set _T_ warmup = 4000 as suggested by the original paper (Vaswani et al., 2017). To study the second aspect, we set _T_ warmup to be 1/500/4000 (“1” refers to the no warm-up setting) and use lr _max_ = 5 _e_<sup>_−_4</sup> or 1 _e_<sup>_−_3</sup> with Adam. For all experiments, a same inverse square root learning rate scheduler is used after the warm-up stage. We use both validation loss and BLEU (Papineni et al., 2002) as the evaluation measure of the model performance.

**Results and discussions** We record the model checkpoints for every epoch during training and calculate the validation loss and BLEU score. The performance of the models are plotted in Figure 2(a) and Figure 2(b). The x-axis is the epoch number and the y-axis is the BLEU score/validation loss. "w/o warm-up" indicates “without

the warm-up stage” while "w/ warm-up" indicates “with the warm-up stage”.

## [xiong_2020_preln::s04::c03]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.2. The learning rate warm-up stage**

First, we can see that for both optimizers, the learning rate warm-up stage is essential. Without the warm-up stage, the BLEU score of the model trained with Adam optimizer can only achieve 8.45. As a comparison, the model trained using the warm-up stage can achieve around 34 in terms of BLEU score. The same trend can also be observed on the validation loss curves. Although the performance of the model trained with SGD is significantly worse than Adam, we can still see similar phenomena as Adam. The BLEU score is just above zero in 15 epochs without using the warm-up stage.

Second, we can see that the optimization process is sensitive to the value of _T_ warmup, which means _T_ warmup is an important hyper-parameter in training the Post-LN Transformer. For example, when setting _T_ warmup = 500, the learned models with Adam achieve only 31.16 and 2.77 in term of BLEU score for _lrmax_ = 5 _e_<sup>_−_4</sup> and 1 _e_<sup>_−_3</sup> respectively.

Such a warm-up stage has several disadvantages. First, its configuration significantly affects the final performance. The practitioners need a careful hyper-parameter tuning, which is computationally expensive for large-scale NLP tasks. Second, the warm-up stage could slow down the optimization. Standard optimization algorithms usually start

**On Layer Normalization in the Transformer Architecture**

## [xiong_2020_preln::s04::c04]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.2. The learning rate warm-up stage**

with a large learning rate for fast convergence. However, when using the warm-up stage, the learning rate has to gradually increase from zero, which may make the training inefficient. Liu et al. (2019a) suggests that the warm-up stage plays a role in reducing the undesirably significant variance in Adam in the early stage of model training. However, according to our results, the warm-up stage also helps the training of SGD. This suggests that the benefit of the warm-up stage may be not for a particular optimizer.

## [xiong_2020_preln::s05::c00]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.3. Understanding the Transformer at initialization**

We can see that the Post-LN Transformer cannot be trained with a large learning rate from scratch. This motivates us to investigate what happens at the model initialization. We first introduce the parameter initialization setting for our theoretical analysis and then present our theoretical findings.

**Notations** We denote _L_ ( _·_ ) as the loss function of one position, _L_<sup>˜</sup> ( _·_ ) as the loss function of the whole sequence, _∥·∥_ 2 and _∥·∥F_ as the _l_ 2 norm (spectral norm) and the Frobenius norm, LN( _x_ ) as the standard layer normalization with scale _γ_ = 1 and bias _β_ = 0, and **J** _LN_ ( _x_ ) =<sup>_∂_</sup><sup><u>LN</u></sup> _∂x_<sup><u>(</u></sup><sup>_x_</sup><sup><u>)</u></sup> as the Jacobian matrix of LN( _x_ ). Let _O_ ( _·_ ) denote standard Big-O notation that suppress multiplicative constants. **Parameter Initialization** The parameter matrices in each Transformer layer are usually initialized by the Xavier initialization (Glorot & Bengio, 2010). Given a matrix of size _nin × nout_ , the Xavier initialization sets the value of each element by independently sampling from Gaussian distribution _N_ (0 _, nin_ +2 _nout_<sup>). The bias vectors are usually initialized</sup> as zero vectors. The scale _γ_ in the layer normalization is set to one.

## [xiong_2020_preln::s05::c01]
Paper: On Layer Normalization in the Transformer Architecture (Pre-LN) (2020) | Section: **3. Optimization for the Transformer** > **3.3. Understanding the Transformer at initialization**

For theoretical analysis, we study a simpler setting. First, we focus on single-head attention instead of the multihead variant and for all layers, we set the shape of _W_<sup>_Q,l_</sup> , _W_<sup>_K,l_</sup> , _W_<sup>_V,l_</sup> , _W_<sup>1</sup><sup>_,l_</sup> , _W_<sup>2</sup><sup>_,l_</sup> to be _d × d_ . Second, we initialize the parameter matrices in the self-attention sublayer _W_<sup>_Q,l_</sup> and _W_<sup>_K,l_</sup> to be zero matrices. In this setting, the attention is a uniform distribution at initialization and MultiHeadAtt( _x_<sup>1</sup> _l,i_<sup>_,_[</sup><sup>_x_1</sup> _l,_ 1<sup>_, x_1</sup> _l,_ 2<sup>_, · · · , x_1</sup> _l,n_<sup>])canbesimplified</sup> as _n_<sup><u>1</u></sup> � _nj_ =1<sup>_xl,jW V,l_.Third,we assume the input vectors</sup> are also sampled from the same Gaussian distribution. This is reasonable since the inputs are linear combinations of word embeddings and learnable positional embeddings, both of which are initialized by Gaussian distributions.

**Post-LN Transformer v.s. Pre-LN Transformer** We compare the Post-LN Transformer with another variant of the Transformer architecture, the Transformer with PreLayer Normalization (Pre-LN). The Pre-LN Transformer was implemented in several systems (Vaswani et al., 2018;

## [zhang_2019_rmsnorm::s00::c00]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization**

**Biao Zhang**<sup>1</sup> **Rico Sennrich**<sup>2</sup><sup>_,_1</sup>

1School of Informatics, University of Edinburgh

2Institute of Computational Linguistics, University of Zurich `B.Zhang@ed.ac.uk, sennrich@cl.uzh.ch`

## [zhang_2019_rmsnorm::s01::c00]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **Abstract**

Layer normalization (LayerNorm) has been successfully applied to various deep neural networks to help stabilize training and boost model convergence because of its capability in handling re-centering and re-scaling of both inputs and weight matrix. However, the computational overhead introduced by LayerNorm makes these improvements expensive and significantly slows the underlying network, e.g. RNN in particular. In this paper, we hypothesize that re-centering invariance in LayerNorm is dispensable and propose root mean square layer normalization, or _RMSNorm_ . RMSNorm regularizes the summed inputs to a neuron in one layer according to root mean square (RMS), giving the model re-scaling invariance property and implicit learning rate adaptation ability. RMSNorm is computationally simpler and thus more efficient than LayerNorm. We also present partial RMSNorm, or _pRMSNorm_ where the RMS is estimated from _p_ % of the summed inputs without breaking the above properties. Extensive experiments on several tasks using diverse network architectures show that RMSNorm achieves comparable performance against LayerNorm but reduces the running time by 7% _∼_ 64% on different models. Source code is available at `https://github.com/bzhangGo/rmsnorm` .

## [zhang_2019_rmsnorm::s02::c00]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **1 Introduction**

How to train deep neural networks efficiently is a long-standing challenge. To accelerate model convergence, Ba et al. [3] propose the layer normalization (LayerNorm) which stabilizes the training of deep neural networks by regularizing neuron dynamics within one layer via mean and variance statistics. Due to its simplicity and requiring no dependencies among training cases, LayerNorm has been widely applied to different neural architectures, which enables remarkable success on various tasks ranging from computer vision [19, 26], speech recognition [37] to natural language processing [31, 35]. In some cases, LayerNorm was found to be essential for successfully training a model [6]. Besides, the decoupling from batch-based samples endows LayerNorm with the superiority over batch normalization (BatchNorm) [12] in handling variable-length sequences using RNNs.

Unfortunately, the incorporation of LayerNorm raises computational overhead. Although this is negligible to small and shallow neural models with few normalization layers, this problem becomes severe when underlying networks grow larger and deeper. As a result, the efficiency gain from faster and more stable training (in terms of number of training steps) is counter-balanced by an increased computational cost per training step, which diminishes the net efficiency, as show in Figure 1. One major feature of LayerNorm that is widely regarded as contributions to the stabilization is its re-centering invariance property: the summed inputs after LayerNorm remain intact when the inputs or weight matrix is shifted by some amount of noise. We argue that this mean normalization does not reduce the variance of hidden states or model gradients, and hypothesize that it has little impact on the success of LayerNorm.

## [zhang_2019_rmsnorm::s02::c01]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **1 Introduction**

In this paper, we propose root mean square layer normalization (RMSNorm), which regularizes the summed inputs to a neuron in one layer with the root mean square (RMS) statistic alone.

33rd Conference on Neural Information Processing Systems (NeurIPS 2019), Vancouver, Canada.

<!-- Start of picture text -->
10 10<br>Baseline Baseline<br>9 LayerNorm 9 LayerNorm<br>8 8<br>7.0 7.0<br>7 7<br>6 6 5.9<br>5.4<br>5 5<br>4 4<br>0 20 40 60 80 100 0 20 40 60 80 100 120 140 160<br>Training Step (x 100) Training Time (in minutes)<br>(a) Training loss vs. training steps. (b) Training loss vs. training time.<br>Loss Loss<br><!-- End of picture text -->

Figure 1: Training procedure of a GRU-based RNNSearch [4] for the first 10k training steps. _Baseline_ means the original model without any normalization. When the Baseline training loss arrives at 7.0, the loss of LayerNorm reaches 5.4 after the same number of training steps 1(a), but only 5.9 after the same training time 1(b).

RMSNorm reduces the amount of computation and increases efficiency over LayerNorm. Despite the simpler formulation, the RMS normalizer helps stabilize the magnitude of layer activations, ensuring invariance to the re-scaling of both weights and datasets. We also show the possibility of estimating RMS on a subset of the summed inputs, maintaining this invariance property. Assuming that the summed inputs have an independent identically distributed structure, we propose partial RMSNorm, where only the first _p_ % summed inputs are utilized for RMS estimation.

## [zhang_2019_rmsnorm::s02::c02]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **1 Introduction**

We thoroughly examine our model on various tasks, including machine translation, image classification, image-caption retrieval and question answering. Experimental results show that across different models, RMSNorm yields comparable performance against LayerNorm but shows superiority in terms of running speed with a speed-up of 7% _∼_ 64%. When estimating the RMS with partial (6.25%) summed inputs, _p_ RMSNorm achieves competitive performance compared to RMSNorm.

## [zhang_2019_rmsnorm::s03::c00]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **2 Related Work**

One bottleneck deep neural networks have been hypothesized to suffer from is the _internal covariate shift_ issue [27], where a layer’s input distribution changes as previous layers are updated, which significantly slows the training.<sup>1</sup> One promising direction to solve this problem is normalization. Ioffe and Szegedy [12] introduce batch normalization (BatchNorm) to stabilize activations based on mean and variance statistics estimated from each training mini-batch. Unfortunately, the reliance across training cases deprives BatchNorm of the capability in handling variable-length sequences, though several researchers develop different strategies to enable it in RNNs [16, 8]. Instead, Salimans and Kingma [22] propose weight normalization (WeightNorm) to reparameterize weight matrix so as to decouple the length of weight vectors from their directions. Ba et al. [3] propose layer normalization which differs from BatchNorm in that statistics are directly estimated from the same layer without accessing other training cases. Due to its simplicity and effectiveness, LayerNorm has been successfully applied to various deep neural models, and achieves state-of-the-art performance on different tasks [19, 37, 31, 6].

## [zhang_2019_rmsnorm::s03::c01]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **2 Related Work**

These studies pioneer the research direction that integrates normalization as a part of the model architecture. This paradigm ensures encouraging performance by shortening model convergence but at the cost of consuming more time for each running step. To improve efficiency, Arpit et al. [2] employ a data-independent method to approximately estimate mean and variance statistics, thus avoiding calculating batch statistics. Ioffe [11] propose batch renormalization so as to reduce the dependence of mini-batches in BatchNorm. Ulyanov et al. [30] replace batch normalization with instance normalization for image generation. Hoffer et al. [10] and Wu et al. [33] observe that _l_ 1-norm can act as an alternative of variance in BatchNorm with the benefit of fewer nonlinear operations and higher computational efficiency. Nevertheless, all these work still follow the original normalization structure and utilize mean statistic estimated from the whole summed inputs to handle re-centering invariance.

> 1Note that the internal covariate shift is given as motivation by [12, 3]. Recent studies have proposed alternative explanations for the success of normalization, such as the uncontrollable growth of layer activations in unnormalized deep networks [5].

2

## [zhang_2019_rmsnorm::s03::c02]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **2 Related Work**

Different from these related work, the proposed RMSNorm modifies the normalization structure by removing the re-centering operation and regularizing the summed inputs with RMS alone. Our model only maintains the re-scaling invariance property which we find can be inherited when the RMS is estimated from only subset of the summed inputs, partially inspired by the group normalization [34]. As a side effect, our model reduces the computational overhead and increases efficiency. Recently, Zhang et al. [36] show that with careful initialization, residual networks can be trained as stable as those with normalization. However, the approach mainly aims at improving residual networks and can not be freely switched without modifying all initialization layers. Besides, it is not trivial to be adapted to other general neural networks, such as RNNs where model depth expands along the variable sequence length. By contrast, our model is simple, effective and can be used as a drop-in replacement of LayerNorm.

## [zhang_2019_rmsnorm::s04::c00]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **3 Background**

We briefly review LayerNorm in this section based on a standard feed-forward neural network. Given an input vector **x** _∈_ R<sup>_m_</sup> , a feed-forward network projects it into an output vector **y** _∈_ R<sup>_n_</sup> through a linear transformation followed by a non-linear activation as follows:

<!-- Start of picture text -->
m<br>ai = � wijxj, yi =  f  ( ai  +  bi )  , (1)<br>j =1<br><!-- End of picture text -->

where **w** _i_ is weight vector to the _i_ -th output neuron, _bi_ is bias scalar which is usually initialized by 0, and _f_ ( _·_ ) is an element-wise non-linear function. **a** _∈_ R<sup>_n_</sup> denotes the weight-summed inputs to neurons, which is also the target of normalization.

This vanilla network might suffer from _internal covariate shift_ issue [12], where a layer’s input distribution changes as previous layers are updated. This could negatively affect the stability of parameters’ gradients, delaying model convergence. To reduce this shift, LayerNorm normalizes the summed inputs so as to fix their mean and variance as follows:

<!-- Start of picture text -->
a ¯ i = ai − µ gi, yi =  f  (¯ ai  +  bi )  , (2)<br>σ<br><!-- End of picture text -->

where ¯ _ai_ is the _i_ -th value of vector **¯a** _∈_ R<sup>_n_</sup> , which acts as the normalized alternative of _ai_ for layer activation. **g** _∈_ R<sup>_n_</sup> is the gain parameter used to re-scale the standardized summed inputs, and is set to 1 at the beginning. _µ_ and _σ_<sup>2</sup> are the mean and variance statistic respectively estimated from raw summed inputs **a** :

<!-- Start of picture text -->
n � � 1 n<br>µ  = n 1 � ai, σ = � n �( ai − µ ) 2 . (3)<br>i =1 i =1<br>�<br><!-- End of picture text -->

## [zhang_2019_rmsnorm::s04::c01]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **3 Background**

Thus, LayerNorm forces the norm of neurons to be decoupled from the inputs and weight matrix.

## [zhang_2019_rmsnorm::s05::c00]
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

## [zhang_2019_rmsnorm::s05::c01]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **4 RMSNorm**

RMS measures the quadratic mean of inputs, which in RMSNorm forces the summed inputs into a _~~√~~_ _<u>n</u>_ <u>-scaled unit sphere.</u> By doing so, the output distribution remains regardless of the scaling of input and weight distributions, benefiting the stability of layer activations. Although Euclidean norm which only differs from RMS by a factor of<sup>_~~√~~_</sup> _<u>n</u>_ has been successfully explored [22], we empirically find that it does not work for layer normalization. We hypothesize that scaling the sphere with the size of the input vector is important because it makes the normalization more robust across vectors of different size. As far as we know, the idea of employing RMS for neural network normalization has not been investigated before.

## [zhang_2019_rmsnorm::s06::c00]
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

## [zhang_2019_rmsnorm::s06::c01]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **4 RMSNorm** > **4.1 Invariance Analysis**

The main difference to LayerNorm is that RMSNorm is not re-centered and thus does not show similar linearity property for variable shifting. It is not invariant to all re-centering operations.

## [zhang_2019_rmsnorm::s07::c00]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **4 RMSNorm** > **4.2 Gradient Analysis**

The above analysis only considers the effect of scaling inputs and the weight matrix on the layer output. In a general setting, however, a RMSNorm-enhanced neural network is trained via standard stochastic gradient descent approach, where the robustness of model gradient is very crucial to parameters’ update and model convergence (see also Santurkar et al. [23] who argue that the success of normalization methods does not come from the added stability to layer inputs, but due to increased smoothness of the optimization landscape). In this section, we investigate the properties of model gradients in RMSNorm.

4

Given a loss function _L_ , we perform back-propagation through Eq. (4) to obtain the gradient with respect to parameters **g** _,_ **b** as follows:

<!-- Start of picture text -->
∂L ∂L Wx<br>(8)<br>∂ b = ∂ ∂ L v , ∂ g = ∂ ∂ L v ⊙ RMS( a ) ,<br><!-- End of picture text -->

where **v** is short for the whole expression inside _f_ ( _·_ ) in Eq. (4), and<sup>_∂L_</sup> _/∂_ **v** is the gradient backpropagated from _L_ to **v** . Both gradients<sup>_∂L_</sup> _/∂_ **b** and<sup>_∂L_</sup> _/∂_ **g** are invariant to the scaling of inputs **x** and the weight matrix **W** (in the case of<sup>_∂L_</sup> _/∂_ **g** because of the linearity property in Eq. (6)). Besides, the gradient of **g** is proportional to the normalized summed inputs, rather than raw inputs. This powers the stability of the magnitude of **g** .

Unlike these vector parameters, the gradient of the weight matrix **W** is more complicated due to the quadratic computation in RMS. Formally,

<!-- Start of picture text -->
∂∂ W L = � i =1 n � x T ⊗ �diag � g  ⊙ ∂ ∂ L v � ×  R �� i ,  where R  = RMS1 ( a ) � I  − ( Wx n RMS ) ( Wx ( a ) 2) T � , (9)<br><!-- End of picture text -->

## [zhang_2019_rmsnorm::s07::c01]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **4 RMSNorm** > **4.2 Gradient Analysis**

diag( _·_ ) denotes the diagonal matrix of input, _⊗_ denotes the Kronecker product, and “ **I** ” indicates identity matrix. For clarity, we explicitly use “ _×_ ” to represent matrix multiplication. The matrix term **R** associates the gradient of **W** with both inputs **x** and weight matrix **W** . With a thorough analysis, we can demonstrate that this term is negatively correlated with both input and weight matrix scaling. After assigning a scale of _δ_ to either input **x** ( **x**<sup>_′_</sup> = _δ_ **x** ) or weight matrix ( **W**<sup>_′_</sup> = _δ_ **W** ), we have

<!-- Start of picture text -->
R ′ = δ RMS1 ( a ) � I  − ( δ nδ Wx 2 RMS ) ( δ Wx ( a ) 2) T � = 1 δ R . (10)<br><!-- End of picture text -->

If we put the scaled term **R**<sup>_′_</sup> back into Eq. (9), we can easily prove that the gradient<sup>_∂L_</sup> _/∂_ **W** is invariant to input scaling, but keeps the negative correlation with weight matrix scaling. Reducing the sensitivity of gradient<sup>_∂L_</sup> _/∂_ **W** to the scaling of inputs ensures its smoothness and improves the stability of learning. On the other hand, the negative correlation acts as an implicit learning rate adaptor and dynamically controls the norm of gradients which avoids large-norm weight matrix and improves model convergence.

## [zhang_2019_rmsnorm::s08::c00]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **5** _p_ **RMSNorm**

The re-scaling invariance property of RMSNorm ascribes to the linearity property of RMS. Considering that neurons in one layer often have independent identically distributed structure, we argue that the RMS can be estimated on a subset of these neurons rather than all of them. We propose partial RMSNorm ( _p_ RMSNorm). Given the unnormalized input **a** , _p_ RMSNorm infers the RMS statistic

from first- _p_ % elements of **a** : RMS( **a** ) = ~~�~~ _k_ <u>1 �</u> _ki_ =1<sup>_a_</sup> _i_<sup>2</sup><sup>_,_where</sup><sup>_k_=</sup><sup>_⌈n · p⌉_denotes the number of</sup> elements used for RMS estimation. The linearity property still holds for RMS as in Eq. (6), which indicates _p_ RMSNorm shares the same invariance properties as RMSNorm as shown in Table 1.

RMS is a biased estimation of the RMS which is often inaccurate. Though theoretically _p_ RMSNorm approximates to RMSNorm, we observe gradient instability where the gradient tends to explode with small _m_ . In practice, however, models with _p_ RMSNorm can succeed in satisfactory convergence with a partial ratio of 6.25%.

## [zhang_2019_rmsnorm::s09::c00]
Paper: Root Mean Square Layer Normalization (RMSNorm) (2019) | Section: **Root Mean Square Layer Normalization** > **6 Experiments**

To test the efficiency of layer normalization across different implementations, we perform experiments with Tensorflow [1], PyTorch [20] and Theano [29]. We add RMSNorm to different models, comparing against an unnormalized baseline and LayerNorm. These models are based on diverse architectures, covering different RNN variants, convolutional and self-attentional models, and various activations (such as sigmoid, tanh, and softmax), with initialization ranging from uniform, normal, orthogonal with different initialization ranges or variances. Unless otherwise noted, all speed-related statistics are measured on one TITAN X (Pascal). Reported time is averaged over 3 runs. We also list the standard deviation of these three runs.

5

<!-- Start of picture text -->
25<br>20<br>Baseline<br>15<br>LayerNorm<br>10 RMSNorm<br>L2-Norm<br>5<br>pRMSNorm<br>0<br>0 10 20 30 40 50<br>Training steps (x30k)<br>ValidBLEUscore<br><!-- End of picture text -->

Figure 2: SacreBLEU score on newstest2013 for the RNNSearch. Models are implemented according to _Nematus_ [25] in Tensorflow.

|Model|Test14|Test17|Time|
|---|---|---|---|
|Baseline|21.7|23.4|399_±_3.40s|
|LayerNorm|22.6|23.6|665_±_32.5s|
|L2-Norm|20.7|22.0|482_±_19.7s|
|RMSNorm|22.4|**23.7**|501_±_11.8s (24.7%)|
|_p_RMSNorm|**22.6**|23.1|493_±_10.7s (25.9%)|

Table 2: SacreBLEU score on newstest2014 (Test14) and newstest2017 (Test17) for RNNSearch using Tensorflowversion Nematus. “ _Time_ ”: the time in second per 1k training steps. We set _p_ to 6.25%. We highlight the best results in bold, and show the speedup of RMSNorm against LayerNorm in bracket.
