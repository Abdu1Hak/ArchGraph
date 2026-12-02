# Pillar: inference

## [kwon_2023_pagedattention::s00::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_**

Woosuk Kwon<sup>1</sup><sup>_,_∗</sup> Zhuohan Li<sup>1</sup><sup>_,_∗</sup> Siyuan Zhuang<sup>1</sup> Ying Sheng<sup>1</sup><sup>_,_2</sup> Lianmin Zheng<sup>1</sup> Cody Hao Yu<sup>3</sup> Joseph E. Gonzalez<sup>1</sup> Hao Zhang<sup>4</sup> Ion Stoica<sup>1</sup>

1UC Berkeley 2Stanford University

## [kwon_2023_pagedattention::s01::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **Abstract**

High throughput serving of large language models (LLMs) requires batching sufficiently many requests at a time. However, existing systems struggle because the key-value cache (KV cache) memory for each request is huge and grows and shrinks dynamically. When managed inefficiently, this memory can be significantly wasted by fragmentation and redundant duplication, limiting the batch size. To address this problem, we propose PagedAttention, an attention algorithm inspired by the classical virtual memory and paging techniques in operating systems. On top of it, we build vLLM, an LLM serving system that achieves (1) near-zero waste in KV cache memory and (2) flexible sharing of KV cache within and across requests to further reduce memory usage. Our evaluations show that vLLM improves the throughput of popular LLMs by 2-4× with the same level of latency compared to the state-of-the-art systems, such as FasterTransformer and Orca. The improvement is more pronounced with longer sequences, larger models, and more complex decoding algorithms. vLLM’s source code is publicly available at https://github.com/vllm-project/vllm.

## [kwon_2023_pagedattention::s02::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

The emergence of large language models ( _LLMs_ ) like GPT [5, 37] and PaLM [9] have enabled new applications such as programming assistants [6, 18] and universal chatbots [19, 35] that are starting to profoundly impact our work and daily routines. Many cloud companies [34, 44] are racing to provide these applications as hosted services. However, running these applications is very expensive, requiring a large number of hardware accelerators such as GPUs. According to recent estimates, processing an LLM request can be 10× more expensive than a traditional keyword query [43]. Given these high costs, increasing the throughput—and hence reducing

> Permission to make digital or hard copies of part or all of this work for personal or classroom use is granted without fee provided that copies are not made or distributed for profit or commercial advantage and that copies bear this notice and the full citation on the first page. Copyrights for thirdparty components of this work must be honored. For all other uses, contact the owner/author(s).

> _SOSP ’23, October 23–26, 2023, Koblenz, Germany_

> © 2023 Copyright held by the owner/author(s). ACM ISBN 979-8-4007-0229-7/23/10.

https://doi.org/10.1145/3600006.3613165

3Independent Researcher 4UC San Diego

<!-- Start of picture text -->
Existing systems vLLM<br>40<br>30<br>KV<br>Parameters  Cache Parameter size<br>(26GB, 65%) (>30%) 1.2k20<br>0.8k<br>Others<br>0.4k<br>NVIDIA A100 40GB<br>0<br>0 10 20 30 40<br>Batch size (# requests)<br>Memory usage (GB)<br>Throughput (token/s)<br><!-- End of picture text -->

## [kwon_2023_pagedattention::s02::c01]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

**Figure 1.** _Left:_ Memory layout when serving an LLM with 13B parameters on NVIDIA A100. The parameters (gray) persist in GPU memory throughout serving. The memory for the KV cache (red) is (de)allocated per serving request. A small amount of memory (yellow) is used ephemerally for activation. _Right:_ vLLM smooths out the rapid growth curve of KV cache memory seen in existing systems [31, 60], leading to a notable boost in serving throughput.

the cost per request—of _LLM serving_ systems is becoming more important.

At the core of LLMs lies an autoregressive Transformer model [53]. This model generates words (tokens), _one at a time_ , based on the input (prompt) and the previous sequence of the output’s tokens it has generated so far. For each request, this expensive process is repeated until the model outputs a termination token. This sequential generation process makes the workload _memory-bound_ , underutilizing the computation power of GPUs and limiting the serving throughput.

Improving the throughput is possible by batching multiple requests together. However, to process many requests in a batch, the memory space for each request should be efficiently managed. For example, Fig. 1 (left) illustrates the memory distribution for a 13B-parameter LLM on an NVIDIA A100 GPU with 40GB RAM. Approximately 65% of the memory is allocated for the model weights, which remain static during serving. Close to 30% of the memory is used to store the dynamic states of the requests. For Transformers, these states consist of the key and value tensors associated with the attention mechanism, commonly referred to as _KV cache_ [41], which represent the context from earlier tokens to generate new output tokens in sequence. The remaining small

> ∗Equal contribution.

1

## [kwon_2023_pagedattention::s02::c02]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

<!-- Start of picture text -->
Token states Reservation Internal frag. External frag.& Others<br>100 8.9<br>80 41.6 36.6<br>60 57.3<br>13.6 25.2 96.3<br>40 17.9<br>13.3<br>20 38.2<br>20.4 26.8<br>0<br>Orca Orca Orca vLLM<br>(Max) (Pow2) (Oracle)<br>KV cache usage (%)<br><!-- End of picture text -->

**Figure 2.** Average percentage of memory wastes in different LLM serving systems during the experiment in §6.2.

percentage of memory is used for other data, including activations – the ephemeral tensors created when evaluating the LLM. Since the model weights are constant and the activations only occupy a small fraction of the GPU memory, the way the KV cache is managed is critical in determining the maximum batch size. When managed inefficiently, the KV cache memory can significantly limit the batch size and consequently the throughput of the LLM, as illustrated in Fig. 1 (right).

In this paper, we observe that existing LLM serving systems [31, 60] fall short of managing the KV cache memory efficiently. This is mainly because they store the KV cache of a request in contiguous memory space, as most deep learning frameworks [33, 39] require tensors to be stored in contiguous memory. However, unlike the tensors in the traditional deep learning workloads, the KV cache has unique characteristics: it dynamically grows and shrinks over time as the model generates new tokens, and its lifetime and length are not known a priori. These characteristics make the existing systems’ approach significantly inefficient in two ways:

## [kwon_2023_pagedattention::s02::c03]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

First, the existing systems [31, 60] suffer from internal and external memory fragmentation. To store the KV cache of a request in contiguous space, they _pre-allocate_ a contiguous chunk of memory with the request’s maximum length (e.g., 2048 tokens). This can result in severe internal fragmentation, since the request’s actual length can be much shorter than its maximum length (e.g., Fig. 11). Moreover, even if the actual length is known a priori, the pre-allocation is still inefficient: As the entire chunk is reserved during the request’s lifetime, other shorter requests cannot utilize any part of the chunk that is currently unused. Besides, external memory fragmentation can also be significant, since the preallocated size can be different for each request. Indeed, our profiling results in Fig. 2 show that only 20.4% - 38.2% of the KV cache memory is used to store the actual token states in the existing systems.

Second, the existing systems cannot exploit the opportunities for memory sharing. LLM services often use advanced

decoding algorithms, such as parallel sampling and beam search, that generate multiple outputs per request. In these scenarios, the request consists of multiple sequences that can partially share their KV cache. However, memory sharing is not possible in the existing systems because the KV cache of the sequences is stored in separate contiguous spaces.

## [kwon_2023_pagedattention::s02::c04]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

To address the above limitations, we propose _PagedAttention_ , an attention algorithm inspired by the operating system’s (OS) solution to memory fragmentation and sharing: _virtual memory with paging_ . PagedAttention divides the request’s KV cache into blocks, each of which can contain the attention keys and values of a fixed number of tokens. In PagedAttention, the blocks for the KV cache are not necessarily stored in contiguous space. Therefore, we can manage the KV cache in a more flexible way as in OS’s virtual memory: one can think of blocks as pages, tokens as bytes, and requests as processes. This design alleviates internal fragmentation by using relatively small blocks and allocating them on demand. Moreover, it eliminates external fragmentation as all blocks have the same size. Finally, it enables memory sharing at the granularity of a block, across the different sequences associated with the same request or even across the different requests.

In this work, we build _vLLM_ , a high-throughput distributed LLM serving engine on top of PagedAttention that achieves near-zero waste in KV cache memory. vLLM uses block-level memory management and preemptive request scheduling that are co-designed with PagedAttention. vLLM supports popular LLMs such as GPT [5], OPT [62], and LLaMA [52] with varying sizes, including the ones exceeding the memory capacity of a single GPU. Our evaluations on various models and workloads show that vLLM improves the LLM serving throughput by 2-4× compared to the state-of-the-art systems [31, 60], without affecting the model accuracy at all. The improvements are more pronounced with longer sequences, larger models, and more complex decoding algorithms (§4.3). In summary, we make the following contributions:

## [kwon_2023_pagedattention::s02::c05]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **1 Introduction**

- We identify the challenges in memory allocation in serving LLMs and quantify their impact on serving performance.

- We propose PagedAttention, an attention algorithm that operates on KV cache stored in non-contiguous paged memory, which is inspired by the virtual memory and paging in OS.

- We design and implement vLLM, a distributed LLM serving engine built on top of PagedAttention.

- We evaluate vLLM on various scenarios and demonstrate that it substantially outperforms the previous state-of-theart solutions such as FasterTransformer [31] and Orca [60].

## [kwon_2023_pagedattention::s03::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **2 Background**

In this section, we describe the generation and serving procedures of typical LLMs and the iteration-level scheduling used in LLM serving.

2

## [kwon_2023_pagedattention::s04::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **2 Background** > **2.1 Transformer-Based Large Language Models**

The task of language modeling is to model the probability of a list of tokens ( _𝑥_ 1 _, . . . ,𝑥𝑛_ ) _._ Since language has a natural sequential ordering, it is common to factorize the joint probability over the whole sequence as the product of conditional probabilities (a.k.a. _autoregressive decomposition_ [3]):

<!-- Start of picture text -->
𝑃 ( 𝑥 ) =  𝑃 ( 𝑥 1) ·  𝑃 ( 𝑥 2 |  𝑥 1) · · ·  𝑃 ( 𝑥𝑛 |  𝑥 1 , . . . ,𝑥𝑛 −1) . (1)<br><!-- End of picture text -->

Transformers [53] have become the de facto standard architecture for modeling the probability above at a large scale. The most important component of a Transformer-based language model is its _self-attention_ layers. For an input hidden state sequence ( _𝑥_ 1 _, . . . ,𝑥𝑛_ ) ∈ R<sup>_𝑛_×</sup><sup>_𝑑_</sup> , a self-attention layer first applies linear transformations on each position _𝑖_ to get the query, key, and value vectors:

<!-- Start of picture text -->
𝑞𝑖 =  𝑊𝑞𝑥𝑖, 𝑘𝑖 =  𝑊𝑘𝑥𝑖, 𝑣𝑖 =  𝑊𝑣𝑥𝑖 . (2)<br><!-- End of picture text -->

Then, the self-attention layer computes the attention score _𝑎𝑖𝑗_ by multiplying the query vector at one position with all the key vectors before it and compute the output _𝑜𝑖_ as the weighted average over the value vectors:

<!-- Start of picture text -->
exp( 𝑞𝑖 ⊤ 𝑘 𝑗 / √ 𝑑 )<br>𝑎𝑖𝑗 = , 𝑜𝑖 = ∑︁ 𝑖 𝑎𝑖𝑗𝑣 𝑗 . (3)<br>� 𝑖𝑡 =1 exp( 𝑞 𝑖 ⊤ 𝑘𝑡 / √ 𝑑 ) 𝑗 =1<br><!-- End of picture text -->

Besides the computation in Eq. 4, all other components in the Transformer model, including the embedding layer, feed-forward layer, layer normalization [2], residual connection [22], output logit computation, and the query, key, and value transformation in Eq. 2, are all applied independently position-wise in a form of _𝑦𝑖_ = _𝑓_ ( _𝑥𝑖_ ) _._

## [kwon_2023_pagedattention::s05::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **2 Background** > **2.2 LLM Service & Autoregressive Generation**

Once trained, LLMs are often deployed as a conditional generation service (e.g., completion API [34] or chatbot [19, 35]). A request to an LLM service provides a list of _input prompt_ tokens ( _𝑥_ 1 _, . . . ,𝑥𝑛_ ) _,_ and the LLM service generates a list of output tokens ( _𝑥𝑛_ +1 _, . . . ,𝑥𝑛_ + _𝑇_ ) according to Eq. 1. We refer to the concatenation of the prompt and output lists as _sequence_ .

Due to the decomposition in Eq. 1, the LLM can only sample and generate new tokens one by one, and the generation process of each new token depends on all the _previous tokens_ in that sequence, specifically their key and value vectors. In this sequential generation process, the key and value vectors of existing tokens are often cached for generating future tokens, known as _KV cache_ . Note that the KV cache of one token depends on all its previous tokens. This means that the KV cache of the same token appearing at different positions in a sequence will be different.

Given a request prompt, the generation computation in the LLM service can be decomposed into two phases:

**The prompt phase** takes the whole user prompt ( _𝑥_ 1 _, . . . ,𝑥𝑛_ ) as input and computes the probability of the first new token _𝑃_ ( _𝑥𝑛_ +1 | _𝑥_ 1 _, . . . ,𝑥𝑛_ ). During this process, also generates the key vectors _𝑘_ 1 _, . . . ,𝑘𝑛_ and value vectors _𝑣_ 1 _, . . . , 𝑣𝑛_ . Since prompt tokens _𝑥_ 1 _, . . . ,𝑥𝑛_ are all known, the computation of the prompt phase can be parallelized using matrixmatrix multiplication operations. Therefore, this phase can efficiently use the parallelism inherent in GPUs.

## [kwon_2023_pagedattention::s05::c01]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **2 Background** > **2.2 LLM Service & Autoregressive Generation**

**The autoregressive generation phase** generates the remaining new tokens sequentially. At iteration _𝑡_ , the model takes one token _𝑥𝑛_ + _𝑡_ as input and computes the probability _𝑃_ ( _𝑥𝑛_ + _𝑡_ +1 | _𝑥_ 1 _, . . . ,𝑥𝑛_ + _𝑡_ ) with the key vectors _𝑘_ 1 _, . . . ,𝑘𝑛_ + _𝑡_ and value vectors _𝑣_ 1 _, . . . , 𝑣𝑛_ + _𝑡_ . Note that the key and value vectors at positions 1 to _𝑛_ + _𝑡_ − 1 are cached at previous iterations, only the new key and value vector _𝑘𝑛_ + _𝑡_ and _𝑣𝑛_ + _𝑡_ are computed at this iteration. This phase completes either when the sequence reaches a maximum length (specified by users or limited by LLMs) or when an end-of-sequence ( _<eos>_ ) token is emitted. The computation at different iterations cannot be parallelized due to the data dependency and often uses matrix-vector multiplication, which is less efficient. As a result, this phase severely underutilizes GPU computation and becomes memory-bound, being responsible for most portion of the latency of a single request.

## [kwon_2023_pagedattention::s06::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **2 Background** > **2.3 Batching Techniques for LLMs**

The compute utilization in serving LLMs can be improved by batching multiple requests. Because the requests share the same model weights, the overhead of moving weights is amortized across the requests in a batch, and can be overwhelmed by the computational overhead when the batch size is sufficiently large. However, batching the requests to an LLM service is non-trivial for two reasons. First, the requests may arrive at different times. A naive batching strategy would either make earlier requests wait for later ones or delay the incoming requests until earlier ones finish, leading to significant queueing delays. Second, the requests may have vastly different input and output lengths (Fig. 11). A straightforward batching technique would pad the inputs and outputs of the requests to equalize their lengths, wasting GPU computation and memory.

To address this problem, fine-grained batching mechanisms, such as cellular batching [16] and iteration-level scheduling [60], have been proposed. Unlike traditional methods that work at the request level, these techniques operate at the iteration level. After each iteration, completed requests are removed from the batch, and new ones are added. Therefore, a new request can be processed after waiting for a single iteration, not waiting for the entire batch to complete. Moreover, with special GPU kernels, these techniques eliminate the need to pad the inputs and outputs. By reducing the queueing delay and the inefficiencies from padding, the fine-grained batching mechanisms significantly increase the throughput of LLM serving.

3

## [kwon_2023_pagedattention::s06::c01]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **2 Background** > **2.3 Batching Techniques for LLMs**

<!-- Start of picture text -->
1 slot for 2 slots future used 1 slot future used<br>generated token ( reserved ) External fragmentation ( reserved )<br>Four score and seven years ago our fathers brought forth <eos> <resv> … <resv> You only live once <eos> <resv> … <resv><br>7 KV cache states for  2038 slots never used  3 KV cache states for  507 slots never used<br>request A’s prompt ( internal fragmentation ) request B’s prompt ( Internal fragmentation )<br>Request A Request B<br>current iteration current iteration<br><!-- End of picture text -->

**Figure 3.** KV cache memory management in existing systems. Three types of memory wastes – reserved, internal fragmentation, and external fragmentation – exist that prevent other requests from fitting into the memory. The token in each memory slot represents its KV cache. Note the same tokens can have different KV cache when at different positions.

## [kwon_2023_pagedattention::s07::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving**

Although fine-grained batching reduces the waste of computing and enables requests to be batched in a more flexible way, the number of requests that can be batched together is still constrained by GPU memory capacity, particularly the space allocated to store the KV cache. In other words, the serving system’s throughput is _memory-bound_ . Overcoming this memory-bound requires addressing the following challenges in the memory management:

**Large KV cache.** The KV Cache size grows quickly with the number of requests. As an example, for the 13B parameter OPT model [62], the KV cache of a single token demands 800 KB of space, calculated as 2 (key and value vectors) × 5120 (hidden state size) × 40 (number of layers) × 2 (bytes per FP16). Since OPT can generate sequences up to 2048 tokens, the memory required to store the KV cache of one request can be as much as 1.6 GB. Concurrent GPUs have memory capacities in the tens of GBs. Even if all available memory was allocated to KV cache, only a few tens of requests could be accommodated. Moreover, inefficient memory management can further decrease the batch size, as shown in Fig. 2. Additionally, given the current trends, the GPU’s computation speed grows faster than the memory capacity [17]. For example, from NVIDIA A100 to H100, The FLOPS increases by more than 2x, but the GPU memory stays at 80GB maximum. Therefore, we believe the memory will become an increasingly significant bottleneck.

## [kwon_2023_pagedattention::s07::c01]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving**

**Complex decoding algorithms.** LLM services offer a range of decoding algorithms for users to select from, each with varying implications for memory management complexity. For example, when users request multiple random samples from a single input prompt, a typical use case in program suggestion [18], the KV cache of the prompt part, which accounts for 12% of the total KV cache memory in our experiment (§6.3), can be shared to minimize memory usage. On the other hand, the KV cache during the autoregressive generation phase should remain unshared due to the different sample results and their dependence on context and position. The extent of KV cache sharing depends on the specific decoding algorithm employed. In more sophisticated algorithms like beam search [49], different request beams can share larger portions (up to 55% memory saving, see

§6.3) of their KV cache, and the sharing pattern evolves as the decoding process advances.

**Scheduling for unknown input & output lengths.** The requests to an LLM service exhibit variability in their input and output lengths. This requires the memory management system to accommodate a wide range of prompt lengths. In addition, as the output length of a request grows at decoding, the memory required for its KV cache also expands and may exhaust available memory for incoming requests or ongoing generation for existing prompts. The system needs to make scheduling decisions, such as deleting or swapping out the KV cache of some requests from GPU memory.

## [kwon_2023_pagedattention::s08::c00]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving** > **3.1 Memory Management in Existing Systems**

Since most operators in current deep learning frameworks [33, 39] require tensors to be stored in contiguous memory, previous LLM serving systems [31, 60] also store the KV cache of one request as a contiguous tensor across the different positions. Due to the unpredictable output lengths from the LLM, they statically allocate a chunk of memory for a request based on the request’s maximum possible sequence length, irrespective of the actual input or eventual output length of the request.

Fig. 3 illustrates two requests: request A with 2048 maximum possible sequence length and request B with a maximum of 512. The chunk pre-allocation scheme in existing systems has three primary sources of memory wastes: _reserved_ slots for future tokens, _internal fragmentation_ due to over-provisioning for potential maximum sequence lengths, and _external fragmentation_ from the memory allocator like the buddy allocator. The external fragmentation will never be used for generated tokens, which is known before serving a request. Internal fragmentation also remains unused, but this is only realized after a request has finished sampling. They are both pure memory waste. Although the reserved memory is eventually used, reserving this space for the entire request’s duration, especially when the reserved space is large, occupies the space that could otherwise be used to process other requests. We visualize the average percentage of memory wastes in our experiments in Fig. 2, revealing that the actual effective memory in previous systems can be as low as 20.4%.

4

## [kwon_2023_pagedattention::s08::c01]
Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM) (2023) | Section: **Efficient Memory Management for Large Language Model Serving with** **_PagedAttention_** > **3 Memory Challenges in LLM Serving** > **3.1 Memory Management in Existing Systems**

<!-- Start of picture text -->
Worker 0<br>Scheduler Cache Model<br>Engine Shard 0<br>Worker 1<br>KV Cache Manager<br>Cache Model<br>Engine Shard 1<br>Block tables …<br>Worker N - 1<br>CPU Block  GPU Block  Cache Model<br>Allocator Allocator Engine Shard N - 1<br><!-- End of picture text -->

**Figure 4.** vLLM system overview.

Although compaction [54] has been proposed as a potential solution to fragmentation, performing compaction in a performance-sensitive LLM serving system is impractical due to the massive KV cache. Even with compaction, the pre-allocated chunk space for each request prevents memory sharing specific to decoding algorithms in existing memory management systems.

## [li_2025_eagle3::s00::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test**

**Yuhui Li**<sup>**1,3**</sup> **, Fangyun Wei**<sup>**2**</sup> **, Chao Zhang**<sup>**1**</sup> **, Hongyang Zhang**<sup>**3,4**</sup>

1Peking University 2Microsoft Research

3University of Waterloo 4Vector Institute

yuhui.li@stu.pku.edu.cn, fawe@microsoft.com c.zhang@pku.edu.cn, hongyang.zhang@uwaterloo.ca

## [li_2025_eagle3::s01::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **Abstract**

The sequential nature of modern LLMs makes them expensive and slow, and speculative sampling has proven to be an effective solution to this problem. Methods like EAGLE perform autoregression at the feature level, reusing toplayer features from the target model to achieve better results than vanilla speculative sampling. A growing trend in the LLM community is scaling up training data to improve model intelligence without increasing inference costs. However, we observe that scaling up data provides limited improvements for EAGLE. We identify that this limitation arises from EAGLE’s feature prediction constraints. In this paper, we introduce EAGLE-3, which abandons feature prediction in favor of direct token prediction and replaces reliance on top-layer features with multi-layer feature fusion via a technique named training-time test. These improvements significantly enhance performance and enable the draft model to fully benefit from scaling up training data. Our experiments include both chat models and reasoning models, evaluated on five tasks. The results show that EAGLE-3 achieves a speedup ratio up to 6.5x, with about 1.4x improvement over EAGLE-2. In the SGLang framework, EAGLE3 achieves a 1.38x throughput improvement at a batch size of 64. The code is available at https://github.com/SafeAILab/EAGLE.

## [li_2025_eagle3::s02::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Modern Large Language Models (LLMs) are being applied to more domains, with their improved capabilities driven by scaling model parameters—some LLMs now exceed hundreds of billions of parameters. In autoregressive generation, each token requires accessing all model parameters, making LLM inference slow and costly.

Recently, test-time scaling up has gained significant attention. Models like ChatGPT o1 and

<!-- Start of picture text -->
4.4<br>4.2<br>4.0<br>EAGLE-2<br>3.8<br>EAGLE-3<br>3.6<br>3.4<br>3.2<br>1 2 4 8<br>6.0<br>5.5<br>EAGLE-2<br>5.0<br>EAGLE-3<br>4.5<br>4.0<br>1 2 4 8<br>Speedup<br>Accept length<br><!-- End of picture text -->

Figure 1: Scaling law evaluated on the MT-bench using LLaMA-Instruct 3.1 8B as the target model, with the x-axis representing the data scale relative to ShareGPT. The new architectural designs in EAGLE-3 enable an increasing scaling curve, which was never observed in the previous works.

DeepSeek-R1 (Guo et al., 2025) engage in deliberate reasoning before responding, pushing the boundaries of LLM capabilities at the cost of longer inference time. However, these models often require lengthy reasoning processes, making them extremely costly, while the increased response time severely impacts user satisfaction. These reasoning models significantly increase the proportion of inference costs in the overall LLM pipeline, driving researchers to explore cheaper and faster inference optimization methods.

## [li_2025_eagle3::s02::c01]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Speculative sampling methods can reduce LLM latency by partially parallelizing the generation process. These methods rapidly generate draft tokens and then verify them in parallel. This allows multiple tokens to be produced in a single forward pass, significantly reducing inference latency. In vanilla speculative sampling, the draft model is a separate, smaller LLM, typically a lower-parameter version from the same series as the target model. This

<!-- Start of picture text -->
Vanilla Speculative sampling Medusa HASS EAGLE EAGLE-2 EAGLE-3<br>5.6x<br>5.0x<br>5 4.4x<br>4.1x 4.1x<br>4 3.1x 3.6x 3.2x 3.4x<br>3 2.8x<br>1.9x  2.1x<br>2<br>1.0x 1.0x 1.0x 1.0x<br>1<br>0<br>Vicuna 13B LLaMA-Instruct 3.1 8B LLaMA-Instruct 3.3 70B DeepSeek R1 LLaMA 8B<br>Speedup<br><!-- End of picture text -->

Figure 2: Speedup ratios of different methods at temperature=0. For the standard speculative sampling, Vicuna-13B uses Vicuna-68M as the draft model. In Table 1, we present comparisons with additional methods, but this figure only showcases a subset. Chat model’s evaluation dataset is MT-bench, and the reasoning model’s evaluation dataset is GSM8K. DeepSeek R1 LLaMA 8B refers to DeepSeek-R1-Distill-LLaMA 8B.

## [li_2025_eagle3::s02::c02]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

draft model operates independently of the target model. Unlike the vanilla speculative sampling, EAGLE (Li et al., 2024c) reuses the top-layer features of the target model (the features before the LM head). It trains the draft model to autoregressively predict the next feature and then uses the target model’s LM head to obtain the draft token. By leveraging the rich information from the target model, EAGLE achieves significantly better acceleration compared to vanilla speculative sampling. Subsequent methods such as HASS (Zhang et al., 2024) and Falcon (Gao et al., 2024) also adopt the approach of predicting the next feature using the current feature sequence.

## [li_2025_eagle3::s02::c03]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

Recent LLMs have increasingly relied on larger training datasets to achieve better performance. For example, LLaMA series models with sizes of 7B (8B) have used 1T, 2T, and 15T tokens of training data for LLaMA 1 (Touvron et al., 2023a), LLaMA 2 (Touvron et al., 2023b), and LLaMA 3 (Dubey et al., 2024), respectively, resulting in significant improvements across various metrics while keeping the model architecture and inference cost largely unchanged. Similarly, we aim to improve the acceptance rate and acceleration ratio of EAGLE by increasing its training data. Unfortunately, we observe that the gains from additional training data for EAGLE are limited. We analyze the reasons behind this phenomenon. As shown in the upper part of Figure 3, EAGLE performs autoregressive prediction at the feature level, predicting the next feature and then feeding the feature into the LM head of the target model to obtain the token distribution. EAGLE’s loss function consists of two components: the feature prediction loss _l_ fea and the token prediction loss _l_ token. Thanks to the feature prediction loss, the draft model trained only at Step

## [li_2025_eagle3::s02::c04]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

1 can adapt to Step 2 and acquire multi-step prediction capabilities. However, with token prediction as the ultimate goal, feature prediction can be seen as an additional constraint, which limits the expressiveness of the draft model and makes it difficult to benefit from increased data. After removing the feature constraint and expanding the training data (the middle part of Figure 3), as shown in Figure 4, the acceptance rate 0- _α_ of the first draft token improves significantly. However, the output of the draft model in Step 1, denoted as _a_ ˆ _t_ +1, is far away from the ground-truth _ft_ +1, causing the input sequence _f_ 1 _, f_ 2 _, · · · , ft,_ ˆ _at_ +1 in Step 2 to deviate significantly from the training distribution, resulting in a very low acceptance rate 1- _α_ for the second draft token, as shown in Figure 4. We can address this issue by incorporating Step 1 into the training process (the bottom of Figure 3). Using this method, the benefits of increasing training data become more pronounced. We name this technique as training-time test.

## [li_2025_eagle3::s02::c05]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

EAGLE and speculative sampling methods such as Medusa (Cai et al., 2024) reuse the top-layer features of the target model, specifically the features immediately before the LM head. For an LM head with a full-rank weight matrix, the top-layer features corresponding to the logits of the next token are unique, ensuring that the information contained in these features aligns directly with the logits of the next token. However, predicting the next-next token based solely on top-layer features—which are inherently limited to the next token—poses a significant challenge. Fortunately, the training-time test technique described above enables the use of features from intermediate layers instead of relying solely on the top layer, as the feature prediction loss _l_ fea has been removed during training.

## [li_2025_eagle3::s02::c06]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

<!-- Start of picture text -->
0.8<br>𝑓 % … 𝑓 #3% 𝑓 # Draft model 𝑓 " #$% ≈ 𝑓 #$% 𝑙*+, 0.80 0.7<br>0.6<br>LM head Step 1 0.78 EAGLE<br>Training 0.5 EAGLE without fea pred<br>𝑡 #$(̂ ≈ 𝑡 #$( 𝑙#-.+/ 0.76 0.4 EAGLE-3<br>EAGLE<br>EAGLE 0.74 EAGLE without fea pred 0.3<br>EAGLE-3<br>𝑓 % … 𝑓 # 𝑓 " #$% Draft model 𝑓 " #$( ≈ 𝑓 #$( 0.72 0.2<br>1 2 4 8 1 2 4 8<br>LM head Step 2<br>Test<br>𝑡 #$0̂ ≈ 𝑡 #$0<br>Figure 4: Comparison of acceptance rates across differ-<br>ent methods, with the x-axis representing the data scale<br>𝑓 % … 𝑓 #3% 𝑓 # Draft model 𝑎2 #$% relative to ShareGPT.<br>LM head Step 1<br>Training<br>ers.<br>𝑡 #$(̂ ≈ 𝑡 #$( 𝑙#-.+/ EAGLE<br>+<br>𝑓 % … 𝑓 # 𝑎2 #$% Draft model 𝑎2 #$( 𝑙*+, removal • Discovery of a scaling law for inference ac-<br>Test LM head Step 2 celeration in large language models: With<br>𝑡 #$0̂ ≈ 𝑡 #$0 the new architecture, we observe that increas-<br>ing the amount of training data for the draft<br>model leads to a proportional increase in the<br>𝑓 % … 𝑓 #3% 𝑓 # Draft model 𝑎2 #$% speedup ratio of EAGLE-3. This scaling be-<br>LM head Step 1 havior was not observed in the original EA-<br>Training/Test Training-time test 𝑡 #$(̂ ≈ 𝑡 #$( 𝑙#-.+/ GLE architecture, as shown in Figure 1 1<br>EAGLE-3<br>𝑓 % … 𝑓 # 𝑎2 #$% Draft model 𝑎2 #$( • Improved inference acceleration: EAGLE-<br>Training/Test LM head Step 2 3, trained with approximately 8x more data<br>𝑡 #$0̂ ≈ 𝑡 #$0 𝑙#-.+/ than EAGLE, achieves a 1.4x latency speedup<br>0- 1-<br><!-- End of picture text -->

Figure 4: Comparison of acceptance rates across different methods, with the x-axis representing the data scale relative to ShareGPT.

## [li_2025_eagle3::s02::c07]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **1 Introduction**

- **Discovery of a scaling law for inference acceleration in large language models:** With the new architecture, we observe that increasing the amount of training data for the draft model leads to a proportional increase in the speedup ratio of EAGLE-3. This scaling behavior was not observed in the original EAGLE architecture, as shown in Figure 1 1

- **Improved inference acceleration:** EAGLE3, trained with approximately 8x more data than EAGLE, achieves a 1.4x latency speedup over EAGLE-2 at batch size 1. Speculative sampling is often thought to reduce throughput at large batch sizes. However, in SGLang (Zheng et al., 2024), a production-grade framework, EAGLE-3 improves throughput by 40% at a batch size of 64. We expect larger data size would lead to further improved speedup ratio.

Figure 3: Illustration of **training-time test** (the bottom part) and its comparison with other draft methods (the upper and middle parts). _f_ denotes the feature, _t_ denotes the token, and _a_ represents the unconstrained vectors. We use the hat to denote the predictions from models. All the methods shown in the figure use the token sequence from the previous time step, but for simplicity, this is not depicted in the figure. The input to EAGLE-3 is not actually _f_ , but it is not shown in this figure. We will provide a detailed explanation in the following section.

## [li_2025_eagle3::s03::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **2 Preliminaries** > **2.1 Speculative Sampling**

To summarize, this paper introduces EAGLE3, an enhanced version of EAGLE that achieves a significant speedup. EAGLE-3 is parallelized and fully compatible with the drafting tree technique from EAGLE-2 (Li et al., 2024b). Our key contributions include:

- **A novel training-time test architecture for the draft model:** We remove the feature prediction constraint and directly predict tokens while simulating multi-step generation during training. This direct token prediction provides complete flexibility in the draft model’s input. Instead of reusing only the top-layer features, we integrate and leverage low-, mid-, and highlevel features from the target model, capturing rich semantic information from different lay-

Speculative sampling (Leviathan et al., 2023; Chen et al., 2023; Sun et al., 2024c,b) is a lossless LLM acceleration technique that alternates between drafting and verification, where drafting is performed at low cost and verification is parallelized, corresponding to the generation of drafts and the verification process, respectively. We use _ti_ to denote the _i_ -th token and _Ta_ : _b_ to represent the token sequence _ta, ta_ +1 _, · · · , tb_ . When _T_ 1: _j_ is used as the prefix, the two stages of speculative sampling are as follows.

In the drafting stage, speculative sampling utilizes a draft model (a smaller version from the same series as the target model) to autoregressively generate _k_ tokens to form the draft. _T_<sup>ˆ</sup> _j_ +1: _j_ + _k_ , while also recording the probability _p_ ˆ for each token.

## [li_2025_eagle3::s03::c01]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **2 Preliminaries** > **2.1 Speculative Sampling**

In the verification stage, speculative sampling invokes the target model to evaluate the draft _T_ ˆ _j_ +1: _j_ + _k_ and records its probability _p_ . Speculative sampling then determines the acceptance of draft tokens sequentially, from front to back. For token _t_<sup>ˆ</sup> _j_ + _i_ , the probability of acceptance is given by min(1 _, pj_ + _i_ ( _t_<sup>ˆ</sup> _j_ + _i_ ) _/p_ ˆ _j_ + _i_ ( _t_<sup>ˆ</sup> _j_ + _i_ )). If the token is accepted, the process moves to the next token. Otherwise, a token is sampled from the distribution norm(max(0 _, pj_ + _i − p_ ˆ _j_ + _i_ )) to replace _t_<sup>ˆ</sup> _j_ + _i_ , and the remaining tokens in the draft are discarded. Appendix A.1 of (Leviathan et al., 2023) proves that speculative sampling is consistent with the distribution of vanilla autoregressive decoding.

## [li_2025_eagle3::s04::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **2 Preliminaries** > **2.2 EAGLE and EAGLE-2**

The draft model with limited capacity struggles to precisely approximate the large-scale target model. EAGLE leverages the top-layer features of the target model as additional information and performs autoregression at the feature level, simplifying the drafting process. EAGLE performs autoregression at the feature level and then uses the LM head of the target model to obtain the draft token. Due to the sampling results at the token layer being hidden, feature-level autoregression introduces uncertainty. EAGLE addresses this issue by feeding the token sequence from the previous time step, i.e., the sampling results, into the draft model. Unlike the chain-like drafts of Vanilla speculative sampling, EAGLE generates multiple draft tokens at the same position, resulting in a tree-like draft. In the verification stage, EAGLE uses tree attention to parallelize the verification of the draft tree. Interestingly, EAGLE inspired the _multi-token prediction_ technique used in the pre-training of DeepSeekv3 (Liu et al., 2024a), which in turn inspired new architectural designs in EAGLE-3.

EAGLE (Li et al., 2024c) and Medusa (Cai et al., 2024), among others, use tree-shaped drafts, where the structure of the draft tree is predefined, static, and context-independent. The difficulty of drafting is closely related to the context, and a static draft tree can lead to resource wastage. EAGLE2 (Li et al., 2024b) approximates the acceptance rate using the confidence of the draft model and dynamically generates the draft tree based on this, performing pruning of the draft tree at the end of the drafting stage. EAGLE-3 also adopts the contextaware dynamic draft tree proposed in EAGLE-2.

## [li_2025_eagle3::s04::c01]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **2 Preliminaries** > **2.2 EAGLE and EAGLE-2**

<!-- Start of picture text -->
...<br>𝑔 how 𝑔 can 𝑎 I 𝑎 do<br>𝑒 can 𝑒 I 𝑒 do 𝑒 it<br>③<br>can I do it<br>I<br>it<br>LM Head<br>LM Head<br>Decoder Layers 𝑎 can 𝑎 I 𝑎 do<br>Concat Decoder Layer<br>ℎ how ℎ can ℎ how ℎ can ②<br>𝑚 how 𝑚 can FC Layer<br>Decoder Layers 𝑙 how 𝑙 can<br>𝑔 how 𝑔 can 𝑎 I<br>FC Layer<br>𝑒 can 𝑒 I 𝑒 do<br>𝑚 how 𝑚 can<br>𝑔 how 𝑔 can can I do<br>Decoder Layers<br>do<br>𝑙 how 𝑙 can LM Head<br>Decoder Layers 𝑎 can 𝑎 I<br>Decoder Layer<br>Embedding ①<br>FC Layer<br>How can<br>𝑔 how 𝑔 can<br>Target Model 𝑒 can 𝑒 I<br>can I<br><!-- End of picture text -->

Figure 5: Diagram of the EAGLE-3 inference pipeline, illustrating the three steps of the draft model. _l_ , _m_ , and _h_ represent the low, middle, and high-level features of the target model, respectively. _e_ denotes the embedding.

## [li_2025_eagle3::s05::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **3 EAGLE-3**

In this section, we provide a detailed description of the implementation of EAGLE-3.

## [li_2025_eagle3::s06::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **3 EAGLE-3** > **3.1 Inference Pipeline**

Consistent with other speculative sampling methods, EAGLE-3 alternates between the drafting and verification stages. The difference between EAGLE-3 and EAGLE lies in the drafting stage, which we introduce with an example, as shown in Figure 5. Consider the prefix “How can”. During the prefill phase or the previous verification stage, the target model performs a forward pass to generate the next token, “I”. We record the low, middle, and high-level feature sequences from the target model’s forward pass, denoted as _l_ , _m_ , and _h_ , respectively. We concatenate the _k_ -dimensional vectors _l_ , _m_ , and _h_ to form a 3 _k_ -dimensional vector, then pass it through a fully connected (FC) layer to reduce it to _k_ -dimensions, obtaining a feature _g_ that integrates information from different layers. Here, _k_ refers to the hidden size of the target model.

Our goal is to generate a draft token sequence with the prefix “How can I”. By inputting only _g_ how and _g_ can, the draft model cannot access the random sampling process. Therefore, similar to EAGLE (Li et al., 2024c), we introduce the embedding _e_ I of the sampled token “I”. The concatenated vector is then passed through an FC layer to reduce its dimensionality to _k_ , and subsequently inputted into a single layer decoder, producing the output _a_ . Finally, we input _a_ I into the LM head and sample to obtain the draft token “do”.

## [li_2025_eagle3::s06::c01]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **3 EAGLE-3** > **3.1 Inference Pipeline**

In Step 1, with the prefix “How can”, we reuse _g_ how and _g_ can from the target model. In Step 2, the prefix becomes “How can I”. Ideally, we would reuse _g_ how, _g_ can, and _g_ I from the target model. However, this is not possible because the token “I” has not yet been checked by the target model, and we cannot obtain _g_ I. Instead, we use the output _a_ I from the draft model in the previous step to replace _g_ I, and concatenate _a_ I with the embedding _e_ do of the sampled result “do” as the input to the draft model in Step 1. In Step 3, we similarly cannot obtain _g_ do, so we use _a_ do as a replacement, concatenating _a_ do with _e_ it as the input to the draft model. The same approach is followed for subsequent steps.

## [li_2025_eagle3::s07::c00]
Paper: EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test (2025) | Section: **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** > **3 EAGLE-3** > **3.2 Draft Model Training**

The input to the draft model in EAGLE is either, or at least approximately, the top-layer features _f_ 1 _, f_ 2 _, · · · , ft_ of the target model. In contrast, the input to the draft model in EAGLE-3 may include the features _g_ 1 _, g_ 2 _, · · · , gt_ from the target model, or it may include the output _at_ +1 _, at_ +2 _· · · , at_ + _j_ from the draft model. Therefore, we need to train the draft model to adapt to different inputs. During training, we perform test steps, where we generate _a_ and feed it back into the draft model for further training.

The core of the draft model in EAGLE-3 is a Transformer decoder layer. Aside from the selfattention operation, no other components interact with the context, so no further modifications are required during training or testing. The only component that requires slight modification is the selfattention, which we will describe in detail below.

Although the actual input consists of features, for clarity, we describe the process using tokens as input. As shown in Figure 6, the original training data is a sequence of length 3, “How can I”, with a normal sequential dependency in the context. Therefore, the attention mask is a standard lower triangular matrix. The outputs at the three positions

## [lin_2023_awq::s00::c00]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: Abstract & Introduction

**AWQ:** **<u>ACTIVATION-AWARE WEIGHT QUANTIZATION</u> FOR ON-DEVICE LLM COMPRESSION AND ACCELERATION**

**Ji Lin**<sup>* 1</sup> **Jiaming Tang**<sup>* 1 2</sup> **Haotian Tang**<sup>† 1</sup> **Shang Yang**<sup>† 1</sup> **Wei-Ming Chen**<sup>3</sup> **Wei-Chen Wang**<sup>1</sup> **Guangxuan Xiao**<sup>1</sup> **Xingyu Dang**<sup>1 4</sup> **Chuang Gan**<sup>5 6</sup> **Song Han**<sup>1 3</sup> https://github.com/mit-han-lab/llm-awq

## [lin_2023_awq::s01::c00]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **ABSTRACT**

Large language models (LLMs) have transformed numerous AI applications. _On-device_ LLM is becoming increasingly important: running LLMs locally on edge devices can reduce the cloud computing cost and protect users’ privacy. However, the astronomical model size and the limited hardware resource pose significant deployment challenges. We propose Activation-aware Weight Quantization (AWQ), a hardware-friendly approach for LLM low-bit weight-only quantization. AWQ finds that not all weights in an LLM are equally important. Protecting _only 1%_ salient weights can greatly reduce quantization error. To identify salient weight channels, we should refer to the activation distribution, not weights. To avoid the hardware-inefficient mix-precision quantization, we mathematically derive that scaling up the salient channels can reduce the quantization error. AWQ employs an equivalent transformation to scale the salient weight channels to protect them. The scale is determined by collecting the activation statistics offline. AWQ does not rely on any backpropagation or reconstruction, so it generalizes to different domains and modalities without overfitting the calibration set. AWQ outperforms existing work on various language modeling and domain-specific benchmarks (coding and math). Thanks to better generalization, it achieves excellent quantization performance for _instruction-tuned_ LMs and, for the first time, _multi-modal_ LMs. Alongside AWQ, we implement TinyChat, an efficient and flexible inference framework tailored for 4-bit on-device LLM/VLMs. With kernel fusion and platform-aware weight packing, TinyChat offers more than **3** _×_ speedup over the Huggingface FP16 implementation on both desktop and mobile GPUs. It also democratizes the deployment of the 70B Llama-2 model on mobile GPUs.

## [lin_2023_awq::s02::c00]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **1 INTRODUCTION**

Deploying large language models (LLMs) directly on edge devices is crucial. On-device usage eliminates delays caused by sending data to a cloud server and enables LLMs to operate offline, which is beneficial for real-time applications like virtual assistants, chatbots, and autonomous vehicles. The operational costs associated with maintaining and scaling centralized cloud infrastructure can also be reduced. On-device LLM also enhances data security by keeping sensitive information local, reducing the chance of data breaches. LLMs, grounded in transformer-based architectures (Vaswani et al., 2017), have gathered significant attention for their impressive performance across diverse benchmarks (Brown et al., 2020; Zhang et al., 2022; Touvron

> *: Algorithm co-lead, †: system co-lead. 1MIT 2Shanghai Jiao Tong University<sup>3</sup> NVIDIA<sup>4</sup> Tsinghua University<sup>5</sup> MIT-IBM Watson AI Lab<sup>6</sup> UMass Amherst. Correspondence to: Song Han _<_ songhan@mit.edu _>_ .

_Proceedings of the 7_<sup>_th_</sup> _MLSys Conference_ , Santa Clara, CA, USA, 2024. **_Best Paper Award._** Copyright 2024 by the author(s).

<!-- Start of picture text -->
fp16 int4<br>AW Q MacBook<br>TinyChat Computer  (Apple M1)<br>(Jetson Orin Nano)<br>Quantization Algorithm: AWQ<br>Raspberry Pi    Inference System: TinyChat AI PC<br>(ARM CPU) (CPU / GPU)<br><!-- End of picture text -->

## [lin_2023_awq::s02::c01]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **1 INTRODUCTION**

**Figure 1.** We introduce **AWQ** , a versatile weight quantization method for LLM. To implement AWQ, we developed **TinyChat** to deploy 4-bit quantized LLMs into various edge platforms, achieving a **3-4** _×_ performance boost compared to FP16. Notably, we’ve also manufactured a **TinyChat computer** , powered by TinyChat, which contains an NVIDIA Jetson Orin Nano with only 8GB of memory and 15W power consumption. Demo: https://youtu.be/z91a8DrfgEw.

et al., 2023a; Scao et al., 2022). However, the large model size leads to the high serving costs. For example, GPT-3 has 175B parameters, which is 350GB in FP16, while the latest B200 GPU only has 192GB memory, let alone edge devices.

**AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration**

Low-bit weight quantization for LLMs can significantly reduce the memory footprint of on-device LLM inference but is hard. Quantization-aware training (QAT) is not efficient due to the high training cost, while post-training quantization (PTQ) suffers from large accuracy degradation under a low-bit setting. The closest work is GPTQ (Frantar et al., 2022), which uses second-order information to perform error compensation. However, it may overfit the calibration set during reconstruction, distorting the learned features on out-of-distribution domains (Figure 8), which is problematic since LLMs are _generalist_ models.

## [lin_2023_awq::s02::c02]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **1 INTRODUCTION**

In this paper, we propose Activation-aware Weight Quantization (AWQ), a hardware-friendly low-bit weight-only quantization method for LLMs. Our method is based on the observation that _weights are not equally important_ for LLMs’ performance. There is a small fraction (0.1%-1%) of _salient_ weights; skipping the quantization of these salient weights will significantly reduce the quantization loss (Table 1). To find the salient weight channels, the insight is that we should refer to the _activation_ distribution instead of the _weight_ distribution, despite we are doing _weightonly_ quantization: weight channels corresponding to larger activation magnitudes are more salient since they process more important features. To avoid the hardware-inefficient mixed-precision implementation, we analyze the error from weight quantization and derive that _scaling up the salient channels can reduce their relative quantization error_ (Equation 2). Following the intuition, we designed a per-channel scaling method to automatically search for the optimal scaling that minimizes the quantization error under full-weight quantization. AWQ does not rely on any backpropagation or reconstruction, so it can well preserve LLMs’ generalization ability on various domains and modalities without overfitting to the calibration set.

## [lin_2023_awq::s02::c03]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **1 INTRODUCTION**

To implement AWQ, we designed TinyChat, an efficient inference framework to convert theoretical memory savings from 4-bit LLM to measured speedup. Our framework significantly speeds up linear layers through on-the-fly dequantization. We also take advantage of efficient 4-bit weight packing and kernel fusion to minimize the inference overhead ( _e.g_ ., intermediate DRAM access and kernel launch overhead), such that we can better realize the speed up from quantizing the weights to 4-bit, despite the computer is byte-aligned.

Experiments show that AWQ outperforms existing work on various tasks for different model families ( _e.g_ ., LLaMA (Touvron et al., 2023a), OPT (Zhang et al., 2022)) and model sizes. Thanks to better generalization, it also achieves good quantization performance for _instructiontuned_ LMs ( _e.g_ ., Vicuna) and, for the first time, _multi-modal_ LMs (OpenFlamingo (Awadalla et al., 2023)). TinyChat further translates the _∼_ 4 _×_ lower memory footprint to mea-

sured speedup. On desktop, laptop and mobile GPUs, we consistently observe a **3.2-3.3** _×_ average speedup compared to the FP16 implementation by Huggingface across a diverse spectrum of LLMs. Furthermore, it facilitates effortless deployment of the Llama-2-70B model on a single NVIDIA Jetson Orin with 64GB of memory. It also democratizes 13 billion parameter LLM at an interactive pace of 30 tokens/second on a laptop RTX 4070 GPU with only 8GB of memory. AWQ has been widely adopted by industry and open-source community: HuggingFace Transformers, NVIDIA TensorRT-LLM, Microsfot DirectML, Google Vertex AI, Intel Neural Compressor, Amazon Sagemaker, AMD, FastChat, vLLM, LMDeploy, and enables Falcon180B deployable on a single H200 GPU.

## [lin_2023_awq::s03::c00]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **2 RELATED WORK**

**Model quantization methods.** Quantization reduces the bit-precision of deep learning models (Han et al., 2016; Jacob et al., 2018; Nagel et al., 2019; Wang et al., 2019; Nagel et al., 2020; Lin et al., 2020), which helps to reduce the model size and accelerate inference. Quantization techniques generally fall into two categories: quantization-aware training (QAT, which relies on backpropagation to update the quantized weights) (Bengio et al., 2013; Gholami et al., 2021; Nagel et al., 2021; Choi et al., 2018) and post-training quantization (Jacob et al., 2018; Nagel et al., 2019; 2020) (PTQ, usually training-free). The QAT methods cannot easily scale up to large models like LLMs. Therefore, people usually use PTQ methods to quantize LLMs.

## [lin_2023_awq::s03::c01]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **2 RELATED WORK**

**Quantization of LLMs.** People study two settings for LLM quantization: (1) W8A8 quantization, where both activation and weights are quantized to INT8 (Dettmers et al., 2022; Xiao et al., 2022; Yao et al., 2022; Wei et al., 2022a; 2023); (2) Low-bit weight-only quantization ( _e.g_ ., W4A16), where only weights are quantized into low-bit integers (Frantar et al., 2022; Dettmers & Zettlemoyer, 2022; Sheng et al., 2023; Park et al., 2022). We focus on the second setting in this work since it not only reduces the hardware barrier (requiring a smaller memory size) but also speeds up the token generation (remedies memory-bound workload). Apart from the vanilla round-to-nearest baseline (RTN), GPTQ (Frantar et al., 2022) is the closest to our work. However, the reconstruction process of GPTQ leads to an over-fitting issue to the calibration set and may not preserve the generalist abilities of LLMs for other modalities and domains. It also requires a reordering trick to work for some models ( _e.g_ ., LLaMA-7B (Touvron et al., 2023a) and OPT66B (Zhang et al., 2022)). Apart from quantiztion methods designed for general-purporse hardware, SpAtten (Wang et al., 2020) designs a progressive approach to gradually increase the number of bits used in softmax calculation.

**System support for low-bit quantized LLMs.** Low-bit quantized LLMs have been a popular setting to reduce in-

**AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration**

## [lin_2023_awq::s03::c02]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **2 RELATED WORK**

<!-- Start of picture text -->
bad hardware efficiency<br>W FP16 Q( W )INT3 Q( W )MixPrec Q( W )INT3<br>+1.2 −0.2 −2.4 −3.4 +1 +0 −2 −3 +1 +0 −2 −3<br>−2.5 −3.5 +1.9 +1.4 −3 −4 +2 +1 determine the salient  −2.5 −3.5 +1.9 +1.4 FP16  scale before quantize<br>channel<br>−0.9 +1.6 −2.5 −1.9 −1 +2 −3 −2 weights by   −1 +2 −3 −2 α<br>−3.5 +1.5 +0.5 −0.1 Q −4 +2 +1 +0 activation −4 +2 +1 +0<br>+1.8 −1.6 −3.2 −3.4 +2 −2 −3 −3 +2 −2 −3 −3 average mag.<br>+2.4 −3.5 −2.8 −3.9 +2 −4 −3 −4 +2 −4 −3 −4<br>+0.1 −3.8 +2.4 +3.4 +0 −4 +2 +3 X * +0 −4 +2 +3 X *<br>+0.9 +3.3 −1.9 −2.3 +1 +3 −2 −2 +1 +3 −2 −2<br>(a) RTN quantization ( PPL 43.2 ) (b) Keep 1% salient weights in FP16 ( PPL 13.0 ) (c) Scale the weights before quantization ( PPL 13.0 )<br><!-- End of picture text -->

**Figure 2.** We observe that we can find 1% of the salient weights in LLMs based on the _activation distribution_ (middle). Keeping the salient weights in FP16 can significantly improve the quantized performance (PPL from 43.2 (left) to 13.0 (middle)), but the mixed-precision format is not hardware-efficient. We follow the activation-awareness principle and propose AWQ (right). AWQ performs per-channel scaling to protect the salient weights and reduce quantization error. We measure the perplexity of OPT-6.7B under INT3-g128 quantization.

## [lin_2023_awq::s03::c03]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **2 RELATED WORK**

ference costs. There are some system supports to achieve a practical speed-up. GPTQ (Frantar et al., 2022) provides INT3 kernels for OPT models and GPTQ-for-LLaMA extends kernel support for INT4 reordered quantization with the help of Triton (Tillet et al., 2019). FlexGen (Sheng et al., 2023), llama.cpp<sup>*</sup> and exllama<sup>†</sup> perform group-wise INT4 quantization to reduce I/O costs and offloading. FasterTransformer implements FP16 _×_ INT4 GEMM for weightonly per-tensor quantization but does not support group quantization. LUT-GEMM (Park et al., 2022) performs bitwise computation on GPU CUDA cores with the help of lookup tables. Our concurrent work, MLC-LLM (MLCTeam, 2023) offers strong results on multiple edge CPU and GPU platforms thanks to the powerful TVM (Chen et al., 2018; Feng et al., 2023) backend.

## [lin_2023_awq::s04::c00]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **3 AWQ: ACTIVATION-AWARE WEIGHT QUANTIZATION**

_Quantization_ maps a floating-point number into lower-bit integers. It is an effective method to reduce the model size and inference costs of LLMs (Dettmers et al., 2022; Frantar et al., 2022; Yao et al., 2022; Xiao et al., 2022). In this section, we first propose a weight-only quantization method to improve accuracy _without training/regression_ by protecting more “important” weights. And then develop a data-driven method to search for the optimal scaling that reduces quantization errors (Figure 2).

## [lin_2023_awq::s05::c00]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **3 AWQ: ACTIVATION-AWARE WEIGHT QUANTIZATION** > **3.1 Improving LLM Quantization by Preserving 1% Salient Weights**

We observe that the weights of LLMs are _not equally important_ : there is a small fraction of _salient_ weights that are much more important for LLMs’ performance compared to others. Skipping the quantization of these salient weights can help bridge the performance degradation due

> *https://github.com/ggerganov/llama.cpp

> †https://github.com/turboderp/exllama

to the quantization loss _without_ any training or regression (Figure 2(b)). To verify the idea, we benchmark the performance of quantized LLMs when skipping part of the weight channels in Table 1. We measured the performance of INT3 quantized models while keeping some ratios of weight channels in FP16. A widely used method to determine the importance of weights is to look at its magnitude or _L_ 2-norm (Han et al., 2015; Frankle & Carbin, 2018). But we find skipping the weight channels with large norm ( _i.e_ ., FP16% (based on W)) does not significantly improve the quantized performance, leading to a similar marginal improvement as random selection. Interestingly, selecting weights based on _activation magnitude_ can significantly improve the performance despite keeping only 0.1%-1% of channels in FP16. We hypothesize that the input features with larger magnitudes are generally more important. Keeping the corresponding weights in FP16 can preserve those features, which contributes to better model performance.

**Limitations:** Despite keeping 0.1% of weights in FP16 can improve the quantized performance without a noticeable increase in model size (measured in total bits), such a mixedprecision data type will make the system implementation difficult. We need to come up with a method to protect the important weights without actually keeping them as FP16.

## [lin_2023_awq::s06::c00]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **3 AWQ: ACTIVATION-AWARE WEIGHT QUANTIZATION** > **3.2 Protecting Salient Weights by Activation-aware Scaling**

We propose an alternative method to reduce the quantization error of the salient weight by _per-channel scaling_ , which does not suffer from the hardware inefficiency issue.

## [lin_2023_awq::s07::c00]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **3 AWQ: ACTIVATION-AWARE WEIGHT QUANTIZATION** > **Analyzing the quantization error.**

We start by analyzing the error from weight-only quantization. Consider a group/block of weight **w** ; the linear operation can be written as _y_ = **wx** , and the quantized counterpart is _y_ = _Q_ ( **w** ) **x** . Specifically, the quantization

**AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration**

|**PPL**_↓_|FP16|RTN|FP16%|(based|on act.)|FP16%|(based|on W)|FP16|% (rand|om)|
|---|---|---|---|---|---|---|---|---|---|---|---|
|||(w3-g128)|0.1%|1%|3%|0.1%|1%|3%|0.1%|1%|3%|
|OPT-1.3B|14.62|119.00|25.03|16.91|16.68|108.71|98.55|98.08|119.76|109.38|61.49|
|OPT-6.7B|10.86|23.54|11.58|11.39|11.36|23.41|22.37|22.45|23.54|24.23|24.22|
|OPT-13B|10.13|46.04|10.51|10.43|10.42|46.07|48.96|54.49|44.87|42.00|39.71|

**Table 1.** Keeping a small fraction of weights (0.1%-1%) in FP16 significantly improves the performance of the quantized models over round-to-nearest (RTN). It is only effective when we select the important weights in FP16 by looking at _activation_ distribution instead of _weight_ distribution. We highlight results with a decent perplexity in green. We used INT3 quantization with a group size of 128 and measured the WikiText perplexity ( _↓_ ).

|**OPT-6.7B**<br>_̸_|_s_= 1|_s_= 1_._25|_s_= 1_._5 _s_= 2|_s_= 4|
|---|---|---|---|---|
|proportion of∆<br>_′̸_ = ∆<br>|0%|2.8%|4.4%<br>8.2%|21.2%|
|average∆<br>_′/_∆<br>|1|1.005|1.013<br>1.038|1.213|
|average <sup>∆</sup><br>_′_<br>∆<sup>_·_</sup> <sup>1</sup><br>_s_|1|0.804|0.676<br>0.519|**0.303**|
|Wiki-2 PPL|23.54|12.87|12.48<br>**11.92**|12.36|

## [lin_2023_awq::s07::c01]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **3 AWQ: ACTIVATION-AWARE WEIGHT QUANTIZATION** > **Analyzing the quantization error.**

**Table 2.** Statistics when multiplying the 1% salient channels by _s >_ 1. Scaling up the salient channels significantly improves the perplexity (23.54 to 11.92). As _s_ goes larger, the percentage of changed ∆ increases, and the error reduction rate for salient channels also increases. However, the best perplexity is achieved at _s_ = 2, since further increasing _s_ will increase the quantization error for _non-salient_ channels.

|**OPT (PPL**_↓_)|1.3B|2.7B|6.7B|13B|30B|
|---|---|---|---|---|---|
|FP16|14.62|12.47|10.86|10.13|9.56|
|RTN|119.47|298.00|23.54|46.04|18.80|
|1% FP16|16.91|13.69|**11.39**|**10.43**|9.85|
|_s_= 2|18.63|14.94|11.92|10.80|10.32|
|AWQ|**16.32**|**13.58**|**11.39**|10.56|**9.77**|

**Table 3.** AWQ protects salient weights and reduces quantization error by using a scaling-based method. It consistently outperforms Round-to-nearest quantization (RTN) and achieves comparable performance as mixed-precision (1% FP16) while being more hardware-friendly. We use 3-bit quantization with group size 128.

## [lin_2023_awq::s08::c00]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **3 AWQ: ACTIVATION-AWARE WEIGHT QUANTIZATION** > function is defined as:

<!-- Start of picture text -->
Q ( w ) = ∆ ·  Round( w ∆= max( | w | ) , (1)<br>∆ ) , 2 N − 1<br><!-- End of picture text -->

where _N_ is the number of quantization bits, and ∆ is the quantization scaler determined by the absolute maximum value. Now consider a weight element _w ∈_ **w** , if we multiply _w_ with _s >_ 1 and the inversely scale _x_ , we will have _Q_ ( _w · s_ )( _x/s_ ), which is:

<!-- Start of picture text -->
Q ( w · s )  · x ′ ·  Round( ws′ )  · x · 1 (2)<br>s = ∆ ∆ s ,<br><!-- End of picture text -->

where ∆ _′_ is the new quantization scaler after applying _s_ . We empirically find that: (1) The expected error from Round( _·_ ) (denoted as RoundErr( _·_ )) does not change: since the round function maps a floating-point number to an integer, the error is roughly uniformly distributed from [0,0.5], resulting in an average error of 0 _._ 25; i.e., RoundErr( _·_ ) _∼_ 0 _._ 25. (2) Scaling up a single element _w_ usually does not change the maximum value from the group **w** . Therefore we have ∆ _′ ≈_ ∆; (3) As ∆ and _x_ are represented in FP16, they have no quantization error. Consequently, the quantization error from equation 1 and 2 can be expressed as

<!-- Start of picture text -->
Err( Q ( w ) x ) = ∆ ·  RoundErr( w<br>∆ )  · x<br>(3)<br>Err( Q ( w · s )( x ′ ·  RoundErr( ws′ )  · x · 1<br>s )) = ∆ ∆ s<br><!-- End of picture text -->

The ratio of the new error to the original error is<sup><u>∆</u></sup> ∆ _′_<sup>_·_</sup><sup><u>1</u></sup> _s_<sup>.</sup> Given ∆ _′ ≈_ ∆ and _s >_ 1, the relative error is smaller for the salient weight _w_ .

## [lin_2023_awq::s08::c01]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **3 AWQ: ACTIVATION-AWARE WEIGHT QUANTIZATION** > function is defined as:

To verify the idea, we multiply the 1% salient channels with _s >_ 1 for the OPT-6.7B model, and measure the change in ∆ for each group in Table 2. We find that scaling up the salient channels is quite effective: the perplexity improves from 23.54 for _s_ = 1 (simply RTN) to 11.92 for _s_ = 2. As _s_ goes larger, the percentage of changed ∆ generally gets larger, but the percentage is still quite small for _s <_ 2 (less than 5%); the relative error for the salient channels continues to go smaller as _s_ increases. Nonetheless, the best PPL actually appears at _s_ = 2. This is because if we use a very large _s_ , it will increase the relative error for the _nonsalient_ channels when ∆ increases (the error of non-salient channels will be amplified by<sup><u>∆</u></sup> ∆ _′_<sup>,andtheratioislarger</sup> than 1 for 21.2% of the channels under _s_ = 4), which can damage the model’s overall accuracy. Therefore, we need to also consider the error from non-salient channels when protecting salient ones.

**Searching to scale.** To consider both salient and nonsalient weights, we choose to automatically search for an optimal (per input channel) scaling factor that minimizes the output difference after quantization for a certain layer.

**AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration**

## [lin_2023_awq::s08::c02]
Paper: AWQ: Activation-Aware Weight Quantization for LLM Compression and Acceleration (2023) | Section: **3 AWQ: ACTIVATION-AWARE WEIGHT QUANTIZATION** > function is defined as:

<!-- Start of picture text -->
180 Generation Stage:  10 3 Weight Activation<br>10 ms 144108 4TFLOPS Arith. Inten. (W4A16= 4,  ) Arith. Inten. >= 16 Context stage:   5 1010 2 134 79x 271 1700x<br>Context (200 tokens) 72<br>Generation (20 tokens) 36 Arith. Inten. = 1Generation Stage: , 1TFLOPS (W16A16) 1 1.7<br>0 10 -1 0.2<br>310 ms 0 75 150 225 300<br>Arithmetic Intensity (FLOPs/Byte) 10 -2 Attention FFN<br>(a) Generation stage is slower (b) Generation stage is bounded by memory bandwidth (c) Weight loading is more expensive<br>Peak TFLOPS<br>Memory footprint (MB)<br><!-- End of picture text -->

**Figure 3.** Bottleneck analysis for Llama-2-7B on NVIDIA RTX 4090. **Left** : In on-device LLM applications, generation stage is much slower than the context stage. **Middle** : The generation stage is memory bound and has low arithmetic intensity. W4A16 quantization can effectively improve the arithmetic intensity by 4 _×_ . **Right** : The amount of weight access is orders of magnitude larger than the amount of activation access. Thus, weight-only quantization is more effective for on-device LLMs.

Formally, we want to optimize the following objective:

<!-- Start of picture text -->
s ∗ = arg min L ( s )<br>s (4)<br>L ( s ) =  ∥Q ( W  ·  diag( s ))(diag( s ) − 1 ·  X )  − WX ∥<br><!-- End of picture text -->

## [shah_2024_flashattention3::s00::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: Abstract & Introduction

FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision Jay Shah<sup>∗1</sup> , Ganesh Bikshandi<sup>∗1</sup> , Ying Zhang2, Vijay Thakkar3 _,_ 4, Pradeep Ramani3, and Tri Dao5 _,_ 6 1Colfax Research 2Meta 3NVIDIA 4Georgia Tech 5Princeton University 6Together AI `{jayhshah,ganesh}@colfax-intl.com` , `yingz@meta.com` , `{vithakkar,prraman}@nvidia.com` , `tri@tridao.me`

July 16, 2024

## [shah_2024_flashattention3::s01::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. FlashAttention elaborated an approach to speed up attention on GPUs through minimizing memory reads/writes. However, it has yet to take advantage of new capabilities present in recent hardware, with FlashAttention-2 achieving only 35% utilization on the H100 GPU. We develop three main techniques to speed up attention on Hopper GPUs: exploiting asynchrony of the Tensor Cores and TMA to (1) overlap overall computation and data movement via warp-specialization and (2) interleave block-wise matmul and softmax operations, and (3) block quantization and incoherent processing that leverages hardware support for FP8 low-precision. We demonstrate that our method, FlashAttention-3, achieves speedup on H100 GPUs by 1.5-2.0× with FP16 reaching up to 740 TFLOPs/s (75% utilization), and with FP8 reaching close to 1.2 PFLOPs/s. We validate that FP8 FlashAttention-3 achieves 2.6× lower numerical error than a baseline FP8 attention.

## [shah_2024_flashattention3::s02::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **1 Introduction**

For the Transformer architecture [59], the attention mechanism constitutes the primary computational bottleneck, since computing the self-attention scores of queries and keys has quadratic scaling in the sequence length. Scaling attention to longer context will unlock new capabilities (modeling and reasoning over multiple long documents [24, 43, 50] and files in large codebases [30, 48]), new modalities (high-resolution images [11], audio [23], video [25]), and new applications (user interaction with long history [53], agent workflow with long horizon [62]). This has generated significant interest in making attention faster in the long-context regime, including by approximation [14, 27, 56] and software optimization ([17, 29, 45]), or even alternative architectures [22, 42, 55].

## [shah_2024_flashattention3::s02::c01]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **1 Introduction**

In this work, we build on the work of Dao et al. [17] on developing exact-attention algorithms that integrate knowledge of the GPU’s execution model and hardware characteristics into their high-level design. In [17], Dao et al. introduced FlashAttention, a novel tiling strategy for parallelizing attention that eliminates intermediate reads/writes to slow global memory through fusing all of the attention operations into a single GPU kernel. Dao [15] restructured the algorithm as FlashAttention-2 to also parallelize over the sequence length dimension and perform the inner loop of the forward pass over blocks of the key and value matrices, thus improving the occupancy and distribution of work on the GPU. However, we observe that FlashAttention-2 nonetheless achieves poor utilization on newer GPUs relative to optimized matrix-multiplication (GEMM) kernels, such as 35% vs. 80-90% on the Hopper H100 GPU. Partially, this may be attributed to implementation-level differences, such as not using Hopper-specific instructions in place of Ampere ones when targeting the Tensor Cores. Several work such as ThunkerKitten [52] and cuDNN 9 [39] has shown that with Hopper-specific instructions and tile-based abstractions, one can speedup attention computation and simplify the implementation.

> ∗Equal contribution

1

## [shah_2024_flashattention3::s02::c02]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **1 Introduction**

More fundamentally, FlashAttention-2’s algorithm adheres to a simplified synchronous model and makes no explicit use of asynchrony and low-precision in its design. Asynchrony is a result of hardware specialization to accelerate the most important operations in a ML workload: specific hardware units performing matrix multiplication (Tensor Cores) or memory loading (Tensor Memory Accelerator – TMA), separate from the rest of the CUDA cores performing logic, integer, and floating point computation. Low precision such as FP8 in Hopper and FP4 in Blackwell, continuing the trend of FP16 (Pascal in 2017) and BF16 (Ampere in 2020), is a proven technique to get double or quadruple throughput for the same power and chip area. We review the capabilities afforded by Hopper in these directions in §2.2. The technical challenge is to redesign FlashAttention-2 to make use of these hardware features: asynchrony requires overlapping computation between matmul and softmax even though one depends on the output of the other, and low-precision requires care to minimize quantization error, especially in the case of outlier features in LLMs [20, 54].

To this end, we propose FlashAttention-3, which contributes and synthesizes three new ideas to further improve performance on newer GPU architectures:<sup>1</sup>

1. **Producer-Consumer asynchrony:** We define a warp-specialized software pipelining scheme that exploits the asynchronous execution of data movement and Tensor Cores by splitting producers and consumers of data into separate warps, thereby extending the algorithm’s ability to hide memory and instruction issue latencies.

## [shah_2024_flashattention3::s02::c03]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **1 Introduction**

2. **Hiding softmax under asynchronous block-wise GEMMs:** We overlap the comparatively low-throughput non-GEMM operations involved in softmax, such as floating point multiply-add and exponential, with the asynchronous WGMMA instructions for GEMM. As part of this, we rework the FlashAttention-2 algorithm to circumvent certain sequential dependencies between softmax and the GEMMs. For example, in the 2-stage version of our algorithm, while softmax executes on one block of the scores matrix, WGMMA executes in the asynchronous proxy to compute the next block.

3. **Hardware-accelerated low-precision GEMM:** We adapt the forward pass algorithm to allow for targeting the FP8 Tensor Cores for GEMM, nearly doubling the measured TFLOPs/s. This requires bridging the different layout conformance requirements of WGMMA in terms of how blocks of FP32 accumulator and FP8 operand matrices are assumed to be laid out in memory. We use the techniques of block quantization and incoherent processing to mitigate the loss of accuracy that results from moving to FP8 precision.

## [shah_2024_flashattention3::s02::c04]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **1 Introduction**

To validate our method empirically, we benchmark FlashAttention-3 on the H100 SXM5 GPU over a range of parameters and show that (1) FP16 achieves 1.5-2.0× speedup over FlashAttention-2 in the forward pass (reaching up to 740 TFLOPs/s) and 1.5-1.75× in the backward pass, (2) FP8 achieves close to 1.2 PFLOPs/s, and (3) for large sequence length, FP16 outperforms and FP8 is competitive<sup>2</sup> with a state-of-the-art implementation of attention from NVIDIA’s cuDNN library. We also validate that FP16 FlashAttention-3 yields the same numerical error as FlashAttention-2 and is better than the standard attention implementation as intermediate results (e.g., softmax rescaling) are kept in FP32. Moreover, FP8 FlashAttention-3 with block quantization and incoherent processing is 2.6× more accurate than standard attention with per-tensor quantization in cases with outlier features.

We open-source FlashAttention-3 with a permissive license<sup>3</sup> and plan to integrate it with PyTorch and Hugging Face libraries to benefit the largest number of researchers and developers.

## [shah_2024_flashattention3::s03::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **2 Background: Multi-Head Attention and GPU Characteristics** > **2.1 Multi-Head Attention**

Let **Q** _,_ **K** _,_ **V** ∈ R<sup>_𝑁_×</sup><sup>_𝑑_</sup> be the query, key and value input sequences associated to a single head, where _𝑁_ is the sequence length and _𝑑_ is the head dimension. Then the attention output **O** is computed as:

<!-- Start of picture text -->
S  =  𝛼 QK ⊤ ∈ R 𝑁 × 𝑁 , P  = softmax( S ) ∈ R 𝑁 × 𝑁 , O  =  PV ∈ R 𝑁 × 𝑑 ,<br><!-- End of picture text -->

> 1We describe our results in the context of NVIDIA’s Hopper architecture. However, our algorithm is operative for any GPU architecture with sufficiently robust asynchronous execution and low-precision capabilities.

> 2More precisely, for head dimension 64 FlashAttention-3 FP8 is ahead, while for head dimensions 128 and 256 it is at par for those cases without causal masking and behind with causal masking.

> 3FlashAttention-3 is available at `https://github.com/Dao-AILab/flash-attention`

2

where softmax is applied row-wise and one typically sets _𝛼_ = 1/ ~~√~~ _𝑑_ as the scaling factor. In practice, we subtract rowmax( **S** ) from **S** to prevent numerical instability with the exponential function. For multi-head attention (MHA), each head has its own set of query, key and value projections, and this computation parallelizes across multiple heads and batches to produce the full output tensor.

Now let _𝜙_ be a scalar loss function and let **d** (−) = _𝜕𝜙_ / _𝜕_ (−) be notation for the gradient. Given the output gradient **dO** ∈ R<sup>_𝑁_×</sup><sup>_𝑑_</sup> , we compute **dQ** , **dK** , and **dV** according to the chain rule as follows:

<!-- Start of picture text -->
dV  =  P ⊤ dO  ∈ R 𝑁 × 𝑑<br>dP  =  dOV ⊤ ∈ R 𝑁 × 𝑁<br>dS  = dsoftmax( dP ) ∈ R 𝑁 × 𝑁<br>dQ  =  𝛼 dSK  ∈ R 𝑁 × 𝑑<br>dK  =  𝛼 dS ⊤ Q  ∈ R 𝑁 × 𝑑 ,<br><!-- End of picture text -->

## [shah_2024_flashattention3::s03::c01]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **2 Background: Multi-Head Attention and GPU Characteristics** > **2.1 Multi-Head Attention**

Here, we have that **d** _𝑠_ = (diag( _𝑝_ ) − _𝑝𝑝_<sup>⊤</sup> ) **d** _𝑝_ for _𝑝_ = softmax( _𝑠_ ) as a function of a vector _𝑠_ , and we write dsoftmax( **dP** ) for this formula applied row-wise. Finally, this computation again parallelizes across the number of heads and batches for the backward pass of MHA.

## [shah_2024_flashattention3::s04::c00]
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

## [shah_2024_flashattention3::s04::c01]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **2 Background: Multi-Head Attention and GPU Characteristics** > **2.2 GPU hardware characteristics and execution model**

**Asynchrony and warp-specialization:** GPUs are throughput processors that rely on concurrency and asynchrony to hide memory and execution latencies. For async memory copy between GMEM and SMEM, Hopper has the Tensor Memory Accelerator (TMA) as a dedicated hardware unit [38, §7.29]. Furthermore, unlike prior architectures such as Ampere, the Tensor Core of Hopper, exposed via the warpgroup-wide WGMMA instruction [40, §9.7.14], is also asynchronous and can source its inputs directly from shared memory.

> 4Luo et al. [34] reports shared memory bandwidth of 128 bytes per clock cycle per SM, and we multiply that by 132 SMs and the boost clock of 1830 MHz.

3

Hardware support for asynchrony allows for warp-specialized kernels, where the warps of a CTA are divided into producer or consumer roles that only ever issue either data movement or computation. Generically, this improves the compiler’s ability to generate optimal instruction schedules [4]. In addition, Hopper supports the dynamic reallocation of registers between warpgroups via `setmaxnreg` [40, §9.7.17.1], so those warps doing MMAs can obtain a larger share of RMEM than those just issuing TMA (for which only a single thread is needed).

**Low-precision number formats:** Modern GPUs have specialized hardware units for accelerating low-precision computation. For example, the WGMMA instruction can target the FP8 Tensor Cores on Hopper to deliver 2x the throughput per SM when compared to FP16 or BF16.

## [shah_2024_flashattention3::s04::c02]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **2 Background: Multi-Head Attention and GPU Characteristics** > **2.2 GPU hardware characteristics and execution model**

However, correctly invoking FP8 WGMMA entails understanding the layout constraints on its operands. Given a GEMM call to multiply _𝐴_ × _𝐵_<sup>⊤</sup> for an _𝑀_ × _𝐾_ -matrix _𝐴_ and an _𝑁_ × _𝐾_ -matrix _𝐵_ , we say that the _𝐴_ or _𝐵_ operand is _mn-major_ if it is contiguous in the outer _𝑀_ or _𝑁_ dimension, and _k-major_ if is instead contiguous in the inner _𝐾_ -dimension. Then for FP16 WGMMA, both mn-major and k-major input operands are accepted for operands in SMEM, but for FP8 WGMMA, only the k-major format is supported. Moreover, in situations such as attention where one wants to fuse back-to-back GEMMs in a single kernel, clashing FP32 accumulator and FP8 operand layouts pose an obstacle to invoking dependent FP8 WGMMAs.

In the context of attention, these layout restrictions entail certain modifications to the design of an FP8 algorithm, which we describe in §3.3.

## [shah_2024_flashattention3::s05::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **2 Background: Multi-Head Attention and GPU Characteristics** > **2.3 Standard Attention and Flash Attention**

Following Dao et al. [17], we let **standard attention** denote an implementation of attention on the GPU that materializes the intermediate matrices **S** and **P** to HBM. The main idea of FlashAttention was to leverage a local version of the softmax reduction to avoid these expensive intermediate reads/writes and fuse attention into a single kernel. Local softmax corresponds to lines 18-19 of the consumer mainloop in Algorithm 1 together with the rescalings of blocks of **O** . The simple derivation that this procedure indeed computes **O** can be found in [15, §2.3.1].

## [shah_2024_flashattention3::s06::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm**

In this section, we describe the FlashAttention-3 algorithm. For simplicity, we focus on the forward pass, with the backward pass algorithm described in Appendix B.1. We first indicate how to integrate warp-specialization with a circular SMEM buffer into the base algorithm of FlashAttention-2. We then explain how to exploit asynchrony of WGMMA to define an overlapped GEMM-softmax 2-stage pipeline. Finally, we describe the modifications needed for FP8, both in terms of layout conformance and accuracy via block quantization and incoherent processing.

## [shah_2024_flashattention3::s07::c00]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

**Warp-specialization** As with FlashAttention-2, the forward pass of FlashAttention-3 is embarrassingly parallel in the batch size, number of heads, and query sequence length. Thus, it will suffice to give a CTA-level view of the algorithm, which operates on a tile **Q** _𝑖_ of the query matrix to compute the corresponding tile **O** _𝑖_ of the output. To simplify the description, we first give the warp-specialization scheme with a circular SMEM buffer that does _not_ have in addition the GEMM-softmax overlapping. Let _𝑑_ be the head dimension, _𝑁_ the sequence length, and fix a query block size _𝐵𝑟_ to divide **Q** into _𝑇𝑟_ = ⌈ _𝐵_<sup>_<u>𝑁</u>_</sup> _𝑟_<sup>⌉blocks</sup><sup>**Q**1</sup><sup>_, ..,_</sup><sup>**Q**</sup><sup>_𝑇𝑟_.</sup>

4

**Algorithm 1** FlashAttention-3 forward pass **without** intra-consumer overlapping – CTA view

**Require:** Matrices **Q** _𝑖_ ∈ R<sup>_𝐵𝑟_×</sup><sup>_𝑑_</sup> and **K** _,_ **V** ∈ R<sup>_𝑁_×</sup><sup>_𝑑_</sup> in HBM, key block size _𝐵𝑐_ with _𝑇𝑐_ = ⌈ _𝐵_<sup>_<u>𝑁</u>_</sup> _𝑐_<sup>⌉.</sup> 1: Initialize pipeline object to manage barrier synchronization with _𝑠_ -stage circular SMEM buffer.

- 2: **if** in producer warpgroup **then**

- 3: Deallocate predetermined number of registers.

- 4: Issue load **Q** _𝑖_ from HBM to shared memory.

- 5: Upon completion, commit to notify consumer of the load of **Q** _𝑖_ . 6: **for** 0 ≤ _𝑗< 𝑇𝑐_ **do** 7: Wait for the ( _𝑗_ % _𝑠_ )th stage of the buffer to be consumed. 8: Issue loads of **K** _𝑗 ,_ **V** _𝑗_ from HBM to shared memory at the ( _𝑗_ % _𝑠_ )th stage of the buffer.

- 9: Upon completion, commit to notify consumers of the loads of **K** _𝑗 ,_ **V** _𝑗_ .

## [shah_2024_flashattention3::s07::c01]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

- 10: **end for** 11: **else** 12: Reallocate predetermined number of registers as function of number of consumer warps. 13: On-chip, initialize **O** _𝑖_ = (0) ∈ R<sup>_𝐵𝑟_×</sup><sup>_𝑑_</sup> and _ℓ𝑖, 𝑚𝑖_ = (0) _,_ (−∞) ∈ R<sup>_𝐵𝑟_</sup> . 14: Wait for **Q** _𝑖_ to be loaded in shared memory. 15: **for** 0 ≤ _𝑗< 𝑇𝑐_ **do** 16: Wait for **K** _𝑗_ to be loaded in shared memory. 17: Compute **S** _𝑖_<sup>(</sup><sup>_𝑗_)</sup> = **Q** _𝑖_ **K**<sup>_𝑇_</sup> _𝑗_<sup>(SS-GEMM).Commitandwait.</sup> 18: Store _𝑚𝑖_<sup>old</sup> = _𝑚𝑖_ and compute _𝑚𝑖_ = max( _𝑚𝑖_<sup>old</sup> _,_ rowmax( **S** _𝑖_<sup>(</sup><sup>_𝑗_)</sup> )). 19: Compute **P**<sup>�</sup> _𝑖_<sup>(</sup><sup>_𝑗_)</sup> = exp( **S** _𝑖_<sup>(</sup><sup>_𝑗_)</sup> − _𝑚𝑖_ ) and _ℓ𝑖_ = exp( _𝑚𝑖_<sup>old</sup> − _𝑚𝑖_ ) _ℓ𝑖_ + rowsum( **P**<sup>�</sup> _𝑖_<sup>(</sup><sup>_𝑗_)</sup> ). 20: Wait for **V** _𝑗_ to be loaded in shared memory. 21: Compute **O** _𝑖_ = diag(exp( _𝑚𝑖_<sup>old</sup> − _𝑚𝑖_ ))<sup>−1</sup> **O** _𝑖_ + **P**<sup>�</sup> _𝑖_<sup>(</sup><sup>_𝑗_)</sup> **V** _𝑗_ (RS-GEMM). Commit and wait. 22: Release the ( _𝑗_ % _𝑠_ )th stage of the buffer for the producer.

- 23: **end for** 24: Compute **O** _𝑖_ = diag( _ℓ𝑖_ )<sup>−1</sup> **O** _𝑖_ and _𝐿𝑖_ = _𝑚𝑖_ + log( _ℓ𝑖_ ).

- 25: Write **O** _𝑖_ and _𝐿𝑖_ to HBM as the _𝑖_ th block of **O** and _𝐿_ .

26: **end if**

## [shah_2024_flashattention3::s07::c02]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

For our implementation of Algorithm 1 on Hopper, we use `setmaxnreg` for (de)allocations, TMA for loads of **Q** _𝑖_ and { **K** _𝑗 ,_ **V** _𝑗_ }0≤ _𝑗<𝑇𝑐_ , and WGMMA to execute the GEMMs in the consumer mainloop, with the SS or RS prefix indicating whether the first operand is sourced from shared memory or register file. For interpreting the execution flow of Algorithm 1, note that issuing TMA loads does not stall on the completion of other loads due to asynchrony. Moreover, in the producer mainloop, no waits will be issued for the first _𝑠_ iterations as the buffer gets filled.

**Pingpong scheduling** The asynchronous nature of WGMMA and TMA, along with warp-specialization, opens up the opportunity to overlap the softmax computation of one warpgroup with the GEMM of another warpgroup. To motivate this, notice that non-matmul operations have much lower throughput than matmul operations on modern hardware accelerators. As an example, the H100 SXM5 GPU has 989 TFLOPS of FP16 matmul but only 3.9 TFLOPS of special functions such as exponential<sup>5</sup> (necessary for softmax). For the attention forward pass in FP16 with head dimension 128, there are 512x more matmul FLOPS compared to exponential operations, but the exponential has 256x lower throughput, so exponential can take 50% of the cycle compared to matmul. The situation is even worse with FP8, where the matmul throughput doubles but the exponential throughput stays the same.

## [shah_2024_flashattention3::s07::c03]
Paper: FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (2024) | Section: **3 FlashAttention-3: Algorithm** > **3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling**

Since the exponential is performed by a separate hardware unit (the multi-function unit), ideally we’d want the exponential calculation to be scheduled when the Tensor Cores are performing the matmul. To do so, we use synchronization barriers ( `bar.sync` instructions) to force the GEMMs (GEMM1 – **PV** of one iteration, and GEMM0 – **QK**<sup>⊤</sup> of the next iteration) of warpgroup 1 to be scheduled before the GEMMs of warpgroup 2. As a result, the softmax of warpgroup 1 will be scheduled while warpgroup 2 is performing its GEMMs. Then the roles swap, with warpgroup 2 doing softmax while warpgroup 1 doing GEMMs (hence, “pingpong” scheduling). This is illustrated

> 5The CUDA programming guide specifies that 16 operations of special functions can be performed per streaming multiprocessor (SM) per clock cycle. We multiply 16 by 132 SMs and 1830 MHz clock speed to get 3.9 TFLOPS of special functions.

5

in Fig. 1. Though in practice the pingpong scheduling is not as clean as depicted in the figure, we generally find this to improve performance (e.g., from 570 TFLOPS to 620-640 TFLOPS for FP16 forward with head dimension 128 and sequence length 8192).

Figure 1: Pingpong scheduling for 2 warpgroups to overlap softmax and GEMMs: the softmax of one warpgroup should be scheduled when the GEMMs of another warpgroup are running. The same color denotes the same iteration.

**Attention variants** For multi-query attention [51] and grouped query attention [3], we follow the approach in FlashAttention-2 and adjust the tensor indexing to avoid duplicating **K** and **V** in HBM.

## [shah_2026_flashattention4::s00::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling

Ted Zadouri<sup>*1,6</sup> Markus Hoehnerbach<sup>*2</sup> Jay Shah<sup>*3</sup> Timmy Liu<sup>4</sup> Vijay Thakkar<sup>2,5</sup> Tri Dao<sup>1,6</sup> 1Princeton University 2Meta 3Colfax Research 4NVIDIA 5Georgia Tech 6Together AI

## [shah_2026_flashattention4::s01::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **Abstract**

Attention, as a core layer of the ubiquitous Transformer architecture, is the bottleneck for large language models and long-context applications. While FlashAttention-3 optimized attention for Hopper GPUs through asynchronous execution and warp specialization, it primarily targets the H100 architecture. The AI industry has rapidly transitioned to deploying Blackwellbased systems such as the B200 and GB200, which exhibit fundamentally different performance characteristics due to asymmetric hardware scaling: tensor core throughput doubles while other functional units (shared memory bandwidth, exponential units) scale more slowly or remain unchanged. We develop several techniques to address these shifting bottlenecks on Blackwell GPUs: (1) redesigned pipelines that exploit fully asynchronous MMA operations and larger tile sizes, (2) software-emulated exponential and conditional softmax rescaling that reduces non-matmul operations, and (3) leveraging tensor memory and the 2-CTA MMA mode to reduce shared memory traffic and atomic adds in the backward pass. We demonstrate that our method, FlashAttention-4, achieves up to 1.3 _×_ speedup over cuDNN 9.13 and 2.7 _×_ over Triton on B200 GPUs with BF16, reaching up to 1613 TFLOPs/s (71% utilization). Beyond algorithmic innovations, we implement FlashAttention-4 entirely in CuTe-DSL embedded in Python, achieving 20-30 _×_ faster compile times compared to traditional C++ template-based approaches while maintaining full expressivity.

## [shah_2026_flashattention4::s02::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **1 Introduction**

The Transformer architecture [27] continues to serve as the primary backbone for nearly all AI applications, from large language models [2] to vision [8] and multimodal systems. For Transformers, the attention mechanism constitutes the primary computational bottleneck, with self-attention scores computed between queries and keys exhibiting quadratic scaling in sequence length. Scaling attention to longer contexts unlocks new capabilities such as reasoning over multiple documents [10, 24], modeling entire codebases [22], and processing high-resolution videos [3, 11]. Meanwhile, accelerator hardware continues to evolve rapidly [19], with each generation delivering substantially higher peak compute throughput. However, this evolution is asymmetric: while matrix multiplication units scale aggressively, other functional units such as memory bandwidth and specialized compute units scale more slowly, creating increasingly unbalanced hardware pipelines that demand careful algorithmic co-design.

This has generated sustained interest in making attention faster through algorithmic innovations that deeply integrate knowledge of GPU hardware characteristics. Dao et al. [6] introduced FlashAttention, which eliminates intermediate reads/writes to slow global memory through

> ∗Equal contribution

1

## [shah_2026_flashattention4::s02::c01]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **1 Introduction**

novel tiling and kernel fusion. Dao [5] restructured this as FlashAttention-2 to parallelize over the sequence length dimension, improving GPU occupancy. Shah et al. [23] further adapted the algorithm for Hopper GPUs as FlashAttention-3, exploiting asynchronous execution through warp specialization and incorporating FP8 support. Recent work has also explored low-precision attention: SageAttention [13] achieves speedups through INT8 quantization, SageAttention2 [12] extends this with INT4/FP8 quantization, and SageAttention3 [14] demonstrates FP4 quantization on Blackwell consumer GPUs. However, these approaches primarily target consumer GPUs, while most AI compute is deployed on datacenter GPUs. Meanwhile, FlashAttention-3 primarily targets the NVIDIA Hopper H100 architecture, while the AI industry has rapidly transitioned to deploying Blackwell-based datacenter systems [19] such as the B200 and GB200, which represent a new generation of GPUs with fundamentally different performance characteristics.

## [shah_2026_flashattention4::s02::c02]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **1 Introduction**

A critical trend in accelerator evolution is the asymmetric scaling of hardware units. Although Blackwell B200 doubles the tensor core throughput compared to Hopper H100 (2.25 PFLOPS vs. 1 PFLOPS for FP16/BF16), other functional units (shared memory bandwidth, exponential units, and integer/floating point ALUs) scale more slowly or remain unchanged. As a result, non-MMA resources emerge as bottlenecks. Our roofline analysis (Sections 3.1 and 3.2) reveals that for typical attention workloads on Blackwell, surprisingly, shared memory traffic and exponential operations now dominate execution time, exceeding MMA compute by 25-60%. Additionally, Blackwell introduces new architectural features: 256 KB of tensor memory (TMEM) per SM for storing intermediate tensor core results, 128 _×_ 128 MMA tiles (double the area of Hopper’s 64 _×_ 128), and fully asynchronous tensor core operations that write directly to TMEM. Simply porting existing attention algorithms to this new hardware either leaves significant performance on the table or is impossible due to lack of forward compatibility for Hopper MMA instructions.

To this end, we propose FlashAttention-4, which co-designs the algorithm and kernel implementation to address the shifting bottlenecks in modern GPU architectures. Rather than treating hardware as a uniform compute resource, we explicitly identify and mitigate bottlenecks in non-matmul units through algorithmic innovations:

1. **Redesigned pipeline for maximum overlap:** We develop new software pipelines for both forward and backward passes that exploit Blackwell’s fully asynchronous MMA operations and larger tile sizes to maximize overlap between tensor cores, softmax computation, and memory operations.

## [shah_2026_flashattention4::s02::c03]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **1 Introduction**

2. **Exponential unit bottleneck mitigation:** For the forward pass, we implement softwareemulated exponential functions using polynomial approximation on FMA units, increasing exponential throughput. We also introduce conditional softmax rescaling that skips unnecessary rescaling operations.

3. **Shared memory traffic reduction:** For the backward pass, we leverage tensor memory to store more intermediate results, reducing shared memory traffic. We also leverage Blackwell’s 2-CTA MMA mode, so each CTA stages and loads half of operand B to further reduce shared memory traffic, which we exploit to restructure the dQ step to halve the number of atomic reductions. We also implement a deterministic execution mode with minimal performance overhead, enabling reproducible training for reinforcement learning applications.

4. **Improved scheduling and resource allocation:** We develop new CTA scheduling strategies and register allocation schemes tailored to Blackwell’s resource constraints and larger tile sizes. Beyond algorithmic innovations, we implement FlashAttention-4 entirely in CuTe-DSL

embedded in Python, achieving 20-30 _×_ faster compile times compared to traditional C++ templatebased approaches while maintaining full expressivity. This framework significantly improves developer

2

productivity and lowers the barrier to entry, enabling researchers to rapidly prototype and deploy new attention variants without deep expertise in C++ template metaprogramming.

## [shah_2026_flashattention4::s02::c04]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **1 Introduction**

To empirically validate our method, we benchmark FlashAttention-4 on the B200 GPU and show that (1) BF16 achieves up to 1.3 _×_ speedup over cuDNN and 2.7 _×_ over the Triton implementation, (2) we achieve near-peak utilization on the shifted bottleneck resources, reaching up to _∼_ 1600 TFLOPS (71% theoretical max), and (3) for large sequence lengths, FlashAttention-4 outperforms alternative attention implementations.

We open source FlashAttention-4 with a permissive license and are working to integrate it with popular libraries to benefit the largest number of researchers and developers. The code is available at `https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute`

## [shah_2026_flashattention4::s03::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **2 Background** > **2.1 Multi-Head Attention**

Let **Q** _,_ **K** _,_ **V** _∈_ R<sup>_N×d_</sup> be the query, key and value input sequences associated to a single head, where _N_ is the sequence length and _d_ is the head dimension. The attention output **O** _∈_ R<sup>_N×d_</sup> is computed as:

<!-- Start of picture text -->
S  =  α QK ⊤ ∈ R N ×N ,<br>P  = softmax( S )  ∈ R N ×N ,<br>O  =  PV  ∈ R N ×d ,<br><!-- End of picture text -->

where softmax is applied row-wise and _α_ = 1 _/_ _~~√~~ d_ is the scaling factor. In practice, we subtract rowmax( **S** ) from **S** for numerical stability. For multi-head attention (MHA), each head has its own set of projections, and this computation parallelizes across multiple heads and batches.

Given output grad **dO** _∈_ R<sup>_N×d_</sup> , the backward computes:

<!-- Start of picture text -->
dV  =  P ⊤ dO , dP  =  dOV ⊤ ,<br>dS  = dsoftmax( dP ) ,<br>dQ  =  α dSK , dK  =  α dS ⊤ Q ,<br><!-- End of picture text -->

where dsoftmax( **dP** ) denotes row-wise softmax gradient **d** _s_ = (diag( _p_ ) _− pp_<sup>_⊤_</sup> ) **d** _p_ for _p_ = softmax( _s_ ).

## [shah_2026_flashattention4::s04::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **2 Background** > **2.2 GPU Hardware Characteristics and Execution Model**

We describe the aspects of the GPU’s execution model relevant for FlashAttention-4, with a focus on the NVIDIA Blackwell architecture (B200 & GB200). We highlight key differences from the prior Hopper architecture that motivate the optimizations in FlashAttention-4.

**Memory hierarchy:** The GPU’s memories are organized as a hierarchy of data locales, with capacity inversely related to bandwidth. Global memory (GMEM), also known as HBM, is the off-chip DRAM that is accessible to all streaming multiprocessors (SMs). Data from GMEM are transparently cached in an on-chip L2 cache. Next, each SM contains a small, programmer-managed, highly banked cache called shared memory (SMEM) on the chip. Lastly, there is the register file within each SM.

Blackwell introduces a new memory level called _tensor memory_ (TMEM), a 256 KB on-chip memory per SM specifically designed for storing intermediate results of tensor core operations. Unlike shared memory, TMEM is warp-synchronous and tightly coupled with the tensor cores, enabling the matrix multiply-accumulate (MMA) units to write outputs directly to TMEM without consuming registers. This alleviates the extreme register pressure that plagued Hopper kernels and

3

enables larger tile sizes. TMEM is allocated in 32-column (16 KB) granules and requires explicit programmer management for allocation, deallocation, and data movement.

## [shah_2026_flashattention4::s04::c01]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **2 Background** > **2.2 GPU Hardware Characteristics and Execution Model**

**Thread hierarchy:** The GPU’s programming model is organized around logical groupings of execution units called threads. From the finest to the coarsest level, the thread hierarchy is comprised of threads, warps (32 threads), warpgroups (4 contiguous warps), threadblocks (i.e. cooperative thread arrays or CTAs), threadblock clusters, and grids. Threads in the same CTA are co-scheduled on the same SM, and CTAs in the same cluster are co-scheduled on the same GPC. SMEM is directly addressable by all threads within a CTA, whereas each thread has at most 256 registers (RMEM) private to itself.

**Tensor cores and increased asynchrony:** Blackwell features fifth-generation tensor cores that operate on tiles significantly larger than in previous architectures. Each MMA tensor core instruction processes 128 _× N_ tiles (typically _N_ = 128 or 256), compared to 64 _× N_ on Hopper. Crucially, Blackwell MMAs write their output directly to TMEM asynchronously, whereas Hopper MMAs write to registers. This full asynchrony enables better overlap between computation and other operations, as the MMA units no longer block on register writeback.

Hardware support for asynchrony allows for warp-specialized kernels, where the warps of a CTA are divided into producer or consumer roles that only ever issue data movement or computation [1].

## [shah_2026_flashattention4::s04::c02]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **2 Background** > **2.2 GPU Hardware Characteristics and Execution Model**

**2-CTA tensor core:** Blackwell supports a 2-CTA tensor core MMA mode in which a CTA pair within the same thread block cluster cooperatively executes a single MMA, allowing the operation to read and write tensor memory from both CTAs. One thread in the pair initiates the MMA, but the peer CTA must be launched and remain active while the operation is in flight. Compared to single CTA MMAs that limit the dimension M to 128, the paired mode supports M = 128 or 256 by partitioning the A tile and the accumulator across the pair in dimension M and partitioning the B tile across the two CTAs in dimension N so that each CTA stages only half of B in its own shared memory while the hardware consumes the combined B tile during the multiply. This reduces redundant shared memory capacity and bandwidth, but since these operations touch tensor memory across the CTA pair, kernels must launch CTAs in fixed pairs and use a consistent 2-CTA mode for tensor memory and tensor core operations throughout the kernel.

**Shifting bottlenecks:** A key trend reflected in Blackwell is that tensor core throughput scales faster than other functional units. Blackwell doubles the FP16/BF16 tensor core throughput compared to Hopper (2.25 PFLOPS [19] vs 1 PFLOPS [17] per GPU), but shared memory bandwidth and exponential unit throughput remain unchanged or scale more slowly. This imbalance shifts the performance bottleneck away from matrix multiplication toward shared memory traffic and non-matmul operations like softmax. As our roofline analysis in Sections 3.1 and 3.2 shows, this requires careful kernel design to maximize overlap between MMA operations and these bottleneck resources.

The throughput of several hardware components on B200 (and GB200) is listed below.

## [shah_2026_flashattention4::s04::c03]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **2 Background** > **2.2 GPU Hardware Characteristics and Execution Model**

1. Tensor cores: The BF16 MMA has a throughput of 8192 ops / clock / SM, doubled from 4096 ops / clock / SM of Hopper. This can be derived from the theoretical maximum FLOPS: 2.25 PFLOPS / 1850 Mhz clock speed / 148 SMs = 8192 ops / clock / SM.

2. Exponential unit. The multifunction unit (MUFU) on B200 and GB200 can perform 16 ops / clock / SM, the same as Hopper [18]. We note that B300 and GB300 GPUs have doubled the exponential throughput to 32 ops / clock / SM, though these GPUs are not yet widely available at the time of writing.

3. SMEM: the read throughput is 128 bytes / clock / SM, the same as Hopper, as measured by microbenchmarking [15].

4

We see that the MMA throughput on Blackwell has doubled compared to Hopper, but other hardware units do not necessarily get faster at the same rate. This reflects a broader trend in accelerator design: increasing the throughput of the most important components (typically matrix multiply units) to get higher performance under similar power / silicon area constraint.

## [shah_2026_flashattention4::s05::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **3 Algorithm** > **3.1 Attention forward pass**

We first do a roofline analysis to show the bottlenecks of attention forward pass, which motivates our new pipeline design, as well as changes in the FlashAttention algorithm to increase the throughput of the exponential unit and avoid most of the softmax rescaling steps.

## [shah_2026_flashattention4::s06::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **3 Algorithm** > **3.1 Attention forward pass** > **3.1.1 Feeds and Speeds**

We provide intuition for our kernel design and optimizations by first analyzing the roofline, based on the throughput of the matmul units (tensor cores), shared memory (smem), and exponential unit. We note that this is a simplified analysis that does not consider all resources in the GPU (e.g., floating point math, register bandwidth, L2 bandwidth). Nevertheless, it can identify bottlenecks.

Let the shape of the tile along the length dimension of the sequence of **Q** and **K** be _M × N_ , and let the head dimension be _d_ . We analyze the compute and memory traffic requirements to identify the performance bottleneck.

**MMA compute.** The forward pass performs two matrix multiply-accumulate (MMA) operations per iteration: **QK**<sup>_⊤_</sup> (computing _M × N_ output from _M × d_ and _d × N_ inputs) and **PV** (computing _M × d_ output from _M × N_ and _N × d_ inputs). Each MMA requires 2 _MNd_ floating-point operations. With a tensor core throughput of 8192 FLOPs per cycle, the total compute time is

<!-- Start of picture text -->
T MMA = 4 MNd cycles . (1)<br>8192<br><!-- End of picture text -->

**Shared memory traffic.** Of the two MMAs, one is shared-shared (SS) where both operands are read from shared memory ( **QK**<sup>_⊤_</sup> ), while the other is tensor-shared (TS) where operand _A_ is read from tensor memory and operand _B_ from shared memory ( **PV** ). Since each MMA instruction operates on tiles of size 128 _×_ 128, computing an _M × N_ output requires _⌈M/_ 128 _⌉× ⌈N/_ 128 _⌉_ MMA instructions. Crucially, when multiple MMA instructions are needed, the shared memory operands are read multiple times.

## [shah_2026_flashattention4::s06::c01]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **3 Algorithm** > **3.1 Attention forward pass** > **3.1.1 Feeds and Speeds**

For **QK**<sup>_⊤_</sup> (SS), computing the _M × N_ output requires _⌈M/_ 128 _⌉× ⌈N/_ 128 _⌉_ MMA instructions, each reading a 128 _× d_ chunk of **Q** and a _d ×_ 128 chunk of **K**<sup>_⊤_</sup> from shared memory. The total shared memory reads are _⌈M/_ 128 _⌉× ⌈N/_ 128 _⌉×_ (128 _d_ + 128 _d_ ) = _⌈M/_ 128 _⌉⌈N/_ 128 _⌉×_ 256 _d_ elements. For **PV** (TS), computing the _M × d_ output requires _⌈M/_ 128 _⌉× ⌈d/_ 128 _⌉_ MMA instructions, each reading a _N ×_ 128 chunk of **V** from shared memory, totaling _⌈M/_ 128 _⌉× ⌈d/_ 128 _⌉×_ 128 _N_ elements. At 2 bytes per element (bf16) and 128 bytes per cycle bandwidth, the shared memory ( _T_ smem) read time is

<!-- Start of picture text -->
= 2 128 M 128 N 256 d  + 2 128 M 128 d 128 N = 3 8192 MNd cycles (2)<br>� �� � � �� �<br><!-- End of picture text -->

(assuming _M_ , _N_ , _d_ are multiples of 128).

**Exponential unit.** The exponential unit computes elementwise operations required for the softmax computation. The forward pass requires exponential operations on _M × N_ values (corresponding to the attention matrix **S** ). With a throughput of 16 operations per cycle, the exponential unit requires

<!-- Start of picture text -->
T exp = MN cycles . (3)<br>16<br><!-- End of picture text -->

Table 1 summarizes the analysis for two typical tile configurations. For _M_ = _N_ = _d_ = 128, the resources are well-balanced, with shared memory (768 cycles) being slightly lower than both MMA

5

Figure 1: FlashAttention-4 forward pipeline. The superscript<sup>_H_</sup> denotes the matrices corresponding to the ”high” Q tile, and superscript<sup>_L_</sup> denotes matrices corresponding to the ”low” Q tile. Each Q tile corresponds to 128 query tokens.

## [shah_2026_flashattention4::s06::c02]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **3 Algorithm** > **3.1 Attention forward pass** > **3.1.1 Feeds and Speeds**

|Resource|128<sup>3</sup>|256_×_128<sup>2</sup>|
|---|---|---|
|MMA compute|**1024**|**2048**|
|Shared memory|768|1536|
|Exponential unit|**1024**|**2048**|

Table 1: Roofline analysis (cycles) for the attention forward pass. For both tile sizes, MMA compute and exponential unit are the primary bottlenecks.

compute and exponential unit (both 1024 cycles). For the larger tile size _M_ = 256 _, N_ = _d_ = 128, the shared memory traffic increases to 1536 cycles due to reading MMA operands multiple times, while MMA compute and exponential unit double to 2048 cycles. This analysis motivates our kernel design to (1) use large tile sizes and maximize overlap between MMA operations and softmax computations (2) increase the throughput of exponential by using other hardware units (3) reduce the time of unnecessary non-matmul operations.

## [shah_2026_flashattention4::s07::c00]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **3 Algorithm** > **3.1 Attention forward pass** > **3.1.2 New pipeline to overlap matmul and softmax**

Since the Blackwell architecture doubled the tensor core flops again, taking care to overlap softmax and tensor core operations is even more crucial than on Hopper. We follow a ping-pong schedule similar to FA-3, where two tiles of the output are computed per thread block. While one tile’s tensor core operations are executed, the other tile computes softmax. While Hopper tensor cores hold the accumulator in registers, with four threads per row in an interleaved pattern, Blackwell tensor cores hold their accumulators in tensor memory. Additionally, a single accumulator tile on Blackwell is 128 by 128 elements large, where Hopper’s tile size was 64 by 128.

The natural way to distribute work across these tiles is then to have two warpgroups of 128

6

threads each, with each thread processing an entire row. This eliminates the need for inter-warp shuffles to reduce the row max, and for multiple statistics registers per thread. Just like with FA-3, we explicitly synchronize the two softmax warpgroups to not overlap in their critical section, which is the part of exponential computation. Each softmax warpgroup proceeds by first loading the entire row into registers, then computing the maximum, then computing the softmax (i.e., subtract the max, rescale, exponentiate, convert to input precision), and finally computing the row sum.

Another difference from FA-3 is that since we transfer **P** via tensor memory rather than register file, we can decouple the rescaling of the output to a separate “correction” warpgroup and thus take it out of the critical path.

## [shah_2026_flashattention4::s07::c01]
Paper: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling (2026) | Section: FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling > **3 Algorithm** > **3.1 Attention forward pass** > **3.1.2 New pipeline to overlap matmul and softmax**

Several tensor memory partitionings are possible to achieve this pipeline overlap. All must allocate two tiles worth of output, leaving (at head dimension 128) half the tensor memory to store **S** and **P** . That memory can store two copies of **S** or four copies of **P** (assuming the input of the FP16 or BF16 tensor core). This leaves us with roughly two partitioning options for the remaining tensor memory: one tile of **S** and two tiles of **P** , or two tiles of **S** that overlap with **P** . We choose the latter because it allows us to start our software pipeline by immediately computing two **S** tiles. It also leaves some tensor memory to communicate rescale statistics to the correction warpgroup.

One issue of the larger Blackwell tile sizes and the chosen thread assignment is that, unless we re-load from tensor memory, we must hold an entire row of 128 elements in register. Given that we use two softmax warpgroups, one correction warpgroup, and one warpgroup to drive tensor cores and TMA units, assigning sufficient registers to softmax and preventing register spills is critical. For BF16 input data types, we need to hold 128 registers for the input, and potentially 64 registers for the output (plus miscellaneous and temporary registers). To reduce register pressure, we stage out storing **P** : The first three quarters are stored once (and trigger the corresponding MMA operations), and the last quarter is stored separately.

## [zheng_2023_sglang::s00::c00]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs**

**Lianmin Zheng**<sup>2</sup><sup>_∗_</sup> **Liangsheng Yin**<sup>3</sup> **Zhiqiang Xie**<sup>1</sup> **Chuyue Sun**<sup>1</sup> **Jeff Huang**<sup>4</sup> **Cody Hao Yu**<sup>5</sup> **Shiyi Cao**<sup>2</sup> **Christos Kozyrakis**<sup>1</sup> **Ion Stoica**<sup>2</sup> **Joseph E. Gonzalez**<sup>2</sup> **Clark Barrett**<sup>1</sup> **Ying Sheng**<sup>1</sup><sup>_∗_</sup>

1 Stanford University 2 UC Berkeley 3 Shanghai Jiao Tong University 4 Texas A&M University 5 Independent Researcher

## [zheng_2023_sglang::s01::c00]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **Abstract**

Large language models (LLMs) are increasingly used for complex tasks that require multiple generation calls, advanced prompting techniques, control flow, and structured inputs/outputs. However, efficient systems are lacking for programming and executing these applications. We introduce SGLang, a system for efficient execution of complex language model programs. SGLang consists of a frontend language and a runtime. The frontend simplifies programming with primitives for generation and parallelism control. The runtime accelerates execution with novel optimizations like RadixAttention for KV cache reuse and compressed finite state machines for faster structured output decoding. Experiments show that SGLang achieves up to 6 _._ 4 _×_ higher throughput compared to state-of-the-art inference systems on various large language and multi-modal models on tasks including agent control, logical reasoning, few-shot learning benchmarks, JSON decoding, retrieval-augmented generation pipelines, and multi-turn chat. The code is publicly available at `https://github.com/sgl-project/sglang` .

## [zheng_2023_sglang::s02::c00]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **1 Introduction**

Recent increases in the capabilities of LLMs have broadened their utility, enabling them to tackle a wider range of general tasks and act as autonomous agents [35, 6, 36, 52, 46]. In such applications, LLMs engage in multi-round planning, reasoning, and interaction with external environments. This is accomplished through tool usage [41, 38], multiple input modalities [47, 2], and a wide range of prompting techniques [30], like few-shot learning [5], self-consistency [53], skeleton-of-thought [33], and tree-of-thought [56]. All of these new use cases require multiple, often dependent, LLM generation calls, showing a trend of using multi-call structures to complete complex tasks [57, 21].

The emergence of these patterns signifies a shift in our interaction with LLMs, moving from simple chatting to a more sophisticated form of programmatic usage of LLMs, which means using a program to schedule and control the generation processes of LLMs. We refer to these programs as "Language Model Programs" (LM Programs) [4, 20]. The advanced prompting techniques and agentic workflow mentioned above fall within the scope of LM programs. There are two common properties of LM programs: (1) LM programs typically contain multiple LLM calls interspersed with control flow. This is needed to complete complex tasks and improve overall quality. (2) LM programs receive structured inputs and produce structured outputs. This is needed to enable the composition of LM programs and to integrate LM programs into existing software systems.

> _∗_ Equal contribution.

Preprint. Under review.

## [zheng_2023_sglang::s02::c01]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **1 Introduction**

|**SGLang Client (Frontend)**||**SGLang Runtime (Backend)**|
|---|---|---|
|Language primitives (Sec. 2)|Interpreter|Optimizations: RadixAttention (Sec. 3),Compressed finite<br>state machines (Sec. 4), API speculative execution (Sec. 5)|

Figure 1: System architecture: An interpreter executes language primitives with optimized runtime.

Despite the widespread use of LM programs, current systems for expressing and executing them remain inefficient. We identify two primary challenges associated with the efficient use of LM programs: _First, programming LM programs is tedious and difficult due to the non-deterministic nature of LLMs._ Developing an LM program often requires extensive string manipulation, experimental tuning of prompts, brittle output parsing, handling multiple input modalities, and implementing parallelism mechanisms. This complexity significantly reduces the readability of even simple programs (Sec. 2).

## [zheng_2023_sglang::s02::c02]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **1 Introduction**

_Secondly and importantly, executing LM programs is inefficient due to redundant computation and memory usage_ . State-of-the-art inference engines (e.g., vLLM [23], TGI [16], and TensorRTLLM [34]), have been optimized to reduce latency and improve throughput without direct knowledge of the workload. This makes these systems general and robust but also results in significant inefficiencies for any given workload. A prominent example is the reuse of the Key-Value (KV) cache (Sec. 3). The KV cache consists of reusable intermediate tensors that are essential for generative inference. During typical batch executions of LM programs, numerous opportunities exist to reuse the KV cache across multiple different LLM calls that share a common prefix. However, current systems lack effective mechanisms to facilitate this reuse, resulting in unnecessary computations and wasted memory. Another example is constrained decoding for structured outputs (e.g., JSON mode), where the output of LLMs is restricted to follow specific grammatical rules defined by a regular expression (Sec. 4). Under these constraints, multiple tokens can often be decoded once. However, existing systems only decode one token at a time, leading to suboptimal decoding speeds.

To address these challenges, we present SGLang, a Structured Generation Language for LLMs. The core idea is to systematically exploit the multi-call structure in LM programs for efficient execution. As shown in Fig. 1, it has two parts: a front-end language and a back-end runtime. The front-end simplifies the programming of LM programs, and the runtime accelerates their execution. The two parts can work together for better performance but can also function independently.

## [zheng_2023_sglang::s02::c03]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **1 Introduction**

We introduce SGLang as a domain-specific language embedded in Python. It provides primitives for generation (e.g., `extend` , `gen` , `select` ) and parallelism control (e.g., `fork` , `join` ). SGLang is compatible with Python’s control flow and libraries, so users can develop advanced prompting workflows easily with native Python syntax. We provide an interpreter and a compiler for SGLang. The interpreter manages the prompt state as a stream and submits primitive operations to the stream for asynchronous execution, ensuring proper control over synchronization and intra-program parallelism. Additionally, SGLang program can be traced and compiled for more optimizations.

## [zheng_2023_sglang::s02::c04]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **1 Introduction**

On the runtime side, we propose several novel optimizations to accelerate the execution of SGLang programs. _The first technique_ , RadixAttention, enables the automatic reuse of the KV cache across multiple generation calls. In existing inference engines, the KV cache of a request is discarded after processing is completed, preventing the KV cache from being reused across multiple calls and significantly slowing down the execution. Instead, our system maintains an LRU cache of the KV cache for all requests within a radix tree. This approach manages the KV cache as a traditional cache and uses a radix tree for efficient matching, insertion, and eviction. It allows the runtime to handle various reuse patterns with a cache-aware scheduling policy efficiently. _The second technique_ is a compressed finite state machine, which enables faster constrained decoding for structured outputs. Existing systems follow the constraints only for the next token by masking probabilities of disallowed tokens, making them able to decode only one token at a time. Instead, our system analyzes the constraints and builds a compressed finite-state machine to represent the constraint. This approach compresses a multi-token path into a single-step path whenever possible, allowing the decoding of multiple tokens at once to achieve faster decoding speed. Lastly, SGLang also supports API-only models like OpenAI’s GPT-4, and we introduce _the third technique_ , API speculative execution, to optimize multi-call programs for API-only models.

## [zheng_2023_sglang::s02::c05]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **1 Introduction**

Using SGLang, we implemented various LLM applications, including agent control, logical reasoning, few-shot learning benchmarks, JSON decoding, retrieval-augmented generation pipelines, multiturn chat, and multi-modality processing. We tested the performance on models including Llama7B/70B [49], Mistral-8x7B [17], LLaVA-v1.5-7B (image) [28], and LLaVA-NeXT-34B (video) [62] on NVIDIA A10G and A100 GPUs. Experimental results show that SGLang achieves up to 6 _._ 4 _×_ higher throughput across a wide range of workloads, models, and hardware setups, compared to existing programming and inference systems, including Guidance [13], vLLM [23], and LMQL [4].

2

## [zheng_2023_sglang::s02::c06]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **1 Introduction**

|dimensions = ["Clarity","Originality","Evidence"]||
|---|---|
|@function<br>def multi_dimensional_judge(s, path, essay):<br>s +=system("Evaluate an essay about an image.")<br>s +=user(image(path) +"Essay:" + essay)<br>s +=assistant("Sure!")|Handle chat template<br>and multi-modal inputs|
|# Return directly if it is not related|Select an option with|
|s +=user("Is the essay related to the image?")|the highest probability|
|s +=assistant(select("related", choices=["yes","no"]))<br>if s["related"] =="no":return|Fetch result; Use Python<br>control flow|
|# Judge multiple dimensions in parallel||
|forks = s.fork(len(dimensions))|Runtime optimization:<br>|
|for f, dimin zip(forks, dimensions):|KV Cache Reuse (Sec. 3)|
|f +=user("Evaluate based on the following dimension:" +<br>dim +". End your judgment with the word 'END'")<br>f +=assistant("Judgment:" +gen("judgment", stop="END"))<br># Merge the judgments|Multiple generation<br>calls run in parallel|
|judgment= "\n".join(f["judgment"]for fin forks)|Fetch generation results|
|# Generate a summary and a grade. Return in the JSON format.||
|s +=user("Provide the judgment, summary, and a letter grade")||
|s +=assistant(judgment +"In summary," +gen("summary", stop=".")<br>+"The grade of it is" +gen("grade"))|Runtime optimization: API<br>speculative execution (Sec. 5)|
|schema =r'\{"summary": "[\w\d\s]+\.", "grade": "[ABCD][+-]?"\}'<br>s +=user("Return in the JSON format.")<br>s +=assistant(gen("output", regex=schema))|Runtime optimization: fast<br>constrained decoding (Sec. 4)|
|state = multi_dimensional_judge.run(...)<br>print(state["output"])|Run an SGLang program|

## [zheng_2023_sglang::s02::c07]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **1 Introduction**

Figure 2: The implementation of a multi-dimensional essay judge in SGLang utilizes the branch-solve-merge prompting technique [40]. Primitives provided by SGLang are shown in red.

## [zheng_2023_sglang::s03::c00]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **2 Programming Model**

This section introduces the SGLang programming model with a running example, describes its language primitives and execution modes, and outlines runtime optimization opportunities. This programming model can simplify tedious operations in multi-call workflows (e.g., string manipulation, API calling, constraint specification, parallelism) by providing flexible and composable primitives.

**A running example.** The language is a domain-specific language embedded in Python. Fig. 2 shows a program that evaluates an essay about an image using the branch-solve-merge prompting method [40]. The function `multi_dimensional_judge` takes three arguments: `s` , `path` , and `essay` . `s` manages the prompt state, `path` is the image file path, and `essay` is the essay text. New strings and SGLang primitives can be appended to the state `s` for execution using the `+=` operator. First, the function adds the image and essay to the prompt. It then checks if the essay is related to the image using `select` , storing the result in `s["related"]` . If related, the prompt is forked into three copies for parallel evaluation from different dimensions, using `gen` to store results in `f["judgment"]` . Next, it merges the judgments, generates a summary, and assigns a letter grade. Finally, it returns the results in JSON format, following a schema defined by a regular expression constraint `regex` . SGLang greatly simplifies this program, as an equivalent program using an OpenAI API-like interface would take 2 _._ 1 _×_ as many lines of code due to manual string manipulation and parallelism control.

## [zheng_2023_sglang::s03::c01]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **2 Programming Model**

**Language primitives.** SGLang provides primitives for controlling prompt state, generation, and parallelism. They can be used together with Python syntax and libraries. Here are the primitives: “ `gen` ” calls a model to generate and stores the results in a variable with the name specified in its first argument. It supports a “ `regex` ” argument to constrain the output to follow a grammar defined by a regular expression (e.g., a JSON schema). “ `select` ” calls a model to choose the highest probability option from a list. The operator “ `+=` ” or “ `extend` ” appends a string to the prompt. The operator “ `[variable_name]` ” fetches the results of a generation. “ `fork` ” creates parallel forks of the prompt state. “ `join` ” rejoins the prompt state. “ `image` ” and “ `video` ” take in image and video inputs.

**Execution modes.** The simplest way to execute an SGLang program is through an interpreter, where a prompt is treated as an asynchronous stream. Primitives like `extend` , `gen` , and `select` are submitted to the stream for asynchronous execution. These non-blocking calls allow Python code to continue running without waiting for the generation to finish. This is similar to launching CUDA kernels asynchronously. Each prompt is managed by a stream executor in a background thread, enabling intra-program parallelism. Fetching generation results will block until they are ready, ensuring correct synchronization. Alternatively, SGLang programs can be compiled as computational graphs and

3

## [zheng_2023_sglang::s03::c02]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **2 Programming Model**

||Ta|ble 1: ComparisonamongLMQL, Guida|nce, and SGLang.|
|---|---|---|---|
|System|Syntax|Language Primitives|Runtime Backends|
|LMQL|Custom|extend, gen, select|HF Transformers, llama.cpp, OpenAI|
|Guidance|Python|extend, gen, select, image|HF Transformers, llama.cpp, OpenAI|
|SGLang|Python|extend, gen, select, image, video, fork, join|SGLang Runtime (SRT), OpenAI|

executed with a graph executor, allowing for more optimizations. This paper uses interpreter mode by default and discusses compiler mode results in Appendix D. SGLang supports open-weight models with its own SGLang Runtime (SRT), as well as API models such as OpenAI and Anthropic models.

**Comparison.** Programming systems for LLMs can be classified as high-level (e.g., LangChain, DSPy) and low-level (e.g., LMQL, Guidance, SGLang). High-level systems provide predefined or auto-generated prompts, such as DSPy’s prompt optimizer. Low-level systems typically do not alter prompts but allow direct manipulation of prompts and primitives. SGLang is a low-level system similar to LMQL and Guidance. Table 1 compares their features. SGLang focuses more on runtime efficiency and comes with its own co-designed runtime, allowing for novel optimizations introduced later. High-level languages (e.g., DSPy) can be compiled to low-level languages (e.g., SGLang). We demonstrate the integration of SGLang as a backend in DSPy for better runtime efficiency in Sec. 6.

**Runtime optimizations.** Fig. 2 shows three runtime optimization opportunities: KV cache reuse, fast constrained decoding, API speculative execution. We will discuss them in the following sections.

## [zheng_2023_sglang::s04::c00]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **3 Efficient KV Cache Reuse with RadixAttention**

SGLang programs can chain multiple generation calls and create parallel copies with the " `fork` " primitive. Additionally, different program instances often share some common parts (e.g., system prompts). These scenarios create many shared prompt prefixes during execution, leading to numerous opportunities for reusing the KV cache. During LLM inference, the KV cache stores intermediate tensors from the forward pass, reused for decoding future tokens. They are named after key-value pairs in the self-attention mechanism [51]. KV cache computation depends only on prefix tokens. Therefore, requests with the same prompt prefix can reuse the KV cache, reducing redundant computation and memory usage. More background and some examples are provided in Appendix A.

Given the KV cache reuse opportunity, a key challenge in optimizing SGLang programs is reusing the KV cache across multiple calls and instances. While some systems explore certain KV cache reuse cases [23, 58, 18, 12], they often need manual configurations and cannot handle all reuse patterns (e.g., dynamic tree structures). Consequently, most state-of-the-art inference systems recompute the KV cache for each request. We will discuss their limitations and our differences in Sec. 7.

## [zheng_2023_sglang::s04::c01]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **3 Efficient KV Cache Reuse with RadixAttention**

This section introduces RadixAttention, a novel technique for automatic and systematic KV cache reuse during runtime. Unlike existing systems that discard the KV cache after a generation request finishes, our system retains the cache for prompts and generation results in a radix tree, enabling efficient prefix search, reuse, insertion, and eviction. We implement an LRU eviction policy and a cache-aware scheduling policy to enhance the cache hit rate. RadixAttention is compatible with techniques like continuous batching [60], paged attention [23], and tensor parallelism [44]. In addition, it introduces only negligible memory and time overhead when there is no cache hit.

**RadixAttention.** A radix tree is a data structure that serves as a space-efficient alternative to a classical trie (prefix tree). Unlike typical trees, the edges of a radix tree can be labeled not just with single elements but also with sequences of elements of varying lengths, significantly enhancing efficiency. In our system, we utilize a radix tree to manage a mapping between sequences of tokens, and their corresponding KV cache tensors. These KV cache tensors are stored in a non-contiguous, paged layout, where the size of each page is equivalent to one token. Because GPU memory is quickly filled by the KV cahce, we introduce a simple LRU eviction policy that evicts the least recently used leaf first. By evicting leaves first, we enable the re-use of their common ancestors until those ancestors become leaves and are also evicted.

## [zheng_2023_sglang::s04::c02]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **3 Efficient KV Cache Reuse with RadixAttention**

In the continuous batching setting, we cannot evict nodes used by the currently running batch. Therefore, each node maintains a reference counter indicating how many running requests are using it. A node is evictable if its reference counter is zero. Note that we do not preallocate a fixed-size memory pool as a cache. Instead, we let the cached tokens and the currently running requests share the same memory pool. Therefore, the system dynamically allocates memory for cache and running requests. When enough waiting requests run, the system will evict all cached tokens in favor of a larger batch size. Fig. 3 shows how the radix tree is maintained for several incoming requests. The

4

## [zheng_2023_sglang::s04::c03]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **3 Efficient KV Cache Reuse with RadixAttention**

<!-- Start of picture text -->
(1) (2) (3) (4) (5)<br>You are a helpful assistant. You are a helpful assistant. You are a helpful assistant. You are a helpful assistant.<br>User: Hello! User: Hello!<br>Assistant: Hi! Assistant: Hi!<br>User: Hello! User: What can you do? User: Hello! User: What can you do?<br>a b Assistant: Hi! Assistant: I can ... Assistant: Hi! Assistant: I can ...<br>User: Solve this problem … d<br>Assistant: Sure! …<br>User: Solve this question… evicted User: Write a story …<br>Assistant: Sure! … Assistant: Sure! …<br>c X<br>(6) (7)<br>Question 1: … Question 1: …<br>You are a helpful assistant. Answer 1: … You are a helpful assistant. Answer 1: …<br>Question 2: ... Question 2: ...<br>Answer 2:… Answer 2:…<br>User: Hello! User: What can you do? Question 3: .. User: Hello! User: What can you do? Question 3:<br>Assistant: Hi! Assistant: I can ... Answer 3: .. Assistant: Hi! Assistant: I can ...<br>e f g<br>User: Write a story … User: Write a story … What … When ... How …<br>Assistant: Sure! … Assistant: Sure! … Answer 3: ... Answer 3: ... Answer 3: ...<br>h<br>(8) (9)<br>Question 1: … Question 1: …<br>You are a helpful assistant. Answer 1: … You are a helpful assistant. Answer 1: …<br>Question 2: ... Question 2: ...<br>Answer 2:… Answer 2:…<br>User: Hello! evicted Question 3: User: Hello! Question 3:<br>Assistant: Hi! Assistant: Hi!<br>X What …<br>User: Solve this question… What … When ... How … Answer 3: X evicted X<br>Assistant: Sure! … Answer 3: ... Answer 3: ... Answer 3: ... evicted<br>User: How about ..?Assistant: It is a … X j k l X This is ... Let us ... We can ... To solve …<br>i<br><!-- End of picture text -->

## [zheng_2023_sglang::s04::c04]
Paper: SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention) (2023) | Section: **SGLang: Efficient Execution of Structured Language Model Programs** > **3 Efficient KV Cache Reuse with RadixAttention**

Figure 3: Examples of RadixAttention operations with an LRU eviction policy, illustrated across nine time points. The figure demonstrates the dynamic evolution of the radix tree in response to various requests. These requests include two chat sessions, a batch of few-shot learning inquiries, and a self-consistency sampling. Each tree edge carries a label denoting a substring or a sequence of tokens. The nodes are color-coded to reflect different states: green for newly added nodes, blue for cached nodes accessed during the time point, and red for nodes that have been evicted. In step (1), the radix tree is initially empty. In step (2), the server processes an incoming user message "Hello" and responds with the LLM output "Hi". The system prompt "You are a helpful assistant", the user message "Hello!", and the LLM reply "Hi!" are consolidated into the tree as a single edge linked to a new node. In step (3), a new prompt arrives and the server finds the prefix of the prompt (i.e., the first turn of the conversation) in the radix tree and reuses its KV cache. The new turn is appended to the tree as a new node. In step (4), a new chat session begins. The node “b” from (3) is split into two nodes to allow the two chat sessions to share the system prompt. In step (5), the second chat session continues. However, due to the memory limit, node "c" from (4) must be evicted. The new turn is appended after node "d" in (4). In step (6), the server receives a few-shot learning query, processes it, and inserts it into the tree. The root node is split because the new query does not share any prefix with existing nodes. In step (7), the server receives a batch of additional few-shot learning queries. These queries share the same set of few-shot examples, so we split node ’e’ from (6) to enable sharing. In step (8), the server receives a new message from the first chat session. It evicts all nodes from the second chat session (node "g" and "h") as they are least recently used. In step (9), the server receives a request to sample more answers for the questions in node "j" from (8), likely for self-consistency prompting. To make space for these requests, we evict node "i", "k", and "l" in (8).
