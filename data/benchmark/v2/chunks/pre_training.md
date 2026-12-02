# Pillar: pre_training

## [bian_2025_arch_scaling::s00::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: Abstract & Introduction

Published as a conference paper at ICLR 2026

## [bian_2025_arch_scaling::s01::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS

**Tao Yu**<sup>_†_</sup>

**Song Bian**<sup>_∗_</sup> **Tao Yu**<sup>_†_</sup> **Shivaram Venkataraman** UW-Madison Amazon Web Services UW-Madison

**Youngsuk Park** Amazon Web Services

_{_ songbian,shivaram _}_ @cs.wisc.edu, _{_ taou,pyoungsu _}_ @amazon.com

## [bian_2025_arch_scaling::s02::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > ABSTRACT

Scaling the number of parameters and the size of training data has proven to be an effective strategy for improving large language model (LLM) performance. Yet, as these models grow increasingly powerful and widely deployed, the cost of inference has become a pressing concern. Despite its importance, the tradeoff between model accuracy and inference efficiency remains underexplored. In this work, we examine how key architectural factors, hidden size, the allocation of parameters between MLP and attention (mlp-to-attention ratio), and groupedquery attention (GQA), influence both inference cost and accuracy. We introduce a conditional scaling law that augments the Chinchilla framework with architectural information, along with a search framework for identifying architectures that are simultaneously inference-efficient and accurate. To validate our approach, we train more than 200 models spanning 80M to 3B parameters and 8B to 100B training tokens, and fit the proposed conditional scaling law. Our results show that the conditional scaling law reliably predicts optimal architectural choices and that the resulting models outperform existing open-source baselines. Under the same training budget, optimized architectures achieve up to 2.1% higher accuracy and 42% greater inference throughput compared to LLaMA-3.2.

## [bian_2025_arch_scaling::s02::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > ABSTRACT

<!-- Start of picture text -->
Throughput (tokens/s) Train Loss<br>3600<br>2.736<br>6 3280 6 2.721<br>5 2960 5 2.706<br>2640 2.691<br>4 4<br>2320 2.676<br>3 3<br>2000 2.661<br>2 1680 2 2.646<br>1360 2.631<br>1 1<br>1040 2.616<br>3000 3500 4000 4500 5000 5500 6000 3000 3500 4000 4500 5000 5500 6000<br>dmodel dmodel<br>2000<br>1<br>2500<br>2250<br>750<br>0<br>3000 3250<br>2750<br>2.625<br>2.655<br>2.640<br>55<br>mlp-to-attention ratio mlp-to-attention ratio<br><!-- End of picture text -->

Figure 1: **Scaling sweep results.** (left) Inference throughput (tokens/s) and (right) Scaling-lawpredicted training loss contours over hidden size _d_ model and mlp-to-attention ratio. Our conditional scaling law enables concurrent gains in throughput and reductions in predicted training loss under a fixed parameter budget. Dotted points indicate the architectures used to fit the scaling law.

> _∗_ Work done during internship at Amazon Web Services.

> _†_ Correspondence to: Tao Yu (taou@amazon.com).

1

Published as a conference paper at ICLR 2026

## [bian_2025_arch_scaling::s03::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 1 INTRODUCTION

Scaling law studies Kaplan et al. (2020); Hoffmann et al. (2022); Muennighoff et al. (2023); Krajewski et al. (2024); Abnar et al. (2025) have shown that increasing model parameters, training tokens, dataset quality, and compute budget consistently reduces pre-training loss, improves downstream task performance Hendrycks et al. (2021); Austin et al. (2021), and enables the emergence of novel capabilities Wei et al. (2022). These insights have driven the development of many state-of-the-art large language models Touvron et al. (2023); Yang et al. (2025); Guo et al. (2025).

However, as the field advances, it has become increasingly clear that focusing exclusively on training overlooks the practical challenges of deploying these models at scale Chien et al. (2023); Wu et al. (2024); Muhamed et al. (2023). A major limitation of existing scaling laws is their omission of inference costs, which constitute the dominant expense in deploying large models in real-world applications Sardana et al. (2023); Park et al. (2024). Moreover, the growing use of LLMs in reasoning systems highlights the need for scaling laws that account for inference costs Snell et al. (2024); Brown et al. (2024); Luo et al. (2024); Qi et al. (2024); Guan et al. (2025). Therefore, we ask the following question:

_Can we explicitly capture the trade-off between inference efficiency and accuracy of large language models?_

## [bian_2025_arch_scaling::s03::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 1 INTRODUCTION

To address this question, a recent study Sardana et al. (2023) proposed scaling laws that incorporate the total FLOPs from both training and inference. However, their formulation requires estimating the total number of tokens generated over a model’s entire lifespan. Because inference is performed repeatedly during deployment, this assumption renders the proposed scaling law impractical for real-world use. Another study Bian et al. (2025) extends Chinchilla scaling laws by incorporating model architecture. However, this work has notable limitations. First, the study considers only the aspect ratio, defined as hidden size over number of layers, as the architectural factor. Yet, as shown in Figure 2, aspect ratio alone fails to capture the full range of factors that influence inference efficiency in large language models. Second, the depth of the model strongly influences accuracy: cutting layers tends to impair the model’s generalization after fine-tuning Petty et al. (2023). Finally, the study lacks a general framework for incorporating broader architectural factors, including hidden size and GQA, into scaling laws.

In this work, we fix the number of layers and study the effect of other architectural factors, including GQA, hidden size, and the mlp-to-attention ratio. This design choice is motivated by recent open-weight models such as LLaMA Touvron et al. (2023), Qwen Yang et al. (2025), Gemma Team et al. (2024a), and Phi Abdin et al. (2024), which, despite having a comparable number of parameters, adopt markedly different architectural designs.

<!-- Start of picture text -->
6000<br>Qwen2.5-1.5B-A100<br>Qwen2.5-1.5B-L40S<br>Qwen3-0.6B-A100<br>4000 Qwen3-0.6B-L40S<br>2000<br>0<br>2 4 2 5 2 6 2 7<br>Batch Size<br>Throughput (tokens/s)<br><!-- End of picture text -->

## [bian_2025_arch_scaling::s03::c02]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 1 INTRODUCTION

Our primary goal is to investigate how model architecBatch Size ture influences both inference efficiency and model acFigure 2: Although larger models genercuracy. We begin by comparing the inference efficiency ally achieve lower inference throughput of models with identical parameter counts but varying than smaller ones, Qwen2.5-1.5B outperarchitectures. Next, we train over 200 models, ranging forms Qwen3-0.6B. Despite having the from 80M to 297M parameters on up to 30B tokens, same number of layers, Qwen2.5-1.5B to systematically characterize the relationship between benefits from a higher hidden size, GQA, architectural design and accuracy. Guided by these emand mlp-to-attention ratio. pirical findings, we introduce a conditional extension of the Chinchilla scaling laws that incorporates architectural parameters, establishing a general framework for identifying model architectures that balance inference efficiency and performance.

Finally, we validate this framework by fitting the proposed scaling law on models between 80M and 297M parameters, and evaluating its predictions when scaling up to pretrain 3B-parameter models. Our results demonstrate that, under identical training setups, the derived optimal 3B-parameter ar-

2

Published as a conference paper at ICLR 2026

chitecture achieves up to 42% higher inference throughput than the LLaMA-3.2-3B architecture, while maintaining better accuracy.

## [bian_2025_arch_scaling::s04::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 2 BACKGROUND

Accurately predicting the performance of large language models during scaling is essential. This enables us to answer key questions: (i) what is the optimal allocation of available resources between model size and training tokens, and (ii) what performance gains can be expected from additional resources? Fortunately, the model loss has been observed to follow a power-law relationship with respect to the number of parameters _N_ and training tokens _D_ Hoffmann et al. (2022); Muennighoff et al. (2023) with:

<!-- Start of picture text -->
L ( N, D ) =  E  + N Aα + D Bβ (1)<br><!-- End of picture text -->

where _L_ is the model loss, _N_ is the number of total parameters and _D_ is the number of tokens used for training and _A_ , _B_ , _E_ , _α_ , _β_ are parameters to be learned.

To fit the learnable parameters in Eq. (1), Chinchilla Hoffmann et al. (2022) employs two strategies: (i) training models with a fixed number of parameters while varying the number of training tokens, and (ii) training models under a fixed compute budget<sup>1</sup> , varying both parameters and tokens. The resulting data are combined to fit the learned parameters in Eq. (1). With the fitted scaling laws, Chinchilla addresses the following question to determine optimal allocation:

<!-- Start of picture text -->
arg min N,D L ( N, D ) s.t. FLOPs( N, D ) =  C (2)<br><!-- End of picture text -->

where _C_ denotes the resource constraint, _N_ the total number of parameters, and _D_ the number of training tokens.

## [bian_2025_arch_scaling::s04::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 2 BACKGROUND

In this paper, we do not address how to optimally allocate compute between model size and training data under a fixed compute budget. Instead, our focus is on identifying model architectures that optimize inference efficiency and accuracy under fixed parameter and token budgets. For example, given a model with 7B parameters trained on 14T tokens, we study how to design an architecture that satisfies both efficiency and accuracy requirements.

## [bian_2025_arch_scaling::s05::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.1 MODEL ARCHITECTURE VARIATIONS

The architecture of a decoder-only transformer is composed of a sequence of stacked decoder blocks, each sharing the same structure to facilitate model-parallel deployment across devices. Under this design, the overall architecture of dense LLMs is primarily determined by the hidden size and the MLP intermediate size, which together specify the attention and MLP layers structure. This work studies the optimal model architecture given a fixed total number of non-embedding parameters _N_ non-embed (at different levels). Although the number of layers _n_ layer also plays a critical role (closely related to aspect ratio (Petty et al., 2023)), varying _n_ layer under a fixed _N_ non-embed substantially impacts both inference cost and accuracy (Tay et al., 2021; Alabdulmohsin et al., 2023). Therefore, we fix _n_ layer and focus on the effects of hidden size _d_ model and the mlp-to-attention ratio _r_ mlp _/_ attn on inference efficiency (§3.2) and accuracy (§3.3), noting that _n_ layer still varies across different _N_ non-embed levels. In §3.3, we introduce a conditional scaling law to predict the performance of architectural variants, and in §3.4, we present a lightweight framework for identifying architectures that optimally balance inference efficiency and accuracy.

Note that the number of attention parameters is primarily determined by the hidden size _d_ model and the attention projection dimension, since most open-weight models adopt non-square _q, k, v_ projection matrices, as seen in Gemma (Team et al., 2024a) and Qwen3 (Yang et al., 2025). For consistency, we fix the per-head dimension _d_ head to 64 for models with _N_ non-embed _≤_ 1B and to 128

## [bian_2025_arch_scaling::s05::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.1 MODEL ARCHITECTURE VARIATIONS

> 1The compute cost is approximated as FLOPs( _N, D_ ) _≈_ 6 _ND_ in Hoffmann et al. (2022); Muennighoff et al. (2023), where _N_ denotes the number of parameters and _D_ the number of training tokens. In this work, we adopt the same settings as prior studies.

3

Published as a conference paper at ICLR 2026

<!-- Start of picture text -->
3000 1200<br>d=2048 r=0.90 r=2.40<br>2500 1000<br>d=4096 r=1.30 r=4.20<br>2000 d=8192 800<br>1500 600<br>1000 400<br>500 200<br>0 0<br>2 4 2 5 2 6 2 7 2 4 2 5 2 6 2 7<br>Batch Size Batch Size<br>Throughput (tokens/s) Throughput (tokens/s)<br><!-- End of picture text -->

Figure 3: **Inference throughput.** (left) hidden size _d_ = _d_ model and (right) mlp-to-attention ratio _r_ = _r_ mlp _/_ attn on the 8B model. Under a fixed parameter budget _N_ non-embed, larger hidden sizes and higher mlp-to-attention ratios improve inference throughput for varying batch sizes.

for models with _N_ non-embed _≥_ 3B. Consequently, to maintain a constant _r_ mlp _/_ attn, we adjust the number of attention heads _n_ head rather than altering the projection dimension directly. This design choice also provides flexibility to incorporate architectural variants such as grouped-query attention.

## [bian_2025_arch_scaling::s06::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.2 INFERENCE EFFICIENCY

Inspired by the success and widespread adoption of open-weight dense models such as Qwen3 (Yang et al., 2025), LLaMA-3.2 (Dubey et al., 2024), and the Gemma-2 (Team et al., 2024b) family, we construct architectural variants by modifying the configurations of the LLaMA-3.2 and Qwen3 dense models (Figure 12-14 in Appendix F). In addition to hidden size and the mlp-to-attention ratio, we find that group-query attention has a critical impact on inference efficiency, even though it only modestly reduces the number of attention parameters (by shrinking the key and value matrices). To disentangle these effects, we conduct controlled ablations of hidden size, MLP-to-attention ratio, and GQA under the following setups:

- _hidden size dmodel:_ fix _N_ non-embed, _r_ mlp _/_ attn and GQA= 4, vary _d_ model and number of attention heads _n_ head (Figure 3 left).

- _mlp-to-attention ratio rmlp/attn:_ fix _N_ non-embed, _d_ model and GQA= 4, vary _n_ head and intermediate size (Figure 3 right).

- _GQA:_ fix _N_ non-embed, _d_ model and _r_ mlp _/_ attn, vary _n_ head and number of key-value heads (Appendix F).

## [bian_2025_arch_scaling::s06::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.2 INFERENCE EFFICIENCY

Figure 3 shows the ablation of varying hidden sizes _d_ model and mlp-to-attention _r_ mlp _/_ attn on the LLaMA-3.1-8B model variants. We observe that larger hidden size (or fewer attention heads) and higher mlp-to-attention ratios improve inference throughput. Similar trends are observed in the LLaMA-3.2-1B and 3B model variants (Appendix F). These gains arise in part because larger _d_ model and higher _r_ mlp _/_ attn reduce the total FLOPs, as detailed in the inference FLOPs analysis (Appendix K). In addition, these architectural choices shrink the KV cache, lowering I/O cost during inference and further improving throughput Adnan et al. (2024). Figure 11 in Appendix F presents the GQA ablation, confirming prior observations Ainslie et al. (2023) that increasing GQA consistently improves inference throughput. A comparable set of ablation experiments on Qwen3 models, also reported in Appendix F, further corroborates these findings.

## [bian_2025_arch_scaling::s07::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.3 A CONDITIONAL SCALING LAW

Improving inference efficiency should not come at the expense of significantly reducing model accuracy, making it crucial to understand how architectural choices affect accuracy and training loss. Because training large-scale language models is prohibitively expensive, a common strategy is to study smaller models and use scaling laws to extrapolate insights to larger scales, for example, the Chinchilla scaling laws (Hoffmann et al., 2022). However, incorporating multiple architectural factors into such laws remains challenging. To address this, we examine the effect of architectural

4

Published as a conference paper at ICLR 2026

<!-- Start of picture text -->
3.9 3.6 3.4<br>r=0.36 r=2.40 r=0.50 r=1.35 r=0.60 r=2.10<br>r=1.20 r=4.20 r=0.84 r=2.00 r=1.10 r=3.20<br>3.8<br>3.5 3.3<br>3.7<br>3.6 3.4 3.2<br>0.0 0.1 0.2 0.3 0.00 0.05 0.10 0.15 0.20 0.00 0.05 0.10 0.15 0.20<br>dmodel /  N dmodel /  N dmodel /  N<br>Figure 4: Loss vs. hidden size. (left) 80M model variants; (center) 145M model variants; (rigrigght)<br>297M model variants. Across model sizes, the relationship between training loss and  d model / √ N<br>hibits a consistent U-shaped curve when architectural factors such as GQA and the MLP-to-attention<br>ratio are held fixed. The legend denotes the MLP-to-attention ratio  r =  r mlp / attn for each model.<br>3.5 3.30 3.15<br>d=512 d=1024 d=512 d=1024 d=768 d=1536<br>d=768 d=1536 3.28 d=768 d=1536 d=1024 d=3072<br>3.10<br>3.26<br>3.4<br>3.24<br>3.05<br>3.22<br>3.3 3.20 3.00<br>0 1 2 3 4 5 6 7 0 1 2 3 4 0 1 2 3 4<br>mlp-to-attention ratio mlp-to-attention ratio mlp-to-attention ratio<br>Loss Loss Loss<br>Loss Loss Loss<br><!-- End of picture text -->

## [bian_2025_arch_scaling::s07::c01]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.3 A CONDITIONAL SCALING LAW

Figure 4: **Loss vs. hidden size.** (left) 80M model variants; (center) 145M model variants; <u>(rigrigght)</u> 297M model variants. Across model sizes, the relationship between training loss and _d_ model _/_ _~~√~~ N_ exhibits a consistent U-shaped curve when architectural factors such as GQA and the MLP-to-attention ratio are held fixed. The legend denotes the MLP-to-attention ratio _r_ = _r_ mlp _/_ attn for each model.

Figure 5: **Loss vs. MLP-to-attention ratio.** (left) 80M model variants; (center) 145M model variants; (right) 297M model variants. Across model sizes, the relationship between training loss and _r_ mlp _/_ attn exhibits a consistent U-shaped curve when architectural factors such as GQA and hidden size are held fixed. The legend denotes the hidden size _d_ = _d_ model for each model.

choices on training loss _L_ in a conditional manner, varying one factor at a time while keeping the others fixed.

**hidden size** _d_ **model.** We note that _d_ model generally scales linearly with<sup>_~~√~~_</sup> _N_ non-embed. Assuming squared attention weight matrices, the number of attention parameters _N_ attn can be expressed as

<!-- Start of picture text -->
1<br>4 d 2 model ∝ N attn =  N non-embed ×<br>r  + 1 ,<br><!-- End of picture text -->

## [bian_2025_arch_scaling::s07::c02]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.3 A CONDITIONAL SCALING LAW

where _r_ = _r_ mlp/attn is fixed, and the constant factor 4 arises from the query, key, value, and output projection layers in each attention block. To capture this scaling behavior, we normalize _d_ model by _~~√~~ N_ non-embed and examine its relation to loss _L_ in Figure 4. The resulting U-shaped curves _L_ ( _d/_ _~~√~~ N | r, N, D_ ) exhibit nearly identical optima across different model sizes. Moreover, Figure 4 confirms that excessively large hidden sizes, which reduce the number of attention heads _n_ head, can degrade accuracy—a phenomenon consistently observed in prior analyses of transformer capacity and head allocation (Kaplan et al., 2020; Hoffmann et al., 2022).

**mlp-to-attention ratio** _r_ **mlp** _/_ **attn.** Figure 5 illustrates how the loss varies with _r_ mlp _/_ attn, conditioned on _d_ model fixed at different levels, where we consistently observe a U-shaped curve _L_ ( _r | d/_ _~~√~~ N, N, D_ ). While the attention mechanism is central to the success of transformers (Vaswani, 2017), recent open-weight models have allocated a progressively smaller fraction of parameters to attention as overall model size increases (e.g., LLaMA and Qwen families). Our analysis indicates that this trend is not universally optimal: there exists an interior optimum in the allocation of attention parameters, and deviating from it in either direction degrades model performance. This suggests that careful tuning of the mlp-to-attention ratio is critical for scaling transformers effectively.

## [bian_2025_arch_scaling::s07::c03]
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

## [bian_2025_arch_scaling::s08::c00]
Paper: Scaling Laws Meet Model Architecture: Toward Inference-Efficient LLMs (2025) | Section: SCALING LAWS MEET MODEL ARCHITECTURE: TOWARD INFERENCE-EFFICIENT LLMS > 3 MODEL ARCHITECTURE-AWARE SCALING LAWS > 3.4 SEARCHING FOR INFERENCE-EFFICIENT ACCURATE MODELS

With the conditional scaling law, we can identify architectures that are both inference-efficient and accurate by solving the following optimization problem: given _N_ , _D_ , and a set of architectural choices _P_ ,

<!-- Start of picture text -->
argmax P IN ( P ) , s.t. L ( P | N, D )  ≤ Lt, (4)<br><!-- End of picture text -->

where _IN_ ( _P_ ) denotes the inference efficiency of an architecture _P_ with total _N_ non-embed parameters, and _Lt,_ ( _≥ L_ opt) is the maximum allowable training loss.

As shown in Figure 11 (Appendix F), GQA has a substantial impact on inference efficiency; However, unlike hidden size and the mlp-to-attention ratio, GQA does not exhibit a consistent continuous relationship with loss (Figure 24, Appendix I) and is highly variable, making it challenging to identify settings that achieve both accuracy and efficiency. Fortunately, the search space for GQA is relatively small once _N_ non-embed, _d_ model, and _r_ mlp _/_ attn are fixed, since GQA must be a prime factor of the number of attention heads _n_ head. In practice, we perform a local GQA search by enumerating feasible values and applying early stopping once performance falls below that of the GQA= 4 baseline. Algorithm 1 summarizes our overall framework for identifying inference-efficient and accurate architectures.

**Algorithm 1:** Searching for Inference-Efficient Accurate Model

**Input:** Model parameters _N_ , training tokens _D_ , target loss _Lt_ ; inference efficiency _IN_ ( _·_ ); optional: the optimal loss _L_ opt( _N, D_ )

## [deepseek_2024_v3::s00::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report**

DeepSeek-AI

```
research@deepseek.com
```

## [deepseek_2024_v3::s01::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token. To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2. Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance. We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities. Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models. Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training. In addition, its training process is remarkably stable. Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks. The model checkpoints are available at `https://github.com/deepseek-ai/DeepSeek-V3` .

<!-- Start of picture text -->
DeepSeek-V3 DeepSeek-V2.5 Qwen2.5-72B-Inst Llama-3.1-405B-Inst GPT-4o-0513 Claude-3.5-Sonnet-1022<br>100<br>90.2<br>80 75.9 78.0 80.0 78.3<br>71.673.372.6 74.7 73.874.6<br>66.2 65.0<br>60 59.1<br>49.051.149.9 51.6 50.8<br>42.0<br>40 41.3 39.2 38.8<br>35.6<br>23.323.3 24.825.323.6 22.623.824.5<br>20 20.3<br>16.7 16.0<br>9.3<br>0<br>MMLU-Pro GPQA-Diamond MATH 500 AIME 2024 Codeforces SWE-bench Verified<br>(EM) (Pass@1) (EM) (Pass@1) (Percentile) (Resolved)<br>Accuracy / Percentile (%)<br><!-- End of picture text -->

## [deepseek_2024_v3::s01::c01]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract**

Figure 1 | Benchmark performance of DeepSeek-V3 and its counterparts.

## [deepseek_2024_v3::s02::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **Contents**

|**1**<br>**Intr**|**oducti**|**on**|**4**|
|---|---|---|---|
|**2**<br>**Arc**|**hitectu**|**re**|**6**|
|2.1|Basic|Architecture . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>6|
||2.1.1|Multi-Head Latent Attention . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>7|
||2.1.2|DeepSeekMoE with Auxiliary-Loss-Free Load Balancing . . . . . . . . .|.<br>8|
|2.2|Multi|-Token Prediction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>10|
|**3**<br>**Infr**|**astruct**|**ures**|**11**|
|3.1|Comp|ute Clusters . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>11|
|3.2|Traini|ng Framework<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>12|
||3.2.1|DualPipe and Computation-Communication Overlap . . . . . . . . . . .|.<br>12|
||3.2.2|Efficient Implementation of Cross-Node All-to-All Communication . . .|.<br>13|
||3.2.3|Extremely Memory Saving with Minimal Overhead . . . . . . . . . . . .|.<br>14|
|3.3|FP8 T|raining . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>14|
||3.3.1|Mixed Precision Framework<br>. . . . . . . . . . . . . . . . . . . . . . . . .|.<br>15|
||3.3.2|Improved Precision from Quantization and Multiplication . . . . . . . .|.<br>16|
||3.3.3|Low-Precision Storage and Communication<br>. . . . . . . . . . . . . . . .|.<br>18|
|3.4|Infere|nce and Deployment . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>18|
||3.4.1|Prefilling . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>19|
||3.4.2|Decoding<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>19|
|3.5|Sugge|stions on Hardware Design . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>20|
||3.5.1|Communication Hardware<br>. . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>20|
||3.5.2|Compute Hardware<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>20|
|**4**<br>**Pre-**|**Trainin**|**g**|**21**|
|4.1|Data|Construction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>21|
|4.2|Hype|r-Parameters . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>22|
|4.3|Long|Context Extension<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>23|
|4.4|Evalu|ations<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>24|
||4.4.1|Evaluation Benchmarks . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>24|
||4.4.2|Evaluation Results . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>24|
|4.5|Discu|ssion . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|.<br>26|
||4.5.1|Ablation Studies for Multi-Token Prediction<br>. . . . . . . . . . . . . . . .|.<br>26|
||4.5.2|Ablation Studies for the Auxiliary-Loss-Free Balancing Strategy . . . . .|.<br>26|

## [deepseek_2024_v3::s02::c01]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **Contents**

2

## [deepseek_2024_v3::s02::c02]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **Contents**

|||4.5.3|Batch-Wise Load Balance VS. Sequence-Wise Load Balance . . . . .|. . . .<br>27|
|---|---|---|---|---|
|**5**|**Post**|**-Traini**|**ng**|**28**|
||5.1|Super|vised Fine-Tuning<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . .<br>28|
||5.2|Reinf|orcement Learning . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . .<br>29|
|||5.2.1|Reward Model<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . .<br>29|
|||5.2.2|Group Relative Policy Optimization . . . . . . . . . . . . . . . . . .|. . . .<br>30|
||5.3|Evalu|ations<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . .<br>30|
|||5.3.1|Evaluation Settings . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . .<br>30|
|||5.3.2|Standard Evaluation . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . .<br>31|
|||5.3.3|Open-Ended Evaluation . . . . . . . . . . . . . . . . . . . . . . . . .|. . . .<br>33|
|||5.3.4|DeepSeek-V3 as a Generative Reward Model . . . . . . . . . . . . .|. . . .<br>33|
||5.4|Discu|ssion . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . .<br>34|
|||5.4.1|Distillation from DeepSeek-R1<br>. . . . . . . . . . . . . . . . . . . . .|. . . .<br>34|
|||5.4.2|Self-Rewarding . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . .<br>34|
|||5.4.3|Multi-Token Prediction Evaluation . . . . . . . . . . . . . . . . . . .|. . . .<br>35|
|**6**|**Con**|**clusio**|**n, Limitations, and Future Directions**|**35**|
|**A **|**Con**|**tributi**|**ons and Acknowledgments**|**45**|
|**B **|**Abl**|**ation S**|**tudies for Low-Precision Training**|**47**|
||B.1|FP8 v.|s. BF16 Training<br>. . . . . . . . . . . . . . . . . . . . . . . . . . . . . .|. . . .<br>47|
||B.2|Discu|ssion About Block-Wise Quantization . . . . . . . . . . . . . . . . . .|. . . .<br>47|

## [deepseek_2024_v3::s02::c03]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **Contents**

**C Expert Specialization Patterns of the 16B Aux-Loss-Based and Aux-Loss-Free Models 48**

3

## [deepseek_2024_v3::s03::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

In recent years, Large Language Models (LLMs) have been undergoing rapid iteration and evolution (Anthropic, 2024; Google, 2024; OpenAI, 2024a), progressively diminishing the gap towards Artificial General Intelligence (AGI). Beyond closed-source models, open-source models, including DeepSeek series (DeepSeek-AI, 2024a,b,c; Guo et al., 2024), LLaMA series (AI@Meta, 2024a,b; Touvron et al., 2023a,b), Qwen series (Qwen, 2023, 2024a,b), and Mistral series (Jiang et al., 2023; Mistral, 2024), are also making significant strides, endeavoring to close the gap with their closed-source counterparts. To further push the boundaries of open-source model capabilities, we scale up our models and introduce DeepSeek-V3, a large Mixture-of-Experts (MoE) model with 671B parameters, of which 37B are activated for each token.

## [deepseek_2024_v3::s03::c01]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

With a forward-looking perspective, we consistently strive for strong model performance and economical costs. Therefore, in terms of architecture, DeepSeek-V3 still adopts Multi-head Latent Attention (MLA) (DeepSeek-AI, 2024c) for efficient inference and DeepSeekMoE (Dai et al., 2024) for cost-effective training. These two architectures have been validated in DeepSeekV2 (DeepSeek-AI, 2024c), demonstrating their capability to maintain robust model performance while achieving efficient training and inference. Beyond the basic architecture, we implement two additional strategies to further enhance the model capabilities. Firstly, DeepSeek-V3 pioneers an auxiliary-loss-free strategy (Wang et al., 2024a) for load balancing, with the aim of minimizing the adverse impact on model performance that arises from the effort to encourage load balancing. Secondly, DeepSeek-V3 employs a multi-token prediction training objective, which we have observed to enhance the overall performance on evaluation benchmarks.

## [deepseek_2024_v3::s03::c02]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

In order to achieve efficient training, we support the FP8 mixed precision training and implement comprehensive optimizations for the training framework. Low-precision training has emerged as a promising solution for efficient training (Dettmers et al., 2022; Kalamkar et al., 2019; Narang et al., 2017; Peng et al., 2023b), its evolution being closely tied to advancements in hardware capabilities (Luo et al., 2024; Micikevicius et al., 2022; Rouhani et al., 2023a). In this work, we introduce an FP8 mixed precision training framework and, for the first time, validate its effectiveness on an extremely large-scale model. Through the support for FP8 computation and storage, we achieve both accelerated training and reduced GPU memory usage. As for the training framework, we design the DualPipe algorithm for efficient pipeline parallelism, which has fewer pipeline bubbles and hides most of the communication during training through computation-communication overlap. This overlap ensures that, as the model further scales up, as long as we maintain a constant computation-to-communication ratio, we can still employ fine-grained experts across nodes while achieving a near-zero all-to-all communication overhead. In addition, we also develop efficient cross-node all-to-all communication kernels to fully utilize InfiniBand (IB) and NVLink bandwidths. Furthermore, we meticulously optimize the memory footprint, making it possible to train DeepSeek-V3 without using costly tensor parallelism. Combining these efforts, we achieve high training efficiency.

## [deepseek_2024_v3::s03::c03]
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

## [deepseek_2024_v3::s03::c04]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction**

Lastly, we emphasize again the economical training costs of DeepSeek-V3, summarized in Table 1, achieved through our optimized co-design of algorithms, frameworks, and hardware. During the pre-training stage, training DeepSeek-V3 on each trillion tokens requires only 180K H800 GPU hours, i.e., 3.7 days on our cluster with 2048 H800 GPUs. Consequently, our pretraining stage is completed in less than two months and costs 2664K GPU hours. Combined with 119K GPU hours for the context length extension and 5K GPU hours for post-training, DeepSeek-V3 costs only 2.788M GPU hours for its full training. Assuming the rental price of the H800 GPU is $2 per GPU hour, our total training costs amount to only $5.576M. Note that the aforementioned costs include only the official training of DeepSeek-V3, excluding the costs associated with prior research and ablation experiments on architectures, algorithms, or data.

Our main contribution includes:

## [deepseek_2024_v3::s04::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Architecture: Innovative Load Balancing Strategy and Training Objective**

- On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance. It can also be used for speculative decoding for inference acceleration.

## [deepseek_2024_v3::s05::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Pre-Training: Towards Ultimate Training Efficiency**

- We design an FP8 mixed precision training framework and, for the first time, validate the feasibility and effectiveness of FP8 training on an extremely large-scale model.

- Through the co-design of algorithms, frameworks, and hardware, we overcome the communication bottleneck in cross-node MoE training, achieving near-full computationcommunication overlap. This significantly enhances our training efficiency and reduces the training costs, enabling us to further scale up the model size without additional overhead.

- At an economical cost of only 2.664M H800 GPU hours, we complete the pre-training of DeepSeek-V3 on 14.8T tokens, producing the currently strongest open-source base model. The subsequent training stages after pre-training require only 0.1M GPU hours.

## [deepseek_2024_v3::s06::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Post-Training: Knowledge Distillation from DeepSeek-R1**

- We introduce an innovative methodology to distill reasoning capabilities from the longChain-of-Thought (CoT) model, specifically from one of the DeepSeek R1 series models, into standard LLMs, particularly DeepSeek-V3. Our pipeline elegantly incorporates the

5

verification and reflection patterns of R1 into DeepSeek-V3 and notably improves its reasoning performance. Meanwhile, we also maintain control over the output style and length of DeepSeek-V3.

## [deepseek_2024_v3::s07::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Summary of Core Evaluation Results**

- **Knowledge** : (1) On educational benchmarks such as MMLU, MMLU-Pro, and GPQA, DeepSeek-V3 outperforms all other open-source models, achieving 88.5 on MMLU, 75.9 on MMLU-Pro, and 59.1 on GPQA. Its performance is comparable to leading closed-source models like GPT-4o and Claude-Sonnet-3.5, narrowing the gap between open-source and closed-source models in this domain. (2) For factuality benchmarks, DeepSeek-V3 demonstrates superior performance among open-source models on both SimpleQA and Chinese SimpleQA. While it trails behind GPT-4o and Claude-Sonnet-3.5 in English factual knowledge (SimpleQA), it surpasses these models in Chinese factual knowledge (Chinese SimpleQA), highlighting its strength in Chinese factual knowledge.

- **Code, Math, and Reasoning** : (1) DeepSeek-V3 achieves state-of-the-art performance on math-related benchmarks among all non-long-CoT open-source and closed-source models. Notably, it even outperforms o1-preview on specific benchmarks, such as MATH-500, demonstrating its robust mathematical reasoning capabilities. (2) On coding-related tasks, DeepSeek-V3 emerges as the top-performing model for coding competition benchmarks, such as LiveCodeBench, solidifying its position as the leading model in this domain. For engineering-related tasks, while DeepSeek-V3 performs slightly below Claude-Sonnet-3.5, it still outpaces all other models by a significant margin, demonstrating its competitiveness across diverse technical benchmarks.

## [deepseek_2024_v3::s07::c01]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **1. Introduction** > **Summary of Core Evaluation Results**

In the remainder of this paper, we first present a detailed exposition of our DeepSeek-V3 model architecture (Section 2). Subsequently, we introduce our infrastructures, encompassing our compute clusters, the training framework, the support for FP8 training, the inference deployment strategy, and our suggestions on future hardware design. Next, we describe our pre-training process, including the construction of training data, hyper-parameter settings, longcontext extension techniques, the associated evaluations, as well as some discussions (Section 4). Thereafter, we discuss our efforts on post-training, which include Supervised Fine-Tuning (SFT), Reinforcement Learning (RL), the corresponding evaluations, and discussions (Section 5). Lastly, we conclude this work, discuss existing limitations of DeepSeek-V3, and propose potential directions for future research (Section 6).

## [deepseek_2024_v3::s08::c00]
Paper: DeepSeek-V3 Technical Report (Aux-Loss-Free MoE & FP8 Pre-Training) (2024) | Section: **DeepSeek-V3 Technical Report** > **Abstract** > **2. Architecture**

We first introduce the basic architecture of DeepSeek-V3, featured by Multi-head Latent Attention (MLA) (DeepSeek-AI, 2024c) for efficient inference and DeepSeekMoE (Dai et al., 2024) for economical training. Then, we present a Multi-Token Prediction (MTP) training objective, which we have observed to enhance the overall performance on evaluation benchmarks. For other minor details not explicitly mentioned, DeepSeek-V3 adheres to the settings of DeepSeekV2 (DeepSeek-AI, 2024c).

## [hoffmann_2022_chinchilla::s00::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models**

**Jordan Hoffmann**<sup>_★_</sup> **, Sebastian Borgeaud**<sup>_★_</sup> **, Arthur Mensch**<sup>_★_</sup> **, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals and Laurent Sifre**<sup>_★_</sup>

> _★_ Equal contributions

**We investigate the optimal model size and number of tokens for training a transformer language model under a given compute budget. We find that current large language models are significantly undertrained, a consequence of the recent focus on scaling language models whilst keeping the amount of training data constant. By training over 400 language models ranging from 70 million to over 16 billion parameters on 5 to 500 billion tokens, we find that for compute-optimal training, the model size and the number of training tokens should be scaled equally: for every doubling of model size the number of training tokens should also be doubled. We test this hypothesis by training a predicted computeoptimal model,** **_Chinchilla_ , that uses the same compute budget as** **_Gopher_ but with 70B parameters and 4** × **more more data.** **_Chinchilla_ uniformly and significantly outperforms** **_Gopher_ (280B), GPT-3 (175B), Jurassic-1 (178B), and Megatron-Turing NLG (530B) on a large range of downstream evaluation tasks. This also means that** **_Chinchilla_ uses substantially less compute for fine-tuning and inference, greatly facilitating downstream usage. As a highlight,** **_Chinchilla_ reaches a state-of-the-art average accuracy of 67.5% on the MMLU benchmark, greater than a 7% improvement over** **_Gopher_ .**

## [hoffmann_2022_chinchilla::s01::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Recently a series of _Large Language Models_ (LLMs) have been introduced (Brown et al., 2020; Lieber et al., 2021; Rae et al., 2021; Smith et al., 2022; Thoppilan et al., 2022), with the largest dense language models now having over 500 billion parameters. These large autoregressive transformers (Vaswani et al., 2017) have demonstrated impressive performance on many tasks using a variety of evaluation protocols such as zero-shot, few-shot, and fine-tuning.

The compute and energy cost for training large language models is substantial (Rae et al., 2021; Thoppilan et al., 2022) and rises with increasing model size. In practice, the allocated training compute budget is often known in advance: how many accelerators are available and for how long we want to use them. Since it is typically only feasible to train these large models once, accurately estimating the best model hyperparameters for a given compute budget is critical (Tay et al., 2021).

## [hoffmann_2022_chinchilla::s01::c01]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Kaplan et al. (2020) showed that there is a power law relationship between the number of parameters in an autoregressive language model (LM) and its performance. As a result, the field has been training larger and larger models, expecting performance improvements. One notable conclusion in Kaplan et al. (2020) is that large models should not be trained to their lowest possible loss to be compute optimal. Whilst we reach the same conclusion, we estimate that large models should be trained for many more training tokens than recommended by the authors. Specifically, given a 10× increase computational budget, they suggests that the size of the model should increase 5 _._ 5× while the number of training tokens should only increase 1.8×. Instead, we find that model size and the number of training tokens should be scaled in equal proportions.

Following Kaplan et al. (2020) and the training setup of GPT-3 (Brown et al., 2020), many of the recently trained large models have been trained for approximately 300 billion tokens (Table 1), in line with the approach of predominantly increasing model size when increasing compute.

_Corresponding authors: {jordanhoffmann|sborgeaud|amensch|sifre}@deepmind.com_ © 2023 DeepMind. All rights reserved

<!-- Start of picture text -->
1T<br>Approach 1<br>100B<br>Approach 2<br>Approach 3<br>Kaplan et al (2020)<br>10B<br>Chinchilla (70B)<br>1.0B Gopher (280B)<br>GPT-3 (175B)<br>Megatron-Turing NLG (530B)<br>100M<br>10M<br>10 17 10 19 10 21 10 23 10 25<br>FLOPs<br>Parameters<br><!-- End of picture text -->

## [hoffmann_2022_chinchilla::s01::c02]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Figure 1 | **Overlaid predictions.** We overlay the predictions from our three different approaches, along with projections from Kaplan et al. (2020). We find that all three methods predict that current large models should be substantially smaller and therefore trained much longer than is currently done. In Figure A3, we show the results with the predicted optimal tokens plotted against the optimal number of parameters for fixed FLOP budgets. **_Chinchilla_ outperforms** **_Gopher_ and the other large models (see Section 4.2).**

In this work, we revisit the question: _Given a fixed FLOPs budget,_<sup>1</sup> _how should one trade-off model size and the number of training tokens?_ To answer this question, we model the final pre-training loss<sup>2</sup> _𝐿_ ( _𝑁, 𝐷_ ) as a function of the number of model parameters _𝑁_ , and the number of training tokens, _𝐷_ . Since the computational budget _𝐶_ is a deterministic function FLOPs( _𝑁, 𝐷_ ) of the number of seen training tokens and model parameters, we are interested in minimizing _𝐿_ under the constraint FLOPs( _𝑁, 𝐷_ ) = _𝐶_ :

<!-- Start of picture text -->
𝑁𝑜𝑝𝑡 ( 𝐶 ) , 𝐷𝑜𝑝𝑡 ( 𝐶 ) = argmin 𝐿 ( 𝑁, 𝐷 ) . (1)<br>𝑁,𝐷 s.t. FLOPs( 𝑁,𝐷 )= 𝐶<br><!-- End of picture text -->

The functions _𝑁𝑜𝑝𝑡_ ( _𝐶_ ), and _𝐷𝑜𝑝𝑡_ ( _𝐶_ ) describe the optimal allocation of a computational budget _𝐶_ . We empirically estimate these functions based on the losses of over 400 models, ranging from under 70M to over 16B parameters, and trained on 5B to over 400B tokens – with each model configuration trained for several different training horizons. Our approach leads to considerably different results than that of Kaplan et al. (2020). We highlight our results in Figure 1 and how our approaches differ in Section 2.

## [hoffmann_2022_chinchilla::s01::c03]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

Based on our estimated compute-optimal frontier, we predict that for the compute budget used to train _Gopher_ , an optimal model should be 4 times smaller, while being training on 4 times more tokens. We verify this by training a more _compute-optimal_ 70B model, called _Chinchilla_ , on 1.4 trillion tokens. Not only does _Chinchilla_ outperform its much larger counterpart, _Gopher_ , but its reduced model size reduces inference cost considerably and greatly facilitates downstream uses on smaller hardware. The energy cost of a large language model is amortized through its usage for inference an fine-tuning. The benefits of a more optimally trained smaller model, therefore, extend beyond the immediate benefits of its improved performance.

> 1For example, knowing the number of accelerators and a target training duration.

> 2For simplicity, we perform our analysis on the smoothed training loss which is an unbiased estimate of the test loss, as we are in the infinite data regime (the number of training tokens is less than the number of tokens in the entire corpus).

2

Table 1 | **Current LLMs** . We show five of the current largest dense transformer models, their size, and the number of training tokens. Other than LaMDA (Thoppilan et al., 2022), most models are trained for approximately 300 billion tokens. We introduce _Chinchilla_ , a substantially smaller model, trained for much longer than 300B tokens.

## [hoffmann_2022_chinchilla::s01::c04]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **1. Introduction**

|Model|Size (# Parameters)|Training Tokens|
|---|---|---|
|LaMDA (Thoppilan et al.,2022)|137 Billion|168 Billion|
|GPT-3 (Brown et al.,2020)|175 Billion|300 Billion|
|Jurassic (Lieber et al.,2021)|178 Billion|300 Billion|
|_Gopher_(Rae et al.,2021)|280 Billion|300 Billion|
|MT-NLG 530B (Smith et al.,2022)|530 Billion|270 Billion|
|_Chinchilla_|70 Billion|1.4 Trillion|

## [hoffmann_2022_chinchilla::s02::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **2. Related Work**

**Large language models.** A variety of large language models have been introduced in the last few years. These include both dense transformer models (Brown et al., 2020; Lieber et al., 2021; Rae et al., 2021; Smith et al., 2022; Thoppilan et al., 2022) and mixture-of-expert (MoE) models (Du et al., 2021; Fedus et al., 2021; Zoph et al., 2022). The largest dense transformers have passed 500 billion parameters (Smith et al., 2022). The drive to train larger and larger models is clear—so far increasing the size of language models has been responsible for improving the state-of-the-art in many language modelling tasks. Nonetheless, large language models face several challenges, including their overwhelming computational requirements (the cost of training and inference increase with model size) (Rae et al., 2021; Thoppilan et al., 2022) and the need for acquiring more high-quality training data. In fact, in this work we find that larger, high quality datasets will play a key role in any further scaling of language models.

## [hoffmann_2022_chinchilla::s02::c01]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **2. Related Work**

**Modelling the scaling behavior.** Understanding the scaling behaviour of language models and their transfer properties has been important in the development of recent large models (Hernandez et al., 2021; Kaplan et al., 2020). Kaplan et al. (2020) first showed a predictable relationship between model size and loss over many orders of magnitude. The authors investigate the question of choosing the optimal model size to train for a given compute budget. Similar to us, they address this question by training various models. Our work differs from Kaplan et al. (2020) in several important ways. First, the authors use a fixed number of training tokens and learning rate schedule for all models; this prevents them from modelling the impact of these hyperparameters on the loss. In contrast, we find that setting the learning rate schedule to approximately match the number of training tokens results in the best final loss regardless of model size—see Figure A1. For a fixed learning rate cosine schedule to 130B tokens, the intermediate loss estimates (for _𝐷_<sup>′</sup> _<<_ 130B) are therefore overestimates of the loss of a model trained with a schedule length matching _𝐷_<sup>′</sup> . Using these intermediate losses results in underestimating the effectiveness of training models on less data than 130B tokens, and eventually contributes to the conclusion that model size should increase faster than training data size as compute budget increases. In contrast, our analysis predicts that both quantities should scale at roughly the same rate. Secondly, we include models with up to 16B parameters, as we observe that there is slight curvature in the FLOP-loss frontier (see Appendix E)—in fact, the majority of the models used in our analysis have more than 500 million parameters, in contrast the majority of runs in Kaplan et al. (2020) are significantly smaller—many being less than 100M parameters.

## [hoffmann_2022_chinchilla::s02::c02]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **2. Related Work**

Recently, Clark et al. (2022) specifically looked in to the scaling properties of Mixture of Expert

3

language models, showing that the scaling with number of experts diminishes as the model size increases—their approach models the loss as a function of two variables: the model size and the number of experts. However, the analysis is done with a fixed number of training tokens, as in Kaplan et al. (2020), potentially underestimating the improvements of branching.

**Estimating hyperparameters for large models.** The model size and the number of training tokens are not the only two parameters to chose when selecting a language model and a procedure to train it. Other important factors include learning rate, learning rate schedule, batch size, optimiser, and width-to-depth ratio. In this work, we focus on model size and the number of training steps, and we rely on existing work and provided experimental heuristics to determine the other necessary hyperparameters. Yang et al. (2021) investigates how to choose a variety of these parameters for training an autoregressive transformer, including the learning rate and batch size. McCandlish et al. (2018) finds only a weak dependence between optimal batch size and model size. Shallue et al. (2018); Zhang et al. (2019) suggest that using larger batch-sizes than those we use is possible. Levine et al. (2020) investigates the optimal depth-to-width ratio for a variety of standard model sizes. We use slightly less deep models than proposed as this translates to better wall-clock performance on our hardware.

## [hoffmann_2022_chinchilla::s02::c03]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **2. Related Work**

**Improved model architectures.** Recently, various promising alternatives to traditional dense transformers have been proposed. For example, through the use of conditional computation large MoE models like the 1.7 trillion parameter Switch transformer (Fedus et al., 2021), the 1.2 Trillion parameter GLaM model (Du et al., 2021), and others (Artetxe et al., 2021; Zoph et al., 2022) are able to provide a large effective model size despite using relatively fewer training and inference FLOPs. However, for very large models the computational benefits of routed models seems to diminish (Clark et al., 2022). An orthogonal approach to improving language models is to augment transformers with explicit retrieval mechanisms, as done by Borgeaud et al. (2021); Guu et al. (2020); Lewis et al. (2020). This approach effectively increases the number of data tokens seen during training (by a factor of ∼ 10 in Borgeaud et al. (2021)). This suggests that the performance of language models may be more dependant on the size of the training data than previously thought.

## [hoffmann_2022_chinchilla::s03::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **3. Estimating the optimal parameter/training tokens allocation**

We present three different approaches to answer the question driving our research: _Given a fixed FLOPs budget, how should one trade-off model size and the number of training tokens?_ In all three cases we start by training a range of models varying both model size and the number of training tokens and use the resulting training curves to fit an empirical estimator of how they should scale. We assume a power-law relationship between compute and model size as done in Clark et al. (2022); Kaplan et al. (2020), though future work may want to include potential curvature in this relationship for large model sizes. The resulting predictions are similar for all three methods and suggest that parameter count and number of training tokens should be increased equally with more compute<sup>3</sup> — with proportions reported in Table 2. This is in clear contrast to previous work on this topic and warrants further investigation.

> 3We compute FLOPs as described in Appendix F.

4

<!-- Start of picture text -->
6.0 10B 1T 1.5T<br>5.5 5B 10 12<br>5.0<br>4.5 2.5B 100B 67B<br>4.0 1B 10 11<br>3.5 500M 10B<br>250M<br>3.0 10 10<br>1.0B<br>75M<br>2.5<br>100M 10 9<br>2.0<br>10 17 10 18 10 19 10 20 10 21 10 22 10 17 10 19 10 21 10 23 10 25 10 17 10 19 10 21 10 23 10 25<br>FLOPS FLOPs FLOPs<br>Tokens<br>Training loss Parameters<br><!-- End of picture text -->

## [hoffmann_2022_chinchilla::s03::c01]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **3. Estimating the optimal parameter/training tokens allocation**

Figure 2 | **Training curve envelope.** On the **left** we show all of our different runs. We launched a range of model sizes going from 70M to 10B, each for four different cosine cycle lengths. From these curves, we extracted the envelope of minimal loss per FLOP, and we used these points to estimate the optimal model size ( **center** ) for a given compute budget and the optimal number of training tokens ( **right** ). In green, we show projections of optimal model size and training token count based on the number of FLOPs used to train _Gopher_ (5 _._ 76 × 10<sup>23</sup> ).

## [hoffmann_2022_chinchilla::s04::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **3. Estimating the optimal parameter/training tokens allocation** > **3.1. Approach 1: Fix model sizes and vary number of training tokens**

In our first approach we vary the number of training steps for a fixed family of models (ranging from 70M to over 10B parameters), training each model for 4 different number of training sequences. From these runs, we are able to directly extract an estimate of the minimum loss achieved for a given number of training FLOPs. Training details for this approach can be found in Appendix D.

For each parameter count _𝑁_ we train 4 different models, decaying the learning rate by a factor of 10× over a horizon (measured in number of training tokens) that ranges by a factor of 16×. Then, for each run, we smooth and then interpolate the training loss curve. From this, we obtain a continuous mapping from FLOP count to training loss for each run. Then, for each FLOP count, we determine which run achieves the lowest loss. Using these interpolants, we obtain a mapping from any FLOP count _𝐶_ , to the most efficient choice of model size _𝑁_ and number of training tokens _𝐷_ such that FLOPs( _𝑁, 𝐷_ ) = _𝐶_ .<sup>4</sup> At 1500 logarithmically spaced FLOP values, we find which model size achieves the lowest loss of all models along with the required number of training tokens. Finally, we fit power laws to estimate the optimal model size and number of training tokens for any given amount of compute (see the center and right panels of Figure 2), obtaining a relationship _𝑁𝑜𝑝𝑡_ ∝ _𝐶_<sup>_𝑎_</sup> and _𝐷𝑜𝑝𝑡_ ∝ _𝐶_<sup>_𝑏_</sup> . We find that _𝑎_ = 0 _._ 50 and _𝑏_ = 0 _._ 50—as summarized in Table 2. In Section D.4, we show a head-to-head comparison at 10<sup>21</sup> FLOPs, using the model size recommended by our analysis and by the analysis of Kaplan et al. (2020)—using the model size we predict has a clear advantage.

## [hoffmann_2022_chinchilla::s05::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **3. Estimating the optimal parameter/training tokens allocation** > **3.2. Approach 2: IsoFLOP profiles**

In our second approach we vary the model size<sup>5</sup> for a fixed set of 9 different training FLOP counts<sup>6</sup> (ranging from 6 × 10<sup>18</sup> to 3 × 10<sup>21</sup> FLOPs), and consider the final training loss for each point<sup>7</sup> . in contrast with Approach 1 that considered points ( _𝑁, 𝐷, 𝐿_ ) along the entire training runs. This allows us to directly answer the question: For a given FLOP budget, what is the optimal parameter count?

> 4Note that all selected points are within the last 15% of training. This suggests that when training a model over _𝐷_ tokens, we should pick a cosine cycle length that decays 10× over approximately _𝐷_ tokens—see further details in Appendix B.

> 5In approach 2, model size varies up to 16B as opposed to approach 1 where we only used models up to 10B.

> 6The number of training tokens is determined by the model size and training FLOPs.

> 7We set the cosine schedule length to match the number of tokens, which is optimal according to the analysis presented in Appendix B.

5

<!-- Start of picture text -->
10T<br>3.2 1T<br>1.4T<br>3.0 1T<br>100B 63B<br>2.8 6e18<br>100B<br>1e19 10B<br>2.6 3e19<br>6e19 10B<br>2.4 1e20 1B<br>3e20<br>6e20 1B<br>2.2 1e21 100M<br>3e21<br>2.0 100M<br>100M 300M 1B 3B 6B 30B 10 17 10 19 10 21 10 23 10 25 10 17 10 19 10 21 10 23 10 25<br>Parameters FLOPs FLOPs<br>Tokens<br>Training Loss Parameters<br><!-- End of picture text -->

## [hoffmann_2022_chinchilla::s05::c01]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **3. Estimating the optimal parameter/training tokens allocation** > **3.2. Approach 2: IsoFLOP profiles**

Figure 3 | **IsoFLOP curves.** For various model sizes, we choose the number of training tokens such that the final FLOPs is a constant. The cosine cycle length is set to match the target FLOP count. We find a clear valley in loss, meaning that for a given FLOP budget there is an optimal model to train ( **left** ). Using the location of these valleys, we project optimal model size and number of tokens for larger models ( **center** and **right** ). In green, we show the estimated number of parameters and tokens for an _optimal_ model trained with the compute budget of _Gopher_ .

For each FLOP budget, we plot the final loss (after smoothing) against the parameter count in Figure 3 (left). In all cases, we ensure that we have trained a diverse enough set of model sizes to see a clear minimum in the loss. We fit a parabola to each IsoFLOPs curve to directly estimate at what model size the minimum loss is achieved (Figure 3 (left)). As with the previous approach, we then fit a power law between FLOPs and loss-optimal model size and number of training tokens, shown in Figure 3 (center, right). Again, we fit exponents of the form _𝑁𝑜𝑝𝑡_ ∝ _𝐶_<sup>_𝑎_</sup> and _𝐷𝑜𝑝𝑡_ ∝ _𝐶_<sup>_𝑏_</sup> and we find that _𝑎_ = 0 _._ 49 and _𝑏_ = 0 _._ 51—as summarized in Table 2.

## [hoffmann_2022_chinchilla::s06::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **3. Estimating the optimal parameter/training tokens allocation** > **3.3. Approach 3: Fitting a parametric loss function**

Lastly, we model all final losses from experiments in Approach 1 & 2 as a parametric function of model parameter count and the number of seen tokens. Following a classical risk decomposition (see Section D.2), we propose the following functional form

<!-- Start of picture text -->
𝐿 ˆ( 𝑁, 𝐷 ) ≜ 𝐸 + 𝑁 𝐴𝛼 + 𝐷 𝐵𝛽 . (2)<br><!-- End of picture text -->

The first term captures the loss for an ideal generative process on the data distribution, and should correspond to the entropy of natural text. The second term captures the fact that a perfectly trained transformer with _𝑁_ parameters underperforms the ideal generative process. The final term captures the fact that the transformer is not trained to convergence, as we only make a finite number of optimisation steps, on a sample of the dataset distribution.

**Model fitting.** To estimate ( _𝐴, 𝐵, 𝐸, 𝛼, 𝛽_ ), we minimize the Huber loss (Huber, 1964) between the predicted and observed log loss using the L-BFGS algorithm (Nocedal, 1980):

<!-- Start of picture text -->
𝐴,𝐵,𝐸,𝛼,𝛽 min ∑︁ Huber 𝛿 � log  𝐿 ˆ ( 𝑁𝑖, 𝐷𝑖 ) − log  𝐿𝑖 � (3)<br>Runs 𝑖<br><!-- End of picture text -->

We account for possible local minima by selecting the best fit from a grid of initialisations. The Huber loss ( _𝛿_ = 10<sup>−3</sup> ) is robust to outliers, which we find important for good predictive performance over held-out data points. Section D.2 details the fitting procedure and the loss decomposition.

6

## [hoffmann_2022_chinchilla::s06::c01]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **3. Estimating the optimal parameter/training tokens allocation** > **3.3. Approach 3: Fitting a parametric loss function**

<!-- Start of picture text -->
IsoLoss contours IsoFLOPs slices<br>100B 5.00<br>40B<br>Train. FLOPs<br>4.00<br>6e+18<br>10B<br>1e+19<br>3e+19<br>6e+19<br>3.00 1e+20<br>1B 3e+20<br>6e+20<br>1e+21<br>3e+21<br>Efficient frontier Gopher<br>100M<br>Empirical data 2.00<br>IsoFLOPs slice<br>10 18 10 19 10 20 10 21 10 22 10 23 Gopher 100M 1B 10B 40B<br>budget<br>Training FLOPs Model size<br>Loss<br>Model size<br><!-- End of picture text -->

Figure 4 | **Parametric fit.** We fit a parametric modelling of the loss _𝐿_<sup>ˆ</sup> ( _𝑁, 𝐷_ ) and display contour ( **left** ) and isoFLOP slices ( **right** ). For each isoFLOP slice, we include a corresponding dashed line in the left plot. In the left plot, we show the efficient frontier in blue, which is a line in log-log space. Specifically, the curve goes through each iso-loss contour at the point with the fewest FLOPs. We project the optimal model size given the _Gopher_ FLOP budget to be 40B parameters.

**Efficient frontier.** We can approximate the functions _𝑁𝑜𝑝𝑡_ and _𝐷𝑜𝑝𝑡_ by minimizing the parametric loss _𝐿_<sup>ˆ</sup> under the constraint FLOPs( _𝑁, 𝐷_ ) ≈ 6 _𝑁𝐷_ (Kaplan et al., 2020). The resulting _𝑁𝑜𝑝𝑡_ and _𝐷𝑜𝑝𝑡_ balance the two terms in Equation (3) that depend on model size and data. By construction, they have a power-law form:

<!-- Start of picture text -->
1<br>𝛼 + 𝛽 𝛽 𝛼<br>𝑁𝑜𝑝𝑡 ( 𝐶 ) =  𝐺 , 𝐷𝑜𝑝𝑡 ( 𝐶 ) =  𝐺 −1 , where 𝐺 = , 𝑎 = (4)<br>� 𝐶 6 � 𝑎 � 𝐶 6 � 𝑏 � 𝛼𝐴𝛽𝐵 � 𝛼 + 𝛽 , and 𝑏 = 𝛼 + 𝛽 .<br><!-- End of picture text -->

We show contours of the fitted function _𝐿_<sup>ˆ</sup> in Figure 4 (left), and the closed-form efficient computational frontier in blue. From this approach, we find that _𝑎_ = 0 _._ 46 and _𝑏_ = 0 _._ 54—as summarized in Table 2.

## [hoffmann_2022_chinchilla::s07::c00]
Paper: Training Compute-Optimal Large Language Models (Chinchilla) (2022) | Section: **Training Compute-Optimal Large Language Models** > **3. Estimating the optimal parameter/training tokens allocation** > **3.4. Optimal model scaling**

We find that the three approaches, despite using different fitting methodologies and different trained models, yield comparable predictions for the optimal scaling in parameters and tokens with FLOPs (shown in Table 2). All three approaches suggest that as compute budget increases, model size and the amount of training data should be increased in approximately equal proportions. The first and second approaches yield very similar predictions for optimal model sizes, as shown in Figure 1 and Figure A3. The third approach predicts even smaller models being optimal at larger compute budgets. We note that the observed points ( _𝐿, 𝑁, 𝐷_ ) for low training FLOPs ( _𝐶_ ⩽ 1 _𝑒_ 21) have larger residuals ∥ _𝐿_ − _𝐿_<sup>ˆ</sup> ( _𝑁, 𝐷_ )∥22<sup>thanpointswithhighercomputationalbudgets.Thefittedmodelplacesincreased</sup> weight on the points with more FLOPs—automatically considering the low-computational budget points as outliers due to the Huber loss. As a consequence of the empirically observed negative curvature in the frontier _𝐶_ → _𝑁𝑜𝑝𝑡_ (see Appendix E), this results in predicting a lower _𝑁𝑜𝑝𝑡_ than the two other approaches.

In Table 3 we show the estimated number of FLOPs and tokens that would ensure that a model of a given size lies on the compute-optimal frontier. Our findings suggests that the current generation of

7

## [kaplan_2020_scaling::s00::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models**

**Jared Kaplan**<sup>_∗_</sup> **Sam McCandlish**<sup>_∗_</sup>

Johns Hopkins University, OpenAI OpenAI `jaredk@jhu.edu sam@openai.com`

|**Tom Henighan**|**Tom B. Brown**|**Benjamin Chess**|**Rewon Child**|
|---|---|---|---|
|OpenAI|OpenAI|OpenAI|OpenAI|
|`henighan@openai.com`|`tom@openai.com`|`bchess@openai.com`|`rewon@openai.com`|
|**Scott Gray**|**Alec Radford**|**Jeffrey Wu**|**Dario Amodei**|
|OpenAI|OpenAI|OpenAI|OpenAI|
|`scott@openai.com`|`alec@openai.com`|`jeffwu@openai.com`|`damodei@openai.com`|

## [kaplan_2020_scaling::s01::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **Abstract**

We study empirical scaling laws for language model performance on the cross-entropy loss. The loss scales as a power-law with model size, dataset size, and the amount of compute used for training, with some trends spanning more than seven orders of magnitude. Other architectural details such as network width or depth have minimal effects within a wide range. Simple equations govern the dependence of overfitting on model/dataset size and the dependence of training speed on model size. These relationships allow us to determine the optimal allocation of a fixed compute budget. Larger models are significantly more sampleefficient, such that optimally compute-efficient training involves training very large models on a relatively modest amount of data and stopping significantly before convergence.

> _∗_ Equal contribution.

Contributions: Jared Kaplan and Sam McCandlish led the research. Tom Henighan contributed the LSTM experiments. Tom Brown, Rewon Child, and Scott Gray, and Alec Radford developed the optimized Transformer implementation. Jeff Wu, Benjamin Chess, and Alec Radford developed the text datasets. Dario Amodei provided guidance throughout the project.

## [kaplan_2020_scaling::s02::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **Contents**

|**1**|**Introduction**|**2**|
|---|---|---|
|**2**|**Background and Methods**|**6**|
|**3**|**Empirical Results and Basic Power Laws**|**7**|
|**4**|**Charting the Infinite Data Limit and Overfitting**|**10**|
|**5**|**Scaling Laws with Model Size and Training Time**|**12**|
|**6**|**Optimal Allocation of the Compute Budget**|**14**|
|**7**|**Related Work**|**18**|
|**8**|**Discussion**|**18**|
|**Ap**|**pendices**|**20**|
|**A **|**Summary of Power Laws**|**20**|
|**B**|**Empirical Model of Compute-Efficient Frontier**|**20**|
|**C **|**Caveats**|**22**|
|**D **|**Supplemental Figures**|**23**|

## [kaplan_2020_scaling::s03::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction**

Language provides a natural domain for the study of artificial intelligence, as the vast majority of reasoning tasks can be efficiently expressed and evaluated in language, and the world’s text provides a wealth of data for unsupervised learning via generative modeling. Deep learning has recently seen rapid progress in language modeling, with state of the art models [RNSS18, DCLT18, YDY<sup>+</sup> 19, LOG<sup>+</sup> 19, RSR<sup>+</sup> 19] approaching human-level performance on many specific tasks [WPN<sup>+</sup> 19], including the composition of coherent multiparagraph prompted text samples [RWC<sup>+</sup> 19].

One might expect language modeling performance to depend on model architecture, the size of neural models, the computing power used to train them, and the data available for this training process. In this work we will empirically investigate the dependence of language modeling loss on all of these factors, focusing on the Transformer architecture [VSP<sup>+</sup> 17, LSP<sup>+</sup> 18]. The high ceiling and low floor for performance on language tasks allows us to study trends over more than seven orders of magnitude in scale.

Throughout we will observe precise power-law scalings for performance as a function of training time, context length, dataset size, model size, and compute budget.

## [kaplan_2020_scaling::s04::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.1 Summary**

Our key findings for Transformer language models are are as follows:

> 2Here we display predicted compute when using a sufficiently small batch size. See Figure 13 for comparison to the purely empirical data.

2

<!-- Start of picture text -->
C omput e Dataset Size  Parameters<br>PF-days, non-embedding tokens non-embedding<br>Test Loss<br><!-- End of picture text -->

**Figure 1** Language modeling performance improves smoothly as we increase the model size, datasetset size, and amount of compute<sup>2</sup> used for training. For optimal performance all three factors must be scaled up in tandem. Empirical performance has a power-law relationship with each individual factor when not bottlenecked by the other two.

**Performance depends strongly on scale, weakly on model shape:** Model performance depends most strongly on scale, which consists of three factors: the number of model parameters _N_ (excluding embeddings), the size of the dataset _D_ , and the amount of compute _C_ used for training. Within reasonable limits, performance depends very weakly on other architectural hyperparameters such as depth vs. width. (Section 3)

**Smooth power laws:** Performance has a power-law relationship with each of the three scale factors _N, D, C_ when not bottlenecked by the other two, with trends spanning more than six orders of magnitude (see Figure 1). We observe no signs of deviation from these trends on the upper end, though performance must flatten out eventually before reaching zero loss. (Section 3)

## [kaplan_2020_scaling::s04::c01]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.1 Summary**

**Universality of overfitting:** Performance improves predictably as long as we scale up _N_ and _D_ in tandem, but enters a regime of diminishing returns if either _N_ or _D_ is held fixed while the other increases. The performance penalty depends predictably on the ratio _N_<sup>0</sup><sup>_._74</sup> _/D_ , meaning that every time we increase the model size 8x, we only need to increase the data by roughly 5x to avoid a penalty. (Section 4)

**Universality of training:** Training curves follow predictable power-laws whose parameters are roughly independent of the model size. By extrapolating the early part of a training curve, we can roughly predict the loss that would be achieved if we trained for much longer. (Section 5)

**Transfer improves with test performance:** When we evaluate models on text with a different distribution than they were trained on, the results are strongly correlated to those on the training validation set with a roughly constant offset in the loss – in other words, transfer to a different distribution incurs a constant penalty but otherwise improves roughly in line with performance on the training set. (Section 3.2.2)

**Sample efficiency:** Large models are more sample-efficient than small models, reaching the same level of performance with fewer optimization steps (Figure 2) and using fewer data points (Figure 4).

## [kaplan_2020_scaling::s04::c02]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.1 Summary**

**Convergence is inefficient:** When working within a fixed compute budget _C_ but without any other restrictions on the model size _N_ or available data _D_ , we attain optimal performance by training _very large models_ and stopping _significantly short of convergence_ (see Figure 3). Maximally compute-efficient training would therefore be far more sample efficient than one might expect based on training small models to convergence, with data requirements growing very slowly as _D ∼ C_<sup>0</sup><sup>_._27</sup> with training compute. (Section 6)

**Optimal batch size:** The ideal batch size for training these models is roughly a power of the loss only, and continues to be determinable by measuring the gradient noise scale [MKAT18]; it is roughly 1-2 million tokens at convergence for the largest models we can train. (Section 5.1)

Taken together, these results show that language modeling performance improves smoothly and predictably as we appropriately scale up model size, data, and compute. We expect that larger language models will perform better and be more sample efficient than current models.

3

Larger models require **fewer samples** to reach the same performance

<!-- Start of picture text -->
Test Loss 10<br>8<br>10 3  Params<br>6<br>10 9  Params<br>4<br>10 7 10 9 10 11<br>Tokens Processed<br><!-- End of picture text -->

The optimal model size grows smoothly with the loss target and compute budget

<!-- Start of picture text -->
Li ne  color indicates<br>10 nu m ber of parameters<br>10 3 10 6 10 9<br>8<br>6 Co m pute-efficient<br>trai n ing stops far<br>sh or t of convergence<br>4<br>1 0 -9 1 0 -6 1 0 -3 10 0<br>Compute (PF-days)<br><!-- End of picture text -->

## [kaplan_2020_scaling::s04::c03]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.1 Summary**

**Figure 2** We show a series of language model training runs, with models ranging in size from 10<sup>3</sup> to 10<sup>9</sup> parameters (excluding embeddings).

<!-- Start of picture text -->
Minimum serial steps  Data requirements<br>increases negligibly grow relatively slowly<br>Optimal model size<br>increases very quickly<br>>1,000,000x Model Size<br>100x Batch Size<br><10x Serial Steps<br><!-- End of picture text -->

**Figure 3** As more compute becomes available, we can choose how much to allocate towards training larger models, using larger batches, and training for more steps. We illustrate this for a billion-fold increase in compute. For optimally compute-efficient training, most of the increase should go towards increased model size. A relatively small increase in data is needed to avoid reuse. Of the increase in data, most can be used to increase parallelism through larger batch sizes, with only a very small increase in serial training time required.

## [kaplan_2020_scaling::s05::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.2 Summary of Scaling Laws**

The test loss of a Transformer trained to autoregressively model language can be predicted using a power-law when performance is limited by only either the number of non-embedding parameters _N_ , the dataset size _D_ , or the optimally allocated compute budget _C_ min (see Figure 1):

1. For models with a limited number of parameters, trained to convergence on sufficiently large datasets:

<!-- Start of picture text -->
L ( N ) = ( N c /N ) αN ; αN ∼ 0 . 076 , N c ∼ 8 . 8  ×  10 13 (non-embedding parameters) (1.1)<br><!-- End of picture text -->

2. For large models trained with a limited dataset with early stopping:

<!-- Start of picture text -->
L ( D ) = ( D c /D ) αD ; αD ∼ 0 . 095 , D c ∼ 5 . 4  ×  10 13 (tokens) (1.2)<br><!-- End of picture text -->

3. When training with a limited amount of compute, a sufficiently large dataset, an optimally-sized model, and a sufficiently small batch size (making optimal<sup>3</sup> use of compute):

<!-- Start of picture text -->
L ( C min) = � C c min /C min� αC min ; αC min ∼ 0 . 050 , C c min ∼ 3 . 1  ×  10 8 (PF-days) (1.3)<br><!-- End of picture text -->

- 3We also observe an empirical power-law trend with the training compute _C_ (Figure 1) while training at fixed batch

- size, but it is the trend with _C_ min that should be used to make predictions. They are related by equation (5.5).

4

<!-- Start of picture text -->
Loss vs Model and Dataset Size Loss vs Model Size and Training Steps<br>4.4<br>4.5<br>4.0<br>4.0 Params 10 8<br>708M 3.6<br>3.5 302M<br>85M3M 3.2 10 7<br>3.0 25M<br>393.2K 2.8<br>10 6<br>2.5<br>2.4<br>10 7 10 8 10 9 10 10 10 4 10 5<br>Tokens in Dataset Estimated Smin<br>Loss Loss<br>Parameters (non-embed)<br><!-- End of picture text -->

## [kaplan_2020_scaling::s05::c01]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.2 Summary of Scaling Laws**

**Figure 4 Left** : The early-stopped test loss _L_ ( _N, D_ ) varies predictably with the dataset size _D_ and model size _N_ according to Equation (1.5). **Right** : After an initial transient period, learning curves for all model sizes _N_ can be fit with Equation (1.6), which is parameterized in terms of _S_ min, the number of steps when training at large batch size (details in Section 5.1).

These relations hold across eight orders of magnitude in _C_ min, six orders of magnitude in _N_ , and over two orders of magnitude in _D_ . They depend very weakly on model shape and other Transformer hyperparameters (depth, width, number of self-attention heads), with specific numerical values associated with the Webtext2 training set [RWC<sup>+</sup> 19]. The power laws _α_ N _, α_ D _, αC_<sup>min</sup> specify the degree of performance improvement expected as we scale up _N_ , _D_ , or _C_ min; for example, doubling the number of parameters yields a loss that is smaller by a factor 2<sup>_−αN_</sup> = 0 _._ 95. The precise numerical values of _N_ c _, C_ c<sup>min</sup> _,_ and _D_ c depend on the vocabulary size and tokenization and hence do not have a fundamental meaning.

The critical batch size, which determines the speed/efficiency tradeoff for data parallelism ([MKAT18]), also roughly obeys a power law in _L_ :

<!-- Start of picture text -->
B∗<br>B crit ( L ) = B∗ ∼ 2  ·  10 8 tokens , αB ∼ 0 . 21 (1.4)<br>L 1 /αB ,<br><!-- End of picture text -->

## [kaplan_2020_scaling::s05::c02]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.2 Summary of Scaling Laws**

Equation (1.1) and (1.2) together suggest that as we increase the model size, we should increase the dataset size sublinearly according to _D ∝ N ααDN ∼ N_<sup>0</sup><sup>_._74</sup> . In fact, we find that there is a single equation combining (1.1) and (1.2) that governs the simultaneous dependence on _N_ and _D_ and governs the degree of overfitting:

<!-- Start of picture text -->
L ( N, D ) = αD + Dc (1.5)<br>�� NNc � α N D � αD<br><!-- End of picture text -->

with fits pictured on the left in figure 4. We conjecture that this functional form may also parameterize the trained log-likelihood for other generative modeling tasks.

When training a given model for a finite number of parameter update steps _S_ in the infinite data limit, after an initial transient period, the learning curves can be accurately fit by (see the right of figure 4)

<!-- Start of picture text -->
Sc<br>L ( N, S ) = + (1.6)<br>� NNc � αN � S min( S ) � αS<br><!-- End of picture text -->

where _Sc ≈_ 2 _._ 1 _×_ 10<sup>3</sup> and _αS ≈_ 0 _._ 76, and _S_ min( _S_ ) is the minimum possible number of optimization steps (parameter updates) estimated using Equation (5.4).

When training within a fixed compute budget _C_ , but with no other constraints, Equation (1.6) leads to the prediction that the optimal model size _N_ , optimal batch size _B_ , optimal number of steps _S_ , and dataset size _D_ should grow as

<!-- Start of picture text -->
N ∝ C α C min /αN , B ∝ C α C min /αB , S ∝ C α C min /αS , D =  B · S (1.7)<br><!-- End of picture text -->

with

## [kaplan_2020_scaling::s05::c03]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **1 Introduction** > **1.2 Summary of Scaling Laws**

_αC_<sup>min</sup> = 1 _/_ (1 _/αS_ + 1 _/αB_ + 1 _/αN_ ) (1.8) which closely matches the empirically optimal results _N ∝ C_ min<sup>0</sup><sup>_._73,</sup><sup>_B∝C_</sup> min<sup>0</sup><sup>_._24,and</sup><sup>_S∝C_</sup> min<sup>0</sup><sup>_._03.Asthe</sup> computational budget _C_ increases, it should be spent primarily on larger models, without dramatic increases in training time or dataset size (see Figure 3). This also implies that as models grow larger, they become increasingly sample efficient. In practice, researchers typically train smaller models for longer than would

5

be maximally compute-efficient because of hardware constraints. Optimal performance depends on total compute as a power law (see Equation (1.3)).

We provide some basic theoretical motivation for Equation (1.5), an analysis of learning curve fits and their implications for training time, and a breakdown of our results per token. We also make some brief comparisons to LSTMs and recurrent Transformers [DGV<sup>+</sup> 18].

## [kaplan_2020_scaling::s06::c00]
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

## [kaplan_2020_scaling::s07::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **2 Background and Methods**

We train language models on WebText2, an extended version of the WebText [RWC<sup>+</sup> 19] dataset, tokenized using byte-pair encoding [SHB15] with a vocabulary size _n_ vocab = 50257. We optimize the autoregressive log-likelihood (i.e. cross-entropy loss) averaged over a 1024-token context, which is also our principal performance metric. We record the loss on the WebText2 test distribution and on a selection of other text distributions. We primarily train decoder-only [LSP<sup>+</sup> 18, RNSS18] Transformer [VSP<sup>+</sup> 17] models, though we also train LSTM models and Universal Transformers [DGV<sup>+</sup> 18] for comparison.

## [kaplan_2020_scaling::s08::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **2 Background and Methods** > **2.1 Parameter and Compute Scaling of Transformers**

We parameterize the Transformer architecture using hyperparameters _n_ layer (number of layers), _d_ model (dimension of the residual stream), _d_ ff (dimension of the intermediate feed-forward layer), _d_ attn (dimension of the attention output), and _n_ heads (number of attention heads per layer). We include _n_ ctx tokens in the input context, with _n_ ctx = 1024 except where otherwise noted.

We use _N_ to denote the model size, which we define as the number of _non-embedding_ parameters

<!-- Start of picture text -->
N ≈ 2 d model n layer (2 d attn +  d ff )<br>= 12 n layer d model 2 with the standard d attn =  d ff / 4 =  d model (2.1)<br><!-- End of picture text -->

where we have excluded biases and other sub-leading terms. Our models also have _n_ vocab _d_ model parameters in an embedding matrix, and use _n_ ctx _d_ model parameters for positional embeddings, but we do not include these when discussing the ‘model size’ _N_ ; we will see that this produces significantly cleaner scaling laws.

Evaluating a forward pass of the Transformer involves roughly

<!-- Start of picture text -->
C forward ≈ 2 N + 2 n layer n ctx d model (2.2)<br><!-- End of picture text -->

add-multiply operations, where the factor of two comes from the multiply-accumulate operation used in matrix multiplication. A more detailed per-operation parameter and compute count is included in Table 1.

6

## [kaplan_2020_scaling::s08::c01]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **2 Background and Methods** > **2.1 Parameter and Compute Scaling of Transformers**

|**Operation**|**Parameters**|**FLOPs per Token**|
|---|---|---|
|Embed|(_n_vocab+_n_ctx)_d_model|4_d_model|
|Attention: QKV|_n_layer_d_model3_d_attn|2_n_layer_d_model3_d_attn|
|Attention: Mask|—|2_n_layer_n_ctx_d_attn|
|Attention: Project|_n_layer_d_attn_d_model|2_n_layer_d_attn_d_embd|
|Feedforward|_n_layer2_d_model_d_ff|2_n_layer2_d_model_d_ff|
|De-embed|—|2_d_model_n_vocab|
|**Total (Non-Embedding)**|_N_ = 2_d_model_n_layer(2_d_attn+_d_ff)|_C_forward = 2_N_ + 2_n_layer_n_ctx_d_attn|

**Table 1** Parameter counts and compute (forward pass) estimates for a Transformer model. Sub-leading terms such as nonlinearities, biases, and layer normalization are omitted.

For contexts and models with _d_ model _> n_ ctx _/_ 12, the context-dependent computational cost per token is a relatively small fraction of the total compute. Since we primarily study models where _d_ model _≫ n_ ctx _/_ 12, we do not include context-dependent terms in our training compute estimate. Accounting for the backwards pass (approximately twice the compute as the forwards pass), we then define the estimated non-embedding compute as _C ≈_ 6 _N_ floating point operators per training token.

## [kaplan_2020_scaling::s09::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **2 Background and Methods** > **2.2 Training Procedures**

Unless otherwise noted, we train models with the Adam optimizer [KB14] for a fixed 2 _._ 5 _×_ 10<sup>5</sup> steps with a batch size of 512 sequences of 1024 tokens. Due to memory constraints, our largest models (more than 1B parameters) were trained with Adafactor [SS18]. We experimented with a variety of learning rates and schedules, as discussed in Appendix D.6. We found that results at convergence were largely independent of learning rate schedule. Unless otherwise noted, all training runs included in our data used a learning rate schedule with a 3000 step linear warmup followed by a cosine decay to zero.

## [kaplan_2020_scaling::s10::c00]
Paper: Scaling Laws for Neural Language Models (2020) | Section: **Scaling Laws for Neural Language Models** > **2 Background and Methods** > **2.3 Datasets**

We train our models on an extended version of the WebText dataset described in [RWC<sup>+</sup> 19]. The original WebText dataset was a web scrape of outbound links from Reddit through December 2017 which received at least 3 karma. In the second version, WebText2, we added outbound Reddit links from the period of January to October 2018, also with a minimum of 3 karma. The karma threshold served as a heuristic for whether people found the link interesting or useful. The text of the new links was extracted with the Newspaper3k python library. In total, the dataset consists of 20.3M documents containing 96 GB of text and 1 _._ 62 _×_ 10<sup>10</sup> words (as defined by `wc` ). We then apply the reversible tokenizer described in [RWC<sup>+</sup> 19], which yields 2 _._ 29 _×_ 10<sup>10</sup> tokens. We reserve 6 _._ 6 _×_ 10<sup>8</sup> of these tokens for use as a test set, and we also test on similarlyprepared samples of Books Corpus [ZKZ<sup>+</sup> 15], Common Crawl [Fou], English Wikipedia, and a collection of publicly-available Internet Books.
