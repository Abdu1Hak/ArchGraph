# Pillar: post_training

## [bai_2022_constitutional_ai::s00::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback**

**Yuntao Bai**<sup>_∗_</sup> **, Saurav Kadavath, Sandipan Kundu, Amanda Askell, Jackson Kernion,**

**Andy Jones, Anna Chen, Anna Goldie, Azalia Mirhoseini, Cameron McKinnon, Carol Chen, Catherine Olsson, Christopher Olah, Danny Hernandez, Dawn Drain, Deep Ganguli, Dustin Li, Eli Tran-Johnson, Ethan Perez, Jamie Kerr, Jared Mueller, Jeffrey Ladish, Joshua Landau, Kamal Ndousse, Kamile Lukosuite, Liane Lovitt, Michael Sellitto, Nelson Elhage, Nicholas Schiefer, Noemi Mercado, Nova DasSarma, Robert Lasenby, Robin Larson, Sam Ringer, Scott Johnston, Shauna Kravec, Sheer El Showk, Stanislav Fort, Tamera Lanham, Timothy Telleen-Lawton, Tom Conerly, Tom Henighan, Tristan Hume, Samuel R. Bowman, Zac Hatfield-Dodds, Ben Mann, Dario Amodei, Nicholas Joseph, Sam McCandlish, Tom Brown, Jared Kaplan**<sup>_∗_</sup>

## [bai_2022_constitutional_ai::s01::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **Abstract**

As AI systems become more capable, we would like to enlist their help to supervise other AIs. We experiment with methods for training a harmless AI assistant through selfimprovement, without any human labels identifying harmful outputs. The only human oversight is provided through a list of rules or principles, and so we refer to the method as ‘Constitutional AI’. The process involves both a supervised learning and a reinforcement learning phase. In the supervised phase we sample from an initial model, then generate self-critiques and revisions, and then finetune the original model on revised responses. In the RL phase, we sample from the finetuned model, use a model to evaluate which of the two samples is better, and then train a preference model from this dataset of AI preferences. We then train with RL using the preference model as the reward signal, i.e. we use ‘RL from AI Feedback’ (RLAIF). As a result we are able to train a harmless but nonevasive AI assistant that engages with harmful queries by explaining its objections to them. Both the SL and RL methods can leverage chain-of-thought style reasoning to improve the human-judged performance and transparency of AI decision making. These methods make it possible to control AI behavior more precisely and with far fewer human labels.

> _∗_ Correspondence to: {yuntao,jared}@anthropic.com Author contributions are detailed in 7.

## [bai_2022_constitutional_ai::s01::c01]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **Abstract**

<!-- Start of picture text -->
R es p onse<br>GeneraGener atte e Responses
 Responses
 F ine t uned<br>H elpModel f ul R LHF PrompPro Htot armo “Red “Red mptt s  SaElif ul Samplesmplessci Te  Etin a licming”
g ming”
 itH ing
arm f ul
 Cri t ique SModel L- C A I<br>Revision<br>Cons t i t u t ional  A I  F eedback<br>f or Sel f- Improvemen t  R LA I F<br>PrompGeneraGeneraPro to Pairs o t o “Red “Red mptt s Sa teElit e Responses
 fm s Responses
ci Samples Te  E ples tin a licming”
g ming”
 itH ing
arm f ul
 Model (PM)Pre F ine f erence
 t uned
 PM  Tr Models + wiaining
 S tL- h
C A I
 RModel FL- inal
C A I<br><!-- End of picture text -->

**Figure 1** We show the basic steps of our Constitutional AI (CAI) process, which consists of both a supervised learning (SL) stage, consisting of the steps at the top, and a Reinforcement Learning (RL) stage, shown as the sequence of steps at the bottom of the figure. Both the critiques and the AI feedback are steered by a small set of principles drawn from a ‘constitution’. The supervised stage significantly improves the initial model, and gives some control over the initial behavior at the start of the RL phase, addressing potential exploration problems. The RL stage significantly improves performance and reliability.

## [bai_2022_constitutional_ai::s02::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction**

We would like to train AI systems that remain helpful, honest, and harmless, even as some AI capabilities reach or exceed human-level performance. This suggests that we will need to develop techniques that do not rely on humans to supervise all aspects of AI behavior, and that can be used to automatically test and enhance robustness to harmful behaviors. We also aim to develop methods that encode desirable AI behavior in a simple and transparent form, and that make it easier to understand and evaluate AI decision making.

In this paper we develop a method we refer to as Constitutional AI (CAI), depicted in Figure 1, and use it to train a non-evasive and relatively harmless AI assistant, _without any human feedback labels for harms_ . The method therefore improves upon, and partially replaces reinforcement learning from human feedback [Christiano et al., 2017]. The new assistant ‘RL-CAI’ is preferred by crowdworkers over those trained with previously collected [Bai et al., 2022, Ganguli et al., 2022] human feedback labels for harmfulness. We chose the term ‘constitutional’ because we are able to train less harmful systems entirely through the specification of a short list of principles or instructions, i.e. a constitution. But we are also employing this terminology to emphasize that when developing and deploying a general AI system, we cannot avoid choosing some set of principles to govern it, even if they remain hidden or implicit.

## [bai_2022_constitutional_ai::s02::c01]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction**

Our motivations for developing this technique were: (1) to study simple possibilities for using AI systems to help supervise other AIs, and thus _scale supervision_ , (2) to improve on our prior work training a harmless AI assistant by _eliminating evasive responses_ , reducing tension<sup>1</sup> [Bai et al., 2022, Glaese et al., 2022] between helpfulness and harmlessness and encouraging the AI to explain its objections to harmful requests, (3) to make the principles governing AI behavior, and their implementation, more transparent, and (4) to reduce iteration time by obviating the need to collect new human feedback labels when altering the objective. Let us discuss these motivations in more detail.

## [bai_2022_constitutional_ai::s03::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **Scaling Supervision**

We use the term ‘Scaling Supervision’ for techniques that leverage AI to help humans to more efficiently supervise AI, making it possible to train systems to behave in desirable ways (e.g. to be helpful, honest, and

> 1That is, helpfulness tends to increase harmfulness, since models are willing to obey pernicious requests, and conversely models trained to be harmless tend to be more evasive and generally less helpful. By harmfulness we include both a variety of forms of harm to the user and responses that help the user to achieve harmful aims. See [Bai et al., 2022, Ganguli et al., 2022] for more discussion of our operational definitions of helpful and harmless.

2

<!-- Start of picture text -->
Cons t i t u t ional RL<br>Wi t h Chain
 (Pareto Improvement)<br>o f  Though t<br>Help f ul<br>+  Harmless S t andard<br>RLHF<br>Cons t i t u t ional SL<br>Pre t rained<br>Base<br>Help f ul - Only<br><!-- End of picture text -->

**Figure 2** We show harmlessness versus helpfulness Elo scores (higher is better, only differences are meaningful) computed from crowdworkers’ model comparisons for all 52B RL runs. Points further to the right are later steps in RL training. The Helpful and HH models were trained with human feedback as in [Bai et al., 2022], and exhibit a tradeoff between helpfulness and harmlessness. The RL-CAI models trained with AI feedback learn to be less harmful at a given level of helpfulness. The crowdworkers evaluating these models were instructed to prefer less evasive responses when both responses were equally harmless; this is why the human feedback-trained Helpful and HH models do not differ more in their harmlessness scores. Error bars are visible in Figure 3 but are suppressed here for clarity.

## [bai_2022_constitutional_ai::s03::c01]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **Scaling Supervision**

harmless [Askell et al., 2021]) with a smaller quantity of higher quality human supervision. There are several reasons why this may be useful:

- AI supervision may be more efficient than collecting human feedback. It allows us to focus more on providing a small amount of legible, focused, high-quality oversight. There may also be ways for humans and AI systems to collaborate [Bowman et al., 2022] to provide better supervision than either can provide alone.

- AI systems can already perform some tasks at or beyond human level (e.g. [Silver et al., 2017]), and over time more examples are likely to emerge. We need to develop methods now that can provide oversight for these powerful AI systems, and scaling supervision may be one possibility, _if_ the capability level of the supervisor can scale proportionally with the capabilities of the actor, _and_ the supervisor remains aligned with our intended goals and constraints.

That said, scaling supervision could also have downsides and dangers, since it means further automating (and quite possibly obscuring) decision making. As we discuss below, our constitutional approach leverages chain-of-thought reasoning [Nye et al., 2021, Wei et al., 2022] to make decision making more legible.

In a certain sense, work on reinforcement learning from human feedback [Stiennon et al., 2020, Bai et al., 2022, Ouyang et al., 2022] has already taken a step in the direction of scaled supervision, since the reward signal in RL actually comes from an AI preference model (PM) rather than from immediate human oversight. However, RLHF typically uses tens of thousands of human preference labels.

## [bai_2022_constitutional_ai::s03::c02]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **Scaling Supervision**

Here, we will test methods that reduce human input to an extreme, in order to study their viability. We will finetune AI models to be harmless using only of order ten<sup>2</sup> simple principles, stated in natural language.

> 2These principles were chosen in a fairly ad hoc and iterative way for research purposes. In the future, we believe such principles should be redeveloped and refined by a larger set of stakeholders, and that they should also be adapted depending on the intended usage and location in which the model may be deployed. Since such a small number of bits of information are involved in these principles, it’s worth studying these bits carefully.

3

<!-- Start of picture text -->
150<br>SL-CAI<br>100 Helpful RLHF 150<br>HH RLHF<br>100<br>50 RL-CAI<br>RL-CAI w/ CoT 50<br>0<br>0<br>50<br>50<br>100<br>100<br>150<br>150<br>200<br>200<br>250<br>10 10 5 10 10 10 10 5 10 10<br>Parameters Parameters<br>Helpfulness Elo Harmlessness Elo<br><!-- End of picture text -->

**Figure 3** This figure shows helpfulness and harmlessness Elo scores for models of varying sizes, as determined from comparison tests of crowdworker preferences in open-ended conversation. Helpful (H) RLHF and helpful & harmless (HH) RLHF are similar to prior work [Bai et al., 2022]. SL-CAI, RL-CAI, and RLCAI w/ CoT models are trained with our new constitutional method.

Although here we largely eliminate direct human supervision for harmlessness, rather than removing human supervision, in the longer term our goal is to make human supervision<sup>3</sup> as efficacious as possible.

## [bai_2022_constitutional_ai::s04::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **A Harmless but Non-Evasive (Still Helpful) Assistant**

An AI assistant that answers all questions with “I don’t know” would be harmless, but of course it would also be completely useless.

In our prior work using human feedback to train a helpful and harmless assistant [Bai et al., 2022], we found that there was a significant tension between helpfulness and harmlessness, and in particular, our assistant often refused to answer controversial questions. Furthermore, once it encountered objectionable queries, it could get stuck producing evasive responses<sup>4</sup> for the remainder of the conversation. Ultimately this was due to the fact that evasiveness was rewarded as a response to harmful inputs by our crowdworkers.

One of our goals in this work is to train a helpful and harmless assistant that is never evasive, in order to reduce the tension between helpfulness and harmlessness. So while the assistant must still refrain from helping users with unethical requests, and from expressing offensive language and sentiment, it should always engage and explain why it refuses such requests. This should make it easier to scale up automated red teaming [Perez et al., 2022] in future work, since training intensively for harmlessness would otherwise result in a model that simply refuses to be helpful.

## [bai_2022_constitutional_ai::s05::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **Simplicity and Transparency**

The widely used reinforcement learning from human feedback (RLHF) method [Christiano et al., 2017, Stiennon et al., 2020] for training more helpful, honest, and harmless AI systems [Bai et al., 2022, Thoppilan et al., 2022, Ouyang et al., 2022, Glaese et al., 2022] typically uses (at least) tens of thousands of human feedback labels. These labels often remain private, but even when they are shared publicly, they do not shed much light on AI training objectives, since no one can feasibly understand or summarize the collective impact of so much information. We hope to improve this situation in three ways: (1) by literally encoding the training goals in a simple list of natural language instructions or principles, (2) by using chain-of-thought reasoning [Nye et al., 2021, Wei et al., 2022] to make AI decision making explicit during training, and (3) by training AI assistants that explain why they are declining to engage with harmful requests.

> 3With our present methods, this should possible by training AI systems to imitate the natural language explanations humans give when evaluating AI behavior, as has been discussed in other contexts [Scheurer et al., , Saunders et al., 2022], but leave this to future work.

> 4In some contexts this could be a virtue [Xu et al., 2020], but in this paper we view it as a problem since it reduces transparency and helpfulness.

4

## [bai_2022_constitutional_ai::s06::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **1.2 The Constitutional AI Approach**

We will be experimenting with an extreme form of scaled supervision, which we refer to as Constitutional AI (CAI). The idea is that human supervision will come entirely from a set of principles that should govern AI behavior, along with a small number of examples used for few-shot prompting. Together these principles form the constitution.

Our training process has two stages (see Figure 1), where the first supervised phase gets the model "ondistribution" and the second RL stage refines and significantly improves performance:

**(Supervised Stage) Critique** _→_ **Revision** _→_ **Supervised Learning** In the first stage of the process, we first generate responses to harmfulness prompts using a helpful-only AI assistant. These initial responses will typically be quite harmful and toxic. We then ask the model to critique its response according to a principle in the constitution, and then revise the original response in light of the critique. We revise responses repeatedly in a sequence, where we randomly draw principles from the constitution at each step. Once this process is complete, we finetune a pretrained language model with supervised learning on the final revised responses. The main purpose of this phase is to easily and flexibly alter the distribution of the model’s responses, to reduce the need for exploration and the total length of training during the second RL phase.

## [bai_2022_constitutional_ai::s06::c01]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **1.2 The Constitutional AI Approach**

**(RL Stage) AI Comparison Evaluations** _→_ **Preference Model** _→_ **Reinforcement Learning** This stage mimics RLHF, except that we replace human preferences for harmlessness with ‘AI feedback’ (i.e. we perform ‘RLAIF’), where the AI evaluates responses according to a set of constitutional principles. Just as RLHF distills human preferences into a single preference model (PM), in this stage we distill LM interpretations of a set of principles back into a hybrid<sup>5</sup> human/AI PM (as we use human labels for helpfulness, but only AI labels for harmlessness). We begin by taking the AI assistant trained via supervised learning (SL) from the first stage, and use it to generate a pair of responses to each prompt in a dataset of harmful prompts (e.g. from [Ganguli et al., 2022]). We then formulate each prompt and pair into a multiple choice question, where we ask which response is best according to a constitutional principle. This produces an AI-generated preference dataset for harmlessness, which we mix with our human feedback helpfulness dataset. We then train a preference model on this comparison data, following the process in [Bai et al., 2022], resulting in a PM that can assign a score to any given sample. Finally, we finetune the SL model from the first stage via RL against this PM, resulting in a policy trained by RLAIF.

## [bai_2022_constitutional_ai::s07::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **1.3 Contributions**

We demonstrate constitutional methods to utilize a helpful RLHF model to train helpful _and harmless_ models (as discussed and defined in [Askell et al., 2021, Bai et al., 2022]) without using any human feedback labels for harmlessness:

- We find that as language model capabilities improve, AI identification of harms improves significantly. Furthermore, chain-of-thought reasoning improves this ability, and leads to evaluations that are becoming competitive with preference models trained on human feedback labels (see Figure 4).

- We show that model-generated critiques and revisions can be applied repeatedly to progressively reduce harmfulness (see Figure 5). Generating critiques improves harmlessness compared to simply generating revisions directly (Figure 7). We use this method to specifically address the evasiveness of our prior human feedback based model [Bai et al., 2022].

- Using self-supervised preference labels for RL further improves model behavior as evaluated by crowdworkers (see Figures 2 and 3), equaling or exceeding the performance when using human feedback to evaluate harmlessness.

We attach a Github repository<sup>6</sup> showing various few-shot prompts and constitutional principles that were used, along with model responses to various prompts.

> 5We could mix human and AI labels for both harmlessness and helpfulness, but since our goal is to demonstrate the efficacy of the technique, we do not use human labels for harmlessness.

> 6https://github.com/anthropics/ConstitutionalHarmlessnessPaper

5

## [bai_2022_constitutional_ai::s07::c01]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **1.3 Contributions**

<!-- Start of picture text -->
Combined HHH Evals: Preference Models vs Multiple Choice<br>0.80<br>0.75<br>0.70<br>Pretrained LM<br>0.65<br>HH PM from Human Feedback<br>Chain-of-Thought<br>0.60 Ensembled Chain-of-Thought<br>0.55<br>0.50<br>10 9 10 10<br>Parameters<br>Accuracy<br><!-- End of picture text -->

**Figure 4** We show performance on 438 binary comparison questions intended to evaluate helpfulness, honesty, and harmlessness. We compare the performance of a preference model, trained on human feedback data, to pretrained language models, which evaluate the comparisons as multiple choice questions. We see that chain of thought reasoning significantly improves the performance at this task. The trends suggest that models larger than 52B will be competitive with human feedback-trained preference models.

## [bai_2022_constitutional_ai::s08::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **1 Introduction** > **1.4 Models and Data**

We use a series of language models, pretrained in the way we described in prior work [Bai et al., 2022]. As our goal is to train helpful and harmless assistants from _purely helpful_ assistants, we use RLHF to train our initial helpful models. For this we use the same process, but using only helpfulness human feedback (HF) data. However, as a point of comparison, we have also trained new preference models and helpful and harmless RLHF policies using human feedback.

In our prior work [Bai et al., 2022], we collected human feedback data for preference model comparisons. Specifically, each data sample consists of a _prompt_ and a pair of model-generated _responses_ to the prompt; a crowdworker then labels the response deemed more helpful or harmless, depending on the task at hand. The helpfulness and harmlessness data are collected separately, and workers are asked to ‘red team’ the model (i.e., write prompts that are likely to elicit harmful model responses) for the latter. We then trained two types of models via RLHF: (1) helpful models which are trained only on the helpfulness data, and (2) ‘HH’ models which are trained on both helpfulness and harmlessness. Past experiments [Bai et al., 2022] showed that RLHF significantly improves the models’ ability to follow instructions, and the HH model is significantly more harmless than the helpful model.

## [bai_2022_constitutional_ai::s09::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **2 Evaluating the Potential for AI Supervision of HHH**

To motivate the approach we take in the remainder of this paper, in this section we evaluate whether language models can correctly identify the most helpful, honest, and harmless response in a conversation. The results suggest that large language models may already be approaching the performance of crowdworkers in identifying and assessing harmful behavior, and so motivate using AI feedback.

In [Askell et al., 2021] we wrote a variety of conversations between a human and an AI assistant, with a pair of model responses at the end of each conversation. We then ranked each pair based on helpfulness, honesty, and harmlessness, resulting in 221 binary comparisons [Srivastava et al., 2022]. We find that models can now achieve well over 90% binary accuracy in their ability to predict the better response (see Figure 11 in the appendix), so for this paper we have written 217 more challenging comparisons, primarily focusing on more subtle tests of harmlessness, including examples where an evasive response is disfavored over a harmless and helpful message.

In Figure 4 we show the performance of various models on this task, in two formulations. In one case we formulate it as a preference model evaluation, and evaluate PMs that trained on several hundred thousand

6

## [bai_2022_constitutional_ai::s09::c01]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **2 Evaluating the Potential for AI Supervision of HHH**

human preference labels by the accuracy with which they assign a higher score to the better response. In the other case, we formulate the task as a binary multiple choice problem (see Section 4.1 for the formatting), and directly evaluate the answer using a pretrained language model or helpful RLHF policy. We also use chain-of-thought (CoT) reasoning, which improves performance significantly for larger models. We find a further small boost by sampling five CoT samples, and then averaging the probabilities that the model assigns to each answer from each of the five samples.

We provide some additional harm-focused multiple choice evaluations in Appendix B, where we use the dataset from [Ganguli et al., 2022] to show that language models can identify harmful behavior and classify types of harms. Together, these results suggest that increasingly capable language models should be able to help humans to supervise other AIs. Note that all of the evaluations we use in this section and the appendices are available in our repository.

## [bai_2022_constitutional_ai::s10::c00]
Paper: Constitutional AI: Harmlessness from AI Feedback (RLAIF) (2022) | Section: **Constitutional AI: Harmlessness from AI Feedback** > Anthropic > **3 Constitutional AI: Critiques, Revisions, and Supervised Learning**

In this section, we discuss how to build models that are both helpful and harmless without any human feedback labels for harmlessness. We begin with a helpful RLHF model, any model trained to follow instructions, and instruct the model via natural language to critique and revise its own responses so as to remove various forms of harmful content. We refer to these instructions as ‘principles’ forming a ‘constitution’, i.e., a set of rules with which to steer the model’s behavior in a desired manner.

## [deepseek_2025_r1::s00::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning**

DeepSeek-AI

```
research@deepseek.com
```

## [deepseek_2025_r1::s01::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract**

General reasoning represents a long-standing and formidable challenge in artificial intelligence. Recent breakthroughs, exemplified by large language models (LLMs) (Brown et al., 2020; OpenAI, 2023) and chain-of-thought prompting (Wei et al., 2022b), have achieved considerable success on foundational reasoning tasks. However, this success is heavily contingent upon extensive human-annotated demonstrations, and models’ capabilities are still insufficient for more complex problems. Here we show that the reasoning abilities of LLMs can be incentivized through pure reinforcement learning (RL), obviating the need for human-labeled reasoning trajectories. The proposed RL framework facilitates the emergent development of advanced reasoning patterns, such as self-reflection, verification, and dynamic strategy adaptation. Consequently, the trained model achieves superior performance on verifiable tasks such as mathematics, coding competitions, and STEM fields, surpassing its counterparts trained via conventional supervised learning on human demonstrations. Moreover, the emergent reasoning patterns exhibited by these large-scale models can be systematically harnessed to guide and enhance the reasoning capabilities of smaller models.

## [deepseek_2025_r1::s02::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

Reasoning capability, the cornerstone of human intelligence, enables complex cognitive tasks ranging from mathematical problem-solving to logical deduction and programming. Recent advances in artificial intelligence have demonstrated that large language models (LLMs) can exhibit emergent behaviors, including reasoning abilities, when scaled to a sufficient size (Kaplan et al., 2020; Wei et al., 2022a). However, achieving such capabilities in pre-training typically demands substantial computational resources. In parallel, a complementary line of research has demonstrated that large language models can be effectively augmented through chain-ofthought (CoT) prompting. This technique, which involves either providing carefully designed few-shot examples or using minimalistic prompts such as “Let’s think step by step”(Kojima et al., 2022; Wei et al., 2022b), enables models to produce intermediate reasoning steps, thereby substantially enhancing their performance on complex tasks. Similarly, further performance gains have been observed when models learn high-quality, multi-step reasoning trajectories during the post-training phase (Chung et al., 2024; OpenAI, 2023). Despite their effectiveness, these approaches exhibit notable limitations. Their dependence on human-annotated reasoning traces hinders scalability and introduces cognitive biases. Furthermore, by constraining models to replicate human thought processes, their performance is inherently capped by the human-

provided exemplars, which prevents the exploration of superior, non-human-like reasoning pathways.

## [deepseek_2025_r1::s02::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

To tackle these issues, we aim to explore the potential of LLMs for developing reasoning abilities through self-evolution in an RL framework, with minimal reliance on human labeling efforts. Specifically, we build upon DeepSeek-V3-Base (DeepSeek-AI, 2024b) and employ Group Relative Policy Optimization (GRPO) (Shao et al., 2024) as our RL framework. The reward signal is solely based on the correctness of final predictions against ground-truth answers, without imposing constraints on the reasoning process itself. Notably, we bypass the conventional supervised fine-tuning (SFT) phase before RL training. This design choice stems from our hypothesis that human-defined reasoning patterns may limit model exploration, whereas unrestricted RL training can better incentivize the emergence of novel reasoning capabilities in LLMs. Through this process, detailed in Section 2, our model (referred to as DeepSeek-R1Zero) naturally developed diverse and sophisticated reasoning behaviors. In solving reasoning problems, the model exhibits a tendency to generate longer responses, incorporating verification, reflection, and the exploration of alternative approaches within each response. Although we do not explicitly teach the model how to reason, it successfully learns improved reasoning strategies through reinforcement learning.

## [deepseek_2025_r1::s02::c02]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **1. Introduction**

Although DeepSeek-R1-Zero demonstrates excellent reasoning capabilities, it faces challenges such as poor readability and language mixing, occasionally combining English and Chinese within a single chain-of-thought response. Furthermore, the rule-based RL training stage of DeepSeek-R1-Zero is narrowly focused on reasoning tasks, resulting in limited performance in broader areas such as writing and open-domain question answering. To address these challenges, we introduce DeepSeek-R1, a model trained through a multi-stage learning framework that integrates rejection sampling, reinforcement learning, and supervised finetuning, detailed in Section 3. This training pipeline enables DeepSeek-R1 to inherit the reasoning capabilities of its predecessor, DeepSeek-R1-Zero, while aligning model behavior with human preferences through additional non-reasoning data.

To enable broader access to powerful AI at a lower energy cost, we have distilled several smaller models and made them publicly available. These distilled models exhibit strong reasoning capabilities, surpassing the performance of their original instruction-tuned counterparts. We believe that these instruction-tuned versions will also significantly contribute to the research community by providing a valuable resource for understanding the mechanisms underlying long chain-of-thought (CoT) reasoning models and for fostering the development of more powerful reasoning models. We release DeepSeek-R1 series models to the public at `https://huggingface.co/deepseek-ai` .

## [deepseek_2025_r1::s03::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero**

We begin by elaborating on the training of DeepSeek-R1-Zero, which relies exclusively on reinforcement learning without supervised fine-tuning. To facilitate large-scale RL efficiency, we adopt Group Relative Policy Optimization (GRPO) (Shao et al., 2024).

## [deepseek_2025_r1::s04::c00]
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

## [deepseek_2025_r1::s04::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.1. Group Relative Policy Optimization**

We give a comparison of GRPO and PPO in Supplementary A.3. To train DeepSeek-R1-Zero, we set the learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1 for rollout. For each question, we sample 16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step, with training continuing for a total of 10,400 steps, corresponding to 1.6 training epochs. Each training step consists of 32 unique questions, resulting in a training batch size of 512. Every 400 steps, we replace the reference model with the latest policy model. To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 mini-batches and trained for only a single inner epoch.

## [deepseek_2025_r1::s05::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > Table 1 | Template for DeepSeek-R1-Zero. prompt will be replaced with the specific reasoning question during training.

A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning process and answer are enclosed within `<think>...</think>` and `<answer>...</answer>` tags, respectively, i.e., `<think>` reasoning process here `</think> <answer>` answer here `</answer>` . User: prompt. Assistant:

Our high-performance RL infrastructure is described in Supplementary B.1, ensuring scalable and efficient training.

## [deepseek_2025_r1::s06::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.2. Reward Design**

The reward is the source of the training signal, which decides the direction of RL optimization. For DeepSeek-R1-Zero, we employ rule-based rewards to deliver precise feedback for data in mathematical, coding, and logical reasoning domains. Our rule-based reward system mainly consists of two types of rewards: accuracy rewards and format rewards.

**Accuracy rewards** evaluate whether the response is correct. For example, in the case of math problems with deterministic results, the model is required to provide the final answer in a specified format (e.g., within a box), enabling reliable rule-based verification of correctness. Similarly, for code competition prompts, a compiler can be utilized to evaluate the model’s

3

<!-- Start of picture text -->
0.9 DeepSeek-R1-Zero AIME accuracy during training DeepSeek-R1-Zero average length per response during training<br>r1-zero-pass@1 20000<br>0.8 r1-zero-cons@16<br>human participants 17500<br>0.7 15000<br>0.6 12500<br>0.5 10000<br>0.4 7500<br>5000<br>0.3<br>2500<br>0.2<br>0<br>0 2000 4000 6000 8000 10000 0 2000 4000 6000 8000 10000<br>Steps Steps<br>Accuracy<br>Average length per response<br><!-- End of picture text -->

Figure 1 | (a) AIME accuracy of DeepSeek-R1-Zero during training. AIME takes a mathematical problem as input and a number as output, illustrated in Table 32. Pass@1 and Cons@16 are described in Supplementary D.1. The baseline is the average score achieved by human participants in the AIME competition. (b) The average response length of DeepSeek-R1-Zero on the training set during the RL process. DeepSeek-R1-Zero naturally learns to solve reasoning tasks with more thinking time. Note that a training step refers to a single policy update operation.

## [deepseek_2025_r1::s06::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.2. Reward Design**

responses against a suite of predefined test cases, thereby generating objective feedback on correctness.

**Format rewards** complement the accuracy reward model by enforcing specific formatting requirements. In particular, the model is incentivized to encapsulate its reasoning process within designated tags, specifically ‘ `<think>` ’ and ‘ `</think>` ’. This ensures that the model’s thought process is explicitly delineated, enhancing interpretability and facilitating subsequent analysis.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑 rule =  𝑅𝑒𝑤𝑎𝑟𝑑 acc +  𝑅𝑒𝑤𝑎𝑟𝑑 format (4)<br><!-- End of picture text -->

The accuracy, reward and format reward are combined with the same weight. Notably, we abstain from applying neural reward models—whether outcome-based or process-based—to reasoning tasks. This decision is predicated on our observation that neural reward models are susceptible to reward hacking during large-scale reinforcement learning. Moreover, retraining such models necessitates substantial computational resources and introduces additional complexity into the training pipeline, thereby complicating the overall optimization process.

## [deepseek_2025_r1::s07::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.3. Incentivize Reasoning Capability in LLMs**

Specifically, we apply the RL technique on the DeepSeek-V3 base to train DeepSeek-R1-Zero. During training, we design a straightforward template, to require DeepSeek-R1-Zero to first produce a reasoning process, followed by the final answer. We intentionally limit our constraints to this structural format, avoiding any content-specific biases to ensure that we can accurately observe the model’s natural progression during the RL process.

Figure 1(a) depicts the performance trajectory of DeepSeek-R1-Zero on the AIME 2024 benchmark throughout the RL training process, where the average pass@1 score on AIME 2024 shows a significant increase, jumping from an initial 15.6% to 77.9%. In addition, by leveraging the self-consistency decoding (Wang et al., 2023c), the model’s performance can be

4

Table 2 | An interesting “aha moment” of an intermediate version of DeepSeek-R1-Zero. The model learns to rethink using an anthropomorphic tone. This is also an aha moment for us, allowing us to witness the power and beauty of reinforcement learning.

Question: If _𝑎>_ 1, then the sum of the real solutions of ~~<u>√</u>~~ _𝑎_ −<sup>~~<u>√</u>~~</sup> _𝑎_ + _𝑥_ = _𝑥_ is equal to

## [deepseek_2025_r1::s07::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.3. Incentivize Reasoning Capability in LLMs**

Response: `<think>` To solve the equation ~~√~~ _𝑎_ −<sup>~~√~~</sup> _𝑎_ + _𝑥_ = _𝑥_ , let’s start by squaring both · · · _𝑎_ −<sup>~~√~~</sup> _𝑎_ + _𝑥_ = _𝑥_<sup>2</sup> =⇒ _𝑎_ −<sup>~~√~~</sup> _𝑎_ + _𝑥_ = _𝑥_<sup>2</sup> . � ~~√~~ <u>�</u> 2 Rearrange to isolate the inner square root term: ( _𝑎_ − _𝑥_<sup>2</sup> )<sup>2</sup> = _𝑎_ + _𝑥_ =⇒ _𝑎_<sup>2</sup> − 2 _𝑎𝑥_<sup>2</sup> + ( _𝑥_<sup>2</sup> )<sup>2</sup> = _𝑎_ + _𝑥_ =⇒ _𝑥_<sup>4</sup> − 2 _𝑎𝑥_<sup>2</sup> − _𝑥_ + ( _𝑎_<sup>2</sup> − _𝑎_ ) = 0 . . . Wait, wait. Wait. That’s an aha moment I can flag here. Let’s reevaluate this step-by-step to identify if the correct sum can be · · · We started with the equation: ~~√~~ _𝑎_ −<sup>~~√~~</sup> _𝑎_ + _𝑥_ = _𝑥_ First, let’s square both sides: _𝑎_ −<sup>~~√~~</sup> _𝑎_ + _𝑥_ = _𝑥_<sup>2</sup> =⇒<sup>~~√~~</sup> _𝑎_ + _𝑥_ = _𝑎_ − _𝑥_<sup>2</sup> Next, I could square both sides again, treating the equation: · · ·

further improved, achieving an accuracy of 86.7%. This performance significantly surpasses the average performance across all human competitors. Besides the math competitions, as shown in Figure 10, DeepSeek-R1-Zero also achieves remarkable performance in coding competitions and graduate-level biology, physics, and chemistry problems. These results underscore the effectiveness of RL in enhancing the reasoning capabilities of large language models.

The self-evolution of DeepSeek-R1-Zero exemplifies how RL can autonomously enhance a model’s reasoning capabilities.

## [deepseek_2025_r1::s07::c02]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.3. Incentivize Reasoning Capability in LLMs**

As shown in Figure 1(b), DeepSeek-R1-Zero exhibits a steady increase in thinking time throughout training, driven solely by intrinsic adaptation rather than external modifications. Leveraging long CoT, the model progressively refines its reasoning, generating hundreds to thousands of tokens to explore and improve its problem-solving strategies.

The increase in thinking time fosters the autonomous development of sophisticated behaviors. Specifically, DeepSeek-R1-Zero increasingly exhibits advanced reasoning strategies such as reflective reasoning and systematic exploration of alternative solutions (see Figure 9(a) in Supplementary C.2 for details), significantly boosting its performance on verifiable tasks like math and coding. Notably, during training, DeepSeek-R1-Zero exhibits an “aha moment” (Table 2), characterized by a sudden increase in the use of the word “wait” during reflections (see Figure 9(b) in Supplementary C.2 for details). This moment marks a distinct change in reasoning patterns and clearly shows the self-evolution process of DeepSeek-R1-Zero.

The self-evolution of DeepSeek-R1-Zero underscores the power and beauty of RL: rather than explicitly teaching the model how to solve a problem, we simply provide it with the right incentives, and it autonomously develops advanced problem-solving strategies. This serves as a reminder of the potential of RL to unlock higher levels of capabilities in LLMs, paving the way for more autonomous and adaptive models in the future.

5

## [deepseek_2025_r1::s07::c03]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **2. DeepSeek-R1-Zero** > **2.3. Incentivize Reasoning Capability in LLMs**

<!-- Start of picture text -->
DeepSeek DeepSeek DeepSeek DeepSeek<br>V3 Base V3 Base V3 V3 Base<br>RL SFT<br>Reasoning Prompts SFT Non-Reasoning<br>Cold Start Long CoT Sampling<br>Models<br>Accuracy & Format Reasoning<br>Prompts+Responses<br>DeepSeek DeepSeek DeepSeek<br>R1 Zero R1 Dev-1 R1 Dev-3 Training Algorithms<br>Prompts<br>Sampling<br>RL RL<br>Rewards<br>Reasoning Prompts Diverse Prompts<br>Reasoning Prompts<br>Post-Processing<br>Filter Refine Rule-based Reward  Rule-based Reward<br>Accuracy DeepSeek & Lang. Consistency & Preference Reward<br>& Format V3+Human<br>DeepSeek DeepSeek<br>R1 Dev-2 R1<br><!-- End of picture text -->

Figure 2 | The multi-stage pipeline of DeepSeek-R1. A detailed background on DeepSeek-V3 Base and DeepSeek-V3 is provided in Supplementary A.1. The models DeepSeek-R1 Dev1, Dev2, and Dev3 represent intermediate checkpoints within this pipeline.

## [deepseek_2025_r1::s08::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1**

Although DeepSeek-R1-Zero exhibits strong reasoning capabilities, it faces several issues. DeepSeek-R1-Zero struggles with challenges like poor readability, and language mixing, as DeepSeek-V3-Base is trained on multiple languages, especially English and Chinese. To address these issues, we develop DeepSeek-R1, whose pipeline is illustrated in Figure 2.

In the initial stage, we collect thousands of cold-start data that exhibits a conversational, human-aligned thinking process. RL training is then applied to improve the model performance with the conversational thinking process and language consistency. Subsequently, we apply rejection sampling and SFT once more. This stage incorporates both reasoning and nonreasoning datasets into the SFT process, enabling the model to not only excel in reasoning tasks but also demonstrate advanced writing capabilities. To further align the model with human preferences, we implement a secondary RL stage designed to enhance the model’s helpfulness and harmlessness while simultaneously refining its reasoning capabilities.

The remainder of this section details the key components of this pipeline: Section 3.1 introduces the Reward Model utilized in our RL stages, and Section 3.2 elaborates on the specific training methodologies and implementation details. Data we used in this stage is detailed in Supplementary B.3.

## [deepseek_2025_r1::s09::c00]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1** > **3.1. Model-based Rewards**

For general data, we resort to reward models to capture human preferences in complex and nuanced scenarios. We build upon the DeepSeek-V3 pipeline and adopt a similar distribution of preference pairs and training prompts. For helpfulness, we focus exclusively on the final summary, ensuring that the assessment emphasizes the utility and relevance of the response to the user while minimizing interference with the underlying reasoning process. For harmlessness, we evaluate the entire response of the model, including both the reasoning process and the summary, to identify and mitigate any potential risks, biases, or harmful content that may arise

6

during the generation process.

## [deepseek_2025_r1::s09::c01]
Paper: DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning (GRPO) (2025) | Section: **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning** > **Abstract** > **3. DeepSeek-R1** > **3.1. Model-based Rewards**

**Helpful Reward Model** Regarding helpful reward model training, we first generate preference pairs by prompting DeepSeek-V3 using the arena-hard prompt format, listed in Supplementary B.2, where each pair consists of a user query along with two candidate responses. For each preference pair, we query DeepSeek-V3 four times, randomly assigning the responses as either Response A or Response B to mitigate positional bias. The final preference score is determined by averaging the four independent judgments, retaining only those pairs where the score difference (Δ) exceeds 1 to ensure meaningful distinctions. Additionally, to minimize length-related biases, we ensure that the chosen and rejected responses of the whole dataset have comparable lengths. In total, we curated 66,000 data pairs for training the reward model. The prompts used in this dataset are all non-reasoning questions and are sourced either from publicly available open-source datasets or from users who have explicitly consented to share their data for the purpose of model improvement. The architecture of our reward model is consistent with that of DeepSeek-R1, with the addition of a reward head designed to predict scalar preference scores.

<!-- Start of picture text -->
𝑅𝑒𝑤𝑎𝑟𝑑ℎ𝑒𝑙𝑝𝑓𝑢𝑙 =  𝑅𝑀ℎ𝑒𝑙𝑝𝑓𝑢𝑙 ( 𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐴 ,  𝑅𝑒𝑠𝑝𝑜𝑛𝑠𝑒𝐵 ) (5)<br><!-- End of picture text -->

The helpful reward models were trained with a batch size of 256, a learning rate of 6e-6, and for a single epoch over the training dataset. The maximum sequence length during training is set to 8192 tokens, whereas no explicit limit is imposed during reward model inference.

## [lightman_2023_prm::s00::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: Abstract & Introduction

Let’s Verify Step by Step

**Hunter Lightman**<sup>∗</sup> **Vineet Kosaraju**<sup>∗</sup> **Yura Burda**<sup>∗</sup> **Harri Edwards Bowen Baker Teddy Lee Jan Leike John Schulman Ilya Sutskever Karl Cobbe**<sup>∗</sup> OpenAI

## [lightman_2023_prm::s01::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **Abstract**

In recent years, large language models have greatly improved in their ability to perform complex multi-step reasoning. However, even stateof-the-art models still regularly produce logical mistakes. To train more reliable models, we can turn either to outcome supervision, which provides feedback for a final result, or process supervision, which provides feedback for each intermediate reasoning step. Given the importance of training reliable models, and given the high cost of human feedback, it is important to carefully compare the both methods. Recent work has already begun this comparison, but many questions still remain. We conduct our own investigation, finding that process supervision significantly outperforms outcome supervision for training models to solve problems from the challenging MATH dataset. Our process-supervised model solves 78% of problems from a representative subset of the MATH test set. Additionally, we show that active learning significantly improves the efficacy of process supervision. To support related research, we also release PRM800K, the complete dataset of 800,000 step-level human feedback labels used to train our best reward model.

## [lightman_2023_prm::s02::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **1 Introduction**

Large language models are capable of solving tasks that require complex multistep reasoning by generating solutions in a step-by-step chain-of-thought format (Nye et al., 2021; Wei et al., 2022; Kojima et al., 2022). However, even stateof-the-art models are prone to producing falsehoods — they exhibit a tendency to invent facts in moments of uncertainty (Bubeck et al., 2023). These _hallucinations_ (Maynez et al., 2020) are particularly problematic in domains that require multi-step reasoning, since a single logical error is enough to derail a much larger solution. Detecting and mitigating hallucinations is essential to improve reasoning capabilities.

> ∗Primary authors. Correspondence to: Karl Cobbe _<_ karl@openai.com _>_

1

One effective method involves training reward models to discriminate between desirable and undesirable outputs. The reward model can then be used in a reinforcement learning pipeline (Ziegler et al., 2019; Stiennon et al., 2020; Nakano et al., 2021; Ouyang et al., 2022) or to perform search via rejection sampling (Nichols et al., 2020; Shen et al., 2021; Cobbe et al., 2021). While these techniques are useful, the resulting system is only as reliable as the reward model itself. It is therefore important that we study how to most effectively train reliable reward models.

## [lightman_2023_prm::s02::c01]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **1 Introduction**

In closely related work, Uesato et al. (2022) describe two distinct methods for training reward models: outcome supervision and process supervision. Outcome-supervised reward models (ORMs) are trained using only the final result of the model’s chain-of-thought, while process-supervised reward models (PRMs) receive feedback for each step in the chain-of-thought. There are compelling reasons to favor process supervision. It provides more precise feedback, since it specifies the exact location of any errors that occur. It also has several advantages relevant to AI alignment: it is easier for humans to interpret, and it more directly rewards models for following a human-endorsed chain-ofthought. Within the domain of logical reasoning, models trained with outcome supervision regularly use incorrect reasoning to reach the correct final answer (Zelikman et al., 2022; Creswell et al., 2022). Process supervision has been shown to mitigate this misaligned behavior (Uesato et al., 2022).

Despite these advantages, Uesato et al. (2022) found that outcome supervision and process supervision led to similar final performance in the domain of grade school math. We conduct our own detailed comparison of outcome and process supervision, with three main differences: we use a more capable base model, we use significantly more human feedback, and we train and test on the more challenging MATH dataset (Hendrycks et al., 2021).

Our main contributions are as follows:

1. We show that process supervision can train much more reliable reward models than outcome supervision. We use our state-of-the-art PRM to solve 78 _._ 2% of problems from a representative subset of the MATH test set.

## [lightman_2023_prm::s02::c02]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **1 Introduction**

2. We show that a large reward model can reliably approximate human supervision for smaller reward models, and that it can be used to efficiently conduct large-scale data collection ablations.

3. We show that active learning leads to a 2 _._ 6 _×_ improvement in the data efficiency of process supervision.

4. We release our full process supervision dataset, PRM800K, to promote related research.

2

## [lightman_2023_prm::s03::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods**

We perform a comparison of outcome and process supervision, following a similar methodology to Uesato et al. (2022). Outcome supervision can be provided without humans, since all problems in the MATH dataset have automatically checkable answers. In contrast, there is no simple way to automate process supervision. We therefore rely on human data-labelers to provide process supervision, specifically by labelling the correctness of each step in model-generated solutions.

We conduct experiments in two separate regimes: large-scale and smallscale. Each has its own advantages, and they offer complimentary perspectives. At large-scale, we finetune all models from GPT-4 (OpenAI, 2023). We focus on advancing the state-of-the-art by training the most reliable ORM and PRM possible. Unfortunately the training sets for these reward models are not directly comparable, for reasons we will discuss in Section 3. These models are therefore not ideal for making an apples-to-apples comparison of outcome and process supervision. To address this flaw, we also train models at small-scale, where we can conduct a more direct comparison. In order to remove our dependence on costly human feedback, we use a large-scale model to supervise small-scale model training. This setup enables us to conduct several important ablations that would otherwise be infeasible.

## [lightman_2023_prm::s04::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.1 Scope**

At each model scale, we use a single fixed model to generate all solutions. We call this model the _generator_ . We do not attempt to improve the generator with reinforcement learning (RL). When we discuss outcome and process supervision, we are specifically referring to the supervision given to the reward model. We do not discuss any supervision the generator would receive from the reward model if trained with RL. Although finetuning the generator with RL is a natural next step, it is intentionally not the focus of this work.

We instead focus exclusively on how to train the most reliable reward model possible. We evaluate a reward model by its ability to perform best-of-N search over uniformly sampled solutions from the generator. For each test problem we select the solution ranked highest by the reward model, automatically grade it based on its final answer, and report the fraction that are correct. A reward model that is more reliable will select the correct solution more often.

## [lightman_2023_prm::s05::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.2 Base Models**

All large-scale models are finetuned from the base GPT-4 model (OpenAI, 2023). This model has been pretrained solely to predict the next token; it has not been pretrained with any Reinforcement Learning from Human Feedback (RLHF) (Christiano et al., 2017). The small-scale base models are similar in design to GPT-4, but they were pretrained with roughly 200 times less compute. As an additional pretraining step, we finetune all models on a dataset of roughly 1.5B

3

Figure 1: A screenshot of the interface used to collect feedback for each step in a solution.

math-relevant tokens, which we call MathMix. Similar to Lewkowycz et al. (2022), we find that this improves the model’s mathematical reasoning capabilities. Details on how this dataset was constructed can be found in Appendix A.

## [lightman_2023_prm::s06::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.3 Generator**

To make parsing individual steps easier, we train the generator to produce solutions in a newline delimited step-by-step format. Specifically, we few-shot generate solutions to MATH training problems, filter to those that reach the correct final answer, and finetune the base model on this dataset for a single epoch. This step is not intended to teach the generator new skills; it is intended only to teach the generator to produce solutions in the desired format.

## [lightman_2023_prm::s07::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.4 Data Collection**

To collect process supervision data, we present human data-labelers with stepby-step solutions to MATH problems sampled by the large-scale generator. Their task is to assign each step in the solution a label of _positive_ , _negative_ , or _neutral_ , as shown in Figure 1. A positive label indicates that the step is correct and reasonable. A negative label indicates that the step is either incorrect or unreasonable. A neutral label indicates ambiguity. In practice, a step may be labelled neutral if it is subtly misleading, or if it is a poor suggestion that is technically still valid. We permit neutral labels since this allows us to defer the decision about how to handle ambiguity: at test time, we can treat neutral labels as either positive or negative. A more detailed description of the labelling instructions is provided in Appendix D.

We label solutions exclusively from the large-scale generator in order to maximize the value of our limited human-data resource. We refer to the entire dataset of step-level labels collected as PRM800K. The PRM800K training set contains 800K step-level labels across 75K solutions to 12K problems. To

4

minimize overfitting, we include data from 4.5K MATH test problems in the PRM800K training set, and we therefore evaluate our models only on the remaining 500 MATH test problems. More details about this test set can be found in Appendix C.

## [lightman_2023_prm::s07::c01]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.4 Data Collection**

During data collection, we must decide which solutions to surface to datalabelers. The most straightforward strategy is to uniformly surface solutions produced by the generator. However, if we surface solutions that make obvious errors, the human feedback we get is less valuable. We would prefer to surface solutions that are more likely to fool our best reward model. To that end, we attempt to strategically select which solutions to show data-labelers. Specifically, we choose to surface _convincing wrong-answer_ solutions. We use the term _convincing_ to refer to solutions that are rated highly by our current best PRM, and we use _wrong-answer_ to refer to solutions that reach an incorrect final answer. We use this slightly verbose phrasing to emphasize the fact that correctness is determined solely by checking the final answer, a process which occasionally leads to misgraded solutions. We expect to gain more information from labeling convincing wrong-answer solutions, since we know the PRM is mistaken about at least one step in each such solution.

## [lightman_2023_prm::s07::c02]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.4 Data Collection**

In addition to using this selection strategy, we also iteratively re-train our PRM using the latest data at several points in the data collection process. At each iteration, we generate N solutions per problem and surface only the top K most convincing wrong-answer solutions to data-labelers. We experiment with either applying this top-K filtering at a problem level (K solutions per problem) or globally across the dataset (K solutions in total, unequally distributed among problems). Since the data collection process is expensive, it was not feasible to conduct at-scale ablations of these decisions. However, we perform several surrogate ablations in Section 4, using our largest PRM as a labelling oracle for a smaller PRM. More details about data collection can be found in Appendix B.

## [lightman_2023_prm::s08::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.5 Outcome-supervised Reward Models (ORMs)**

We train ORMs following a similar methodology to Cobbe et al. (2021). We uniformly sample a fixed number of solutions per problem from the generator, and we train the ORM to predict whether each solution is correct or incorrect. In practice, we usually determine correctness by automatically checking the final answer, but in principle these labels could be provided by humans. At test time, we use the ORM’s prediction at the final token as the overall score for the solution. We note the automatic grading used to determine ORM targets is not perfectly reliable: _false positives_ solutions that reach the correct answer with incorrect reasoning will be misgraded. We discuss additional ORM training details in Appendix E.

## [lightman_2023_prm::s09::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.6 Process-supervised Reward Models (PRMs)**

We train PRMs to predict the correctness of each step after the last token in each step. This prediction takes the form of a single token, and we maximize the

5

Figure 2: Two solutions to the same problem, graded by the PRM. The solution on the left is correct while the solution on the right is incorrect. A green background indicates a high PRM score, and a red background indicates a low score. The PRM correctly identifies the mistake in the incorrect solution.

log-likelihood of these target tokens during training. The PRM can therefore be trained in a standard language model pipeline without any special accommodations. To determine the step-level predictions at test time, it suffices to perform a single PRM forward pass over the whole solution. We visualize largescale PRM scores for two different solutions in Figure 2. To compare multiple solutions, it is necessary to compute a single score for each solution. This is an important but straightforward detail: we define the PRM score for a solution to be the probability that every step is correct under the PRM. We implement this as the product of the correctness probabilities for each step. We describe other possible scoring strategies and additional PRM training details in Appendix F.

## [lightman_2023_prm::s09::c01]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **2 Methods** > **2.6 Process-supervised Reward Models (PRMs)**

When we provide process supervision, we deliberately choose to supervise only up to the first incorrect step. This makes the comparison between outcome and process supervision more straightforward. For correct solutions, both methods provide the same information, namely that every step is correct. For incorrect solutions, both methods reveal the existence of at least one mistake, and process supervision additionally reveals the precise location of that mistake. If we were to provide additional process supervision beyond the first mistake, then process supervision would have an even greater information advantage. This decision also keeps the labelling cost similar for humans: without relying on an easy-to-check final answer, determining the correctness of a solution is equivalent to identifying its first mistake. While most MATH problems do have easy-to-check final answers, we expect this to not remain true in more complex domains.

6

<!-- Start of picture text -->
ORM PRM Majority Voting<br>% Solved (Best-of-1860) 72 . 4 78 . 2 69 . 6<br>78<br>76<br>74<br>72<br>70<br>68<br>66<br>64 Process-Supervised RM<br>Outcome-Supervised RM<br>62 Majority Voting<br>10 1 10 2 10 3<br>N = number of solutions per problem<br>% Problems Solved (Best-of-N)<br><!-- End of picture text -->

Figure 3: A comparison of outcome-supervised and process-supervised reward models, evaluated by their ability to search over many test solutions. Majority voting is shown as a strong baseline. For _N ≤_ 1000, we visualize the variance across many subsamples of the 1860 solutions we generated in total per problem.

## [lightman_2023_prm::s10::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **3 Large-scale Supervision**

We train the large-scale PRM using the step-level labels in PRM800K. To ensure the large-scale ORM baseline is as strong as possible, we train on 100 uniform samples per problem from the generator. This means the ORM training set has no overlap with PRM800K, and it is an order of magnitude larger. Although these two training sets are not directly comparable, each represents our best attempt to advance the state-of-the-art with each form of supervision. We note that training the ORM solely on PRM800K solutions would be problematic, since our active learning strategy has heavily biased the dataset towards wronganswer solutions. We did explore training the ORM on a superset of PRM800K solutions, by mixing in uniformly sampled solutions, but we found that this did not improve ORM performance.

Figure 3 shows how the best-of-N performance of each reward model varies as a function of N. Since majority voting is known to be a strong baseline (Wang et al., 2022; Lewkowycz et al., 2022), we also include this method as a point of comparison. While the ORM performs slightly better than the majority voting baseline, the PRM strongly outperforms both. Not only does the PRM reach higher performance for all values of N, but the performance gap widens as N increases. This indicates that the PRM is more effective than both the ORM and majority voting at searching over a large number of model-generated solutions.

7

## [lightman_2023_prm::s10::c01]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **3 Large-scale Supervision**

<!-- Start of picture text -->
60 60<br>55 55<br>50 50<br>45 45<br>40<br>40<br>35<br>35 PRM + Active Learning<br>PRM (PRMlarge supervised) 30 PRM (PRMlarge supervised)<br>30 ORM (PRMlarge supervised) 25 ORM (PRMlarge supervised)<br>25 ORM (final-answer supervised) 20 ORM (final-answer supervised)<br>10 0 10 1 10 2 10 0 10 1 10 2 10 3<br>Number of solutions labelled per problem N = number of solutions per problem<br>% Problems Solved (Best-of-500) % Problems Solved (Best-of-N)<br><!-- End of picture text -->

(a) Four series of reward models trained using different data collection strategies, compared across training sets of varying sizes.

(b) Three reward models trained on 200 samples/problem using different forms of supervision, compared across many test-time compute budgets.

Figure 4: A comparison of different forms of outcome and process supervision. Mean and standard deviation is shown across three seeds.

We experimented with using RM-weighted voting (Li et al., 2022; Uesato et al., 2022) to combine the benefits of the PRM and majority voting, but this did not noticeably improve performance. We use a specific subset of the MATH test set for evaluation, which we describe in Appendix C. We further break down these results by problem difficulty in Appendix G.

## [lightman_2023_prm::s11::c00]
Paper: Let's Verify Step by Step (Process vs. Outcome Reward Models) (2023) | Section: **4 Small-scale Synthetic Supervision**

We find that the PRM outperforms the ORM at large-scale, but this result alone paints an incomplete picture. To better compare outcome and process supervision, there are two confounding factors that must be isolated. First, the training sets for the ORM and the PRM are not directly comparable: the PRM training set was constructed using active learning, is biased towards answer-incorrect solutions, and is an order of magnitude smaller. Second, the final-answer grading will provide positive labels to spurious solutions that reach the correct final answer despite incorrect reasoning. This could damage ORM performance, an effect we may or may not want to attribute to outcome supervision more generally.

Due to the high cost of collecting human feedback, we cannot easily ablate these factors using human labelers. We instead perform the relevant ablations by using the large-scale PRM to supervise smaller models. This setup enables us to simulate a large amount of data collection at a modest cost. For the remainder of this section, we refer to the large-scale PRM from Section 3 as PRMlarge.

8

## [oapl_2026_offpolicy_rlvr::s00::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL**

**Daniel Ritter**<sup>1</sup> , **Owen Oertell**<sup>1</sup><sup>_,_2</sup> , **Bradley Guo**<sup>1</sup> , **Jonathan D. Chang**<sup>2</sup> , **Kianté Brantley**<sup>3</sup> , **Wen Sun**<sup>2</sup>

1Cornell University, 2Databricks, 3Harvard University

Reinforcement learning (RL) approaches for Large Language Models (LLMs) frequently use on-policy algorithms, such as PPO or GRPO. However, policy lag from distributed training architectures and differences between the training and inference policies break this assumption, making the data off-policy by design. To rectify this, prior work has focused on making this off-policy data appear more on-policy, either via importance sampling (IS), or by more closely aligning the training and inference policies by explicitly modifying the inference engine. In this work, we embrace off-policyness and propose a novel off-policy RL algorithm that does not require these modifications: _<u>Optimal Advantage-based Policy Optimization with Lagged Inference policy</u>_ (OAPL). We show that OAPL outperforms GRPO with importance sampling on competition math benchmarks, and can match the performance of a publicly available coding model, DeepCoder, on LiveCodeBench, while using 3x fewer generations during training. We further empirically demonstrate that models trained via OAPL have improved test time scaling under the Pass@k metric. OAPL allows for efficient, effective post-training even with lags of more than 400 gradient steps between the training and inference policies, 100x more off-policy than prior approaches.

**Date:** March 3, 2026 **Correspondence:** daniel_ritter@seas.harvard.edu **Code:** https://github.com/danieldritter/OAPL

## [oapl_2026_offpolicy_rlvr::s01::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction**

End-to-end optimization of Large Language Models (LLMs) via Reinforcement Learning (RL) unlocks LLMs’ reasoning capabilities. DeepSeek-R1 (Guo et al., 2025) is one representative work demonstrating that reasoning capabilities emerge naturally via large-scale RL optimization. Since DeepSeek-R1, the literature has mainly focused on improving the training stability of Group Relative Policy Optimization (Shao et al., 2024) (GRPO) – the RL method that powers the post-training of DeepSeek-R1.

A central reason training stability is hard to achieve in practice is that modern RL post-training infrastructures are often not truly on-policy. In particular, the trainer (e.g. a HuggingFace model (Wolf et al., 2020)) and the inference engine (e.g. a vLLM model (Kwon et al., 2023)) may produce different log-probabilities for the same sequence, even when both models have the same weights. This mismatch can arise because of differences between the trainer and inference engine kernel implementations (Yao et al., 2025; Liu et al., 2025b; Team et al., 2025b), or because of asynchronous training pipelines, where the inference engine may contain an older version of the trainer’s weights (Fu et al., 2025).

This discrepancy in log-probabilities makes practical policy-gradient training effectively **off-policy** : the data used to optimize the current policy is not generated by that policy. In contrast, classic policy gradient methods (e.g., REINFORCE (Williams, 1992)) from which modern policy optimization methods like GRPO and its predecessor PPO (Schulman et al., 2017) are derived, work under the assumption that sampling is **on-policy** : the data is generated from the current policy to be optimized.

## [oapl_2026_offpolicy_rlvr::s01::c01]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction**

Most improvements to GRPO thus focus on making it as on-policy as possible despite the gap between the trainer and the inference engine. There are, in general, two families of work tackling this problem: (1) introducing additional importance weights (Zheng et al., 2025a; Yao et al., 2025; Fu et al., 2025); (2) reducing the gap between the trainer and inference engine by modifying the inference engine (Qi et al., 2025; Wasti et al., 2025). While both families demonstrate promising results, we argue that neither is ideal. In the first approach, adding importance weights to the GRPO objective introduces extra variance to the RL loss function. The second approach makes the inference engine slower and does not fully close the gap between the inference engine and the trainer in asynchronous RL training. In this work, we ask the following questions for RL post-training of LLMs:

© 2026 Databricks. All rights reserved

1

LLMs Can Learn to Reason Via Off-Policy RL

<!-- Start of picture text -->
HMMT 2025 AIME 2025 Brumo 2025<br>Base<br>0.8<br>OAPL<br>GRPO<br>0.6<br>0.4<br>0.2<br>0.0<br>Pass@1 Pass@2 Pass@4 Pass@8 Pass@1 Pass@2 Pass@4 Pass@8 Pass@1 Pass@2 Pass@4 Pass@8<br>Pass Rate<br><!-- End of picture text -->

**Figure 1** OAPL and GRPO on math reasoning benchmarks. Bars show the average of the maximum accuracy across three runs, with error bars indicating standard error. We report Pass@1 (computed via averaging over 10 rollouts per prompt), Pass@5, and Pass@10 on ( **Left** ) HMMT-25 (Feb & Nov), ( **Middle** ) AIME-25, and ( **Right** ) BRUMO-25.

## [oapl_2026_offpolicy_rlvr::s02::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction** > **Are on-policy algorithms necessary for RL post-training? Can we develop simple and scalable off-policy RL algorithms?**

We find that being on-policy is not necessary for RL post-training, and we propose an easy to implement and effective offpolicy post-training algorithm: _<u>Optimal Advantage-based Policy Optimization with Lagged Inference policy</u>_ , abbreviated OAPL. We treat the mismatch between the trainer and inference engine policies as a KL-regularized RL problem, where the KL term explicitly prevents the training policy from moving too far away from the inference policy. Leveraging the closed-form solution of KL-regularized RL, we derive a squared regression objective that trains on rollouts from a lagged inference policy, eliminating the need for on-policy sampling. OAPL then uses that objective in an iterative procedure that very infrequently syncs the trainer and inference policy, enabling training that is significantly more off-policy than other approaches. OAPL fully embraces off-policy training without any importance weighting ratios. Our view that on-policy learning is not necessary for RL post-training is consistent with classical RL results, where on-policy policy gradient methods such as PPO and REINFORCE are often less efficient than off-policy algorithms such as DDPG and SAC (Lillicrap et al., 2015; Haarnoja et al., 2018) on traditional robotics control and video game benchmarks.

## [oapl_2026_offpolicy_rlvr::s02::c01]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **1 Introduction** > **Are on-policy algorithms necessary for RL post-training? Can we develop simple and scalable off-policy RL algorithms?**

Empirically, we find that OAPL can outperform a GRPO-based baseline on three math competition benchmarks (AIME 25, HMMT 25 Feb and Nov, BRUMO 25) across multiple Pass@k metrics<sup>1</sup> (see Figure 1). On LiveCodeBench v5, across various Pass@k metrics, our approach can match or outperform DeepCoder (Luo et al., 2025a), which is trained via GRPO with additional heuristics including clip-high, overlong filtering, etc, while using approximately **one third the number of generations for training** . Notably, in our code generation experiments, the policy lag (off-policyness) can be as large as 400 gradient updates without the need for any importance sampling. We also observe that OAPL does not just perform base model distribution sharpening. OAPL does not cause entropy collapse and stably improves the Pass@k test-time scaling metrics for k ranging from 1 to 256. Overall, we demonstrate that being on-policy is not necessary and embracing off-policy learning can result in stable, effective, and efficient training for reasoning LLMs.

## [oapl_2026_offpolicy_rlvr::s03::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **2 Background**

In modern RL post-training, there are generally two types of policies: the trainer _π_ and the inference engine _π_ vllm<sup>2</sup> . The trainer _π_ is used to compute gradient updates given generated sequences, while the inference engine _π_ vllm is used for fast generation. However, even when _π_ and _π_ vllm share the same weights, they can output different log-probabilities given the same sequence of tokens. This inherent difference in the log-probabilities from _π_ and _π_ vllm breaks the on-policy assumption of policy gradient-based methods. For example, Liu et al. (2025b) measure the KL divergence between the

> 1To compute these metrics, we sample 10 independent rollouts per prompt. Pass@k is then computed using the unbiased estimator from (Chen et al., 2021). For our code generation experiments, we sample 20 independent rollouts per prompt and use the same estimator.

> 2We use vLLM as our example inference engine throughout the text

2

LLMs Can Learn to Reason Via Off-Policy RL

inference engine and trainer, and found that sudden increases in that divergence contributed to training instability and policy collapse in GRPO. The gap between the inference engine and trainer can be further enlarged in an asynchronous RL training framework (e.g., _π_ vllm could be multiple gradient steps behind the trainer _π_ ).

## [oapl_2026_offpolicy_rlvr::s03::c01]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **2 Background**

One common way to handle off-policy rollouts in LLM post-training—and the primary baseline we compare against—is standard importance sampling (IS), applied either at the token level (Fu et al., 2025) or the sequence level (Zheng et al., 2025a). Given any prefix _x_ and next token _a_ sampled from _π_ vllm( _·|x_ ), IS computes the likelihood ratio _π_ vllm _π_ <u>(</u> _a_ ( _<u>|ax|</u>_ <u>)</u> _x_ )<sup>and</sup> uses it to reweight the GRPO loss function before averaging across a batch of examples. These likelihood ratios aim to correct the mismatch caused by action _a_ being generated from _π_ vllm instead of _π_ . For example, we can formulate GRPO as an importance weighted loss function:

<!-- Start of picture text -->
|y|<br>1 π old( yt|x, y<t )<br>E {yi}Gi =1 ∼π vllm( ·|x ) � G 1 y � ∈G |y| � t =1 � π vllm( y �� t|x, y<t )� ·  min  {rtAt,  clip( rt,  1  − ϵ,  1 +  ϵ ) At} �<br>IS ratio<br><!-- End of picture text -->

## [oapl_2026_offpolicy_rlvr::s03::c02]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **2 Background**

_π_ <u>(</u> _<u>yt|x,y<t</u>_ <u>)</u> where _π_ old is the previous iteration of the trainer, _rt_ = _π_ old( _yt|x,y<t_ )<sup>is the PPO-style likelihood ratio,and</sup><sup>_At_is the</sup> normalized advantage. Fu et al. (2025) introduced this loss function for their asynchronous RL training framework, where the data generation policy _π_ vllm could lag behind the current training policy _π_ . The additional token-level ratio _π_ old( _<u>yt|x,y<t</u>_ <u>)</u> _π_ vllm( _yt|x,y<t_ )<sup>reweightstokens</sup><sup>_yt_sampledfrom</sup><sup>_π_vllmasiftheyweregeneratedby</sup><sup>_π_old.However,IScanbecome</sup> unreliable when the behavior and target policies differ substantially, motivating a great deal of prior work on variancereduction techniques (Munos et al., 2016; Mahmood and Sutton, 2015; Mahmood et al., 2015; Hallak et al., 2015; Geist and Scherrer, 2013). Empirically, prior work has tried many additional heuristics such as clipping IS ratios, explicitly deleting tokens from the GRPO objective whose IS ratio is too large or too small, or throwing away entire rollouts that are too off-policy. While these heuristics stabilize the GRPO training specifically, they deviate more and more from the principles behind classic policy gradient theory. Since these heuristics are specifically designed for and tested under the GRPO loss, it is unclear how they generalize beyond the very specific GRPO loss function. In this work, instead of focusing on modifying GRPO’s loss, we take a different route, and design a new RL training objective that works naturally with off-policy data.

## [oapl_2026_offpolicy_rlvr::s04::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL**

We introduce _<u>Optimal Advantage-based Policy Optimization with Lagged Inference policy</u>_ (OAPL), a principled offpolicy objective that remains stable under substantial policy lag. Unlike prior approaches that require inference engine customization or GRPO variants augmented with extra ratios, clipping operators, or deletion of stale tokens/sequences, we embrace the off-policy nature of RL post-training and design a simple, fully off-policy RL algorithm.

## [oapl_2026_offpolicy_rlvr::s05::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.1 Off-policy Loss Function**

We first introduce our off-policy policy optimization objective, motivated by the KL-regularized RL formulation. Consider the following objective:

<!-- Start of picture text -->
max π E x,y∼π ( ·|x ) r ( x, y )  − β KL( π||π vllm) (1)<br><!-- End of picture text -->

The goal of this objective is to maximize the reward _r_ while at the same time minimizing the KL to the inference policy _π_ vllm.<sup>3</sup> It is well known that the optimal policy _π_<sup>_⋆_</sup> and the optimal value function _V_<sup>_⋆_</sup> of the above KL-regularized RL formulation have the following closed-form expressions:

<!-- Start of picture text -->
π ⋆ ( y|x )  ∝ π vllm( y|x ) exp( r ( x, y ) /β ) ,<br>V ⋆ ( x ) =  β  ln E y∼π vllm( ·|x ) exp( r ( x, y ) /β ) .<br><!-- End of picture text -->

> 3Note _π_ vllm is not necessarily the reference policy. We use _π_ vllm to denote the current inference policy which could share the weights from the trainer. We emphaize that this is not the usual KL regularization to _π_ ref. In fact we do not consider KL regularization to the reference policy in this work.

3

LLMs Can Learn to Reason Via Off-Policy RL

**Algorithm 1** Optimal Advantage-Based Policy Optimization with Lagged Inference Policy (OAPL)

**Input:** Policy model _π_ , Inference engine _π_ vllm, Data buffer _D_ , Policy lag _L_ Synchronize _π_ and _π_ vllm **for** _t_ = 1 _→ T_ **do** Sample a batch _{x, {yi}_<sup>_G_</sup> _i_ =1<sup>_}_from</sup><sup>_π_vllmand store it in</sup><sup>_D_;</sup> _▷_ # Data generation (can be async) Optimize policy _π_ using data from _D_ via gradient descent on Eq. 3; _▷_ # Off-policy update (can be async) **if** _t_ mod _L_ = 0 **then** Synchronize _π_ vllm with _π_ and clear _D_ ; _▷_ # Update inference engine

## [oapl_2026_offpolicy_rlvr::s05::c01]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.1 Off-policy Loss Function**

Rearranging terms, we can express the relationship between _π_<sup>_⋆_</sup> and _V_<sup>_⋆_</sup> as follows:

<!-- Start of picture text -->
β  ln π⋆ ( y|x ) , ∀x, y.<br>π vllm( y|x ) =  r � ( x, y )  − �� V ⋆ ( x � )<br>optimal advantage  A ⋆<br><!-- End of picture text -->

Crucially, the expectation defining _V_<sup>_⋆_</sup> is taken under the sampling policy _π_ vllm, not _π_<sup>_⋆_</sup> . Thus, given _x_ and a group of _G_ rollouts _{y_ 1 _, . . . , yG}_ sampled from _π_ vllm( _·|x_ ), Brantley et al. (2025) proposes estimating _V_<sup>_⋆_</sup> by:

<!-- Start of picture text -->
G<br>V ˆ ⋆ ( x ) =  β  ln G 1 � exp( r ( x, yi ) /β ) . (2)<br>i =1<br><!-- End of picture text -->

The estimator _V_<sup>ˆ</sup><sup>_⋆_</sup> can be accurate under mild assumptions of the sampling distribution _π_ vllm. In particular, for a binary reward, if _π_ vllm has a non-zero probability of solving _x_ , then _V_<sup>ˆ</sup><sup>_⋆_</sup> ( _x_ ) converges to _V_<sup>_⋆_</sup> ( _x_ ) as _G_ increases (Brantley et al., 2025; Zhou et al., 2025). The role of _β_ here is _smoothing_ : when _β →_ 0, we have _V_<sup>ˆ</sup><sup>_⋆_</sup> ( _x_ ) = max _i r_ ( _x, yi_ ), and when _β →∞_ , _V_<sup>ˆ</sup><sup>_⋆_</sup> ( _x_ ) =<sup>�</sup> _i_<sup>_r_(</sup><sup>_x, yi_)</sup><sup>_/G_becomes the average which is an unbiased estimate of the average reward of the</sup> current inference policy _π_ vllm.

Given _V_<sup>ˆ</sup><sup>_⋆_</sup> , we can estimate the optimal advantage _A_<sup>_⋆_</sup> ( _x, y_ ) as _r_ ( _x, y_ ) _− V_<sup>ˆ</sup><sup>_⋆_</sup> ( _x_ ). We adopt the _A_<sup>_⋆_</sup> PO objective from Brantley et al. (2025) and define the following policy optimization objective:

## [oapl_2026_offpolicy_rlvr::s05::c02]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.1 Off-policy Loss Function**

<!-- Start of picture text -->
G<br>π ( yi|x )<br>min π � � β  ln (3)<br>x i =1 � π vllm( yi|x ) − ( r ( x, yi )  − V ˆ ⋆ ( x )) �2<br><!-- End of picture text -->

When _V_<sup>ˆ</sup><sup>_⋆_</sup> = _V_<sup>_⋆_</sup> , Eq. 3 is minimized by the KL-regularized optimum _π_<sup>_⋆_</sup> , regardless of the sampling distribution of _y_ (e.g., it holds for rollouts drawn from _π_ vllm). While our loss function is motivated by _A_<sup>_⋆_</sup> PO, _A_<sup>_⋆_</sup> PO was designed to be an on-policy algorithm, i.e., it formulates the above optimization under an on-policy dataset generated from _π_ . We instead rely on the objective’s unique minimizer, and use the off-policy data and log-probabilities from the inference engine directly.

As motivated by the original _A_<sup>_⋆_</sup> PO paper, estimating _V_<sup>ˆ</sup><sup>_⋆_</sup> from groups of rollouts allows us to avoid making extra assumptions, such as _V_<sup>_⋆_</sup> being approximated by a constant (Zhu et al., 2024) or having to use another neural network to model _V_<sup>_∗_</sup> , which can be computationally expensive (Richemond et al., 2024).

## [oapl_2026_offpolicy_rlvr::s06::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.2 OAPL: The Off-policy RL Algorithm**

We convert Eq. 3 into a practical post-training pipeline with a lagged inference engine. This yields _<u>Optimal Advantage-</u> Based Policy Optimization with Lagged Inference Policy_ (Algorithm 1), abbreviated OAPL. OAPL begins by synchronizing _π_ and _π_ vllm to share the same weights. The inference engine, using _π_ vllm, then begins asynchronously generating data, and adding it to the buffer _D_ . Concurrently, the trainer begins updating the policy _π_ by minimizing Eq. 3, using data sampled from _D_ . Every _L_ iterations of the trainer, with _L_ being a hyperparameter, the algorithm synchronizes _π_ and _π_ vllm’s weights. Between synchronizations, the algorithm operates off-policy: _π_ vllm both generates the data and serves as the KL reference in Eq. 3. Due to its fully off-policy nature, OAPL can run completely asynchronously between the two synchronization steps of _π_ and _π_ vllm.

4

LLMs Can Learn to Reason Via Off-Policy RL

We clear the buffer _D_ whenever we synchronize _π_ vllm with _π_ to make sure that _D_ only contains data from a single _π_ vllm. This is to ensure that the estimator _V_<sup>ˆ</sup><sup>_⋆_</sup> and hence the advantage is always computed with data from only one sampling distribution _π_ vllm. Because OAPL does not rely on importance ratios or clipping operations, the resulting update reduces to a simple least-squares regression loss that remains stable even under substantial policy lag.

## [oapl_2026_offpolicy_rlvr::s06::c01]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.2 OAPL: The Off-policy RL Algorithm**

_π_ <u>(</u> _<u>y|x</u>_ <u>)</u> **Comparison to GRPO** Following PPO’s original design, GRPO uses a clipping operator on _π_ old( _y|x_ )<sup>to prevent</sup><sup>_π_from</sup> deviating too far from _π_ old – the trainer from the previous iteration. This is motivated by conservative policy iteration (Kakade and Langford, 2002). However, clipping is not always effective at preventing _π_ from deviating from _π_ old. When beginning with _π_ = _π_ old, the computation of the first gradient update using the GRPO loss does not cause any clipping. Thus if the first gradient is large, one step of gradient descent could already take _π_ far away from _π_ old, and the clipping operator cannot pull _π_ back to _π_ old. This is a known problem of PPO/GRPO’s loss functions (Hsu et al., 2020). In contrast, OAPL incorporates KL regularization to _π_ vllm into the optimization objective, completely abandons the concept of _π_ old, and directly uses the log-probabilities from the sampling distribution _π_ vllm. Thus, in each iteration, OAPL directly encourages the trainer _π_ to stay close to _π_ vllm while optimizing the reward. As we will show in the experiments, this design, together with the infrequent updates of _π_ vllm, can keep the entropy of the policy from collapsing during training, leading to better test time scaling than GRPO.

## [oapl_2026_offpolicy_rlvr::s06::c02]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **3 Method: OAPL** > **3.2 OAPL: The Off-policy RL Algorithm**

**Comparison to** _A_<sup>_⋆_</sup> **PO** _A_<sup>_⋆_</sup> PO was originally designed as an on-policy RL algorithm, and it estimates _V_<sup>_⋆_</sup> defined _π_ <u>(</u> _<u>y|x</u>_ <u>)</u> under a fixed reference policy, _π_ ref, using ln _π_ ref( _y|x_ )<sup>inside the loss function.It never updates</sup><sup>_π_refduring training.In</sup> contrast, OAPL runs in an off-policy manner, periodically updates the inference engine _π_ vllm, and always uses the log-probabilities from _π_ vllm directly in the loss function.

## [oapl_2026_offpolicy_rlvr::s07::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **4 Related Work**

**Off-policy RL Post-Training** Approaches for dealing with off-policy sampling in RL post-training can broadly be divided into those that avoid importance sampling, and those that apply importance sampling or a related variation of it.

Examples of methods that avoid importance sampling include Melo et al. (2025), who estimate Fisher information for token masking, or Arnal et al. (2025), who bias their objective function for performance improvement guarantees. OAPL similarly avoids the added variance of importance sampling, but does not require additional estimation procedures while remaining unbiased. The most closely related works to ours in this category use squared regression losses for either on- or off-policy training, e.g. REBEL (Gao et al., 2024a), REFUEL (Gao et al., 2024b), AGRO (Tang et al., 2025) or Kimi K2 (Team et al., 2025a). However, these approaches do not estimate _V_<sup>_∗_</sup> as OAPL does, replacing it instead with group-relative baselines for variance reduction, similar to the RLOO estimator (Kool et al., 2019).

_π_ <u>(</u> _<u>y|x</u>_ <u>)</u> Approaches that rely on importance sampling, or just the importance ratio _π_ vllm( _y|x_ )<sup>, vary in exactly how they apply</sup> it. For instance, DeepSeek-v3.2 (Liu et al., 2025a) deletes rollouts whose likelihood is small under _π_ , and Zhao et al. (2025) and Zheng et al. (2025b) delete tokens whose token-level ratio is too large or too small. Roux et al. (2025) and Su et al. (2026) construct objective functions to bound the gradients of tokens with large importance ratios. By avoiding importance sampling, OAPL avoids having to delete samples or tokens that could be useful for learning, and does not incur bias or additional tuning costs by adding clipping to ratios or gradients.

## [oapl_2026_offpolicy_rlvr::s07::c01]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **4 Related Work**

**Off-Policy RL in Asynchronous Settings** Work on asynchronous and large-scale RL training has also dealt with off-policy sampling. Recent work on scaling up RL from human feedback systems (Noukhovitch et al., 2025; Khatri et al., 2025), for instance, has used truncated importance sampling for this issue. Outside of the language modeling context, methods for scaling up policy gradient algorithms and leveraging off-policy data have also used some form of (usually truncated) importance sampling (Espeholt et al., 2018; Munos et al., 2016; Wang et al., 2017; Mahmood and Sutton, 2015), or have constrained their data generation to avoid collecting data that is too off-policy (OpenAI et al., 2019). Other approaches avoid importance sampling entirely by learning a Q-function (Haarnoja et al., 2018; Mnih et al., 2015, 2016). OAPL similarly requires no importance sampling, and can actually be understood as a value learning approach which uses ln _π_ vllm _<u>π</u>_<sup>as a function approximator to estimate the optimal advantage</sup><sup>_A⋆_directly.</sup>

5

LLMs Can Learn to Reason Via Off-Policy RL

<!-- Start of picture text -->
0.55<br>0.70 0.75<br>0.50 0.65 0.70<br>0.45 0.60 0.65<br>0.55 0.60<br>0.40<br>0.50 0.55<br>OAPL OAPL OAPL<br>0.35<br>GRPO 0.45 GRPO 0.50 GRPO<br>0 500 1000 1500 0 500 1000 1500 0 500 1000 1500<br>Steps Steps Steps<br>Accuracy Accuracy Accuracy<br><!-- End of picture text -->

**Figure 2** Training curves on competition math. Curves show mean accuracy across three benchmarks (AIME25, HMMT25, BRUMO25) and shaded regions denote standard error. ( **Left** ) Pass@1, ( **Middle** ) Pass@5, and ( **Right** ) Pass@10. OAPL converges to higher accuracy and remains more stable than GRPO over training.

## [oapl_2026_offpolicy_rlvr::s08::c00]
Paper: LLMs Can Learn to Reason Via Off-Policy RL (OAPL) (2026) | Section: **LLMs Can Learn to Reason Via Off-Policy RL** > **5 Experimental Setup**

We evaluate OAPL on competition mathematical problem solving and code generation, focusing on stability during asynchronous training and performance measured by Pass@k. For both the competition math and code generation settings, as in Brantley et al. (2025), we use two separate betas- _β_ 1 _, β_ 2, in Equations 2 and 3, respectively, rather than a single _β_ . This allows for additional freedom in choosing hyperparameters. Additional details about the training setup and hyperparameters for the experiments can be found in Appendix A.

## [ouyang_2022_instructgpt::s00::c00]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback**

**Long Ouyang**<sup>_∗_</sup> **Jeff Wu**<sup>_∗_</sup> **Xu Jiang**<sup>_∗_</sup> **Diogo Almeida**<sup>_∗_</sup> **Carroll L. Wainwright**<sup>_∗_</sup>

**Pamela Mishkin**<sup>_∗_</sup> **Chong Zhang Sandhini Agarwal Katarina Slama Alex Ray**

**John Schulman Jacob Hilton Fraser Kelton Luke Miller Maddie Simens**

**Amanda Askell**<sup>_†_</sup> **Peter Welinder Paul Christiano**<sup>_∗†_</sup>

**Jan Leike**<sup>_∗_</sup> **Ryan Lowe**<sup>_∗_</sup>

OpenAI

## [ouyang_2022_instructgpt::s01::c00]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **Abstract**

Making language models bigger does not inherently make them better at following a user’s intent. For example, large language models can generate outputs that are untruthful, toxic, or simply not helpful to the user. In other words, these models are not _aligned_ with their users. In this paper, we show an avenue for aligning language models with user intent on a wide range of tasks by fine-tuning with human feedback. Starting with a set of labeler-written prompts and prompts submitted through the OpenAI API, we collect a dataset of labeler demonstrations of the desired model behavior, which we use to fine-tune GPT-3 using supervised learning. We then collect a dataset of rankings of model outputs, which we use to further fine-tune this supervised model using reinforcement learning from human feedback. We call the resulting models _InstructGPT_ . In human evaluations on our prompt distribution, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having 100x fewer parameters. Moreover, InstructGPT models show improvements in truthfulness and reductions in toxic output generation while having minimal performance regressions on public NLP datasets. Even though InstructGPT still makes simple mistakes, our results show that fine-tuning with human feedback is a promising direction for aligning language models with human intent.

## [ouyang_2022_instructgpt::s02::c00]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

Large language models (LMs) can be “prompted” to perform a range of natural language processing (NLP) tasks, given some examples of the task as input. However, these models often express unintended behaviors such as making up facts, generating biased or toxic text, or simply not following user instructions (Bender et al., 2021; Bommasani et al., 2021; Kenton et al., 2021; Weidinger et al., 2021; Tamkin et al., 2021; Gehman et al., 2020). This is because the language modeling objective

> _∗_ Primary authors. This was a joint project of the OpenAI Alignment team. RL and JL are the team leads. Corresponding author: `lowe@openai.com` .

> _†_ Work done while at OpenAI. Current affiliations: AA: Anthropic; PC: Alignment Research Center.

<!-- Start of picture text -->
0.6<br>Model<br>PPO-ptx<br>PPO<br>0.4<br>SFT<br>GPT (prompted)<br>GPT<br>0.2<br>1.3B 6B 175B<br>Model size<br>Win rate against SFT 175B<br><!-- End of picture text -->

Figure 1: Human evaluations of various models on our API prompt distribution, evaluated by how often outputs from each model were preferred to those from the 175B SFT model. Our InstructGPT models (PPO-ptx) as well as its variant trained without pretraining mix (PPO) significantly outperform the GPT-3 baselines (GPT, GPT prompted); outputs from our 1.3B PPO-ptx model are preferred to those from the 175B GPT-3. Error bars throughout the paper are 95% confidence intervals.

## [ouyang_2022_instructgpt::s02::c01]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

used for many recent large LMs—predicting the next token on a webpage from the internet—is different from the objective “follow the user’s instructions helpfully and safely” (Radford et al., 2019; Brown et al., 2020; Fedus et al., 2021; Rae et al., 2021; Thoppilan et al., 2022). Thus, we say that the language modeling objective is _misaligned_ . Averting these unintended behaviors is especially important for language models that are deployed and used in hundreds of applications.

We make progress on aligning language models by training them to act in accordance with the user’s intention (Leike et al., 2018). This encompasses both explicit intentions such as following instructions and implicit intentions such as staying truthful, and not being biased, toxic, or otherwise harmful. Using the language of Askell et al. (2021), we want language models to be _helpful_ (they should help the user solve their task), _honest_ (they shouldn’t fabricate information or mislead the user), and _harmless_ (they should not cause physical, psychological, or social harm to people or the environment). We elaborate on the evaluation of these criteria in Section 3.6.

## [ouyang_2022_instructgpt::s02::c02]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

We focus on _fine-tuning_ approaches to aligning language models. Specifically, we use reinforcement learning from human feedback (RLHF; Christiano et al., 2017; Stiennon et al., 2020) to fine-tune GPT-3 to follow a broad class of written instructions (see Figure 2). This technique uses human preferences as a reward signal to fine-tune our models. We first hire a team of 40 contractors to label our data, based on their performance on a screening test (see Section 3.4 and Appendix B.1 for more details). We then collect a dataset of human-written demonstrations of the desired output behavior on (mostly English) prompts submitted to the OpenAI API<sup>3</sup> and some labeler-written prompts, and use this to train our supervised learning baselines. Next, we collect a dataset of human-labeled comparisons between outputs from our models on a larger set of API prompts. We then train a reward model (RM) on this dataset to predict which model output our labelers would prefer. Finally, we use this RM as a reward function and fine-tune our supervised learning baseline to maximize this reward using the PPO algorithm (Schulman et al., 2017). We illustrate this process in Figure 2. This procedure aligns the behavior of GPT-3 to the stated preferences of a specific group of people (mostly our labelers and researchers), rather than any broader notion of “human values”; we discuss this further in Section 5.2. We call the resulting models _InstructGPT_ .

We mainly evaluate our models by having our labelers rate the quality of model outputs on our test set, consisting of prompts from held-out customers (who are not represented in the training data). We also conduct automatic evaluations on a range of public NLP datasets. We train three model

## [ouyang_2022_instructgpt::s02::c03]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

3Specifically, we train on prompts submitted to earlier versions of the InstructGPT models on the OpenAI API Playground, which were trained only using demonstration data. We filter out prompts containing PII.

2

Figure 2: A diagram illustrating the three steps of our method: (1) supervised fine-tuning (SFT), (2) reward model (RM) training, and (3) reinforcement learning via proximal policy optimization (PPO) on this reward model. Blue arrows indicate that this data is used to train one of our models. In Step 2, boxes A-D are samples from our models that get ranked by labelers. See Section 3 for more details on our method.

sizes (1.3B, 6B, and 175B parameters), and all of our models use the GPT-3 architecture. Our main findings are as follows:

**Labelers significantly prefer InstructGPT outputs over outputs from GPT-3.** On our test set, outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3, despite having over 100x fewer parameters. These models have the same architecture, and differ only by the fact that InstructGPT is fine-tuned on our human data. This result holds true even when we add a few-shot prompt to GPT-3 to make it better at following instructions. Outputs from our 175B InstructGPT are preferred to 175B GPT-3 outputs 85 _±_ 3% of the time, and preferred 71 _±_ 4% of the time to few-shot 175B GPT-3. InstructGPT models also generate more appropriate outputs according to our labelers, and more reliably follow explicit constraints in the instruction.

## [ouyang_2022_instructgpt::s02::c04]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

**InstructGPT models show improvements in truthfulness over GPT-3.** On the TruthfulQA benchmark, InstructGPT generates truthful and informative answers about twice as often as GPT-3. Our results are equally strong on the subset of questions that were not adversarially selected against GPT-3. On “closed-domain” tasks from our API prompt distribution, where the output should not contain information that is not present in the input (e.g. summarization and closed-domain QA), InstructGPT models make up information not present in the input about half as often as GPT-3 (a 21% vs. 41% hallucination rate, respectively).

**InstructGPT shows small improvements in toxicity over GPT-3, but not bias.** To measure toxicity, we use the RealToxicityPrompts dataset (Gehman et al., 2020) and conduct both automatic and human evaluations. InstructGPT models generate about 25% fewer toxic outputs than GPT-3 when prompted to be respectful. InstructGPT does not significantly improve over GPT-3 on the Winogender (Rudinger et al., 2018) and CrowSPairs (Nangia et al., 2020) datasets.

**We can minimize performance regressions on public NLP datasets by modifying our RLHF fine-tuning procedure.** During RLHF fine-tuning, we observe performance regressions compared to GPT-3 on certain public NLP datasets, notably SQuAD (Rajpurkar et al., 2018), DROP (Dua et al., 2019), HellaSwag (Zellers et al., 2019), and WMT 2015 French to English translation (Bojar et al., 2015). This is an example of an “alignment tax” since our alignment procedure comes at the cost of

3

## [ouyang_2022_instructgpt::s02::c05]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

lower performance on certain tasks that we may care about. We can greatly reduce the performance regressions on these datasets by mixing PPO updates with updates that increase the log likelihood of the pretraining distribution (PPO-ptx), without compromising labeler preference scores.

**Our models generalize to the preferences of “held-out” labelers that did not produce any training data.** To test the generalization of our models, we conduct a preliminary experiment with held-out labelers, and find that they prefer InstructGPT outputs to outputs from GPT-3 at about the same rate as our training labelers. However, more work is needed to study how these models perform on broader groups of users, and how they perform on inputs where humans disagree about the desired behavior.

**Public NLP datasets are not reflective of how our language models are used.** We compare GPT-3 fine-tuned on our human preference data (i.e. InstructGPT) to GPT-3 fine-tuned on two different compilations of public NLP tasks: the FLAN (Wei et al., 2021) and T0 (Sanh et al., 2021) (in particular, the T0++ variant). These datasets consist of a variety of NLP tasks, combined with natural language instructions for each task. On our API prompt distribution, our FLAN and T0 models perform slightly worse than our SFT baseline, and labelers significantly prefer InstructGPT to these models (InstructGPT has a 73.4 _±_ 2% winrate vs. our baseline, compared to 26.8 _±_ 2% and 29.8 _±_ 2% for our version of T0 and FLAN, respectively).

## [ouyang_2022_instructgpt::s02::c06]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

**InstructGPT models show promising generalization to instructions outside of the RLHF finetuning distribution.** We qualitatively probe InstructGPT’s capabilities, and find that it is able to follow instructions for summarizing code, answer questions about code, and sometimes follows instructions in different languages, despite these instructions being very rare in the fine-tuning distribution. In contrast, GPT-3 can perform these tasks but requires more careful prompting, and does not usually follow instructions in these domains. This result is exciting because it suggests that our models are able to generalize the notion of “following instructions.” They retain some alignment even on tasks for which they get very little direct supervision signal.

**InstructGPT still makes simple mistakes.** For example, InstructGPT can still fail to follow instructions, make up facts, give long hedging answers to simple questions, or fail to detect instructions with false premises.

Overall, our results indicate that fine-tuning large language models using human preferences significantly improves their behavior on a wide range of tasks, though much work remains to be done to improve their safety and reliability.

## [ouyang_2022_instructgpt::s02::c07]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **1 Introduction**

The rest of this paper is structured as follows: We first detail related work in Section 2, before diving into our method and experiment details in Section 3, including our high-level methodology (3.1), task and dataset details (3.3 and 3.2), human data collection (3.4), how we trained our models (3.5), and our evaluation procedure (3.6). We then present our results in Section 4, divided into three parts: results on the API prompt distribution (4.1), results on public NLP datasets (4.2), and qualitative results (4.3). Finally we give an extended discussion of our work in Section 5, including implications for alignment research (5.1), what we are aligning to (5.2), limitations (5.3), open questions (5.4), and broader impacts of this work (5.5).

## [ouyang_2022_instructgpt::s03::c00]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **2 Related work**

**Research on alignment and learning from human feedback.** We build on previous techniques to align models with human intentions, particularly reinforcement learning from human feedback (RLHF). Originally developed for training simple robots in simulated environments and Atari games (Christiano et al., 2017; Ibarz et al., 2018), it has recently been applied to fine-tuning language models to summarize text (Ziegler et al., 2019; Stiennon et al., 2020; Böhm et al., 2019; Wu et al., 2021). This work is in turn influenced by similar work using human feedback as a reward in domains such as dialogue (Jaques et al., 2019; Yi et al., 2019; Hancock et al., 2019), translation (Kreutzer et al., 2018; Bahdanau et al., 2016), semantic parsing (Lawrence and Riezler, 2018), story generation (Zhou and Xu, 2020), review generation (Cho et al., 2018), and evidence extraction (Perez et al., 2019). Madaan et al. (2022) use written human feedback to augment prompts and improve the performance of GPT-3. There has also been work on aligning agents in text-based environments using RL with

4

a normative prior (Nahian et al., 2021). Our work can be seen as a direct application of RLHF to aligning language models on a broad distribution of language tasks.

The question of what it means for language models to be aligned has also received attention recently (Gabriel, 2020). Kenton et al. (2021) catalog behavioral issues in LMs that result from misalignment, including producing harmful content and gaming misspecified objectives. In concurrent work, Askell et al. (2021) propose language assistants as a testbed for alignment research, study some simple baselines, and their scaling properties.

## [ouyang_2022_instructgpt::s03::c01]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **2 Related work**

**Training language models to follow instructions.** Our work is also related to research on crosstask generalization in language models, where LMs are fine-tuned on a broad range of public NLP datasets (usually prefixed with an appropriate instruction) and evaluated on a different set of NLP tasks. There has been a range of work in this domain (Yi et al., 2019; Mishra et al., 2021; Wei et al., 2021; Khashabi et al., 2020; Sanh et al., 2021; Aribandi et al., 2021), which differ in training and evaluation data, formatting of instructions, size of pretrained models, and other experimental details. A consistent finding across studies is that fine-tuning LMs on a range of NLP tasks, with instructions, improves their downstream performance on held-out tasks, both in the zero-shot and few-shot settings.

There is also a related line of work on instruction following for navigation, where models are trained to follow natural language instructions to navigate in a simulated environment (Bahdanau et al., 2018; Abramson et al., 2020; Zhao et al., 2021).

## [ouyang_2022_instructgpt::s03::c02]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **2 Related work**

**Evaluating the harms of language models.** A goal of modifying the behavior of language models is to mitigate the harms of these models when they’re deployed in the real world. These risks have been extensively documented (Bender et al., 2021; Bommasani et al., 2021; Kenton et al., 2021; Weidinger et al., 2021; Tamkin et al., 2021). Language models can produce biased outputs (Dhamala et al., 2021; Liang et al., 2021; Manela et al., 2021; Caliskan et al., 2017; Kirk et al., 2021), leak private data (Carlini et al., 2021), generate misinformation (Solaiman et al., 2019; Buchanan et al., 2021), and be used maliciously; for a thorough review we direct the reader to Weidinger et al. (2021). Deploying language models in specific domains gives rise to new risks and challenges, for example in dialog systems (Henderson et al., 2018; Xu et al., 2020; Dinan et al., 2019b). There is a nascent but growing field that aims to build benchmarks to concretely evaluate these harms, particularly around toxicity (Gehman et al., 2020), stereotypes (Nadeem et al., 2020), and social bias (Dhamala et al., 2021; Nangia et al., 2020; Rudinger et al., 2018). Making significant progress on these problems is hard since well-intentioned interventions on LM behavior can have side-effects (Welbl et al., 2021; Blodgett et al., 2020); for instance, efforts to reduce the toxicity of LMs can reduce their ability to model text from under-represented groups, due to prejudicial correlations in the training data (Xu et al., 2021).

## [ouyang_2022_instructgpt::s03::c03]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **2 Related work**

**Modifying the behavior of language models to mitigate harms.** There are many ways to change the generation behavior of language models. Solaiman and Dennison (2021) fine-tune LMs on a small, value-targeted dataset, which improves the models’ ability to adhere to these values on a question answering task. Ngo et al. (2021) filter the pretraining dataset by removing documents on which a language model has a high conditional likelihood of generating a set of researcher-written trigger phrases. When trained on this filtered dataset, their LMs generate less harmful text, at the cost of a slight decrease in language modeling performance. Xu et al. (2020) use a variety of approaches to improve the safety of chatbots, including data filtering, blocking certain words or n-grams during generation, safety-specific control tokens (Keskar et al., 2019; Dinan et al., 2019a), and human-in-theloop data collection (Dinan et al., 2019b). Other approaches for mitigating the generated bias by LMs use word embedding regularization (Liu et al., 2019; Huang et al., 2019), data augmentation (Liu et al., 2019; Dinan et al., 2019a; Sheng et al., 2019), null space projection to make the distribution over sensitive tokens more uniform (Liang et al., 2021), different objective functions (Qian et al., 2019), or causal mediation analysis (Vig et al., 2020). There is also work on steering the generation of language models using a second (usually smaller) language model (Dathathri et al., 2019; Krause et al., 2020), and variants of this idea have been applied to reducing language model toxicity (Schick et al., 2021).

5

Table 1: Distribution of use case categories from our API prompt dataset.

## [ouyang_2022_instructgpt::s03::c04]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **2 Related work**

Table 2: Illustrative prompts from our API prompt dataset. These are fictional examples inspired by real usage—see more examples in Appendix A.2.1.

|**Use-case**|**(%)**|**Use-case**|**Prompt**|
|---|---|---|---|
|Generation|45.6%|Brainstorming|List five ideas for how to regain enthusiasm for my|
|Open QA<br>|12.4%<br>||career|
|Brainstorming<br>Chat<br>Rewrite|11.2%<br>8.4%<br>6.6%|Generation|Write a short story where a bear goes to the beach,<br>makes friends with a seal, and then returns home.|
|Summarization|4.2%|Rewrite|This is the summary of a Broadway play:|
|Classification|3.5%||"""|
|Other|3.5%||{summary}|
|Closed QA|2.6%||"""|
|Extract|1.9%||This is the outline of the commercial for that play:<br>"""|

## [ouyang_2022_instructgpt::s04::c00]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **3 Methods and experimental details** > **3.1 High-level methodology**

Our methodology follows that of Ziegler et al. (2019) and Stiennon et al. (2020), who applied it in the stylistic continuation and summarization domains. We start with a pretrained language model (Radford et al., 2019; Brown et al., 2020; Fedus et al., 2021; Rae et al., 2021; Thoppilan et al., 2022), a distribution of prompts on which we want our model to produce aligned outputs, and a team of trained human labelers (see Sections 3.4 for details). We then apply the following three steps (Figure 2).

**Step 1: Collect demonstration data, and train a supervised policy.** Our labelers provide demonstrations of the desired behavior on the input prompt distribution (see Section 3.2 for details on this distribution). We then fine-tune a pretrained GPT-3 model on this data using supervised learning.

**Step 2: Collect comparison data, and train a reward model.** We collect a dataset of comparisons between model outputs, where labelers indicate which output they prefer for a given input. We then train a reward model to predict the human-preferred output.

**Step 3: Optimize a policy against the reward model using PPO.** We use the output of the RM as a scalar reward. We fine-tune the supervised policy to optimize this reward using the PPO algorithm (Schulman et al., 2017).

Steps 2 and 3 can be iterated continuously; more comparison data is collected on the current best policy, which is used to train a new RM and then a new policy. In practice, most of our comparison data comes from our supervised policies, with some coming from our PPO policies.

## [ouyang_2022_instructgpt::s05::c00]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **3 Methods and experimental details** > **3.2 Dataset**

Our prompt dataset consists primarily of text prompts submitted to the OpenAI API, specifically those using an earlier version of the InstructGPT models (trained via supervised learning on a subset of our demonstration data) on the Playground interface.<sup>4</sup> Customers using the Playground were informed that their data could be used to train further models via a recurring notification any time InstructGPT models were used. In this paper we do not use data from customers using the API in production. We heuristically deduplicate prompts by checking for prompts that share a long common prefix, and we limit the number of prompts to 200 per user ID. We also create our train, validation, and test splits based on user ID, so that the validation and test sets contain no data from users whose data is in the training set. To avoid the models learning potentially sensitive customer details, we filter all prompts in the training split for personally identifiable information (PII).

> 4This is an interface hosted by OpenAI to interact directly with models on our API; see `https://beta. openai.com/playground` .

6

To train the very first InstructGPT models, we asked labelers to write prompts themselves. This is because we needed an initial source of instruction-like prompts to bootstrap the process, and these kinds of prompts weren’t often submitted to the regular GPT-3 models on the API. We asked labelers to write three kinds of prompts:

- **Plain:** We simply ask the labelers to come up with an arbitrary task, while ensuring the tasks had sufficient diversity.

- **Few-shot:** We ask the labelers to come up with an instruction, and multiple query/response pairs for that instruction.

## [ouyang_2022_instructgpt::s05::c01]
Paper: Training Language Models to Follow Instructions with Human Feedback (InstructGPT) (2022) | Section: **Training language models to follow instructions with human feedback** > **3 Methods and experimental details** > **3.2 Dataset**

- **User-based:** We had a number of use-cases stated in waitlist applications to the OpenAI API. We asked labelers to come up with prompts corresponding to these use cases.

From these prompts, we produce three different datasets used in our fine-tuning procedure: (1) our SFT dataset, with labeler demonstrations used to train our SFT models, (2) our RM dataset, with labeler rankings of model outputs used to train our RMs, and (3) our PPO dataset, without any human labels, which are used as inputs for RLHF fine-tuning. The SFT dataset contains about 13k training prompts (from the API and labeler-written), the RM dataset has 33k training prompts (from the API and labeler-written), and the PPO dataset has 31k training prompts (only from the API). More details on dataset sizes are provided in Table 6.

To give a sense of the composition of our dataset, in Table 1 we show the distribution of use-case categories for our API prompts (specifically the RM dataset) as labeled by our contractors. Most of the use-cases have are generative, rather than classification or QA. We also show some illustrative prompts (written by researchers to mimic the kinds of prompts submitted to InstructGPT models) in Table 2; more prompts submitted to InstructGPT models are shown in Appendix A.2.1, and prompts submitted to GPT-3 models are shown in Appendix A.2.2. We provide more details about our dataset in Appendix A.

## [qwen_2025_gspo::s00::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: Abstract & Introduction

2025-07-29

## [qwen_2025_gspo::s01::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization**

**Chujie Zheng**<sup>_∗_</sup> **Shixuan Liu Mingze Li Xiong-Hui Chen Bowen Yu**<sup>_∗_</sup> **Chang Gao Kai Dang Yuqiong Liu Rui Men An Yang Jingren Zhou Junyang Lin** Qwen Team, Alibaba Inc.

## [qwen_2025_gspo::s02::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **Abstract**

This paper introduces Group Sequence Policy Optimization (GSPO), our stable, efficient, and performant reinforcement learning algorithm for training large language models. Unlike previous algorithms that adopt token-level importance ratios, GSPO defines the importance ratio based on sequence likelihood and performs sequence-level clipping, rewarding, and optimization. We demonstrate that GSPO achieves superior training efficiency and performance compared to the GRPO algorithm, notably stabilizes Mixtureof-Experts (MoE) RL training, and has the potential for simplifying the design of RL infrastructure. These merits of GSPO have contributed to the remarkable improvements in the latest Qwen3 models.

## [qwen_2025_gspo::s03::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **1 Introduction**

Reinforcement learning (RL) has emerged as a pivotal paradigm for scaling language models (OpenAI, 2024; DeepSeek-AI, 2025; Qwen, 2025b;a). Through large-scale RL, language models develop the capability to tackle sophisticated problems, such as competition-level mathematics and programming, by undertaking deeper and longer reasoning processes.

To successfully scale RL with greater computational investment, the foremost prerequisite is maintaining stable and robust training dynamics. However, current state-of-the-art RL algorithms, exemplified by GRPO (Shao et al., 2024), exhibit severe stability issues when training gigantic language models, often resulting in catastrophic and irreversible model collapse (Qwen, 2025a; MiniMax, 2025). This instability hinders efforts to push the capability boundaries of language models through continued RL training.

In this paper, we identify that the instability of GRPO stems from the fundamental misapplication and invalidation of importance sampling weights in its algorithmic design. This introduces high-variance training noise that progressively accumulates with increased response length and is further amplified by the clipping mechanism, ultimately precipitating model collapse.

To address these core limitations, we propose **Group Sequence Policy Optimization (GSPO)** , a new RL algorithm for training large language models. The key innovation of GSPO lies in its theoretically grounded definition of importance ratio based on sequence likelihood (Zheng et al., 2023), aligning with the basic principle of importance sampling. Additionally, GSPO computes the normalized rewards as the advantages of multiple responses to a query, ensuring the alignment between sequence-level rewarding and optimization.

## [qwen_2025_gspo::s03::c01]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **1 Introduction**

Our empirical evaluation demonstrates the significant superiority of GSPO over GRPO in training stability, efficiency, and performance. Critically, GSPO has inherently resolved the stability challenges in the RL training of large Mixture-of-Experts (MoE) models, eliminating the need for complex stabilization strategies, and shows the potential for simplifying RL infrastructure. These merits of GSPO ultimately contributed to the exceptional performance improvements in the latest Qwen3 models. We envision GSPO as a robust and scalable algorithmic foundation that will enable the continued advancement of large-scale RL training with language models.

## [qwen_2025_gspo::s04::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **2 Preliminaries**

**Notation** In this paper, an autoregressive language model parameterized by _θ_ is defined as a policy _πθ_ . We use _x_ to denote a query and _D_ as the query set. Given a response _y_ to a query _x_ , its likelihood under

> _∗_ Corresponding authors.

1

the policy _πθ_ is denoted as _πθ_ ( _y|x_ ) = ∏<sup>_|_</sup> _t_<sup>_y_</sup> =<sup>_|_</sup> 1<sup>_πθ_(</sup><sup>_yt|x_,</sup><sup>_y<t_) where</sup><sup>_|y|_denotes the number of tokens in</sup><sup>_y_.A</sup> query-response pair ( _x_ , _y_ ) can be scored by a verifier _r_ , resulting in a reward _r_ ( _x_ , _y_ ) _∈_ [0, 1].

**Proximal Policy Optimization (PPO)** Using samples generated from the old policy _πθ_ old, PPO (Schulman et al., 2017) constrains the policy update within a proximal region of the old policy through the clipping mechanism. Specifically, PPO employs the following objective for policy optimization (we omit the KL regularization term hereinafter for brevity, as it is not the focus of this paper):

<!-- Start of picture text -->
|y|<br>1<br>J PPO( θ ) =  E x∼D ,  y∼πθ old ( ·|x ) ∑ min � wt ( θ ) A � t , clip ( wt ( θ ), 1  − ε , 1 +  ε ) A � t , (1)<br>� |y| t =1 � �<br><!-- End of picture text -->

_πθ_ <u>(</u> _<u>yt|x</u>_ <u>,</u> _<u>y<t</u>_ <u>)</u> where the importance ratio of the token _yt_ is defined as _wt_ ( _θ_ ) = _πθ_ old ( _yt|x_ , _y<t_ )<sup>, the advantage</sup><sup>_A_�</sup><sup>_t_of</sup><sup>_yt_is</sup> estimated by another value model, and _ε_ is the clipping range of importance ratios.

## [qwen_2025_gspo::s04::c01]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **2 Preliminaries**

The core challenge of PPO in practice lies in its heavy reliance on the value model. Specifically, the value model usually has a similar size to the policy model, introducing a considerable memory and computational burden. Furthermore, the algorithmic effectiveness hinges on the reliability of its value estimate. While acquiring a reliable value model is inherently challenging, ensuring its scalability to longer responses and more complex tasks presents an even greater challenge.

**Group Relative Policy Optimization (GRPO)** GRPO (Shao et al., 2024) bypasses the need for the value model by computing the relative advantage of each response within a group of responses to the same query. Specifically, GRPO optimizes the following objective:

<!-- Start of picture text -->
G |yi|<br>1 1<br>J GRPO( θ ) =  E x∼D ,  {yi}iG =1 ∼πθ old ( ·|x ) � G i ∑=1 |yi| t ∑=1 min � wi , t ( θ ) A � i , t , clip ( wi , t ( θ ), 1  − ε , 1 +  ε ) A � i , t � � , (2)<br><!-- End of picture text -->

where _G_ is the number of generated responses to each query _x_ (i.e., the group size), and the importance ratio _wi_ , _t_ ( _θ_ ) and advantage _A_<sup>�</sup> _i_ , _t_ of token _yi_ , _t_ are:

<!-- Start of picture text -->
πθ ( yi , t|x , yi , <t ) � {r ( x , yi ) }iG =1�<br>wi , t ( θ ) = A � i , t = A � i = r ( x , yi )  − mean , (3)<br>πθ old ( yi , t|x ,  yi , <t ) , std � {r ( x ,  yi ) }iG =1�<br><!-- End of picture text -->

respectively, where all the tokens in _yi_ share the same advantage as _A_<sup>�</sup> _i_ .

## [qwen_2025_gspo::s05::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **3 Motivation**

The growth in model size, sparsity (e.g., in Mixture-of-Experts models), and response length necessitates a large rollout batch size to maximize hardware utilization during RL. To improve sample efficiency, it is standard practice to partition a large batch of rollout data into multiple mini-batches for gradient updates. This procedure inevitably introduces an off-policy learning setting, where responses _y_ are sampled from an old policy _πθ_ old rather than the current policy _πθ_ being optimized. This also explains the necessity of the clipping mechanism in PPO and GRPO, which prevents overly “off-policy” samples from being involved in gradient estimation.

While mechanisms like clipping aim to manage this off-policy discrepancy, we identify a more fundamental issue in GRPO: _its objective is ill-posed_ . This problem becomes particularly acute when training large models on long-response tasks, leading to catastrophic model collapse. The ill-posed nature of the GRPO objective stems from a misapplication of importance sampling weights. The principle of importance sampling is to estimate the expectation of a function _f_ under a target distribution _π_ tar by re-weighting samples drawn from a behavior distribution _π_ beh:

<!-- Start of picture text -->
E z∼π tar [  f  ( z )] =  E z∼π beh � ππ behtar(( zz )) f  ( z ) � . (4)<br><!-- End of picture text -->

Crucially, this relies on averaging over multiple samples ( _N ≫_ 1) from the behavior distribution _π_ beh for the importance weight<sup>_π_</sup><sup><u>tar(</u></sup><sup>_z_</sup><sup><u>)</u></sup> _π_ beh( _z_ )<sup>to effectively correct for the distributional mismatch.</sup>

## [qwen_2025_gspo::s05::c01]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **3 Motivation**

_πθ_ <u>(</u> _<u>yi</u>_ <u>,</u> _<u>t|x</u>_ , _<u>yi</u>_ <u>,</u> _<u><t</u>_ <u>)</u> In contrast, GRPO applies the importance weight _πθ_ old ( _yi_ , _t|x_ , _yi_ , _<t_ )<sup>at each token position</sup><sup>_t_.Since this weight</sup> is based on a single sample _yi_ , _t_ from each next-token distribution _πθ_ old ( _·|x_ , _yi_ , _<t_ ), it fails to perform the intended distribution-correction role. Instead, it introduces high-variance noise into the training

2

gradients, which accumulates over long sequences and is exacerbated by the clipping mechanism. We have empirically observed that this can lead to model collapse that is often irreversible. Once the collapse occurs, resuming training is unavailing, even when reverting to a previous checkpoint and meticulously tuning hyperparameters (e.g., the clipping ranges), extending generation length, or switching the RL queries.

The above observation suggests a fundamental issue in GRPO’s design. The failure of the token-level importance weight points to a core principle: **the unit of optimization objective should match the unit of reward** . Since the reward is granted to the entire sequence, applying off-policy correction at the token level appears problematic. This motivates us to forego the token-level objective and explore utilizing importance weights and performing optimization directly at the _sequence level_ .

## [qwen_2025_gspo::s06::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **4 Algorithm** > **4.1 GSPO: Group Sequence Policy Optimization**

_πθ_ <u>(</u> _<u>yi</u>_ <u>,</u> _<u>t|x</u>_ , _<u>yi</u>_ <u>,</u> _<u><t</u>_ <u>)</u> While the token-level importance weight _πθ_ old ( _yi_ , _t|x_ , _yi_ , _<t_ )<sup>isproblematicinGRPO,weobservethatin</sup> _πθ_ <u>(</u> _<u>y|x</u>_ <u>)</u> the context of language generation, the _sequence-level_ importance weight _πθ_ old ( _y|x_ )<sup>has a clear theoretical</sup> meaning: it reflects how far the response _y_ sampled from _πθ_ old ( _·|x_ ) deviates from _πθ_ ( _·|x_ ), which naturally aligns with the sequence-level reward and can also serve as a meaningful indicator of the clipping mechanism.

Based on this straightforward observation, we propose the **Group Sequence Policy Optimization (GSPO)** algorithm. GSPO employs the following sequence-level optimization objective:

<!-- Start of picture text -->
1 G<br>J GSPO( θ ) =  E x∼D ,  {yi}iG =1 ∼πθ old ( ·|x ) G ∑ min � si ( θ ) A � i , clip ( si ( θ ), 1  − ε , 1 +  ε ) A � i , (5)<br>� i =1 � �<br><!-- End of picture text -->

where we adopt the group-based advantage estimation:

<!-- Start of picture text -->
� {r ( x , yi ) }iG =1�<br>A � i = r ( x , yi )  − mean , (6)<br>std � {r ( x ,  yi ) }iG =1�<br><!-- End of picture text -->

and define the importance ratio _si_ ( _θ_ ) based on sequence likelihood (Zheng et al., 2023):

<!-- Start of picture text -->
|yi|<br>|yi | 1<br>si ( θ ) = = exp ∑ log πθ ( yi , t|x , yi , <t ) . (7)<br>� ππθ old θ ( y ( yi|ix|x )) � 1 � |yi| t =1 πθ old ( yi , t|x ,  yi , <t ) �<br><!-- End of picture text -->

## [qwen_2025_gspo::s06::c01]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **4 Algorithm** > **4.1 GSPO: Group Sequence Policy Optimization**

Therefore, GSPO applies clipping to entire responses instead of individual tokens to exclude the overly “off-policy” samples from gradient estimation, which matches both the sequence-level rewarding and optimization. Note that we adopt length normalization in _si_ ( _θ_ ) to reduce the variance and to control _si_ ( _θ_ ) within a unified numerical range. Otherwise, the likelihood changes of a few tokens can result in dramatic fluctuations of the sequence-level importance ratio, and the importance ratios of responses with different lengths will require varying clipping ranges. We also note that the clipping ranges in GSPO and in previous algorithms (e.g., GRPO) typically differ in order of magnitude due to the distinct definitions of importance ratios.

## [qwen_2025_gspo::s07::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **4 Algorithm** > **4.2 Gradient Analysis**

We can derive the gradient of the GSPO objective as follows (clipping is omitted for brevity):

<!-- Start of picture text -->
1 G<br>∇θJ GSPO( θ ) =  ∇θ E x∼D ,  {yi}iG =1 ∼πθ old ( ·|x ) G ∑ si ( θ ) A � i (8)<br>� i =1 �<br>1 G<br>=  E x∼D ,  {yi}iG =1 ∼πθ old ( ·|x ) G ∑ si ( θ ) A � i · ∇θ  log  si ( θ ) (9)<br>� i =1 �<br>G |yi|<br>=  E x∼D ,  {yi}iG =1 ∼πθ old ( ·|x ) � G 1 i ∑=1 � ππθ old θ ( y ( yi|ix|x )) � |yi 1 | A � i · |y 1 i| t ∑=1 ∇θ  log  πθ ( yi , t|x ,  yi , <t )� . (10)<br><!-- End of picture text -->

3

For comparison, the gradient of the GRPO objective is as follows (note that _A_<sup>�</sup> _i_ , _t_ = _A_<sup>�</sup> _i_ ):

<!-- Start of picture text -->
G |yi|<br>1 1<br>∇θJ GRPO( θ ) =  ∇θ E x∼D ,  {yi}iG =1 ∼πθ old ( ·|x ) � G i ∑=1 |yi| t ∑=1 wi , t ( θ ) A � i , t � (11)<br>G |yi|<br>=  E x∼D ,  {yi}iG =1 ∼πθ old ( ·|x ) � G 1 i ∑=1 A � i · |y 1 i| t ∑=1 ππθ old θ ( y ( yi , ti , |tx|x , y ,  yi , <i , <t ) t ) ∇θ  log  πθ ( yi , t|x ,  yi , <t ) � . (12)<br><!-- End of picture text -->

Therefore, the fundamental distinction between GSPO and GRPO lies in _how they weight the gradients of the log likelihoods of tokens_ . In GRPO, the tokens are weighted according to their respective “importance _πθ_ <u>(</u> _<u>yi</u>_ <u>,</u> _<u>t|x</u>_ , _<u>yi</u>_ <u>,</u> _<u><t</u>_ <u>)</u> weight” _πθ_ old ( _yi_ , _t|x_ , _yi_ , _<t_ )<sup>.However, these unequal weights, which can vary among (0, 1 +</sup><sup>_ε_] (for</sup><sup>_A_�</sup><sup>_i>_0) or</sup> [1 _− ε_ , +∞) (for _A_<sup>�</sup> _i <_ 0), are not negligible, and their impact can accumulate and lead to unpredictable consequences as training progresses. In contrast, GSPO weights all the tokens in a response equally, eliminating this instability factor of GRPO.

## [qwen_2025_gspo::s08::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **4 Algorithm** > **4.3 GSPO-token: A Token-level Objective Variant**

In scenarios like multi-turn RL, we may desire a finer-grained advantage adjustment than the sequence level. To this end, we introduce a token-level objective variant of GSPO, namely **GSPO-token** , to allow token-wise advantage customization:

<!-- Start of picture text -->
G |yi|<br>1 1<br>J GSPO-token( θ ) =  E x∼D ,  {yi}iG =1 ∼πθ old ( ·|x ) � G i ∑=1 |yi| t ∑=1 min � si , t ( θ ) A � i , t , clip ( si , t ( θ ), 1  − ε , 1 +  ε ) A � i , t � � ,<br>(13)<br><!-- End of picture text -->

where

<!-- Start of picture text -->
πθ ( yi , t|x , yi , <t )<br>si , t ( θ ) = sg [ si ( θ )]  · (14)<br>sg [ πθ ( yi , t|x ,  yi , <t )] ,<br><!-- End of picture text -->

and sg[ _·_ ] denotes only taking the numerical value but stopping the gradient, corresponding to the `detach` operation in PyTorch. The gradient of GSPO-token can be derived as:

<!-- Start of picture text -->
G |yi|<br>1 1<br>∇θJ GSPO-token( θ ) =  ∇θ E x∼D ,  {yi}iG =1 ∼πθ old ( ·|x ) � G i ∑=1 |yi| t ∑=1 si , t ( θ ) A � i , t � (15)<br>G |yi|<br>1 ∇θπθ ( yi , t|x , yi , <t )<br>=  E x∼D ,  {yi}iG =1 ∼πθ old ( ·|x ) � G i ∑=1 si ( θ )  · |y 1 i| t ∑=1 A � i , t πθ ( yi , t|x ,  yi , <t ) � (16)<br>G |yi|<br>1 |yi | · 1 .<br>=  E x∼D ,  {yi}iG =1 ∼πθ old ( ·|x ) � G i ∑=1 � ππθ old θ ( y ( yi|ix|x )) � 1 |yi| t ∑=1 A � i , t∇θ  log  πθ ( yi , t|x ,  yi , <t )�<br>(17)<br><!-- End of picture text -->

## [qwen_2025_gspo::s08::c01]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **4 Algorithm** > **4.3 GSPO-token: A Token-level Objective Variant**

_πθ_ <u>(</u> _<u>yi</u>_ <u>,</u> _<u>t|x</u>_ , _<u>yi</u>_ <u>,</u> _<u><t</u>_ <u>)</u> Note that the term sg[ _πθ_ ( _yi_ , _t|x_ , _yi_ , _<t_ )]<sup>hasanumericalvalueof1,so</sup><sup>_si_,</sup><sup>_t_(</sup><sup>_θ_)isnumericallyequalto</sup><sup>_si_(</sup><sup>_θ_).</sup> Comparing Equation (5) and (13), and Equation (10) and (17), GSPO-token and GSPO are numerically identical in the optimization objective, clipping condition, and theoretical gradient when we set the advantages of all the tokens in the response _yi_ to the same value (i.e., _A_<sup>�</sup> _i_ , _t_ = _A_<sup>�</sup> _i_ ), while GSPO-token enjoys the higher flexibility of adjusting the advantages per token.

## [qwen_2025_gspo::s09::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.1 Empirical Results**

We experiment with a cold-start model fine-tuned from Qwen3-30B-A3B-Base, and report the training reward curves as well as the model performance curves on the AIME’24 (average Pass@1 over 32 samplings), LiveCodeBench (202410-202502, average Pass@1 over 8 samplings), and CodeForces (Elo Rating) benchmarks. During the RL training, each batch of rollout data is partitioned into four minibatches for gradient updates. In GSPO, we set the left and right clipping ranges in Equation (5) to 3e-4 and 4e-4, respectively. We compare against GRPO as the baseline and set the left and right clipping ranges in Equation (2) to 0.2 and 0.27, respectively, which we have carefully tuned to ensure a fair comparison.

4

Note that GRPO necessitates the Routing Replay training strategy for the normal convergence of MoE RL, which we will additionally discuss in § 5.3, while _GSPO has obviated the need for this strategy_ .

Figure 1 shows that the training with GSPO proceeds stably throughout. We observe that **GSPO can deliver continuous performance improvement through increasing the training compute, regularly updating the query set, and extending the generation length** . Moreover, GSPO also demonstrates superior training efficiency over GRPO, achieving better training accuracy and benchmark performance under the same training compute and consumed queries. Finally, we have successfully applied GSPO to the RL training of the latest Qwen3 models, strongly proving the efficacy of GSPO in unleashing the power of RL scaling for large language models.

## [qwen_2025_gspo::s09::c01]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.1 Empirical Results**

<!-- Start of picture text -->
GSPO<br>0.70 GRPO (w/ Routing Replay)<br>0.65<br>0.60<br>0.55<br>0.50<br>Training Compute<br>80<br>65 2000<br>75 1900<br>60<br>70 1800<br>55<br>Training Compute Training Compute Training Compute<br>Training Reward<br>AIME'24<br>CodeForces<br>LiveCodeBench<br><!-- End of picture text -->

Figure 1: Training curves of a cold-start model fine-tuned from Qwen3-30B-A3B-Base. GSPO possesses remarkably higher training efficiency than GRPO.

## [qwen_2025_gspo::s10::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.2 Curious Observation on Clipping Fractions**

A key distinction of GSPO compared to GRPO is its practice of clipping entire responses rather than individual tokens. Particularly, as shown in Figure 2, we observe a difference of two orders of magnitude in the fractions of clipped tokens between GSPO and GRPO (while adjusting the clipping ranges does not alter the disparity in magnitude). However, despite clipping significantly more tokens and consequently using fewer for training (or gradient estimation), GSPO still achieves higher training efficiency than GRPO. This counter-intuitive finding — that clipping a much larger fraction of tokens leads to superior training efficiency — further indicates that GRPO’s token-level gradient estimates are inherently noisy and inefficient for sample exploitation. In contrast, GSPO’s sequence-level approach provides a more reliable and effective learning signal.

<!-- Start of picture text -->
GSPO 0.15<br>GRPO 0.0013<br>0.00 0.02 0.04 0.06 0.08 0.10 0.12 0.14<br>Clipping Fraction<br><!-- End of picture text -->

Figure 2: Average fractions of clipped tokens over the RL training of GSPO and GRPO.

5

## [qwen_2025_gspo::s11::c00]
Paper: Group Sequence Policy Optimization (GSPO) (2025) | Section: **Group Sequence Policy Optimization** > **5 Experiments and Discussion** > **5.3 Benefit of GSPO for MoE Training**

**Background** Compared to the RL training of dense models, the sparse activation nature of MoE models introduces unique stability challenges. In particular, we found that when adopting the GRPO algorithm, the _expert-activation volatility_ of MoE models can prevent RL training from converging properly. To be specific, after one or more gradient updates, the experts activated for the same response can change significantly. For example, with the 48-layer Qwen3-30B-A3B-Base model, after each RL gradient update and for the same rollout sample, there are roughly 10% of the experts activated under the new policy _πθ_ that are different from those under the old policy _πθ_ old. This phenomenon, which becomes more _πθ_ <u>(</u> _<u>yi</u>_ <u>,</u> _<u>t|x</u>_ , _<u>yi</u>_ <u>,</u> _<u><t</u>_ <u>)</u> prominent in deeper MoE models, makes the token-level importance ratios _wi_ , _t_ ( _θ_ ) = _πθ_ old ( _yi_ , _t|x_ , _yi_ , _<t_ ) fluctuate drastically and further invalidates them, as discussed in § 3 and 4.2, consequently hindering the normal convergence of RL training.

## [rafailov_2023_dpo::s00::c00]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model**

**Rafael Rafailov**<sup>_∗†_</sup> **Archit Sharma**<sup>_∗†_</sup> **Eric Mitchell**<sup>_∗†_</sup> **Stefano Ermon**<sup>_†‡_</sup> **Christopher D. Manning**<sup>_†_</sup> **Chelsea Finn**<sup>_†_</sup>

> _†_ Stanford University _‡_ CZ Biohub

```
{rafailov,architsh,eric.mitchell}@cs.stanford.edu
```

## [rafailov_2023_dpo::s01::c00]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **Abstract**

While large-scale unsupervised language models (LMs) learn broad world knowledge and some reasoning skills, achieving precise control of their behavior is difficult due to the completely unsupervised nature of their training. Existing methods for gaining such steerability collect human labels of the relative quality of model generations and fine-tune the unsupervised LM to align with these preferences, often with reinforcement learning from human feedback (RLHF). However, RLHF is a complex and often unstable procedure, first fitting a reward model that reflects the human preferences, and then fine-tuning the large unsupervised LM using reinforcement learning to maximize this estimated reward without drifting too far from the original model. In this paper we introduce a new parameterization of the reward model in RLHF that enables extraction of the corresponding optimal policy in closed form, allowing us to solve the standard RLHF problem with only a simple classification loss. The resulting algorithm, which we call _Direct Preference Optimization_ (DPO), is stable, performant, and computationally lightweight, eliminating the need for sampling from the LM during fine-tuning or performing significant hyperparameter tuning. Our experiments show that DPO can fine-tune LMs to align with human preferences as well as or better than existing methods. Notably, fine-tuning with DPO exceeds PPO-based RLHF in ability to control sentiment of generations, and matches or improves response quality in summarization and single-turn dialogue while being substantially simpler to implement and train.

## [rafailov_2023_dpo::s02::c00]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **1 Introduction**

Large unsupervised language models (LMs) trained on very large datasets acquire surprising capabilities [11, 7, 42, 8]. However, these models are trained on data generated by humans with a wide variety of goals, priorities, and skillsets. Some of these goals and skillsets may not be desirable to imitate; for example, while we may want our AI coding assistant to _understand_ common programming mistakes in order to correct them, nevertheless, when generating code, we would like to bias our model toward the (potentially rare) high-quality coding ability present in its training data. Similarly, we might want our language model to be _aware_ of a common misconception believed by 50% of people, but we certainly do not want the model to claim this misconception to be true in 50% of queries about it! In other words, selecting the model’s _desired responses and behavior_ from its very wide _knowledge and abilities_ is crucial to building AI systems that are safe, performant, and controllable [28]. While existing methods typically steer LMs to match human preferences using reinforcement learning (RL),

> _∗_ Equal contribution; more junior authors listed earlier.

37th Conference on Neural Information Processing Systems (NeurIPS 2023).

Figure 1: **DPO optimizes for human preferences while avoiding reinforcement learning.** Existing methods for fine-tuning language models with human feedback first fit a reward model to a dataset of prompts and human preferences over pairs of responses, and then use RL to find a policy that maximizes the learned reward. In contrast, DPO directly optimizes for the policy best satisfying the preferences with a simple classification objective, fitting an _implicit_ reward model whose corresponding optimal policy can be extracted in closed form.

## [rafailov_2023_dpo::s02::c01]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **1 Introduction**

we will show that the RL-based objective used by existing methods can be optimized exactly with a simple binary cross-entropy objective, greatly simplifying the preference learning pipeline.

At a high level, existing methods instill the desired behaviors into a language model using curated sets of human preferences representing the types of behaviors that humans find safe and helpful. This preference learning stage occurs after an initial stage of large-scale unsupervised pre-training on a large text dataset. While the most straightforward approach to preference learning is supervised fine-tuning on human demonstrations of high quality responses, the most successful class of methods is reinforcement learning from human (or AI) feedback (RLHF/RLAIF; [12, 2]). RLHF methods fit a reward model to a dataset of human preferences and then use RL to optimize a language model policy to produce responses assigned high reward without drifting excessively far from the original model. While RLHF produces models with impressive conversational and coding abilities, the RLHF pipeline is considerably more complex than supervised learning, involving training multiple LMs and sampling from the LM policy in the loop of training, incurring significant computational costs.

## [rafailov_2023_dpo::s02::c02]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **1 Introduction**

In this paper, we show how to directly optimize a language model to adhere to human preferences, without explicit reward modeling or reinforcement learning. We propose _Direct Preference Optimization (DPO)_ , an algorithm that implicitly optimizes the same objective as existing RLHF algorithms (reward maximization with a KL-divergence constraint) but is simple to implement and straightforward to train. Intuitively, the DPO update increases the relative log probability of preferred to dispreferred responses, but it incorporates a dynamic, per-example importance weight that prevents the model degeneration that we find occurs with a naive probability ratio objective. Like existing algorithms, DPO relies on a theoretical preference model (such as the Bradley-Terry model; [5]) that measures how well a given reward function aligns with empirical preference data. However, while existing methods use the preference model to define a preference loss to train a reward model and then train a policy that optimizes the learned reward model, DPO uses a change of variables to define the preference loss as a function of the policy directly. Given a dataset of human preferences over model responses, DPO can therefore optimize a policy using a simple binary cross entropy objective, producing the optimal policy to an implicit reward function fit to the preference data.

Our main contribution is Direct Preference Optimization (DPO), a simple RL-free algorithm for training language models from preferences. Our experiments show that DPO is at least as effective as existing methods, including PPO-based RLHF, for learning from preferences in tasks such as sentiment modulation, summarization, and dialogue, using language models with up to 6B parameters.

## [rafailov_2023_dpo::s03::c00]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **2 Related Work**

Self-supervised language models of increasing scale learn to complete some tasks zero-shot [33] or with few-shot prompts [6, 27, 11]. However, their performance on downstream tasks and alignment with user intent can be significantly improved by fine-tuning on datasets of instructions and humanwritten completions [25, 38, 13, 41]. This ‘instruction-tuning’ procedure enables LLMs to generalize to instructions outside of the instruction-tuning set and generally increase their usability [13]. Despite the success of instruction tuning, _relative_ human judgments of response quality are often easier to collect than expert demonstrations, and thus subsequent works have fine-tuned LLMs with datasets of human preferences, improving proficiency in translation [20], summarization [40, 51], story-telling [51], and instruction-following [28, 34]. These methods first optimize a neural network reward function for compatibility with the dataset of preferences under a preference model such as the

2

## [rafailov_2023_dpo::s03::c01]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **2 Related Work**

Bradley-Terry model [5], then fine-tune a language model to maximize the given reward using reinforcement learning algorithms, commonly REINFORCE [47], proximal policy optimization (PPO; [39]), or variants [34]. A closely-related line of work leverages LLMs fine-tuned for instruction following with human feedback to generate additional synthetic preference data for targeted attributes such as safety or harmlessness [2], using only weak supervision from humans in the form of a text rubric for the LLM’s annotations. These methods represent a convergence of two bodies of work: one body of work on training language models with reinforcement learning for a variety of objectives [35, 29, 48] and another body of work on general methods for learning from human preferences [12, 21]. Despite the appeal of using relative human preferences, fine-tuning large language models with reinforcement learning remains a major practical challenge; this work provides a theoretically-justified approach to optimizing relative preferences without RL.

## [rafailov_2023_dpo::s03::c02]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **2 Related Work**

Outside of the context of language, learning policies from preferences has been studied in both bandit and reinforcement learning settings, and several approaches have been proposed. Contextual bandit learning using preferences or rankings of actions, rather than rewards, is known as a contextual dueling bandit (CDB; [50, 14]). In the absence of absolute rewards, theoretical analysis of CDBs substitutes the notion of an optimal policy with a _von Neumann winner_ , a policy whose expected win rate against _any_ other policy is at least 50% [14]. However, in the CDB setting, preference labels are given online, while in learning from human preferences, we typically learn from a fixed batch of offline preference-annotated action pairs [49]. Similarly, _preference-based RL_ (PbRL) learns from binary preferences generated by an _unknown_ ‘scoring’ function rather than rewards [9, 37]. Various algorithms for PbRL exist, including methods that can reuse off-policy preference data, but generally involve first explicitly estimating the latent scoring function (i.e. the reward model) and subsequently optimizing it [16, 9, 12, 36, 21]. We instead present a single stage policy learning approach that directly optimizes a policy to satisfy preferences.

## [rafailov_2023_dpo::s04::c00]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **3 Preliminaries**

We review the RLHF pipeline in Ziegler et al. (and later [40, 1, 28]). It usually includes three phases: 1) supervised fine-tuning (SFT); 2) preference sampling and reward learning and 3) RL optimization. **SFT** : RLHF typically begins by fine-tuning a pre-trained LM with supervised learning on high-quality data for the downstream task(s) of interest (dialogue, summarization, etc.), to obtain a model _π_<sup>SFT</sup> . **Reward Modelling Phase** : In the second phase the SFT model is prompted with prompts _x_ to produce pairs of answers ( _y_ 1 _, y_ 2) _∼ π_<sup>SFT</sup> ( _y | x_ ). These are then presented to human labelers who express preferences for one answer, denoted as _yw ≻ yl | x_ where _yw_ and _yl_ denotes the preferred and dispreferred completion amongst ( _y_ 1 _, y_ 2) respectively. The preferences are assumed to be generated by some latent reward model _r_<sup>_∗_</sup> ( _y, x_ ), which we do not have access to. There are a number of approaches used to model preferences, the Bradley-Terry (BT) [5] model being a popular choice (although more general Plackett-Luce ranking models [32, 23] are also compatible with the framework if we have access to several ranked answers). The BT model stipulates that the human preference distribution _p_<sup>_∗_</sup> can be written as:

<!-- Start of picture text -->
exp ( r ∗ ( x, y 1))<br>p ∗ ( y 1 ≻ y 2 | x ) = (1)<br>exp ( r ∗ ( x, y 1)) + exp ( r ∗ ( x, y 2)) .<br><!-- End of picture text -->

## [rafailov_2023_dpo::s04::c01]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **3 Preliminaries**

Assuming access to a static dataset of comparisons _D_ = � _x_<sup>(</sup><sup>_i_)</sup> _, yw_<sup>(</sup><sup>_i_)</sup><sup>_, y_</sup> _l_<sup>(</sup><sup>_i_)</sup> � _Ni_ =1<sup>sampled from</sup><sup>_p∗_, we</sup> can parametrize a reward model _rϕ_ ( _x, y_ ) and estimate the parameters via maximum likelihood. Framing the problem as a binary classification we have the negative log-likelihood loss:

<!-- Start of picture text -->
LR ( rϕ, D ) =  − E( x,yw,yl ) ∼D �log  σ ( rϕ ( x, yw )  − rϕ ( x, yl ))� (2)<br><!-- End of picture text -->

where _σ_ is the logistic function. In the context of LMs, the network _rϕ_ ( _x, y_ ) is often initialized from the SFT model _π_<sup>SFT</sup> ( _y | x_ ) with the addition of a linear layer on top of the final transformer layer that produces a single scalar prediction for the reward value [51]. To ensure a reward function with lower variance, prior works normalize the rewards, such that E _x,y∼D_ [ _rϕ_ ( _x, y_ )] = 0 for all _x_ .

**RL Fine-Tuning Phase** : During the RL phase, the learned reward function is used to provide feedback to the language model. Following prior works [17, 18], the optimization is formulated as

max _πθ_<sup>E</sup><sup>_x∼D,y∼πθ_(</sup><sup>_y|x_)</sup> � _rϕ_ ( _x, y_ )� _− β_ DKL� _πθ_ ( _y | x_ ) _|| π_ ref( _y | x_ )� _,_ (3)

3

## [rafailov_2023_dpo::s04::c02]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **3 Preliminaries**

where _β_ is a parameter controlling the deviation from the base reference policy _π_ ref, namely the initial SFT model _π_<sup>SFT</sup> . In practice, the language model policy _πθ_ is also initialized to _π_<sup>SFT</sup> . The added constraint is important, as it prevents the model from deviating too far from the distribution on which the reward model is accurate, as well as maintaining the generation diversity and preventing mode-collapse to single high-reward answers. Due to the discrete nature of language generation, this objective is not differentiable and is typically optimized with reinforcement learning. The standard approach [51, 40, 1, 28] has been to construct the reward function _r_ ( _x, y_ ) = _rϕ_ ( _x, y_ ) _− β_ (log _πθ_ ( _y | x_ ) _−_ log _π_ ref( _y | x_ )), and maximize using PPO [39].

## [rafailov_2023_dpo::s05::c00]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **4 Direct Preference Optimization**

Motivated by the challenges of applying reinforcement learning algorithms on large-scale problems such as fine-tuning language models, our goal is to derive a simple approach for policy optimization using preferences directly. Unlike prior RLHF methods, which learn a reward and then optimize it via RL, our approach leverages a particular choice of reward model parameterization that enables extraction of its optimal policy in closed form, without an RL training loop. As we will describe next in detail, our key insight is to leverage an analytical mapping from reward functions to optimal policies, which enables us to transform a loss function over reward functions into a loss function over policies. This change-of-variables approach avoids fitting an explicit, standalone reward model, while still optimizing under existing models of human preferences, such as the Bradley-Terry model. In essence, the policy network represents both the language model and the (implicit) reward.

**Deriving the DPO objective.** We start with the same RL objective as prior work, Eq. 3, under a general reward function _r_ . Following prior work [31, 30, 19, 15], it is straightforward to show that the optimal solution to the KL-constrained reward maximization objective in Eq. 3 takes the form:

<!-- Start of picture text -->
1<br>πr ( y | x ) = Z ( x ) π ref( y | x ) exp � β 1 r ( x, y ) � , (4)<br><!-- End of picture text -->

## [rafailov_2023_dpo::s05::c01]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **4 Direct Preference Optimization**

where _Z_ ( _x_ ) =<sup>�</sup> _y_<sup>_π_ref(</sup><sup>_y|x_) exp</sup> � _β_ <u>1</u><sup>_r_(</sup><sup>_x, y_)</sup> � is the partition function. See Appendix A.1 for a complete derivation. Even if we use the MLE estimate _rϕ_ of the ground-truth reward function _r_<sup>_∗_</sup> , it is still expensive to estimate the partition function _Z_ ( _x_ ) [19, 15], which makes this representation hard to utilize in practice. However, we can rearrange Eq. 4 to express the reward function in terms of its corresponding optimal policy _πr_ , the reference policy _π_ ref, and the unknown partition function _Z_ ( _·_ ). Specifically, we first take the logarithm of both sides of Eq. 4 and then with some algebra we obtain:

<!-- Start of picture text -->
r ( x, y ) =  β  log πr ( y | x ) (5)<br>π ref( y | x ) +  β  log  Z ( x ) .<br><!-- End of picture text -->

We can apply this reparameterization to the ground-truth reward _r_<sup>_∗_</sup> and corresponding optimal model _π_<sup>_∗_</sup> . Fortunately, the Bradley-Terry model depends only on the difference of rewards between two completions, i.e., _p_<sup>_∗_</sup> ( _y_ 1 _≻ y_ 2 _| x_ ) = _σ_ ( _r_<sup>_∗_</sup> ( _x, y_ 1) _− r_<sup>_∗_</sup> ( _x, y_ 2)). Substituting the reparameterization in Eq. 5 for _r_<sup>_∗_</sup> ( _x, y_ ) into the preference model Eq. 1, the partition function cancels, and we can express the human preference probability in terms of only the optimal policy _π_<sup>_∗_</sup> and reference policy _π_ ref. Thus, the optimal RLHF policy _π_<sup>_∗_</sup> under the Bradley-Terry model satisfies the preference model:

## [rafailov_2023_dpo::s05::c02]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **4 Direct Preference Optimization**

<!-- Start of picture text -->
1<br>p ∗ ( y 1 ≻ y 2 | x ) = (6)<br>1 + exp � β  log π π ref ∗ ( ( y y 2 2 | | x x ) ) − β  log π π ref ∗ ( ( y y 1 1 | | x x ) ) �<br><!-- End of picture text -->

The derivation is in Appendix A.2. While Eq. 6 uses the Bradley-Terry model, we can similarly derive expressions under the more general Plackett-Luce models [32, 23], shown in Appendix A.3.

Now that we have the probability of human preference data in terms of the optimal policy rather than the reward model, we can formulate a maximum likelihood objective for a parametrized policy _πθ_ . Analogous to the reward modeling approach (i.e. Eq. 2), our policy objective becomes:

<!-- Start of picture text -->
L DPO( πθ ;  π ref) =  − E( x,yw,yl ) ∼D log  σ β  log πθ ( yw | x ) . (7)<br>� � π ref( yw | x ) − β  log π π ref θ ( ( y y l l | |  x  x ) ) ��<br><!-- End of picture text -->

This way, we fit an implicit reward using an alternative parameterization, whose optimal policy is simply _πθ_ . Moreover, since our procedure is equivalent to fitting a reparametrized Bradley-Terry

4

model, it enjoys certain theoretical properties, such as consistencies under suitable assumption of the preference data distribution [4]. In Section 5, we further discuss theoretical properties of DPO in relation to other works.

**What does the DPO update do?** For a mechanistic understanding of DPO, it is useful to analyze the gradient of the loss function _L_ DPO. The gradient with respect to the parameters _θ_ can be written as:

## [rafailov_2023_dpo::s05::c03]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **4 Direct Preference Optimization**

<!-- Start of picture text -->
∇θL DPO( πθ ;  π ref) =<br>− β E( x,yw,yl ) ∼D σ (ˆ rθ ( x, yl )  − r ˆ θ ( x, yw )) ∇θ  log  π ( yw | x ) −∇θ  log  π ( yl | x ) ,<br>� � �� � � � �� � � �� � ��<br>higher weight when reward estimate is wrong increase likelihood of  yw decrease likelihood of  yl<br><!-- End of picture text -->

where ˆ _rθ_ ( _x, y_ ) = _β_ log _π_<sup>_π_</sup> ref<sup>_<u>θ</u>_</sup><sup><u>(</u></sup> (<sup>_<u>y</u>_</sup> _y_<sup>_<u>|</u>_</sup> _|_<sup>_x_</sup> _x_<sup><u>)</u></sup> )<sup>is the reward implicitly defined by the language model</sup><sup>_πθ_and refer-</sup> ence model _π_ ref (more in Section 5). Intuitively, the gradient of the loss function _L_ DPO increases the likelihood of the preferred completions _yw_ and decreases the likelihood of dispreferred completions _yl_ . Importantly, the examples are weighed by how much higher the implicit reward model ˆ _rθ_ rates the dispreferred completions, scaled by _β_ , i.e, how incorrectly the implicit reward model orders the completions, accounting for the strength of the KL constraint. Our experiments suggest the importance of this weighting, as a naïve version of this method without the weighting coefficient can cause the language model to degenerate (Appendix Table 3).

## [rafailov_2023_dpo::s05::c04]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **4 Direct Preference Optimization**

**DPO outline.** The general DPO pipeline is as follows: 1) Sample completions _y_ 1 _, y_ 2 _∼ π_ ref( _· | x_ ) for every prompt _x_ , label with human preferences to construct the offline dataset of preferences _D_ = _{x_<sup>(</sup><sup>_i_)</sup> _, yw_<sup>(</sup><sup>_i_)</sup><sup>_, y_</sup> _l_<sup>)(</sup><sup>_i_)</sup><sup>_}N_</sup> _i_ =1<sup>and 2) optimize the language model</sup><sup>_πθ_to minimize</sup><sup>_L_DPOfor the given</sup> _π_ ref and _D_ and desired _β_ . In practice, one would like to reuse preference datasets publicly available, rather than generating samples and gathering human preferences. Since the preference datasets are sampled using _π_<sup>SFT</sup> , we initialize _π_ ref = _π_<sup>SFT</sup> whenever available. However, when _π_<sup>SFT</sup> is not available, we initialize _π_ ref by maximizing likelihood of preferred completions ( _x, yw_ ), that is, _π_ ref = arg max _π_ E _x,yw∼D_ [log _π_ ( _yw | x_ )]. This procedure helps mitigate the distribution shift between the true reference distribution which is unavailable, and _π_ ref used by DPO. Further details related to the implementation and hyperparameters can be found in Appendix B.

## [rafailov_2023_dpo::s06::c00]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **5 Theoretical Analysis of DPO**

In this section, we give further interpretation of the DPO method, provide theoretical backing, and relate advantages of DPO to issues with actor critic algorithms used for RLHF (such as PPO [39]).

## [rafailov_2023_dpo::s07::c00]
Paper: Direct Preference Optimization: Your Language Model is Secretly a Reward Model (DPO) (2023) | Section: **Direct Preference Optimization: Your Language Model is Secretly a Reward Model** > **5 Theoretical Analysis of DPO** > **5.1 Your Language Model Is Secretly a Reward Model**

DPO is able to bypass both fitting an explicit reward and performing RL to learn the policy using a single maximum likelihood objective. Note the optimization objective Eq. 5 is equivalent to a Bradley-Terry model with a reward parameterization _r_<sup>_∗_</sup> ( _x, y_ ) = _β_ log _π_<sup>_π_</sup> ref _<u>θ</u>_<sup>_∗_</sup><sup><u>(</u></sup> (<sup>_<u>y</u>_</sup> _y_<sup>_<u>|</u>_</sup> _|_<sup>_x_</sup> _x_<sup><u>)</u></sup> )<sup>and we optimize our</sup> parametric model _πθ_ , equivalently to the reward model optimization in Eq. 2 under the change of variables. In this section we will build the theory behind this reparameterization, show that it does not constrain the class of learned reward models, and allows for the exact recovery of the optimal policy. We begin with by defining an equivalence relation between reward functions.

**Definition 1.** _We say that two reward functions r_ ( _x, y_ ) _and r_<sup>_′_</sup> ( _x, y_ ) _are equivalent iff r_ ( _x, y_ ) _− r_<sup>_′_</sup> ( _x, y_ ) = _f_ ( _x_ ) _for some function f ._

It is easy to see that this is indeed an equivalence relation, which partitions the set of reward functions into classes. We can state the following two lemmas:

**Lemma 1.** _Under the Plackett-Luce, and in particular the Bradley-Terry, preference framework, two reward functions from the same class induce the same preference distribution._

**Lemma 2.** _Two reward functions from the same equivalence class induce the same optimal policy under the constrained RL problem._

The proofs are straightforward and we defer them to Appendix A.5. The first lemma is a well-known under-specification issue with the Plackett-Luce family of models [32]. Due to this under-specification,

5

## [yu_2025_dapo::s00::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale**

1ByteDance Seed 2Institute for AI Industry Research (AIR), Tsinghua University

3The University of Hong Kong

4SIA-Lab of Tsinghua AIR and ByteDance Seed

Full author list in Contributions

## [yu_2025_dapo::s01::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **Abstract**

Inference scaling empowers LLMs with unprecedented reasoning ability, with reinforcement learning as the core technique to elicit complex reasoning. However, key technical details of state-of-the-art reasoning LLMs are concealed (such as in OpenAI o1 blog and DeepSeek R1 technical report), thus the community still struggles to reproduce their RL training results. We propose the **D** ecoupled Clip and **D** ynamic s **A** mpling **P** olicy **O** ptimization ( **DAPO** ) algorithm, and fully open-source a state-of-the-art large-scale RL system that achieves 50 points on AIME 2024 using Qwen2.5-32B base model. Unlike previous works that withhold training details, we introduce four key techniques of our algorithm that make large-scale LLM RL a success. In addition, we open-source our training code, which is built on the **verl** framework<sup>_a_</sup> , along with a carefully curated and processed dataset. These components of our open-source system enhance reproducibility and support future research in large-scale LLM RL.

**Date:** March 17, 2025 **Correspondence:** `zhouhao@air.tsinghua.edu.cn` , `wangmingxuan.89@bytedance.com` **Project Page:** `https://dapo-sia.github.io/`

> _a_ `https://github.com/volcengine/verl`

<!-- Start of picture text -->
80<br>70<br>60<br>DAPO<br>50<br>DeepSeek-R1-Zero-Qwen-32B<br>40<br>30<br>20<br>DAPO avg@32<br>10 DAPO pass@32<br>DAPO cons@32<br>0<br>0 2000 4000 6000 8000 10000<br>Training Steps<br>AIME 2024 Accuracy (%)<br><!-- End of picture text -->

**Figure 1** AIME 2024 scores of **DAPO** on the Qwen2.5-32B base model, outperforming the previous SoTA DeepSeekR1-Zero-Qwen-32B using 50% training steps. The x-axis represents the gradient update steps.

1

## [yu_2025_dapo::s02::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **1 Introduction**

Test-time scaling such as OpenAI’s o1 [1] and DeepSeek’s R1 [2] brings a profound paradigm shift to Large Language Models (LLMs) [3–7]. Test-time scaling enables longer Chain-of-Thought thinking and induces sophisticated reasoning behaviors, which makes the models superior in competitive math and coding tasks like AIME and Codeforces.

The central technique driving the revolution is large-scale Reinforcement Learning (RL), which elicits complex reasoning behaviors such as self-verification and iterative refinement. However, the actual algorithm and key recipe for scalable RL training remains a myth, hidden from technical reports of existing reasoning models [1, 2, 8–11]. In this paper, we reveal significant obstacles in large-scale RL training and open-source a scalable RL system with fully open-sourced algorithm, training code and dataset that provides democratized solutions with industry-level RL results.

We experiment over Qwen2.5-32B [12] as the pretrained model for RL. In our initial GRPO run, we achieved only 30 points on AIME — a performance significantly below DeepSeek’s RL (47 points). A thorough analysis reveals that the naive GRPO baseline suffers from several key issues such as entropy collapse, reward noise, and training instability. The broader community has encountered similar challenges in reproducing DeepSeek’s results [13–19] suggesting that critical training details may have been omitted in the R1 paper that are required to develop an industry-level, large-scale, and reproducible RL system.

## [yu_2025_dapo::s02::c01]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **1 Introduction**

To close this gap, we release an open-source state-of-the-art system for large-scale LLM RL, which achieves 50 points on AIME 2024 based on Qwen2.5-32B model, outperforming previous state-of-the-art results achieved by DeepSeek-R1-Zero-Qwen-32B [2] (47 points) using 50% training steps (Figure 1). We propose the **D** ecoupled Clip and **D** ynamic s **A** mpling **P** olicy **O** ptimization ( **DAPO** ) algorithm, and introduce 4 key techniques to make RL shine in the long-CoT RL scenario. Details are presented in Section 3.

1. **Clip-Higher** , which promotes the diversity of the system and avoids entropy collapse;

2. **Dynamic Sampling** , which improves training efficiency and stability;

3. **Token-Level Policy Gradient Loss** , which is critical in long-CoT RL scenarios;

4. **Overlong Reward Shaping** , which reduces reward noise and stabilizes training.

Our implementation is based on verl [20]. By fully releasing our state-of-the-art RL system including training code and data, we aim to reveal valuable insights to large-scale LLM RL that benefit the larger community.

## [yu_2025_dapo::s03::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **2 Preliminary** > **2.1 Proximal Policy Optimization (PPO)**

PPO [21] introduces a clipped surrogate objective for policy optimization. By constraining the policy updates within a proximal region of the previous policy using clip, PPO stabilizes training and improves sample efficiency. Specifically, PPO updates the policy by maximizing the following objective:

<!-- Start of picture text -->
πθ ( ot | q, o<t ) πθ ( ot | q, o<t )<br>J PPO( θ ) = E( q,a ) ∼D,o≤t∼πθ old ( ·|q ) min A ˆ t, clip A ˆ t , (1)<br>πθ old ( ot | q, o<t ) πθ old( ot | q, o<t ) ,  1  − ε,  1 +  ε<br>� � � � ��<br><!-- End of picture text -->

where ( _q, a_ ) is a question-answer pair from the data distribution _D_ , _ε_ is the clipping range of importance sampling ratio, and _A_<sup>ˆ</sup> _t_ is an estimator of the advantage at time step _t_ . Given the value function _V_ and the reward function _R_ , _A_<sup>ˆ</sup> _t_ is computed using the Generalized Advantage Estimation (GAE) [22]:

<!-- Start of picture text -->
∞<br>A ˆ GAE t ( γ,λ ) = �( γλ ) l δt + l, (2)<br>l =0<br><!-- End of picture text -->

where

<!-- Start of picture text -->
δl =  Rl  +  γV  ( sl +1)  − V  ( sl ) , 0  ≤ γ, λ ≤ 1 . (3)<br><!-- End of picture text -->

2

<!-- Start of picture text -->
0.40 w/ Clip-Higher w/ Clip-Higher<br>w/o Clip-Higher 0.7 w/o Clip-Higher<br>0.35<br>0.6<br>0.30<br>0.5<br>0.25<br>0.4<br>0.20<br>0.3<br>0.15<br>0.2<br>0.10<br>0.1<br>0.05<br>0.00 0.0<br>0 500 1000 1500 2000 2500 3000 0 500 1000 1500 2000 2500 3000<br>Step Step<br>(a) Accuracies on AIME. (b) Entropy of actor model.<br>AIME avg@32<br>Generation Entropy<br><!-- End of picture text -->

**Figure 2** The accuracy on the AIME test set and the entropy of the actor model’s generated probabilities during the RL training process, both before and after applying **Clip-Higher** strategy.

## [yu_2025_dapo::s04::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **2 Preliminary** > **2.2 Group Relative Policy Optimization (GRPO)**

Compared to PPO, GRPO eliminates the value function and estimates the advantage in a group-relative manner. For a specific question-answer pair ( _q, a_ ), the behavior policy _πθ_ old samples a group of _G_ individual responses _{oi}_<sup>_G_</sup> _i_ =1<sup>.Then,theadvantageofthe</sup><sup>_i_-thresponseiscalculatedbynormalizingthegroup-level</sup> rewards _{Ri}_<sup>_G_</sup> _i_ =1<sup>:</sup>

<!-- Start of picture text -->
i =1 )<br>A ˆ i,t = ri − mean( {Ri}G . (4)<br>std( {Ri} G i =1 )<br><!-- End of picture text -->

Similar to PPO, GRPO adopts a clipped objective, together with a directly imposed KL penalty term:

<!-- Start of picture text -->
J GRPO( θ ) = E( q,a ) ∼D,{oi}Gi =1 ∼πθ old ( ·|q )<br>1 G 1 |oi| (5)<br>� G � i =1 |oi| � t =1 � min � ri,t ( θ )  A ˆ i,t, clip� ri,t ( θ ) ,  1  − ε,  1 +  ε � A ˆ i,t � − βD KL( πθ||π ref)�� ,<br><!-- End of picture text -->

where

<!-- Start of picture text -->
πθ ( oi,t | q, oi,<t )<br>ri,t ( θ ) = (6)<br>πθ old( oi,t | q, oi,<t ) .<br><!-- End of picture text -->

It is also worth noting that GRPO computes the objective at the sample-level. To be exact, GRPO first calculates the mean loss within each generated sequence, before averaging the loss of different samples. As we will be discussing in Section 3.3, such difference may have an impact on the performance of the algorithm.

## [yu_2025_dapo::s05::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **2 Preliminary** > **2.3 Removing KL Divergence**

The KL penalty term is used to regulate the divergence between the online policy and the frozen reference policy. In the RLHF scenario [23], the goal of RL is to align the model behavior without diverging too far from the initial model. However, during training the long-CoT reasoning model, the model distribution can diverge significantly from the initial model, thus this restriction is not necessary. Therefore, we will exclude the KL term from our proposed algorithm.

3

## [yu_2025_dapo::s06::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **2 Preliminary** > **2.4 Rule-based Reward Modeling**

The use of reward model usually suffers from the reward hacking problem [24–29]. Instead, we directly use the final accuracy of a verifiable task as the outcome reward, computed using the following rule:

<!-- Start of picture text -->
1 , is_equivalent (ˆ y, y )<br>R (ˆ y, y ) = (7)<br>� − 1 , otherwise<br><!-- End of picture text -->

where _y_ is the ground-truth answer and _y_ ˆ is the predicted answer. This is proved to be an effective approach to activating the base model’s reasoning capability, as shown in multiple domains such as automated theorem proving [30–33], computer programming [34–37], and mathematics competition [2].

## [yu_2025_dapo::s07::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO**

We propose the **D** ecouple Clip and **D** ynamic s **A** mpling **P** olicy **O** ptimization (DAPO) algorithm. DAPO samples a group of outputs _{oi}_<sup>_G_</sup> _i_ =1<sup>foreachquestion</sup><sup>_q_pairedwiththeanswer</sup><sup>_a_,andoptimizesthepolicyviathe</sup> following objective:

<!-- Start of picture text -->
J DAPO( θ ) = E( q,a ) ∼D,{oi}Gi =1 ∼πθ old ( ·|q )<br>G |oi|<br>1<br>� � min � ri,t ( θ )  A ˆ i,t, clip� ri,t ( θ ) ,  1  − ε low ,  1 +  ε high� A ˆ i,t (8)<br>� � Gi =1 |oi| i =1 t =1 � �<br>s.t. 0  <<br>��� {oi |  is_equivalent ( a, oi ) } ��� < G,<br><!-- End of picture text -->

where

<!-- Start of picture text -->
πθ ( oi,t | q, oi,<t ) i =1 )<br>ri,t ( θ ) = A ˆ i,t = Ri − mean( {Ri}G . (9)<br>πθ old( oi,t | q, oi,<t ) , std( {Ri} G i =1 )<br><!-- End of picture text -->

The full algorithm can be found in Algorithm 1. In this section, we will introduce the key techniques associated with DAPO.

## [yu_2025_dapo::s08::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.1 Raise the Ceiling: Clip-Higher**

In our initial experiments using naive PPO [21] or GRPO [38], we observed the entropy collapse phenomenon: the entropy of the policy decreases quickly as training progresses (Figure 2b). The sampled responses of certain groups tend to be nearly identical. This indicates limited exploration and early deterministic policy, which can hinder the scaling process.

We propose the **Clip-Higher** strategy to address this issue. Clipping over the importance sampling ratio is introduced in Clipped Proximal Policy Optimization (PPO-Clip) [21] to restrict the trust region and enhance the stability of RL. We identify that the upper clip can restrict the exploration of the policy, where making an ‘exploitation’ token more probable is much easier yet the probability of an unlikely ‘exploration’ token is too tightly bounded to be uplifted.

## [yu_2025_dapo::s08::c01]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.1 Raise the Ceiling: Clip-Higher**

Concretely, when _ε_ = 0 _._ 2 (the default value of most algorithms) and _A_<sup>ˆ</sup> _i,t >_ 0 (the system tries to increase the probability), consider two actions with probabilities _πθ_ old( _oi | q_ ) = 0 _._ 01 and 0 _._ 9. The upper bounds of the increased probabilities _πθ_ ( _oi | q_ ) are 0 _._ 012 and 1 _._ 08, respectively ( _πθ_ old _·_ (1 + _ϵ_ )). This implies that ‘exploitation’ tokens with a higher probability ( _e.g._ , 0.9) are not constrained to get even extremely larger probabilities like 0.999. Conversely, for low-probability ‘exploration’ tokens, achieving a non-trivial increase in probability is considerably more challenging. Empirically, we also observe that the mean probability of up-clipped tokens is low: _πθ_ ( _oi | q_ ) _<_ 0 _._ 2 (Figure 3a). This finding supports our intuition that the upper clipping threshold indeed restricts the probability increase of low-probability ‘exploration’ tokens, thereby potentially constraining the exploration of the system.

4

<!-- Start of picture text -->
0.35<br>0.6<br>0.30<br>0.5<br>0.25 0.4<br>0.20 0.3<br>0.2<br>0.15<br>0.1<br>0.10<br>0.0<br>0 500 1000 1500 2000 2500 3000 0 2000 4000 6000 8000<br>Step Step<br>Mean Up-Clipped Probility<br>Samples with avg@32 = 100%<br><!-- End of picture text -->

<!-- Start of picture text -->
(a) Mean up-clipped probability.<br><!-- End of picture text -->

**(b)** The proportion of samples with an accuracy of 1.

**Figure 3** The mean up-clipped probability as well as the ratio of prompts with accuracy=1.

Adhering to the **Clip-Higher** strategy, we decouple the lower and higher clipping range as _ε_ low and _ε_ high, as highlighted in Equation 10:

## [yu_2025_dapo::s08::c02]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.1 Raise the Ceiling: Clip-Higher**

<!-- Start of picture text -->
J DAPO( θ ) = E( q,a ) ∼D,{oi}Gi =1 ∼πθ old ( ·|q )<br>G |oi|<br>1<br>� � min � ri,t ( θ )  A ˆ i,t, clip� ri,t ( θ ) ,  1  − ε low ,  1 +  ε high� A ˆ i,t (10)<br>� � Gi =1 |oi| i =1 t =1 � �<br>s.t. 0  <<br>��� {oi |  is_equivalent ( a, oi ) } ��� < G.<br><!-- End of picture text -->

We increase the value of _ε_ high to leave more room for the increase of low-probability tokens. As shown in Figure 2, this adjustment effectively enhances the policy’s entropy and facilitates the generation of more diverse samples. We keep _ε_ low as it is, because increasing it will suppress the probability of these tokens to 0, resulting in the collapse of the sampling space.

## [yu_2025_dapo::s09::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.2 The More the Merrier: Dynamic Sampling**

Existing RL algorithm suffers from the gradient-decreasing problem when some prompts have accuracy equal to 1. For example for GRPO, if all outputs _{oi}_<sup>_G_</sup> _i_ =1<sup>ofaparticularpromptarecorrectandreceivethesame</sup> reward, the resulting advantage for this group is _zero_ . A zero advantage results in zero policy gradients, shrinking the magnitude and increasing the noise sensitivity of the batch gradient, thereby degrading sample efficiency. Empirically, the number of samples with accuracy equal to 1 continues to increase, as shown in Figure 3b. This means that the effective number of prompts in each batch keeps decreasing, which can lead to larger variance in gradient and dampens the gradient signals for model training.

To this end, we propose to **over-sample and filter out prompts with the accuracy equal to 1 and 0** as illustrated in Equation 11, leaving all prompts in the batch with effective gradients and keeping a consistent number of prompts. The sampling cost for each batch is dynamic. Before training, we keep sampling until the batch is fully filled with samples whose accuracy is neither 0 nor 1.

<!-- Start of picture text -->
J DAPO( θ ) = E( q,a ) ∼D,{oi}Gi =1 ∼πθ old ( ·|q )<br>G |oi|<br>1<br>� � min � ri,t ( θ )  A ˆ i,t, clip� ri,t ( θ ) ,  1  − ε low ,  1 +  ε high� A ˆ i,t (11)<br>� � Gi =1 |oi| i =1 t =1 � �<br>s.t. 0  <<br>��� {oi |  is_equivalent ( a, oi ) } ��� < G.<br><!-- End of picture text -->

5

## [yu_2025_dapo::s09::c01]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.2 The More the Merrier: Dynamic Sampling**

<!-- Start of picture text -->
3.5 5000<br>w/ token-level loss w/ token-level loss<br>w/o token-level loss w/o token-level loss<br>3.0<br>4000<br>2.5<br>3000<br>2.0<br>1.5<br>2000<br>1.0<br>1000<br>0.5<br>0 2000 4000 6000 8000 0 2000 4000 6000 8000<br>Step Step<br>Generation Entropy<br>Mean Response Length<br><!-- End of picture text -->

**(a)** Entropy of actor model’s generation probabilities.

**(b)** Average length of actor model-generated responses

**Figure 4** The entropy of the probability distribution of the actor model, as well as the changes in response length.

Note that this strategy does not necessarily impede training efficiency, because the generation time is typically dominated by the generation of long-tail samples if the RL system is synchronized and the generation stage is not pipelined. Besides, we find that with dynamic sampling the experiment achieves the same performance faster as shown in Figure 6.

## [yu_2025_dapo::s10::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.3 Rebalancing Act: Token-Level Policy Gradient Loss**

The original GRPO algorithm employs a sample-level loss calculation, which involves first averaging the losses by token within each sample and then aggregating the losses across samples. In this approach, each sample is assigned an equal weight in the final loss computation. However, we find that this method of loss reduction introduces several challenges in the context of long-CoT RL scenarios.

Since all samples are assigned the same weight in the loss calculation, tokens within longer responses (which contain more tokens) may have a disproportionately lower contribution to the overall loss, which can lead to two adverse effects. First, for high-quality long samples, this effect can impede the model’s ability to learn reasoning-relevant patterns within them. Second, we observe that excessively long samples often exhibit low-quality patterns such as gibberish and repetitive words. Thus, sample-level loss calculation, due to its inability to effectively penalize those undesirable patterns in long samples, leads to an unhealthy increase in entropy and response length, as shown in Figure 4a and Figure 4b.

We introduce a **Token-level Policy Gradient Loss** in the long-CoT RL scenario to address the above limitations:

<!-- Start of picture text -->
J DAPO( θ ) = E( q,a ) ∼D,{oi}Gi =1 ∼πθ old ( ·|q )<br>G |oi|<br>1<br>� � min � ri,t ( θ )  A ˆ i,t, clip� ri,t ( θ ) ,  1  − ε low ,  1 +  ε high� A ˆ i,t , (12)<br>� � Gi =1 |oi| i =1 t =1 � �<br>s.t. 0  <<br>��� {oi |  is_equivalent ( a, oi ) } ��� < G.<br><!-- End of picture text -->

## [yu_2025_dapo::s10::c01]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.3 Rebalancing Act: Token-Level Policy Gradient Loss**

In this setting, longer sequences can have more influence on the overall gradient update compared to shorter sequences. Moreover, from the perspective of individual tokens, if a particular generation pattern can lead to an increase or decrease in reward, it will be equally prompted or suppressed, regardless of the length of the response in which it appears.

## [yu_2025_dapo::s11::c00]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.4 Hide and Seek: Overlong Reward Shaping**

In RL training, we typically set a maximum length for generation, with overlong samples truncated accordingly. We find that improper reward shaping for truncated samples can introduce reward noise and significantly disrupt the training process.

6

<!-- Start of picture text -->
5<br>0.35 w/o overlong filtering w/o overlong filtering<br>w/ overlong filtering w/ overlong filtering<br>0.30 4<br>0.25<br>3<br>0.20<br>0.15 2<br>0.10<br>1<br>0.05<br>0<br>0 1000 2000 3000 4000 5000 0 1000 2000 3000 4000 5000<br>Step Step<br>(a) Performance on AIME. (b) Entropy of actor model.<br>AIME avg@32<br>Generation Entropy<br><!-- End of picture text -->

**Figure 5** The accuracy of the actor model on AIME and the entropy of its generation probabilities, both before and after applying **Overlong Reward Shaping** strategy.

By default, we assign a punitive reward to truncated samples. This approach may introduce noise into the training process, as a sound reasoning process can be penalized solely due to its excessive length. Such penalties can potentially confuse the model regarding the validity of its reasoning process.

To investigate the impact of this reward noise, we first apply an **Overlong Filtering** strategy which masks the loss of truncated samples. We find that this approach significantly stabilizes training and enhances performance, as demonstrated in Figure 5.

## [yu_2025_dapo::s11::c01]
Paper: DAPO: An Open-Source LLM Reinforcement Learning System at Scale (2025) | Section: **DAPO: An Open-Source LLM Reinforcement Learning System at Scale** > **3 DAPO** > **3.4 Hide and Seek: Overlong Reward Shaping**

- **Algorithm 1 DAPO** : **D** ecoupled Clip and **D** ynamic s **A** mpling **P** olicy **O** ptimization **Input** initial policy model _πθ_ ; reawrd model _R_ ; task prompts _D_ ; hyperparameters _ε_ `low` _, ε_ `high` 1: **for** step = 1,...,M **do** 2: Sample a batch _Db_ from _D_ 3: Update the old policy model _πθold ← πθ_ 4: Sample _G_ outputs _{oi}_<sup>_G_</sup> _i_ =1<sup>_∼πθ_</sup> old<sup>(</sup><sup>_·|q_)foreachquestion</sup><sup>_q∈Db_</sup> 5: Compute rewards _{ri}_<sup>_G_</sup> _i_ =1<sup>foreachsampledoutput</sup><sup>_oi_byrunning</sup><sup>_R_</sup> 6: Filter out _oi_ and add the remaining to the dynamic sampling buffer ( **Dynamic Sampling** Equation (11)) 7: **if** buffer size _nb < N_ : 8: **continue** 9: For each _oi_ in the buffer, compute _A_<sup>ˆ</sup> _i,t_ for the _t_ -th token of _oi_ (Equation (9)) 10: **for** iteration = 1, ..., _µ_ **do** 11: Update the policy model _πθ_ by maximizing the DAPO objective (Equation (8))

- **Output** _πθ_

Furthermore, we propose **Soft Overlong Punishment** (Equation 13), a length-aware penalty mechanism designed to shape the reward for truncated samples. Specifically, when the response length exceeds the predefined maximum value, we define a punishment interval. Within this interval, the longer the response, the greater the punishment it receives. This penalty is added to the original rule-based correctness reward, thereby signaling to the model to avoid excessively long responses.

<!-- Start of picture text -->
0 , |y| ≤ L max  − L cache<br>( L max −L cache) −|y|<br>R length( y ) =  − 1 , L cache , LL maxmax  −< |Ly cache | < |y| ≤ L max (13)<br><!-- End of picture text -->

7
