# Novelty Search: Emotion-Aware Strategy Selection for Emotional Support

**Contributor:** Komali Kotte  
**Scope:** Preliminary literature scan related to emotion recognition, emotional-support strategy selection, and strategy-guided response generation.

## 1. Objective

This search examines whether prior work has already combined emotion recognition, support-strategy selection, and strategy-guided response generation in a pipeline similar to the project.

The goal is to identify nearby research and describe the project's possible contribution carefully. This document is a preliminary search, not a systematic review.

## 2. Search Queries

The following queries were used to locate related work:

- `LLM emotional support strategy planner preference bias ESConv`
- `ESConv strategy selection large language model emotion-aware response generation oracle strategy`
- `Emotional support conversation emotion and strategy prompting LLM pipeline strategy classifier`

These queries focus on strategy selection, emotional-support conversation datasets, and the effect of strategy choice on generated responses.

## 3. Related Work

### 3.1 Strategy Preference Bias in Emotional Support Conversation

Kang et al. (2024) study strategy preference bias in emotional-support conversation systems using ESConv. Their work discusses how language models may over-prefer certain support strategies and investigates ways external assistance can reduce this bias.

**Relevance:** This is directly related to the reliability of strategy selection. It suggests that strategy choice should be evaluated rather than assuming a language model will consistently choose the most appropriate strategy.

Reference: arXiv:2402.13211 (2024).  
https://arxiv.org/abs/2402.13211

### 3.2 straQ*: LLM-Based Strategy Planning

Wang et al. (2025) present straQ*, a line of work on using a language model as a strategy planner for emotional-support conversations.

**Relevance:** It is closely related to the idea of separating strategy planning from response generation. A project claiming that strategy planning itself is entirely new would therefore be too broad.

Reference: arXiv:2505.06987 (2025).  
https://arxiv.org/abs/2505.06987

### 3.3 ESCA: Strategy-Aware Emotional Support

ESCA describes an approach involving a strategy planner and a strategy-aligned prompt generator for emotional-support conversation.

**Relevance:** This work is another example of planning a support strategy before generating a response. It is important related work when describing a modular strategy-selection and generation pipeline.

Reference: AAAI Open Journal of the American Association for Artificial Intelligence, article 38807.  
https://ojs.aaai.org/index.php/AAAI/article/view/38807

### 3.4 STRIDE-ED

STRIDE-ED describes a pipeline involving emotion recognition, strategy inference, and strategy-guided response generation.

**Relevance:** Its pipeline is conceptually close to a multi-stage emotional-support system. The project should distinguish itself through its specific implementation, evaluation setup, or measured findings rather than claiming that the general pipeline is unprecedented.

Reference: arXiv:2604.07100 (2026).  
https://arxiv.org/abs/2604.07100

### 3.5 Uncertainty Estimation for Strategy Preference Bias

Zhou et al. (2025) investigate uncertainty estimation as a way to mitigate strategy preference bias.

**Relevance:** This work highlights the importance of uncertainty and confidence when selecting a support strategy. It may inform future evaluation of whether the system should trust a predicted strategy or use a fallback.

Reference: arXiv:2509.12661 (2025).  
https://arxiv.org/abs/2509.12661

## 4. Comparison and Research Gap

The located work shows that several elements of the proposed system already exist in related research:

- Emotion recognition has been studied for conversational systems.
- Emotional-support strategy planning has been explored.
- Strategy-aware prompting and response generation have been proposed.
- Strategy preference bias and uncertainty have been investigated.

Therefore, the project should **not** claim that combining emotion recognition, strategy selection, and response generation is entirely novel.

A narrower possible contribution is to measure how much response quality changes when the strategy is supplied as a reference (oracle strategy) compared with when the strategy is predicted by the project's own strategy-selection component. This comparison would need a clearly defined dataset split, consistent evaluation conditions, and suitable response-quality metrics.

The preliminary search did not establish that no prior paper has reported this exact comparison for the project's specific small, open-model pipeline and official ESConv evaluation split. That claim requires a fuller review of the papers and their experiments.

## 5. Suggested Evaluation Direction

If supported by the implementation and available data, the project could compare:

1. **Reference-strategy condition:** Generate a response using the reference strategy label.
2. **Predicted-strategy condition:** Generate a response using the strategy predicted by the system.

Keep the dataset split, response-generation model, prompt format, and decoding settings consistent across conditions. Report the number of examples and the evaluation method. If human evaluation is not available, state the limitations of any automatic metrics.

This experiment can estimate the effect of strategy-prediction errors on downstream response generation. It does not, by itself, prove that the complete system is novel.

## 6. Limitations of This Search

- This is a preliminary search based on titles, abstracts, and available descriptions, not a full systematic literature review.
- The cited papers should be read in full before making strong claims about their methods or results.
- The exact overlap between these papers and the project's implementation has not yet been verified.
- The proposed oracle-versus-predicted strategy comparison is a possible evaluation direction, not a confirmed result.

## 7. References

1. Kang et al. (2024). Research on strategy preference bias in emotional-support conversations. arXiv:2402.13211. https://arxiv.org/abs/2402.13211
2. Wang et al. (2025). straQ*: LLM-based strategy planning for emotional-support conversations. arXiv:2505.06987. https://arxiv.org/abs/2505.06987
3. ESCA. Strategy planning and strategy-aligned prompt generation for emotional-support conversation. AAAI OJS article 38807. https://ojs.aaai.org/index.php/AAAI/article/view/38807
4. STRIDE-ED (2026). Emotion recognition, strategy inference, and strategy-guided generation. arXiv:2604.07100. https://arxiv.org/abs/2604.07100
5. Zhou et al. (2025). Work on uncertainty estimation for mitigating strategy preference bias. arXiv:2509.12661. https://arxiv.org/abs/2509.12661
