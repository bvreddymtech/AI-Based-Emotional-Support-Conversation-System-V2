# Stage 1: Emotion Analysis

**Owner:** Komali (23BQ1A4290)

## 1. Purpose

Stage 1 analyses the user's message and predicts the emotion expressed in that message. The predicted emotion is passed to the later stages of the emotional-support conversation pipeline so that the response can take the user's emotional state into account.

## 2. Input and output

- **Input:** A user message, represented as token IDs after text tokenization.
- **Encoder representation:** The transformer encoder produces a pooled representation \(h\).
- **Representation shape stated in the project notes:** \(h \in \mathbb{R}^{768}\).
- **Output shape stated in the project notes:** A probability distribution over seven emotion labels, \(p \in [0,1]^7\).

The exact tokenizer, encoder checkpoint, seven label names, and preprocessing steps should match the implementation in the repository. Do not assume these details if the source code specifies something different.

## 3. Emotion classification

The project notes describe the classification process using a simplified linear classification head.

First, the classifier calculates a score (logit) for each emotion:

\[
z = Wh + b
\]

where:

- \(h\) is the pooled representation produced by the encoder.
- \(W\) is the classifier weight matrix.
- \(b\) is the bias vector.
- \(z\) contains the scores for the emotion classes.

For seven emotion classes and a 768-dimensional representation, the simplified dimensions are:

\[
W \in \mathbb{R}^{7 \times 768}, \qquad b \in \mathbb{R}^{7}
\]

The logits are converted into probabilities using softmax:

\[
P(e_k \mid x) =
\frac{\exp(z_k)}{\sum_{j=1}^{7}\exp(z_j)}
\]

Here, \(x\) is the input message and \(e_k\) is the \(k\)-th emotion class. The probabilities across all seven classes sum to 1.

The predicted emotion is the class with the highest probability:

\[
\hat{e} = \arg\max_k P(e_k \mid x)
\]

The predicted label \(\hat{e}\) is then made available to the next stage of the pipeline.

## 4. Illustrative softmax calculation

For a simple example, suppose a classifier produces three logits:

\[
z = (2, 1, 0)
\]

Their exponentials are approximately:

\[
\exp(z) = (7.389,\ 2.718,\ 1)
\]

The sum is approximately \(11.107\). The resulting probabilities are:

\[
p \approx (0.665,\ 0.245,\ 0.090)
\]

The first class has the highest probability in this example. This is an illustration of softmax, not a measured result from the project's model.

## 5. Classifier parameter-count note

For the simplified single linear layer with seven outputs and 768 input features:

\[
7 \times 768 + 7 = 5,383
\]

This count includes the weights and biases of that one linear layer only. The project notes state that the actual classification head contains an additional dense layer, so **5,383 is not the total parameter count of the complete implemented head**.

## 6. Handoff to the next stage

Stage 1 supplies its predicted emotion label to the subsequent conversation pipeline. The later stages can use this label together with the conversation context when selecting an emotional-support strategy and generating a response.

## 7. Implementation details to verify

Before treating this document as a final description of the implementation, check the repository source code and confirm:

1. The exact encoder model and checkpoint.
2. The tokenizer and text preprocessing steps.
3. The actual seven emotion labels and their order.
4. The pooling method used to obtain the encoder representation.
5. The exact classifier-head layers and dimensions.
6. How the predicted emotion is passed to the next stage.
7. The evaluation metrics and test results, if they are reported.

Update this document if the implementation differs from the simplified mathematical description above.

## References

- Goodfellow, I., Bengio, Y., and Courville, A. *Deep Learning*, Chapter 6.2.2.3.
- `j-hartmann/emotion-english-distilroberta-base` model reference, as listed in the project contribution guide. Verify that this is the checkpoint actually used by the repository before describing it as the implemented model.
