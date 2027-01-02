# Transformer

> **Key idea:** a transformer reads all the words at the same time and uses **attention** to decide which words matter to each other. It doesn't need an RNN.

**Used for:** LLMs and chatbots · translation · summarization · embeddings · image and speech models

**Contents:** [1. Why It Is Needed](#1-why-it-is-needed) · [2. Flow](#2-flow) · [3. Building Blocks](#3-building-blocks) · [4. Self-Attention Example](#4-self-attention-example) · [5. Formulas](#5-formulas) · [6. Types of Transformers](#6-types-of-transformers) · [7. Training](#7-training) · [8. Pros and Cons](#8-pros-and-cons) · [9. Where It Stands Today](#9-where-it-stands-today)

---

## 1. Why It Is Needed

| Issue with RNN-based [Seq2Seq](4_Seq2Seq.md) | Transformer solution                                        |
| -------------------------------------------- | ----------------------------------------------------------- |
| **Slow:** reads one word after another       | Reads all input words in parallel                           |
| **Forgets early words** in long text         | Every word can look directly at every other word            |
| **Bottleneck:** one vector for all the input | The decoder can look at the encoder's output for every word |

```text
RNN:          I → love → AI        one at a time
Transformer:  [I, love, AI]        all at once, each word looks at the others
```

---

## 2. Flow

![Transformer flow: the encoder reads the input in parallel, and the decoder uses masked self-attention and cross-attention to write the next word](images/transformer_flow.svg)

Editable version: [transformer_flow.drawio](images/transformer_flow.drawio)

1. The **encoder** reads the input and gives each word a vector that includes its context.
2. The **decoder** looks at its own output so far and at the encoder's output.
3. It predicts the next word, adds it to the output, and repeats until `[END]`.

---

## 3. Building Blocks

### 3.1 Input: Embedding and Position

- **Tokenization:** splits the text into tokens (words or parts of words).
- **Embedding:** turns each token into a vector that captures its meaning.
- **Positional encoding:** adds the position of each token. All words are read at once, so without it "dog bites man" and "man bites dog" would look the same.

### 3.2 Attention

Attention lets a word collect information from the words that matter to it. Each word gets three vectors:

| Vector        | Question it answers             | Library analogy              |
| ------------- | ------------------------------- | ---------------------------- |
| **Query (Q)** | What am I looking for?          | Your search request          |
| **Key (K)**   | What do I contain?              | The label on each book       |
| **Value (V)** | What information do I give?     | The content inside the book  |

A word compares its query with every key. The better the match, the more of that word's value it takes.

**Types of attention**

| Type                      | Who looks at whom                                                 | Where used |
| ------------------------- | ----------------------------------------------------------------- | ---------- |
| **Self-attention**        | Each word looks at all the words in the same sentence             | Encoder    |
| **Masked self-attention** | Each word looks only at itself and earlier words, not future ones | Decoder    |
| **Cross-attention**       | The decoder (Q) looks at the encoder's output (K, V)              | Decoder    |

**Multi-head attention** runs several attentions in parallel. Each head can learn a different kind of link, such as grammar, meaning, or which noun "it" refers to. The results are then joined.

### 3.3 Feed-Forward Network

A small neural network applied to each word separately. Attention **collects** information from other words, and the feed-forward network **processes** it.

### 3.4 Add & Norm

- **Add (residual connection):** adds the layer's input back to its output, so information and gradients pass easily through many layers.
- **Norm (layer normalization):** keeps the values in a stable range, so training is smoother.

### 3.5 Output: Linear and Softmax

- **Linear:** gives a score to every token in the vocabulary.
- **Softmax:** turns the scores into probabilities, which are used to choose the next word.

---

## 4. Self-Attention Example

**What it does**

```text
"The cat slept because it was tired"

What does "it" refer to?
"it" looks at every word → strongest match: "cat"
So the vector for "it" now carries information about "cat".
```

**With numbers** (simplified: one number per value, scores already scaled)

```text
Sentence: I love AI        Word being updated: "AI"

Step 1: Scores (Q of "AI" · K of each word)
    I = 1,   love = 1,   AI = 2

Step 2: Softmax (turns scores into weights that add up to 1)
    I = 0.21,   love = 0.21,   AI = 0.58

Step 3: Weighted sum of values (V: I = 1, love = 2, AI = 3)
    0.21 × 1 + 0.21 × 2 + 0.58 × 3 = 2.37

The new value for "AI" is a mix of all three words.
```

This happens for every word at the same time.

---

## 5. Formulas

```text
Q, K, V:        Q = X × W_Q,   K = X × W_K,   V = X × W_V
Attention:      Attention(Q, K, V) = softmax(Q × Kᵀ / √d_k) × V
Multi-head:     MultiHead = Concat(head_1, ..., head_h) × W_O
Feed-forward:   FFN(x) = W_2 × ReLU(W_1 × x + b_1) + b_2
Add & Norm:     output = LayerNorm(x + Layer(x))
```

| Symbol              | Meaning                                                            |
| ------------------- | ------------------------------------------------------------------ |
| `X`                 | Input vectors, one row per word                                    |
| `W_Q`, `W_K`, `W_V` | Learned weights that create Q, K, and V                            |
| `Q × Kᵀ`            | Match score between every pair of words                            |
| `√d_k`              | Scaling by the key size; keeps the scores from growing too large   |
| `h`                 | Number of attention heads                                          |

These are the formulas of the original 2017 transformer. Many newer models change some details, such as normalizing before each layer instead of after it.

---

## 6. Types of Transformers

| Type                | How it works                                  | Best for                                | Examples                  |
| ------------------- | --------------------------------------------- | --------------------------------------- | ------------------------- |
| **Encoder-only**    | Each word sees the words on both sides        | Classification, NER, embeddings, search | BERT, RoBERTa, ModernBERT |
| **Decoder-only**    | Each word sees only earlier words             | Text generation, chatbots               | GPT, Claude, Llama        |
| **Encoder-decoder** | Encoder reads the input, decoder writes       | Translation, summarization              | T5, BART                  |

**In RAG:** the embedding model is often encoder-only (it finds the documents), and the LLM is usually decoder-only (it writes the answer).

---

## 7. Training

| Type                | Training task                               | Example                                  |
| ------------------- | ------------------------------------------- | ---------------------------------------- |
| **Encoder-only**    | Predict hidden words (masked language model) | "I [MASK] AI" → love                    |
| **Decoder-only**    | Predict the next word                       | "I love" → AI                            |
| **Encoder-decoder** | Produce the output from the input           | "I love AI" → "J'aime l'IA"              |

Models are usually **pre-trained** on large amounts of text, then **fine-tuned** for a specific task or to follow instructions.

---

## 8. Pros and Cons

### 8.1 Pros

- **Fast training:** processes all words in parallel, which suits GPUs.
- **Handles long-range links:** any word can look directly at any other word.
- **Scales well:** quality tends to improve with more data and larger models.
- **Flexible:** the same design works for text, images, and audio.

### 8.2 Cons

| Limitation                  | Why it happens                                                                  | Common solution                        |
| --------------------------- | ------------------------------------------------------------------------------- | -------------------------------------- |
| **Expensive on long text**  | Every word is compared with every other word; 2× the words means 4× the scores  | FlashAttention, sparse attention       |
| **Limited context window**  | Memory and training limit how many tokens fit                                   | Chunking, RAG                          |
| **Needs a lot of data**     | Has many parameters and few built-in assumptions                                | Pre-trained models, fine-tuning        |
| **Slow generation**         | The output is still written one token at a time                                 | KV cache, speculative decoding         |

---

## 9. Where It Stands Today

- Introduced in 2017 in the paper **"Attention Is All You Need"**.
- It is the base of nearly all of today's LLMs, most of which are **decoder-only**.
- Common upgrades include rotary position embeddings (**RoPE**), grouped-query attention (**GQA**), and mixture of experts (**MoE**).
