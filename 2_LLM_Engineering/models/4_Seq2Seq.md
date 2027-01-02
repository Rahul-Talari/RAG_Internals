# Seq2Seq: Encoder-Decoder Architecture

> **Key idea:** Seq2Seq turns one sequence into another. An **encoder** reads the whole input and sums it up, then a **decoder** writes the output one word at a time.

**Used for:** machine translation · text summarization · chatbots · speech-to-text

**Contents:** [1. Why It Is Needed](#1-why-it-is-needed) · [2. Flow](#2-flow) · [3. How It Works](#3-how-it-works) · [4. Formulas](#4-formulas) · [5. Training](#5-training) · [6. Pros and Cons](#6-pros-and-cons) · [7. Where It Stands Today](#7-where-it-stands-today)

---

## 1. Why It Is Needed

A single [RNN](1_RNN.md), [LSTM](2_LSTM.md), or [GRU](3_GRU.md) that gives one output per input word can't translate well, for two reasons:

| Issue                 | Example                                                                     | Seq2Seq solution                                     |
| --------------------- | --------------------------------------------------------------------------- | ---------------------------------------------------- |
| **Different lengths** | "I love AI" has 3 words; the French "J'aime l'IA" has 2                     | The output can be shorter or longer than the input   |
| **Different order**   | "red car" becomes "voiture rouge" (car red), so the order is swapped        | The decoder starts only after the whole input is read |

---

## 2. Flow

![Seq2Seq flow: the encoder reads "I love AI", passes a context vector to the decoder, and the decoder writes "J'aime l'IA"](images/seq2seq_flow.svg)

Editable version: [seq2seq_flow.drawio](images/seq2seq_flow.drawio)

---

## 3. How It Works

| Part               | Role                                                                     |
| ------------------ | ------------------------------------------------------------------------ |
| **Encoder**        | An RNN, LSTM, or GRU that reads the input                                |
| **Context vector** | The encoder's last hidden state; a fixed-size summary of the whole input |
| **Decoder**        | A second RNN, LSTM, or GRU that writes the output                        |

**Example:** translate "I love AI" into French

```text
ENCODER (reads)
    "I"     →  h1
    "love"  →  h2
    "AI"    →  h3  →  context vector (summary of "I love AI")

DECODER (writes)
    Step 1:  context + [START]   →  s1  →  "J'aime"
    Step 2:  s1      + "J'aime"  →  s2  →  "l'IA"
    Step 3:  s2      + "l'IA"    →  s3  →  [END]  →  stop

Output: J'aime l'IA
```

`[START]` tells the decoder to begin, and `[END]` tells it to stop. This is how the output can be any length.

> **Analogy:** a human translator listens to the full sentence, keeps its meaning in mind, and then says it in the other language.

---

## 4. Formulas

```text
Encoder:         h_t = RNN(x_t, h_(t-1))
Context vector:  c = h_T                          (last encoder state)
Decoder start:   s_0 = c
Decoder:         s_t = RNN(y_(t-1), s_(t-1))
Output:          P(y_t) = softmax(W × s_t + b)    (probability of each word)
```

| Symbol    | Meaning                                             |
| --------- | --------------------------------------------------- |
| `x_t`     | Input word vector at step `t`                       |
| `h_t`     | Encoder hidden state                                |
| `s_t`     | Decoder hidden state                                |
| `y_(t-1)` | Previous output word; `[START]` at the first step   |
| `RNN(…)`  | One step of an RNN, LSTM, or GRU                    |

With an LSTM, both the hidden state and the cell state are passed to the decoder.

---

## 5. Training

The encoder and decoder are trained together on pairs, such as an English sentence and its French translation.

**Teacher forcing:** during training, the decoder gets the **correct** previous word instead of its own guess. This makes training faster and more stable.

```text
Correct output: J'aime l'IA
Decoder guesses "Je" at step 1 (wrong)

Without teacher forcing:  step 2 gets "Je"      → the mistake can spread
With teacher forcing:     step 2 gets "J'aime"  → training stays on track
```

**When generating**, the correct words aren't available, so the decoder uses its own output. It can choose words in two common ways:

- **Greedy search:** picks the most likely word at each step.
- **Beam search:** keeps several of the best partial sentences and picks the best one at the end.

---

## 6. Pros and Cons

### 6.1 Pros

- **Flexible lengths:** the input and output can have different lengths.
- **Handles reordering:** the whole input is read before writing starts.
- **Trained end to end:** one model learns the whole task from input-output pairs.
- **General design:** the same structure works for translation, summarization, and speech.

### 6.2 Cons

| Limitation              | Why it happens                                                              | Common solution                       |
| ----------------------- | --------------------------------------------------------------------------- | ------------------------------------- |
| **Context bottleneck**  | One fixed-size vector must hold the whole input, so long sentences lose detail | Attention                          |
| **Forgets early words** | The last hidden state is influenced most by the latest words                | Attention, LSTM, GRU                  |
| **Mistakes spread**     | Each output word depends on the previous ones                               | Beam search                           |
| **Slow**                | Words are processed one after another                                       | Transformers                          |

**The bottleneck in short**

```text
3-word sentence   →  one context vector  →  enough room
50-word sentence  →  same-size vector    →  details are lost
```

**Attention** fixes this by letting the decoder look back at **all** encoder states (`h1`, `h2`, `h3`), not only the last one.

---

## 7. Where It Stands Today

- **Attention** was added to Seq2Seq to remove the bottleneck, and later became the core of transformers.
- **Transformers** have mostly replaced RNN-based Seq2Seq models.
- **The encoder-decoder idea is still used:** T5 and BART are encoder-decoder transformers.
