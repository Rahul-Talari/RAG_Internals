# Long Short-Term Memory (LSTM)

> **Key idea:** an LSTM is an RNN with a separate long-term memory and three gates that decide what to forget, what to add, and what to pass on.

**Used for:** text generation · machine translation · speech recognition · time-series forecasting

**Contents:** [1. Why It Is Needed](#1-why-it-is-needed) · [2. Flow](#2-flow) · [3. How It Works](#3-how-it-works) · [4. Formulas](#4-formulas) · [5. Training](#5-training) · [6. Pros and Cons](#6-pros-and-cons) · [7. Where It Stands Today](#7-where-it-stands-today)

---

## 1. Why It Is Needed

A basic [RNN](1_RNN.md) rewrites its whole memory at every step, so early words fade in long sequences. For example:

"I grew up in **France** ... (many words later) ... I speak fluent **___**."

To predict "French", the network must still remember "France". An LSTM can keep that information in its long-term memory until it is needed.

---

## 2. Flow

![LSTM flow: one cell in which the forget, input, and output gates control the cell state and the hidden state](images/lstm_flow.svg)

Editable version: [lstm_flow.drawio](images/lstm_flow.drawio)

---

## 3. How It Works

An LSTM carries two memories from step to step:

| Memory               | Role                                                         |
| -------------------- | ------------------------------------------------------------ |
| **Cell state `C`**   | Long-term memory; changed only by forgetting and adding      |
| **Hidden state `h`** | Short-term memory; used for the output and for the next step |

At each step:

1. **Forget gate** — decides how much of the old cell state to keep.
2. **Input gate** — decides how much of the new content to add.
3. **Update** — cell state = the part of the old memory that is kept + the new content that is added.
4. **Output gate** — decides which part of the cell state becomes the new hidden state.

**Example** (simplified; a real LSTM learns what to store as numbers)

```text
Text: "I grew up in France ... I speak fluent ___"

"France"          → Input gate opens      → cell state stores: France
"..."             → Forget gate keeps it  → cell state still has: France
"I speak fluent"  → Output gate opens     → hidden state uses: France

Prediction: French
```

---

## 4. Formulas

`[h_(t-1), x_t]` means the previous hidden state and the current input joined together.

```text
Forget gate:       f_t = σ(W_f × [h_(t-1), x_t] + b_f)
Input gate:        i_t = σ(W_i × [h_(t-1), x_t] + b_i)
New content:       C̃_t = tanh(W_C × [h_(t-1), x_t] + b_C)
Cell state:        C_t = f_t ⊙ C_(t-1) + i_t ⊙ C̃_t
Output gate:       o_t = σ(W_o × [h_(t-1), x_t] + b_o)
Hidden state:      h_t = o_t ⊙ tanh(C_t)
```

| Symbol   | Meaning                                                           |
| -------- | ----------------------------------------------------------------- |
| `σ`      | Sigmoid; gives values from 0 (block) to 1 (let through)           |
| `tanh`   | Gives values from -1 to 1                                         |
| `⊙`      | Element-by-element multiplication (shown as × in the diagram)     |
| `W`, `b` | Weights and biases, learned in training and shared across steps   |

**Cell state update with numbers** (one value)

```text
Old memory:   C_(t-1) = 0.8     Forget gate:  f_t = 0.9  (keep 90%)
New content:  C̃_t     = 0.5     Input gate:   i_t = 0.2  (add 20%)

C_t = 0.9 × 0.8 + 0.2 × 0.5
    = 0.72 + 0.10
    = 0.82
```

---

## 5. Training

LSTMs are trained with **backpropagation through time (BPTT)**, like RNNs. The difference is the cell state: it is updated mostly by adding, so when the forget gate stays close to 1, gradients can flow back through many steps without shrinking much.

---

## 6. Pros and Cons

### 6.1 Pros

- **Longer memory:** remembers information over many more steps than a basic RNN.
- **Reduces vanishing gradients:** the cell state gives gradients a more direct path back.
- **Selective memory:** the gates learn what to keep, add, and ignore.
- **Suits sequence data:** works well for time series, speech, and streaming input.

### 6.2 Cons

| Limitation                         | Why it happens                                                       | Common solution   |
| ---------------------------------- | -------------------------------------------------------------------- | ----------------- |
| **More parameters**                | Has four sets of weights, where a basic RNN has one                  | GRU               |
| **Slow training**                  | Each step waits for the previous one, so steps can't run in parallel | Transformers      |
| **Still limited on long text**     | All past information must fit in a fixed-size memory                 | Attention         |
| **Exploding gradients**            | Gradients can still grow too large                                   | Gradient clipping |

---

## 7. Where It Stands Today

- **GRU** is a simpler version with two gates and no separate cell state.
- **Transformers** have mostly replaced LSTMs for language tasks.
- LSTMs are still used for time-series forecasting, speech, and small or on-device models.
