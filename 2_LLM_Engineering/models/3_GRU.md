# Gated Recurrent Unit (GRU)

> **Key idea:** a GRU is a simpler LSTM. It keeps one memory, the hidden state, and uses two gates to decide how much of the past to use and how much of the memory to replace.

**Used for:** time-series forecasting · speech recognition · text classification · small or on-device models

**Contents:** [1. Why It Is Needed](#1-why-it-is-needed) · [2. Flow](#2-flow) · [3. How It Works](#3-how-it-works) · [4. Formulas](#4-formulas) · [5. Training](#5-training) · [6. Pros and Cons](#6-pros-and-cons) · [7. RNN vs LSTM vs GRU](#7-rnn-vs-lstm-vs-gru) · [8. Where It Stands Today](#8-where-it-stands-today)

---

## 1. Why It Is Needed

A basic [RNN](1_RNN.md) forgets early words. An [LSTM](2_LSTM.md) fixes this, but it needs two memories and three gates, which means more parameters and more computation.

A GRU keeps most of the LSTM's benefit with a simpler design: **one memory and two gates**.

---

## 2. Flow

![GRU flow: one cell in which the reset and update gates control how the hidden state is changed](images/gru_flow.svg)

Editable version: [gru_flow.drawio](images/gru_flow.drawio)

---

## 3. How It Works

At each step:

1. **Reset gate** — decides how much of the past to use when creating new content.
2. **New content** — combines the current input with the part of the past that the reset gate lets through.
3. **Update gate** — decides how much of the memory to replace with the new content.
4. **New hidden state** — the part of the old memory that is kept + the new content that is added.

One update gate does the work of the LSTM's forget and input gates: if it adds 20% new content, it keeps 80% of the old memory.

**Example** (simplified; a real GRU learns what to store as numbers)

```text
Text: "I grew up in France ... I speak fluent ___"

"France"          → Update gate high  → memory stores: France
"..."             → Update gate low   → memory still has: France
"I speak fluent"  → hidden state still carries: France

Prediction: French
```

---

## 4. Formulas

`[a, b]` means the two vectors joined together.

```text
Update gate:   z_t = σ(W_z × [h_(t-1), x_t] + b_z)
Reset gate:    r_t = σ(W_r × [h_(t-1), x_t] + b_r)
New content:   h̃_t = tanh(W_h × [r_t ⊙ h_(t-1), x_t] + b_h)
Hidden state:  h_t = (1 - z_t) ⊙ h_(t-1) + z_t ⊙ h̃_t
```

| Symbol   | Meaning                                                         |
| -------- | --------------------------------------------------------------- |
| `σ`      | Sigmoid; gives values from 0 (block) to 1 (let through)         |
| `tanh`   | Gives values from -1 to 1                                       |
| `⊙`      | Element-by-element multiplication (shown as × in the diagram)   |
| `W`, `b` | Weights and biases, learned in training and shared across steps |

> **Note:** some sources and libraries, including PyTorch, swap `z_t` and `1 - z_t`. The idea is the same; only the meaning of a high or low `z_t` is reversed.

**Hidden state update with numbers** (one value)

```text
Old memory:   h_(t-1) = 0.8     Update gate:  z_t = 0.25  (replace 25%, keep 75%)
New content:  h̃_t     = 0.4

h_t = (1 - 0.25) × 0.8 + 0.25 × 0.4
    = 0.60 + 0.10
    = 0.70
```

---

## 5. Training

GRUs are trained with **backpropagation through time (BPTT)**, like RNNs and LSTMs. When the update gate stays close to 0, the old memory passes through almost unchanged, so gradients can flow back through many steps without shrinking much.

---

## 6. Pros and Cons

### 6.1 Pros

- **Simpler than LSTM:** two gates and one memory.
- **Fewer parameters:** about 25% fewer than an LSTM of the same size, so it usually trains faster.
- **Longer memory than an RNN:** reduces the vanishing gradient problem.
- **Good with less data:** fewer parameters can mean less overfitting on small datasets.

### 6.2 Cons

| Limitation                     | Why it happens                                                       | Common solution   |
| ------------------------------ | -------------------------------------------------------------------- | ----------------- |
| **Less control over memory**   | No separate cell state or output gate                                | LSTM              |
| **Slow training**              | Each step waits for the previous one, so steps can't run in parallel | Transformers      |
| **Still limited on long text** | All past information must fit in a fixed-size memory                 | Attention         |
| **Exploding gradients**        | Gradients can still grow too large                                   | Gradient clipping |

---

## 7. RNN vs LSTM vs GRU

| Feature             | RNN                     | LSTM                            | GRU                             |
| ------------------- | ----------------------- | ------------------------------- | ------------------------------- |
| **Memory**          | Hidden state            | Cell state + hidden state       | Hidden state                    |
| **Gates**           | None                    | 3 (forget, input, output)       | 2 (reset, update)               |
| **Sets of weights** | 1                       | 4                               | 3                               |
| **Long sequences**  | Weak                    | Good                            | Good                            |
| **Cost per step**   | Lowest                  | Highest                         | Medium                          |
| **Choose it for**   | Learning, short inputs  | Longer or more complex patterns | Smaller models, limited compute |

LSTM and GRU often perform about the same, so it is worth testing both on your data.

---

## 8. Where It Stands Today

- **Transformers** have mostly replaced GRUs for language tasks.
- GRUs are still used for time-series forecasting, speech, and small or on-device models.
