# Recurrent Neural Network (RNN)

> **Key idea:** an RNN reads a sequence one step at a time and carries a hidden state forward, so each step can use what came before it.

**Used for:** text generation · sentiment analysis · speech recognition · time-series forecasting

**Contents:** [1. Why It Is Needed](#1-why-it-is-needed) · [2. Flow](#2-flow) · [3. How It Works](#3-how-it-works) · [4. Formulas](#4-formulas) · [5. Training](#5-training) · [6. Pros and Cons](#6-pros-and-cons) · [7. Where It Stands Today](#7-where-it-stands-today)

---

## 1. Why It Is Needed

### 1.1 What an ANN Does

A basic artificial neural network (ANN) takes a fixed-size input, passes it through its layers once, and gives an output:

```text
Input → Hidden layers → Output
```

This works well when the inputs don't form a sequence, such as predicting a house price from its size, location, and age.

### 1.2 Issues with an ANN and How an RNN Solves Them

#### A. Context Issues

> The ANN misses how words relate to each other.

| Issue          | What goes wrong                                                                 | Example                                                | RNN solution                                                 |
| -------------- | ------------------------------------------------------------------------------- | ------------------------------------------------------ | ------------------------------------------------------------ |
| **No memory**  | Each input is processed on its own; nothing is carried over from earlier inputs | Reading "love" without knowing that "I" came before it | Carries a hidden state, which works like a short-term memory |
| **Word order** | If word vectors are added or averaged to get a fixed size, the order is lost    | "dog bites man" and "man bites dog" look the same      | Reads words in order, so the order affects the hidden state  |

#### B. Size and Weight Issues

> An ANN has a fixed number of input slots, and every slot has its own weights.

![ANN vs RNN: the ANN has separate weights for each word slot, while the RNN uses the same weights for every word](images/ann_vs_rnn.svg)

**1. Fixed input size** — the number of slots can't change.

```text
"I love AI"            →  3 words  →  fits
"I love AI very much"  →  5 words  →  doesn't fit, so 2 words are cut
"Hello"                →  1 word   →  2 empty slots are filled with zeros (padding)
```

**2. Too many parameters** — longer sentences need more slots, and each slot adds more weights.

```text
3 words    →  3 slots    →  3 sets of weights
100 words  →  100 slots  →  100 sets of weights
```

**3. No shared learning** — the same word must be learned again in every position.

```text
"AI is great"  →  "AI" in slot 1  →  w1 learns about "AI"
"I love AI"    →  "AI" in slot 3  →  w3 knows nothing about it yet
```

**How an RNN solves them** — one slot and one set of weights, used again for every word.

| ANN issue           | RNN solution                                                          |
| ------------------- | --------------------------------------------------------------------- |
| Fixed input size    | Repeats the same step for each word, so any length works              |
| Too many parameters | Has one set of weights, whether the sentence has 3 words or 100       |
| No shared learning  | What it learns about "AI" in one position works in every position     |

> **Analogy:** an ANN is like a form with exactly 3 boxes and a different clerk for each box. An RNN is like one clerk who reads the words one by one and keeps notes.

---

## 2. Flow

![RNN flow: the folded loop on the left and the same network unrolled over three words on the right](images/rnn_flow.svg)

Editable version: [rnn_flow.drawio](images/rnn_flow.drawio)

---

## 3. How It Works

1. **Input** — convert each word into a vector (for example, a word embedding).
2. **Start** — set the initial hidden state `h0`, usually to zeros.
3. **Update** — at each step, combine the current input with the previous hidden state to get the new hidden state.
4. **Output** — use the hidden state to predict an output, at every step or only at the last one.
5. **Repeat** — pass the hidden state to the next step until the sequence ends.

**Example**

```text
Sentence: I love AI

t = 1:  x1 = "I"     + h0  →  h1  (has seen: I)
t = 2:  x2 = "love"  + h1  →  h2  (has seen: I love)
t = 3:  x3 = "AI"    + h2  →  h3  (has seen: I love AI)

h3 summarizes the whole sentence.
For sentiment analysis, the output is predicted from h3.
```

---

## 4. Formulas

```text
Hidden state:  h_t = tanh(W_xh × x_t + W_hh × h_(t-1) + b_h)
Output:        y_t = W_hy × h_t + b_y
```

| Symbol       | Meaning                                                                 |
| ------------ | ----------------------------------------------------------------------- |
| `x_t`        | Input vector at step `t`                                                |
| `h_t`        | Hidden state at step `t` (the network's memory)                         |
| `h_(t-1)`    | Hidden state from the previous step                                     |
| `y_t`        | Output at step `t`; apply softmax to turn it into class probabilities   |
| `W_xh`       | Weights from input to hidden state                                      |
| `W_hh`       | Weights from the previous hidden state to the current one               |
| `W_hy`       | Weights from hidden state to output                                     |
| `b_h`, `b_y` | Bias terms                                                              |

The same weights are used at every step, so an RNN can handle sequences of different lengths.

---

## 5. Training

RNNs are trained with **backpropagation through time (BPTT)**:

1. Unroll the network over the sequence.
2. Run the forward pass and calculate the loss.
3. Send the gradients backward through every time step.
4. Update the shared weights.

---

## 6. Pros and Cons

### 6.1 Pros

- **Remembers context:** uses earlier inputs to understand the current one.
- **Handles any length:** works on short and long sequences with the same network.
- **Small model:** sharing weights across steps keeps the number of parameters low.
- **Suits streaming data:** processes items as they arrive.

### 6.2 Cons

| Limitation              | Why it happens                                                | Common solution                     |
| ----------------------- | ------------------------------------------------------------- | ----------------------------------- |
| **Vanishing gradients** | Gradients shrink as they pass back through many steps         | LSTM, GRU                           |
| **Exploding gradients** | Gradients grow very large as they pass back through many steps | Gradient clipping                  |
| **Short memory**        | Early words fade from the hidden state in long sequences      | LSTM, GRU, attention                |
| **Slow training**       | Each step waits for the previous one, so steps can't run in parallel | Transformers                 |

---

## 7. Where It Stands Today

- **LSTM and GRU** improve the memory problem by using gates.
- **Transformers** have mostly replaced RNNs for language tasks.
- RNNs still suit small models, simple time series, and streaming data.
