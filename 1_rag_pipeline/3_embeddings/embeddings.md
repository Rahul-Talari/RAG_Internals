# Embeddings

> Embeddings convert text into numerical vectors that capture meaning.

**Used for:** semantic search · similarity · clustering · classification · retrieval

## Index

1. [Embedding Types](#1-embedding-types)
   1. [Frequency-based representations](#11-frequency-based-representations)
      1. [One-hot encoding](#111-one-hot-encoding)
      2. [Bag of words (BoW)](#112-bag-of-words-bow)
      3. [TF-IDF](#113-tf-idf-term-frequency-inverse-document-frequency)
      4. [N-grams](#114-n-grams)
   2. [Static word embeddings](#12-static-word-embeddings)
      1. [Word2Vec](#121-word2vec)
      2. [Other static embeddings](#122-other-static-embeddings)
   3. [Contextual embeddings](#13-contextual-embeddings)
   4. [Sentence and document embeddings](#14-sentence-and-document-embeddings)
   5. [LLM-based embeddings](#15-llm-based-embeddings)
2. [Customization](#2-customization)
3. [Evaluation](#3-evaluation)

---

| Type                         | Vector        | Level                    | Characteristics                                                               |
| ---------------------------- | ------------- | ------------------------ | ----------------------------------------------------------------------------- |
| Frequency-based              | Sparse        | Word, sentence, document | Simple and interpretable; limited semantic understanding                      |
| Static word (neural network) | Dense, static | Word                     | Fixed representations; learns semantic relationships from word statistics     |
| Contextual                   | Dense         | Word or token            | Changes representation based on surrounding context                           |
| Sentence/document            | Dense         | Sentence or document     | Captures overall meaning of larger text units for similarity and search       |
| LLM-based                    | Dense         | Various                  | Strong semantic, contextual, and multilingual representations for RAG         |

---

## 1. Embedding Types

### 1.1 Frequency-based representations

#### 1.1.1 One-hot encoding

**Represents:** word identity (one vector per word)

> **Key idea:** every word gets a binary vector with a single `1`.
> One-hot encoding creates vectors for individual words, not directly for entire sentences; a sentence is a sequence or matrix of its word vectors.

**Process**

1. **Vocabulary creation** — identify all unique words in the corpus.
2. **Vector assignment** — give each word a binary vector with one `1` and all remaining values `0`.
3. **Sentence representation** — represent a sentence as a sequence or matrix of word vectors.

**Example**

```text
Sentences:
    S1: I love AI
    S2: I love Python

Vocabulary: [I, love, AI, Python]  (Vocabulary Size = 4)
    I      → [1, 0, 0, 0]
    love   → [0, 1, 0, 0]
    AI     → [0, 0, 1, 0]
    Python → [0, 0, 0, 1]

Sentence Vectors:
    S1 → [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    S2 → [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
```

---

#### 1.1.2 Bag of words (BoW)

**Represents:** word frequency or presence (one vector per document or sentence)

> **Key idea:** count how often each vocabulary word appears.
> The vector length equals the vocabulary size.

**Process**

1. **Vocabulary creation** — identify all unique words in the corpus.
2. **Vectorization** — count the occurrence of every vocabulary word in each document.
3. **Document representation** — represent each document or sentence as a numerical frequency vector.

**Example**

```text
Sentences:
    S1: I love AI
    S2: I love Python
    S3: AI loves AI

Vocabulary: [I, love, AI, Python, loves]  (Vocabulary Size = 5)

Sentence Vectors:
    S1 → [1, 1, 1, 0, 0]
    S2 → [1, 1, 0, 1, 0]
    S3 → [0, 0, 2, 0, 1]
```

**Variants**

| Variant         | What it records                                  |
| --------------- | ------------------------------------------------ |
| Binary BoW      | Whether a word is present (`1`) or absent (`0`). |
| Count-based BoW | The frequency of each word in a document.        |

---

#### 1.1.3 TF-IDF: Term frequency-inverse document frequency

**Represents:** word importance relative to the corpus (one vector per document)

> **Key idea:** a word matters if it is frequent in *this* document but rare across the corpus.
> TF-IDF measures the importance of a word in a document relative to the entire corpus.

**Process**

1. **Vocabulary creation** — identify all unique words in the corpus.
2. **Term frequency (TF)** — how often a term appears in a document.
3. **Document frequency (DF)** — number of documents containing the term.
4. **Inverse document frequency (IDF)** — reduces the weight of terms that occur in many documents.
5. **TF-IDF calculation** — multiply TF by IDF.
6. **Document representation** — represent each document as a numerical TF-IDF vector.

**Formulas**

```text
TF      = Term count in document / Total terms in document
IDF     = ln(Total number of documents / Number of documents containing the term)
TF-IDF  = TF × IDF
```

**Example**

```text
Documents:
    D1: I love AI AI
    D2: I love Python
    D3: Python loves coding

Vocabulary: [I, love, AI, Python, loves, coding]
Total Documents (N) = 3

CALCULATE TF-IDF FOR D1:

1. TERM FREQUENCY (TF):
    Total terms in D1 = 4

    I      → 1/4 = 0.25
    love   → 1/4 = 0.25
    AI     → 2/4 = 0.50
    Python → 0/4 = 0
    loves  → 0/4 = 0
    coding → 0/4 = 0

1. INVERSE DOCUMENT FREQUENCY (IDF):
    IDF = ln(N / DF)

    I      → ln(3/2) = 0.405
    love   → ln(3/2) = 0.405
    AI     → ln(3/1) = 1.099
    Python → ln(3/2) = 0.405
    loves  → ln(3/1) = 1.099
    coding → ln(3/1) = 1.099

1. TF-IDF CALCULATION:
    TF-IDF = TF × IDF

    I      → 0.25 × 0.405 = 0.101
    love   → 0.25 × 0.405 = 0.101
    AI     → 0.50 × 1.099 = 0.549
    Python → 0
    loves  → 0
    coding → 0

1. FINAL TF-IDF VECTOR:
    D1 → [0.101, 0.101, 0.549, 0, 0, 0]
```

---

#### 1.1.4 N-grams

**Represents:** local word order and short phrases (one vector per document or sentence)

> **Key idea:** count runs of `N` consecutive words, so word order is partly kept.
> N-grams capture local word order and short-range context.

**Process**

1. **Tokenization and generation** — split text into tokens and generate consecutive sequences of length `N`.
2. **Vocabulary creation** — identify all unique N-grams in the corpus.
3. **Vectorization and representation** — count each N-gram and represent each document or sentence as a numerical vector.

**Types**

| Type    | `N` | Example unit                     |
| ------- | --: | -------------------------------- |
| Unigram |   1 | Individual word                  |
| Bigram  |   2 | Consecutive pair of words        |
| Trigram |   3 | Consecutive group of three words |

**Example**

```text
Sentences:
    S1: I love machine learning and I love AI
    S2: I love deep learning and I love machine learning

UNIGRAMS (N=1):
    [I, love, machine, learning, and, AI, deep]

    S1 → [2, 2, 1, 1, 1, 1, 0]
    S2 → [2, 2, 1, 2, 1, 0, 1]

BIGRAMS (N=2):
    [I love, love machine, machine learning, learning and,
     and I, love AI, love deep, deep learning]

    S1 → [2, 1, 1, 1, 1, 1, 0, 0]
    S2 → [2, 1, 1, 1, 1, 0, 1, 1]

TRIGRAMS (N=3):
    [I love machine, love machine learning, machine learning and,
     learning and I, and I love, I love AI,
     I love deep, love deep learning, deep learning and]

    S1 → [1, 1, 1, 1, 1, 1, 0, 0, 0]
    S2 → [1, 1, 0, 1, 1, 0, 1, 1, 1]
```

---

### 1.2 Static word embeddings

#### 1.2.1 Word2Vec

> **Key idea:** a shallow ANN learns semantic relationships and associations between words from a large text corpus.
> Once trained, it converts words into numerical vectors (embeddings).

**Architectures**

| Architecture                       | What it predicts                                        |
| ---------------------------------- | ------------------------------------------------------- |
| **CBOW (Continuous Bag of Words)** | A target word, using the surrounding context words.     |
| **Skip-gram**                      | The surrounding context words, using a target word.     |

**Common capabilities after training** (both CBOW and Skip-gram)

1. Identify semantically similar words, synonyms, and related words.
2. Measure word similarity using cosine similarity.
3. Perform word analogy tasks (King − Man + Woman ≈ Queen).

**Implementation**

- Use pretrained Word2Vec models.
- Train a custom Word2Vec model from scratch using your own text corpus.

#### 1.2.2 Other static embeddings

- **GloVe**
- **FastText**
- **Average Word2Vec**

---

### 1.3 Contextual embeddings

- **ELMo:** Uses bidirectional LSTM (BiLSTM) models to produce contextual representations.
- **BERT and RoBERTa:** Use transformer encoders to learn contextual representations through self-attention.

### 1.4 Sentence and document embeddings

- **SBERT**
- **Sentence Transformers**

### 1.5 LLM-based embeddings

- **Modern embedding models:** E5, BGE, and Nomic Embed

---

## 2. Customization

**Fine-tuning:** Adapts a pre-trained embedding model to a specific task or domain.

---

## 3. Evaluation

**MTEB — Massive Text Embedding Benchmark** · 🔗 [Leaderboard](https://huggingface.co/spaces/mteb/leaderboard)

Benchmarks embedding performance across tasks such as: Retrieval · Classification · Clustering · Semantic similarity
