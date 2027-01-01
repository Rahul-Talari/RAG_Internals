# NLP to LLM: A Practical Overview

**Contents:** [Text Data Hierarchy](#text-data-hierarchy) · [1. Text Processing](#1-text-processing-and-linguistic-analysis) · [2. Embeddings](#2-text-representation-and-embeddings) · [3. NLP Models](#3-nlp-models) · [Explanations](#explanations)

---

## Text Data Hierarchy

**Corpus** (collection of documents) → **Document** (sequence of words or tokens) → **Word/Token** (individual text unit) · **Vocabulary** (set of unique words or tokens)

---

## 1. Text Processing and Linguistic Analysis

### 1.1 Text preprocessing

**a. Text cleaning** — Prepares clean text for text classification, sentiment analysis, and information extraction.

- Removing HTML tags and URLs
- Removing unwanted characters and noise
- Removing duplicate spaces
- Removing unnecessary punctuation

**b. Text normalization** — Ensures consistent text representation for search, information retrieval, and text classification.

- Case normalization (lowercasing)
- Unicode normalization
- Contraction and abbreviation expansion
- Spelling correction
- Number normalization
- Word normalization (stemming, lemmatization)
- Stop-word removal

**c. Tokenization** — Converts text into tokens for language modeling, machine translation, and LLM processing.

- Word tokenization
- Subword tokenization (Byte Pair Encoding - BPE)
- Character tokenization

### 1.2 Linguistic analysis

Helps understand grammatical structure, identify entities, and extract relationships for question answering and information extraction.

- Sentence segmentation
- Part-of-speech (POS) tagging
- Named entity recognition (NER)
- Dependency parsing
- Constituency parsing

---

## 2. Text Representation and Embeddings

Embeddings convert text into numerical vectors that capture meaning.

Full notes and worked examples: [embeddings.md](1_rag_pipeline/3_embeddings/embeddings.md)

---

## 3. NLP Models

### 3.1 Neural network architectures

- Artificial neural networks (ANN)
- Recurrent neural networks (RNN)
- Long short-term memory networks (LSTM)
- Gated recurrent units (GRU)

### 3.2 Sequence and transformer models

- Seq2Seq encoder-decoder architectures
- Attention mechanisms
- Transformers
  - **BERT:** Encoder-only
  - **GPT:** Decoder-only
  - **T5:** Encoder-decoder

---

<br>
<br>

# Explanations

> Detailed explanations and worked examples, following the index above.

## 3. NLP Models

_Explanations to be added._
