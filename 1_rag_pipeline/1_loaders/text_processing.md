# Text Processing and Linguistic Analysis

**Contents:** [Text Data Hierarchy](#text-data-hierarchy) · [1. Text Preprocessing](#1-text-preprocessing) · [2. Linguistic Analysis](#2-linguistic-analysis)

---

## Text Data Hierarchy

**Corpus** (collection of documents) → **Document** (sequence of words or tokens) → **Word/Token** (individual text unit) · **Vocabulary** (set of unique words or tokens)

---

## 1. Text Preprocessing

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

---

## 2. Linguistic Analysis

Helps understand grammatical structure, identify entities, and extract relationships for question answering and information extraction.

- Sentence segmentation
- Part-of-speech (POS) tagging
- Named entity recognition (NER)
- Dependency parsing
- Constituency parsing
