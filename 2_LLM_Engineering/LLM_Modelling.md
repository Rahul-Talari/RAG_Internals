# NLP to LLM: A Practical Overview

**Contents:** [1. Text Processing](#1-text-processing-and-linguistic-analysis) · [2. Embeddings](#2-text-representation-and-embeddings) · [3. NLP Models](#3-nlp-models)

---

## 1. Text Processing and Linguistic Analysis

Cleaning, normalizing, and tokenizing text, and analyzing its grammatical structure.

Full notes: [text_processing.md](../1_rag_pipeline/1_loaders/text_processing.md)

---

## 2. Text Representation and Embeddings

Embeddings convert text into numerical vectors that capture meaning.

Full notes and worked examples: [embeddings.md](../1_rag_pipeline/3_embeddings/embeddings.md)

---

## 3. NLP Models

### 3.1 Earlier neural networks

Mostly replaced by transformers for language tasks, but useful for understanding how they evolved.

- Artificial neural networks (ANN)
- Recurrent neural networks (RNN)
- Long short-term memory networks (LSTM)
- Gated recurrent units (GRU)
- Seq2Seq encoder-decoder architectures (RNN-based)
- Attention mechanisms (first added to Seq2Seq, later the core of transformers)

### 3.2 Transformers

- **Encoder-only:** understanding tasks such as classification, NER, and embeddings
  - BERT, RoBERTa, ModernBERT
- **Decoder-only:** text generation; the standard design for today's LLMs
  - GPT, Claude, Gemini, Llama, Qwen, DeepSeek, Mistral
- **Encoder-decoder:** input-to-output tasks such as translation and summarization
  - T5, BART

### 3.3 Modern LLM developments

- **Mixture of experts (MoE):** activates only some parts of the model for each token, which lowers compute cost.
- **Reasoning models:** work through intermediate steps before giving the final answer.
- **Multimodal models:** handle text together with images, audio, or video.
