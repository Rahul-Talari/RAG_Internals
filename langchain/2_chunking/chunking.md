<pre>
=======================================================================================================================================
                                                               <b>CHUNKING</b>
=======================================================================================================================================

<b>1. What is chunking?</b>
   └─ Chunking is the process of breaking large documents into smaller, manageable pieces for AI indexing, search, and generation.


<b>2. Why do we need chunking?</b>
   ├─ <b>Context Limits</b>              : Fits text into LLM and embedding model windows.
   ├─ <b>Retrieval Quality & Latency</b> : Pinpoints exact passages instead of searching whole books.
   └─ <b>Cost Control</b>                : Lowers token consumption during search and generation.


<b>3. How can we do chunking?</b>

   <b>GENERAL STRATEGIES</b>
      ├─ <b>Fixed-Size Chunking</b>        : Split text into fixed-size chunks                                  → Character Text Splitter
      ├─ <b>Recursive Chunking</b>         : Split hierarchically using paragraph → sentence → word boundaries  → Recursive Text Splitter
      ├─ <b>Document-Specific Chunking</b> : Chunk according to document structure: Java, Python, HTML, Markdown
      ├─ <b>Semantic Chunking</b>          : Split based on topic boundaries; uses embeddings to identify semantic similarity
      └─ <b>Agentic/LLM-Based Chunking</b> : Use LLMs to identify meaningful chunk boundaries

   <b>CONTEXT / BEST PRACTICES</b>
      ├─ <b>Overlap</b>          : Repeat content between adjacent chunks → Preserves boundary context              (1,2 techniques)
      ├─ <b>Context-Enriched</b> : Add relevant document/section context → Helps LLM understand the chunk           (2,3,4 techniques)
      ├─ <b>Metadata</b>         : Document + Section + Page + Source + Access Info → Helps filter/manage chunks
      └─ <b>Chunk Expansion</b>  : Retrieve relevant chunk + neighboring chunks → Restores surrounding context after retrieval

   <b>TUNING</b>
      ├─ <b>Chunk Size</b>    : 250–500 tokens → General RAG; 500–1,000 tokens → Complex docs
      └─ <b>Chunk Overlap</b> : 10–20% of chunk size

   <b>CONSIDERATIONS</b>
      ├─ <b>1. Content Type</b>      : Text + Tables + Images + Charts + Code
      ├─ <b>2. Query & Retrieval</b> : Query Type: Simple + Analytical + Multi-hop  &  Retrieval: Precision vs Recall
      ├─ <b>3. Model Limits</b>      : Embedding + LLM Context Window
      └─ <b>4. System</b>            : Cost + Latency + Storage


<b>4. How to decide this is the best one? Evaluation & Selection Tuning</b>

   <b>A. RETRIEVAL</b>
      ├─ <b>Context Precision</b>      : Retrieved context is relevant
      ├─ <b>Context Recall</b>         : Required context is retrieved
      ├─ <b>Recall@K / Precision@K</b> : Retrieval effectiveness
      └─ <b>MRR / NDCG</b>             : Ranking quality

   <b>B. GENERATION</b>
      └─ <b>Answer Quality</b> : Relevance + Correctness + Groundedness

   <b>C. SYSTEM</b>
      └─ <b>Latency + Cost</b> : Speed + Token/Compute usage
=======================================================================================================================================
</pre>
