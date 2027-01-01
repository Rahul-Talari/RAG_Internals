<pre>
========================================================================================================================
                                                   <b>DOCUMENT INGESTION</b>
========================================================================================================================

<b>[RAW DOCUMENT]</b>
      │
      ▼
<b>1. PDF PARSER</b>
   ├─ <b>Text Extraction</b>       : PyMuPDF, pypdf, pdfplumber, pdfminer.six, pypdfium2, pdftotext, Apache Tika
   ├─ <b>LLM/RAG Extraction</b>    : PyMuPDF4LLM, Unstructured, MarkItDown, OpenDataLoader PDF
   └─ <b>Layout Understanding</b>  : Docling, Marker, MinerU, Extractous, Kreuzberg
      │
      ▼
<b>2. OCR</b>
   ├─ <b>General OCR</b>           : Tesseract, EasyOCR, RapidOCR, Keras-OCR
   ├─ <b>Advanced OCR</b>          : PaddleOCR, Baidu Unlimited-OCR, Surya, docTR, MMOCR
   ├─ <b>Specialized OCR</b>       : Pix2Text, TrOCR
   └─ <b>PDF OCR</b>               : OCRmyPDF
      │
      ▼
<b>3. UNIFIED PAYLOAD</b>
   ├─ Text + Reading Order
   ├─ Tables + Images + Equations
   ├─ Bounding Boxes + Metadata
   └─ Page / Section / Header / Footer
      │
      ▼
<b>4. STRUCTURED EXTRACTION</b>
   ├─ <b>NLP / Document Models</b> : spaCy, GLiNER, DeepKE, GROBID, LayoutParser, DeepDoctection
   ├─ <b>LLM Extraction</b>        : LangExtract
   └─ <b>Schema Enforcement</b>    : Instructor, Outlines, Guidance
      │
      ▼
<b>5. VALIDATION & PROVENANCE</b>
   ├─ <b>Schema Validation</b>     : Pydantic, JSON Schema
   ├─ <b>Source Attribution</b>    : Page / Section / Bounding Box
   └─ <b>Quality Validation</b>    : Confidence / Accuracy / Validation
      │
      ▼
<b>[FINAL INGESTED DOCUMENT]</b>
   └─ Clean Text + Tables + Metadata + Entities + Provenance

========================================================================================================================
                                                    <b>WHAT TO CONSIDER</b>
========================================================================================================================

<b>1. PDF PARSER — CONSIDER</b>
   ├─ <b>PDF Type</b>      : Native / Scanned / Hybrid
   ├─ <b>Extraction</b>    : Accuracy / Reading Order / Multi-column
   ├─ <b>Elements</b>      : Tables / Images / Equations / Lists
   ├─ <b>Layout</b>        : Bounding Boxes / Sections / Headers / Footers
   ├─ <b>Metadata</b>      : Pages / Author / Title
   ├─ <b>Output</b>        : Text / Markdown / HTML / JSON
   └─ <b>Production</b>    : Large Files / Performance / Errors / Licensing

<b>2. OCR — CONSIDER</b>
   ├─ <b>Accuracy</b>      : Character / Word / Reading Order / Confidence
   ├─ <b>Image Quality</b> : Resolution / Noise / Skew / Rotation
   ├─ <b>Content</b>       : Tables / Handwriting / Equations / Key-Value
   ├─ <b>Language</b>      : Multilingual / Indic / CJK
   ├─ <b>Layout</b>        : Bounding Boxes / Page Coordinates
   └─ <b>Production</b>    : CPU/GPU / Batch / Latency / Offline / Licensing
========================================================================================================================
</pre>
