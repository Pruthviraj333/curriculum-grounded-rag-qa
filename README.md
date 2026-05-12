# Curriculum-Grounded Educational QA System using RAG and LLMs

## Overview

This project presents a curriculum-grounded educational question answering system using Retrieval-Augmented Generation (RAG), FAISS cosine similarity retrieval, and Large Language Models.

The system uses NCERT textbooks as the trusted educational knowledge source and generates student-friendly answers while reducing hallucinated responses through strict retrieval filtering and confidence-based grounding.

---

## Features

- Curriculum-grounded educational QA
- Retrieval-Augmented Generation (RAG)
- Cosine similarity retrieval using FAISS
- Hallucination reduction
- Confidence-based answer filtering
- Keyword-overlap validation
- Student-friendly answer generation
- Strict no-answer fallback mechanism
- Semantic educational search

---

## Core Pipeline

```bash
ingestion.py
   ↓
chunking.py
   ↓
new_embedding.py
   ↓
new_strict_rag.py
```

---

## Technologies Used

- Python
- FAISS
- SentenceTransformers
- OpenAI GPT-4o-mini
- NumPy
- pdfplumber
- PyTorch
- Transformers

---

## System Architecture

1. NCERT textbooks are extracted using pdfplumber.
2. Text is chunked into semantically meaningful segments.
3. SentenceTransformer generates normalized embeddings.
4. FAISS IndexFlatIP performs cosine similarity retrieval.
5. Retrieved curriculum-grounded chunks are passed to the LLM.
6. Strict filtering and confidence gating reduce hallucinated responses.

---

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

Set OpenAI API key:

```bash
set OPENAI_API_KEY=your_api_key
```

Run embedding generation:

```bash
python src/new_embedding.py
```

Run the educational QA system:

```bash
python src/new_strict_rag.py
```

---

## Dataset

NCERT textbooks were used as the trusted curriculum source.

Official NCERT repository:  
https://ncert.nic.in/textbook.php

---

## Research Focus

- Educational Retrieval-Augmented Generation
- Curriculum-grounded AI tutoring
- Hallucination reduction
- Semantic educational search
- Retrieval-based educational assistance

---

## Example Capabilities

- Answering curriculum-grounded factual questions
- Generating conceptual educational explanations
- Rejecting unsupported or out-of-domain queries
- Reducing hallucinated educational responses

---

## Repository Structure

```bash
data_ncert/
│
├── src/
│   ├── ingestion.py
│   ├── chunking.py
│   ├── new_embedding.py
│   └── new_strict_rag.py
│
├── README.md
├── requirements.txt
├── .gitignore
```

---

## Author

Pruthviraj Khot  
M.Tech Artificial Intelligence and Data Science  
Pimpri Chinchwad College of Engineering

---

## License

This project is intended for educational and research purposes only.git add .