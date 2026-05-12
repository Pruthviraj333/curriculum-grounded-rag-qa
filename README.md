# Curriculum-Grounded Educational QA System using RAG and LLMs

## Overview

This project presents a curriculum-grounded educational question answering system using Retrieval-Augmented Generation (RAG), FAISS vector search, and Large Language Models.

The system uses NCERT textbooks as the trusted educational knowledge source and generates student-friendly answers while reducing hallucinated responses.

---

## Features

- Curriculum-grounded educational QA
- Retrieval-Augmented Generation (RAG)
- Cosine similarity retrieval using FAISS
- Hallucination reduction
- Confidence-based answer filtering
- Keyword-overlap validation
- Student-friendly answer generation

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