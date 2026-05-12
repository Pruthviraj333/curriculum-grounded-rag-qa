import faiss
import pickle
import os
import re
import numpy as np

from sentence_transformers import SentenceTransformer
from openai import OpenAI


# =========================================================
# CONFIG
# =========================================================

SHOW_CONTEXT = True

TOP_K = 8

# FINAL TUNED VALUES
SIMILARITY_THRESHOLD = 0.35

MIN_CONTEXTS = 2

MIN_AVG_CONFIDENCE = 0.45

MIN_KEYWORD_MATCHES = 1


# =========================================================
# API KEY
# =========================================================

api_key = os.getenv("OPENAI_API_KEY")

if not api_key:

    print("❌ OPENAI_API_KEY not found.")
    exit()

client = OpenAI(api_key=api_key)


# =========================================================
# LOAD FAISS INDEX
# =========================================================

print("📦 Loading NEW FAISS index...")

index = faiss.read_index(
    "vector_db/new_faiss_index.bin"
)


# =========================================================
# LOAD METADATA
# =========================================================

print("📦 Loading NEW metadata...")

data = []

with open("vector_db/new_data.pkl", "rb") as f:

    while True:

        try:

            data.append(
                pickle.load(f)
            )

        except EOFError:
            break


print(f"✅ Loaded metadata entries: {len(data)}")


# =========================================================
# LOAD EMBEDDING MODEL
# =========================================================

print("🤖 Loading embedding model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("\n✅ STRICT NCERT RAG SYSTEM READY")


# =========================================================
# KEYWORD EXTRACTION
# =========================================================

def extract_keywords(text):

    stopwords = {

        "what", "is", "the", "of", "a", "an",
        "how", "why", "find", "calculate",
        "when", "does", "do", "and", "to",
        "in", "on", "for", "with", "by",
        "from", "that", "this", "these",
        "those", "are", "was", "were",
        "be", "been", "has", "have",
        "had", "will", "would", "can",
        "could", "should"

    }

    words = re.findall(
        r'\b\w+\b',
        text.lower()
    )

    keywords = {

        word for word in words

        if len(word) > 2
        and word not in stopwords
    }

    return keywords


# =========================================================
# RETRIEVAL
# =========================================================

def retrieve(query, top_k=TOP_K):

    query_embedding = model.encode(

        [query],

        normalize_embeddings=True,

        show_progress_bar=False

    ).astype("float32")

    query_embedding = np.ascontiguousarray(
        query_embedding
    )

    similarities, indices = index.search(

        query_embedding,

        top_k
    )

    results = []

    seen = set()

    query_keywords = extract_keywords(query)

    print("\n📊 Retrieval Scores:\n")

    for rank, idx in enumerate(indices[0]):

        if idx == -1:
            continue

        score = float(
            similarities[0][rank]
        )

        print(
            f"Rank {rank+1} "
            f"| Score: {score:.4f}"
        )

        # =================================================
        # SIMILARITY FILTER
        # =================================================

        if score < SIMILARITY_THRESHOLD:
            continue

        chunk = data[idx]

        text = chunk["text"].strip()

        if not text:
            continue

        if text in seen:
            continue

        # =================================================
        # KEYWORD OVERLAP FILTER
        # =================================================

        chunk_keywords = extract_keywords(text)

        overlap = query_keywords.intersection(
            chunk_keywords
        )

        if len(overlap) < MIN_KEYWORD_MATCHES:
            continue

        seen.add(text)

        meta = chunk["metadata"]

        cleaned = text.replace(
            "\n",
            " "
        )

        results.append({

            "text": cleaned,

            "class": meta.get(
                "class",
                "unknown"
            ),

            "subject": meta.get(
                "subject",
                "unknown"
            ),

            "file_name": meta.get(
                "file_name",
                "unknown"
            ),

            "score": score
        })

    return results


# =========================================================
# ANSWER GENERATION
# =========================================================

def generate_answer(query, contexts):

    # =====================================================
    # CONTEXT CHECK
    # =====================================================

    if not contexts:

        return (
            "Answer not found in "
            "NCERT content."
        )

    if len(contexts) < MIN_CONTEXTS:

        return (
            "Answer not found in "
            "NCERT content."
        )

    # =====================================================
    # CONFIDENCE CHECK
    # =====================================================

    avg_confidence = sum(

        c["score"]

        for c in contexts

    ) / len(contexts)

    print(
        f"\n📈 Average Confidence: "
        f"{avg_confidence:.4f}"
    )

    if avg_confidence < MIN_AVG_CONFIDENCE:

        return (
            "Answer not found in "
            "NCERT content."
        )

    # =====================================================
    # BUILD CONTEXT
    # =====================================================

    context_text = "\n\n".join([

        (
            f"[Class: {c['class']} | "
            f"Subject: {c['subject']}]\n"
            f"{c['text']}"
        )

        for c in contexts

    ])

    # =====================================================
    # STRICT PROMPT
    # =====================================================

    prompt = f"""
You are a STRICT NCERT educational assistant.

STRICT RULES:

1. Answer ONLY from the provided context.

2. NEVER use outside knowledge.

3. NEVER guess.

4. NEVER infer missing information.

5. If the retrieved context is educationally relevant,
you may generate a concise educational answer
based on the provided context.

If the context is unrelated or insufficient,
respond ONLY with:

"Answer not found in NCERT content."

6. Keep answers simple and student-friendly.

7. Mention source briefly.

8. For numerical questions:
   solve step-by-step ONLY when
   the retrieved context is clearly
   educationally relevant.

================ CONTEXT ================

{context_text}

================ QUESTION ================

{query}

================ ANSWER ================
"""

    try:

        response = client.chat.completions.create(

            model="gpt-4o-mini",

            messages=[

                {
                    "role": "system",

                    "content": (
                        "You must refuse answering "
                        "if context is insufficient."
                    )
                },

                {
                    "role": "user",

                    "content": prompt
                }

            ],

            temperature=0,

            max_tokens=300
        )

        return response.choices[0].message.content

    except Exception as e:

        return f"⚠️ API Error: {e}"


# =========================================================
# MAIN LOOP
# =========================================================

if __name__ == "__main__":

    print(
        "\n🚀 STRICT NCERT RAG SYSTEM STARTED\n"
    )

    try:

        while True:

            query = input(

                "\n❓ Ask question "
                "(type 'exit' to quit): "

            ).strip()

            if query.lower() == "exit":

                print("\n👋 Goodbye!")
                break

            if not query:
                continue

            # =================================================
            # RETRIEVE
            # =================================================

            contexts = retrieve(query)

            # =================================================
            # SHOW CONTEXT
            # =================================================

            if SHOW_CONTEXT:

                print(
                    "\n📚 Retrieved Context:\n"
                )

                if contexts:

                    for c in contexts[:5]:

                        print(

                            f"[Score: "
                            f"{c['score']:.4f}] "

                            f"[Class: "
                            f"{c['class']}] "

                            f"[Subject: "
                            f"{c['subject']}]\n"

                            f"{c['text'][:300]}"
                        )

                        print(
                            "\n" + "-"*70 + "\n"
                        )

                else:

                    print(
                        "❌ No strong relevant "
                        "context found.\n"
                    )

            # =================================================
            # GENERATE ANSWER
            # =================================================

            answer = generate_answer(

                query,

                contexts
            )

            print("\n🤖 Final Answer:\n")

            print(answer)

    except KeyboardInterrupt:

        print("\n👋 Program stopped.")