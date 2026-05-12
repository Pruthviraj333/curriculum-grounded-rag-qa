import pickle
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer


# ==========================================
# LOAD CHUNKS
# ==========================================

def load_chunks(file_path):

    with open(file_path, "rb") as f:

        while True:

            try:
                yield pickle.load(f)

            except EOFError:
                break


print("📦 Loading chunks...")

chunks_gen = load_chunks(
    "vector_db/chunks.pkl"
)


# ==========================================
# LOAD MODEL
# ==========================================

print("🤖 Loading embedding model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==========================================
# FAISS CONFIG
# ==========================================

dimension = 384

# Cosine similarity
index = faiss.IndexFlatIP(dimension)


# ==========================================
# SETTINGS
# ==========================================

batch_size = 128

batch_texts = []

batch_metadata = []

count = 0

failed = 0


# ==========================================
# OUTPUT FILES
# ==========================================

metadata_output = "vector_db/new_data.pkl"

# Fresh metadata file
with open(metadata_output, "wb") as f:
    pass


# ==========================================
# GENERATE EMBEDDINGS
# ==========================================

print("🔢 Generating embeddings...")


for chunk in chunks_gen:

    try:

        text = chunk["text"]

        if not text or len(text.strip()) == 0:
            continue

        batch_texts.append(text)

        batch_metadata.append(chunk)

        # ==================================
        # PROCESS BATCH
        # ==================================

        if len(batch_texts) == batch_size:

            embeddings = model.encode(

                batch_texts,

                normalize_embeddings=True,

                show_progress_bar=False

            ).astype("float32")

            embeddings = np.ascontiguousarray(
                embeddings
            )

            # Add to FAISS
            index.add(embeddings)

            # Incremental metadata save
            with open(metadata_output, "ab") as f:

                for item in batch_metadata:
                    pickle.dump(item, f)

            count += len(batch_texts)

            print(f"✅ Processed: {count}")

            batch_texts = []

            batch_metadata = []

    except Exception as e:

        failed += 1

        print(f"❌ Failed chunk: {e}")


# ==========================================
# LAST BATCH
# ==========================================

if batch_texts:

    embeddings = model.encode(

        batch_texts,

        normalize_embeddings=True,

        show_progress_bar=False

    ).astype("float32")

    embeddings = np.ascontiguousarray(
        embeddings
    )

    index.add(embeddings)

    with open(metadata_output, "ab") as f:

        for item in batch_metadata:
            pickle.dump(item, f)

    count += len(batch_texts)


# ==========================================
# SAVE FAISS
# ==========================================

print("\n💾 Saving NEW FAISS index...")

faiss.write_index(

    index,

    "vector_db/new_faiss_index.bin"
)


# ==========================================
# FINAL STATS
# ==========================================

print(f"\n📊 Total Processed: {count}")

print(f"⚠️ Failed Chunks: {failed}")

print(
    "\n✅ NEW VECTOR DATABASE CREATED SUCCESSFULLY"
)

print(
    "✅ Files Created:"
)

print(
    "   → vector_db/new_faiss_index.bin"
)

print(
    "   → vector_db/new_data.pkl"
)