import os
import pdfplumber
import pickle

def chunk_text(text, chunk_size=500):
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


def process_pdfs(base_path):
    os.makedirs("vector_db", exist_ok=True)

    chunks_file = "vector_db/chunks.pkl"

    # start fresh file
    with open(chunks_file, "wb") as f:
        pass

    count = 0

    for root, dirs, files in os.walk(base_path):
        for file in files:
            if file.endswith(".pdf"):
                file_path = os.path.join(root, file)

                parts = file_path.split(os.sep)

                metadata = {
                    "class": next((p for p in parts if "class" in p.lower()), "unknown"),
                    "subject": parts[-2],
                    "file_name": file
                }

                try:
                    with pdfplumber.open(file_path) as pdf:
                        text = ""

                        for page in pdf.pages:
                            content = page.extract_text()
                            if content:
                                text += content + "\n"

                    chunks = chunk_text(text)

                    # 🔥 SAVE IMMEDIATELY (important)
                    with open(chunks_file, "ab") as f:
                        for chunk in chunks:
                            pickle.dump({
                                "text": chunk,
                                "metadata": metadata
                            }, f)

                    count += 1
                    print(f"✅ {count}: {file}")

                except Exception as e:
                    print(f"❌ Error: {file} → {e}")


# RUN
process_pdfs(".")

print("\n💾 All chunks saved incrementally in vector_db/chunks.pkl")