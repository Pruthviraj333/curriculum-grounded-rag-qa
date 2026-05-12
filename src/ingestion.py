import os
import pdfplumber

def load_all_pdfs(base_path):
    documents = []

    for root, dirs, files in os.walk(base_path):
        for file in files:
            if file.endswith(".pdf"):
                file_path = os.path.join(root, file)

                # metadata extract
                parts = file_path.split(os.sep)

                metadata = {
                    "class": next((p for p in parts if "class" in p.lower()), "unknown"),
                    "subject": parts[-2],
                    "file_name": file
                }

                try:
                    text = ""

                    with pdfplumber.open(file_path) as pdf:
                        for page in pdf.pages:
                            content = page.extract_text()
                            if content:
                                text += content + "\n"

                    if text.strip():
                        documents.append({
                            "text": text,
                            "metadata": metadata
                        })

                    print(f"✅ Loaded: {file}")

                except Exception as e:
                    print(f"❌ Error in {file}: {e}")

    return documents


# 🔥 run test
docs = load_all_pdfs(".")   # current folder (DATA_NCERT)

print("\n📊 SUMMARY")
print(f"Total documents loaded: {len(docs)}")

if docs:
    print("\n🧾 Sample metadata:")
    print(docs[0]["metadata"])

    print("\n📄 Sample text:")
    print(docs[0]["text"][:500])