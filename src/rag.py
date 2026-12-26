import glob
import os
import re
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

chunks = []
for path in glob.glob("data/contracts/*.pdf"):
    vendor = os.path.basename(path).replace(".pdf", "")
    text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    for clause in re.split(r"\n\s*(?=[1-5]\. [A-Z])", text)[1:]:
        chunks.append((vendor, " ".join(clause.split())))

vectors = model.encode([f"{v}: {c}" for v, c in chunks],
                       normalize_embeddings=True)
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)


def search(question, vendor=None, k=2):
    q = model.encode([question], normalize_embeddings=True)
    _, ids = index.search(q, len(chunks))
    results = [chunks[i] for i in ids[0]]
    if vendor:
        results = [r for r in results if r[0] == vendor]
    return results[:k]


if __name__ == "__main__":
    print("Total clauses:", len(chunks))
    for v, c in search("What is the late delivery penalty?", "Vendor_C"):
        print(v, "->", c)