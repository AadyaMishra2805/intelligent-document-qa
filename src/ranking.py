from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import re

# -----------------------------
# STEP 1: Read PDF
# -----------------------------

reader = PdfReader("data/faq.pdf")

text = ""

for page in reader.pages:
    extracted = page.extract_text()

    if extracted:
        text += extracted

# -----------------------------
# STEP 2: Clean Text
# -----------------------------

text = text.lower()

text = re.sub(r"\s+", " ", text)

text = text.strip()

# -----------------------------
# STEP 3: Chunking
# -----------------------------

chunk_size = 200

chunks = []

for i in range(0, len(text), chunk_size):
    chunk = text[i:i + chunk_size]
    chunks.append(chunk)

# -----------------------------
# STEP 4: Load Model
# -----------------------------

model = SentenceTransformer('all-MiniLM-L6-v2')

# -----------------------------
# STEP 5: Generate Embeddings
# -----------------------------

embeddings = model.encode(chunks)

embeddings = np.array(embeddings)

# -----------------------------
# STEP 6: Create FAISS Index
# -----------------------------

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

# -----------------------------
# STEP 7: User Query
# -----------------------------

query = input("Ask your question: ")

query_embedding = model.encode([query])

query_embedding = np.array(query_embedding)

# -----------------------------
# STEP 8: Retrieve Top Answers
# -----------------------------

k = 3

distances, indices = index.search(query_embedding, k)

# -----------------------------
# STEP 9: Display Ranked Results
# -----------------------------

print("\nTop Relevant Answers:\n")

for rank, idx in enumerate(indices[0]):

    chunk = chunks[idx]

    distance = distances[0][rank]

    # Convert distance into confidence score
    confidence = round((1 / (1 + distance)) * 100, 2)

    print(f"Rank {rank + 1}")
    print(f"Confidence Score: {confidence}%")
    print(f"Answer: {chunk}")
    print("-" * 50)