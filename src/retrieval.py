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

# Convert to numpy array
embeddings = np.array(embeddings)

# -----------------------------
# STEP 6: Create FAISS Index
# -----------------------------

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(embeddings)

# -----------------------------
# STEP 7: User Question
# -----------------------------

query = input("Ask a question: ")

# Convert question to embedding
query_embedding = model.encode([query])

query_embedding = np.array(query_embedding)

# -----------------------------
# STEP 8: Search Similar Chunk
# -----------------------------

k = 1

distances, indices = index.search(query_embedding, k)

# -----------------------------
# STEP 9: Retrieve Answer
# -----------------------------

best_match = chunks[indices[0][0]]

print("\nMost Relevant Answer:\n")

print(best_match)