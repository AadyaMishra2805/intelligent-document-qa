from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import re

# Read PDF
reader = PdfReader("data/faq.pdf")

text = ""

for page in reader.pages:
    extracted = page.extract_text()

    if extracted:
        text += extracted

# Clean text
text = text.lower()
text = re.sub(r"\s+", " ", text)
text = text.strip()

# Chunking
chunk_size = 200

chunks = []

for i in range(0, len(text), chunk_size):
    chunk = text[i:i + chunk_size]
    chunks.append(chunk)

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Generate embeddings
embeddings = model.encode(chunks)

# Print results
print("Total Chunks:", len(chunks))

print("\nEmbedding Shape:")
print(embeddings.shape)

print("\nFirst Embedding Vector:")
print(embeddings[0])