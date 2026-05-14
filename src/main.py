from src.ingestion import extract_text
from src.preprocessing import preprocess_text, create_chunks
from src.embeddings import generate_embeddings, model
from src.retrieval import create_faiss_index, search_query

# STEP 1: Extract text
text = extract_text("data/faq.pdf")

# STEP 2: Preprocess text
clean_text = preprocess_text(text)

# STEP 3: Create chunks
chunks = create_chunks(clean_text)

# STEP 4: Generate embeddings
embeddings = generate_embeddings(chunks)

# STEP 5: Create FAISS index
index = create_faiss_index(embeddings)

# STEP 6: User query
query = input("Ask your question: ")

# STEP 7: Search
distances, indices = search_query(index, model, query)

# STEP 8: Display results
print("\nTop Relevant Answers:\n")

for rank, idx in enumerate(indices[0]):

    chunk = chunks[idx]

    distance = distances[0][rank]

    confidence = round((1 / (1 + distance)) * 100, 2)

    print(f"Rank {rank + 1}")
    print(f"Confidence: {confidence}%")
    print(f"Answer: {chunk}")

    print("-" * 50)