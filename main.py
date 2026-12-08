
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Document chunks
chunks = [
    "AI is transforming education",
    "RAG helps reduce hallucination",
    "Embeddings convert text into vectors"
]

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Create embeddings
chunk_embeddings = model.encode(chunks)

# User query
query = "How to reduce hallucination?"

# Query embedding
query_embedding = model.encode(query)

# Similarity search
similarities = cosine_similarity(
    [query_embedding],
    chunk_embeddings
)

# Retrieve best chunk
best_match = similarities.argmax()

retrieved_chunk = chunks[best_match]

# Augmented prompt
prompt = f'''
Context:
{retrieved_chunk}

Question:
{query}
'''

print(prompt)