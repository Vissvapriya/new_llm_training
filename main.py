
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_community.document_loaders import PyPDFLoader

# Load PDF
pdf_path = "C:\\Users\\P.Vissvapriya\\Downloads\\Checklist_1_Student_Self_Assessment.pdf"

loader = PyPDFLoader(pdf_path)
chunks = loader.load()

# Extract text from Document objects
texts = [doc.page_content for doc in chunks]

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Create embeddings
chunk_embeddings = model.encode(texts)

# User query
query = "What is the purpose of the student self-assessment checklist?"

# Query embedding
query_embedding = model.encode(query)

# Similarity search
similarities = cosine_similarity(
    [query_embedding],
    chunk_embeddings
)

# Retrieve best chunk
best_match = similarities.argmax()

retrieved_chunk = texts[best_match]

# Augmented prompt
prompt = f'''
Context:
{retrieved_chunk}

Question:
{query}
'''

print(prompt)
