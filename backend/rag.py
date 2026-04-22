import uuid
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from config import settings

# In-memory vector store representation
# Example mapping: doc_id -> {"chunks": ["...", "..."], "embeddings": [[...], [...]]}
IN_MEMORY_STORE = {}

# Lazy initialization placeholders for Models
embedder = None
llm = None

def get_embedder():
    global embedder
    if embedder is None:
        embedder = SentenceTransformer(settings.EMBEDDING_MODEL)
    return embedder

def get_llm():
    global llm
    if llm is None:
        llm = ChatGroq(
            temperature=0, 
            model_name=settings.LLM_MODEL, 
            api_key=settings.GROQ_API_KEY
        )
    return llm

def load_document(text: str) -> str:
  
    return text.strip()

def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def create_embeddings(chunks: list[str]) -> np.ndarray:
    model = get_embedder()
    embeddings = model.encode(chunks)
    return embeddings

def similarity_search(doc_id: str, query_embedding: np.ndarray, k: int = 3) -> list[dict]:
    doc_data = IN_MEMORY_STORE.get(doc_id)
    if not doc_data:
        raise ValueError("Document not found.")
    
    doc_emb = doc_data["embeddings"]
    
    # Cosine Similarity execution: (A dot B) / (||A|| * ||B||)
    norms_doc = np.linalg.norm(doc_emb, axis=1, keepdims=True)
    norm_query = np.linalg.norm(query_embedding)
    
    # Prevent division by zero
    norms_doc[norms_doc == 0] = 1
    norm_query = norm_query if norm_query != 0 else 1
    
    similarities = np.dot(doc_emb, query_embedding) / (norms_doc.flatten() * norm_query)
    
    # Isolate top-k entries
    top_indices = np.argsort(similarities)[-k:][::-1]
    
    results = []
    for idx in top_indices:
        results.append({
            "chunk_index": int(idx),
            "chunk": doc_data["chunks"][idx]
        })
    return results

def generate_answer(question: str, retrieved_chunks: list[str]) -> str:
    PROMPT_TEMPLATE = """You must answer ONLY from the context below.
If answer is not present, say 'Answer not found in the document.'

Context:
{chunks}

Question:
{question}"""

    prompt = PromptTemplate(
        input_variables=["chunks", "question"], 
        template=PROMPT_TEMPLATE
    )
    
    context = "\\n\\n".join(retrieved_chunks)
    chain = prompt | get_llm()
    response = chain.invoke({"chunks": context, "question": question})
    
    return response.content

def process_upload(text_content: str) -> dict:
    text = load_document(text_content)
    chunks = chunk_text(text, chunk_size=300, overlap=50)
    embeddings = create_embeddings(chunks)
    
    doc_id = str(uuid.uuid4())
    IN_MEMORY_STORE[doc_id] = {
        "chunks": chunks,
        "embeddings": embeddings
    }
    return {"document_id": doc_id, "total_chunks": len(chunks)}

def answer_question(doc_id: str, question: str) -> dict:
    if doc_id not in IN_MEMORY_STORE:
        raise ValueError("Document not found.")
        
    model = get_embedder()
    query_emb = model.encode(question)
    
    top_k_results = similarity_search(doc_id, query_emb, k=3)
    retrieved_chunks = [res["chunk"] for res in top_k_results]
    chunk_indexes = [res["chunk_index"] for res in top_k_results]
    
    answer = generate_answer(question, retrieved_chunks)
    
    return {
        "answer": answer,
        "sources": chunk_indexes
    }
