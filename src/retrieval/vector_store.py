import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Paths
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(CURRENT_DIR, "..", "..", "faiss_index")

def get_embedding_model():
    """Returns the HuggingFace embedding model."""
    # all-MiniLM-L6-v2 is fast, lightweight, and effective for English texts
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def create_vector_store(chunks):
    """Creates a FAISS vector database from document chunks and saves it."""
    print("Initializing embedding model (this may download the model for the first time)...")
    embeddings = get_embedding_model()
    
    print(f"Embedding {len(chunks)} chunks and creating FAISS index (this might take a few moments)...")
    vector_db = FAISS.from_documents(chunks, embeddings)
    
    print(f"Saving FAISS index to {DB_PATH}...")
    vector_db.save_local(DB_PATH)
    print("Vector database saved successfully!")
    
    return vector_db

def load_vector_store():
    """Loads the FAISS vector database from disk."""
    embeddings = get_embedding_model()
    # allow_dangerous_deserialization=True is required in newer LangChain versions to load local FAISS files
    vector_db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    return vector_db

# Test the vector store creation and search
if __name__ == "__main__":
    from document_processor import load_and_split_document
    
    sample_file = os.path.join(CURRENT_DIR, "..", "..", "data", "sample.pdf")
    
    if os.path.exists(sample_file):
        # 1. Load and chunk the document
        chunks = load_and_split_document(sample_file)
        
        # 2. Create the FAISS database and save it
        vector_db = create_vector_store(chunks)
        
        # 3. Test a quick similarity search
        query = "What is C++?"
        print(f"\n--- Testing Similarity Search for query: '{query}' ---")
        
        # k=2 means we want the top 2 most relevant chunks
        results = vector_db.similarity_search(query, k=2) 
        
        for i, res in enumerate(results):
            print(f"\nResult {i+1}:")
            print(res.page_content[:200] + "...\n")
    else:
        print("Error: sample.pdf not found in data/ directory.")