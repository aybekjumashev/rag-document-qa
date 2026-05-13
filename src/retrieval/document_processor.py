import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_and_split_document(file_path: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    """
    Loads a PDF document and splits it into smaller chunks.
    chunk_size: Maximum size of each chunk.
    chunk_overlap: Overlap between chunks to preserve context.
    """
    print(f"Loading document from: {file_path} ...")
    
    # 1. Hújjetti júklew (Load document)
    loader = PyPDFLoader(file_path)
    documents = loader.load()

    # 2. Hújjetti kishi bóleklerge bóliw (Split document)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Success! Document split into {len(chunks)} chunks.")
    
    return chunks

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sample_file = os.path.join(current_dir, "..", "..", "data", "sample.pdf")
    
    if os.path.exists(sample_file):
        docs = load_and_split_document(sample_file)
        print("\n--- First chunk preview ---")
        print(docs[0].page_content[:250] + "...")
    else:
        print(f"Error: Please place a PDF file named 'sample.pdf' inside the 'data' folder to test.")