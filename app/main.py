import os
import sys
import streamlit as st

# Add 'src' directory to Python path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(CURRENT_DIR, "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from retrieval.document_processor import load_and_split_document
from retrieval.vector_store import create_vector_store
from llm.rag_chain import build_rag_chain

# Page configuration
st.set_page_config(page_title="RAG Document Q&A", page_icon="📚", layout="centered")

st.title("📚 RAG Document Q&A")
st.markdown("Upload any PDF document, process it, and ask questions in natural language!")

# Initialize session states
if "messages" not in st.session_state:
    st.session_state.messages =[]
if "is_processed" not in st.session_state:
    st.session_state.is_processed = False

# Sidebar for file uploading
with st.sidebar:
    st.header("📂 Document Upload")
    uploaded_file = st.file_uploader("Upload your PDF file here", type=["pdf"])
    process_button = st.button("Process Document")

    st.markdown("---")
    st.markdown("**Instructions:**")
    st.markdown("1. Upload a PDF file.")
    st.markdown("2. Click 'Process Document'.")
    st.markdown("3. Wait for the vector database to build.")
    st.markdown("4. Start chatting!")

# Process the uploaded document
if process_button and uploaded_file is not None:
    with st.spinner("Processing document... This might take a few moments."):
        # Save the uploaded file temporarily
        data_dir = os.path.join(CURRENT_DIR, "..", "data")
        os.makedirs(data_dir, exist_ok=True)
        temp_file_path = os.path.join(data_dir, "uploaded_document.pdf")
        
        with open(temp_file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # 1. Load and split the document into chunks
        chunks = load_and_split_document(temp_file_path)
        
        # 2. Create the Vector Store (FAISS)
        create_vector_store(chunks)
        
        # Clear the cache so that the new model/vector DB is loaded
        st.cache_resource.clear()
        
        st.session_state.is_processed = True
        # Clear previous chat history for the new document
        st.session_state.messages =[] 
        
        st.success("Document processed successfully! You can now start asking questions.")

# Function to load the RAG chain and retriever
@st.cache_resource(show_spinner="Initializing AI Model and loading Vector Database...")
def load_chain():
    chain, retriever = build_rag_chain()
    return chain, retriever

# Chat Interface (Shown only if a document is processed)
if st.session_state.is_processed:
    chain, retriever = load_chain()
    
    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    # Chat Input
    if prompt := st.chat_input("Ask a question about your document..."):
        
        # Add user prompt to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
            
        # Assistant response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = chain.invoke(prompt)
                    docs = retriever.invoke(prompt)
                    
                    # Display the generated answer
                    st.markdown(result.strip())
                    
                    # Display the source documents in an expander
                    with st.expander("📚 Source Documents (References)"):
                        for i, doc in enumerate(docs):
                            st.write(f"**Source {i+1}:** {doc.page_content[:300]}...")
                            
                    # Add assistant response to history
                    st.session_state.messages.append({"role": "assistant", "content": result.strip()})
                    
                except Exception as e:
                    st.error(f"An error occurred: {e}")
else:
    st.info("👈 Please upload and process a PDF document from the sidebar to begin.")