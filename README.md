# 📚 RAG Document Q&A (Retrieval-Augmented Generation)

## 📖 Project Overview
This project is a sophisticated **Retrieval-Augmented Generation (RAG)** application built to process private documents (PDFs) and provide intelligent, context-aware answers. By combining **FAISS** for high-speed similarity search and **Hugging Face LLMs** for natural language generation, the system ensures that the AI's responses are grounded in the provided document, significantly reducing hallucinations.

## 🏗️ System Architecture
The project follows a modular design to ensure scalability:
1. **Document Processor:** Loads PDF files and chunks them into semantic pieces using `RecursiveCharacterTextSplitter`.
2. **Vector Store:** Converts text chunks into vector embeddings using `all-MiniLM-L6-v2` and stores them in a local **FAISS** index.
3. **Retrieval Chain:** Uses LangChain's **LCEL (LangChain Expression Language)** to link the user query, retrieved context, and the LLM.
4. **Web UI:** An interactive interface powered by **Streamlit**.

## 📂 Project Structure
```text
rag-document-qa/
├── app/
│   └── main.py              # Streamlit Web UI and chat orchestration
├── data/                    # Storage for raw PDF documents
├── src/
│   ├── llm/
│   │   └── rag_chain.py     # RAG logic, Prompt templates, and LLM connection
│   └── retrieval/
│       ├── document_processor.py # PDF loading and text splitting logic
│       └── vector_store.py      # FAISS indexing and similarity search
├── .env                     # API Token management
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
```

## 🛠️ Tech Stack
- **Framework:** Python, LangChain, Streamlit
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Database:** FAISS (Facebook AI Similarity Search)
- **LLM:** `Qwen/Qwen2.5-7B-Instruct` (via Hugging Face Inference API)

## 🚀 Setup & Installation

### 1. Prerequisites
Ensure you have Python 3.10+ installed.

### 2. Clone and Install
```bash
git clone https://github.com/your-repo/rag-document-qa.git
cd rag-document-qa

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. API Configuration
Create a `.env` file in the root directory:
```env
HUGGINGFACEHUB_API_TOKEN=your_huggingface_api_token_here
```

### 4. Running the Application
```bash
streamlit run app/main.py
```

## 🧠 How it Works
1. **Embedding:** When a document is processed, text is converted into mathematical vectors.
2. **Retrieval:** When a user asks a question, the system searches the FAISS database for the `k` most semantically similar text chunks.
3. **Augmentation:** These chunks are injected into a prompt template alongside the user's question.
4. **Generation:** The LLM receives the prompt and generates a concise, accurate response based *only* on the retrieved information.

## 📊 Evaluation & Metrics
- **Retrieval Accuracy:** Measured using Top-k relevance scoring.
- **Answer Quality:** Validated through context-grounded reasoning.
- **Latency:** Optimized via local FAISS indexing and Hugging Face's high-speed inference.

