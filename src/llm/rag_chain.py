import os
import sys
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 'src' papkasın Python oqıy alıwı ushın jollarǵa qosamız
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from retrieval.vector_store import load_vector_store

# .env faylın oqıw
load_dotenv()

def get_llm():
    """Hugging Face API arqalı LLM modelin Chat formatında tayarlaw."""
    print("Connecting to Hugging Face LLM API...")
    llm = HuggingFaceEndpoint(
        # Zephyr ornına endi chat ushın ashıq hám kúshli Qwen modelin qoyamız
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        temperature=0.1,      
        max_new_tokens=512,
    )
    chat_model = ChatHuggingFace(llm=llm)
    return chat_model

def format_docs(docs):
    """Tabılǵan hújjetlerdiń tekstlerin biriktiriw."""
    return "\n\n".join(doc.page_content for doc in docs)

def build_rag_chain():
    """LCEL arqalı RAG jıynaw (ChatPrompt menen)."""
    vector_db = load_vector_store()
    retriever = vector_db.as_retriever(search_kwargs={"k": 3}) 

    chat_model = get_llm()

    # Ápiwayı Prompt ornına ChatPromptTemplate isletemiz
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Use the following pieces of context to answer the question. If you don't know the answer, just say that you don't know, don't try to make up an answer.\n\nContext: {context}"),
        ("human", "{question}")
    ])

    # LCEL formatındaǵı RAG zınjırı
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | chat_model
        | StrOutputParser()
    )
    
    return rag_chain, retriever

if __name__ == "__main__":
    chain, retriever = build_rag_chain()
    query = "What is C++?"
    
    print(f"\nAsking LLM: '{query}'")
    print("Waiting for response... (This requires internet connection)\n")
    
    result = chain.invoke(query)
    
    print("========== ANSWER ==========")
    print(result.strip())
    print("============================")
    
    print("\n--- Source Documents (Retrieved Context) ---")
    docs = retriever.invoke(query)
    for i, doc in enumerate(docs):
        print(f"Source {i+1}: {doc.page_content[:150].replace('\n', ' ')}...")