import os
from dotenv import load_dotenv
import shutil

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_core.messages import HumanMessage, AIMessage

#rank_bm25
import re
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

#Loaders
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader, PyPDFLoader, WebBaseLoader, DirectoryLoader

#Text-splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

from functools import lru_cache
load_dotenv()

#Config
PERSIST_DIR = "chroma_db"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 4

#MMR
MMR_FETCH_K = 20
MMR_LAMBDA = 0.6

#BM25
HYBRID_K = 8
BM25_WEIGHT = 0.4
VECTOR_WEIGHT = 0.6

#Loaders
def load_pdf(file_path: str):
    return PyPDFLoader(file_path).load()


def load_text_file(file_path: str):
    return TextLoader(file_path, encoding="utf-8").load()


def load_urls(urls: list[str]):
    return WebBaseLoader(urls).load()


def load_all_sources(pdf_paths=None, text_paths=None, urls=None):
    all_docs = []
    for pdf_path in (pdf_paths or []):
        all_docs.extend(load_pdf(pdf_path))
    for text_path in (text_paths or []):
        all_docs.extend(load_text_file(text_path))
    if urls:
        all_docs.extend(load_urls(urls))
    return all_docs


#Chunking
def chunk_documents(documents, chunk_size = CHUNK_SIZE, chunk_overlap = CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    return chunks

#Embedding + Vector Store
@lru_cache(maxsize=1)
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def build_vectorstore(chunks, embeddings, persist_dir=PERSIST_DIR, collection_name="default"):
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    return vectorstore

def load_vectorstore(embeddings, persist_dir = PERSIST_DIR):

    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings,
    )
    return vectorstore

def clear_vectorstore(persist_dir=PERSIST_DIR):
    """
    Delete the persisted Chroma DB folder entirely, so a fresh
    vectorstore can be built without mixing old and new documents.
    """
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)

#LLM + Retrieval Chain
@lru_cache(maxsize=1)
def get_llm():
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY"),
    )


#BM25
_SPLIT_RE = re.compile(r"[\s\-_/\\.,;:!?()\[\]{}\"'|]+")

def bm25_tokenize(text: str) -> list[str]:
    return [t for t in _SPLIT_RE.split(text.lower()) if t]

def build_hybrid_retriever(vectorstore):
    vector_retriever = vectorstore.as_retriever(
        search_type = "mmr",
        search_kwargs = {
            "k": HYBRID_K,
            "fetch_k": MMR_FETCH_K,
            "lambda_mult": MMR_LAMBDA
        },
    )

    data = vectorstore.get(include = ["documents", "metadatas"])
    docs = [
        Document(page_content=text, metadata = meta or {})
        for text, meta in zip(data["documents"], data["metadatas"])
        if text
    ]
    if not docs:
        return vector_retriever

    bm25 = BM25Retriever.from_documents(
        docs, k=HYBRID_K, preprocess_func=bm25_tokenize
    )
    ensemble = EnsembleRetriever(
        retrievers=[bm25, vector_retriever],
        weights=[BM25_WEIGHT, VECTOR_WEIGHT]
    )

    return ensemble | RunnableLambda(lambda docs:docs[:TOP_K])

def compare_hybrid(vectorstore, query):
    mmr = vectorstore.max_marginal_relevance_search(
        query, k=TOP_K, fetch_k=MMR_FETCH_K, lambda_mult=MMR_LAMBDA
    )
    hybrid = build_hybrid_retriever(vectorstore).invoke(query)
    mmr_texts = {d.page_content for d in mmr}
    for i, d in enumerate(hybrid, 1):
        tag = "" if d.page_content in mmr_texts else "  <-- NEW (hybrid ne add kiya)"
        print(f"[{i}] {d.metadata.get('source','?')} p.{d.metadata.get('page','-')}{tag}")
        print(f"     {d.page_content[:120]!r}")
        
#history aware rag chain
def build_rag_chain(vectorstore, llm, top_k=TOP_K):
# old retriever    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})

    retriever = build_hybrid_retriever(vectorstore)

    contextualize_q_system_prompt =(
        "Given a chat history and the latest user question, "
        "which might reference context in the chat history, "
        "formulate a standalone question which can be understood "
        "without the chat history. Do NOT answer the question, "
        "just reformulate it if needed, otherwise return it as is."
    )

    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),   
        ("human", "{input}"),
    ])

    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    qa_system_prompt = (
        "You are a helpful assistant answering questions using ONLY the "
        "context provided below. If the answer is not in the context, "
        "say you don't know — do not make up information.\n\n"
        "When you use information from the context, cite it using "
        "cite it using plain square brackets like [1], [2], etc. — do not use any other bracket style."
        "[1], [2], etc. matching the numbered context blocks below.\n\n"
        "Formatting rules:\n"
        "- Use clear paragraphs or bullet points for lists — do NOT use markdown tables.\n"
        "- Do not add emoji headers, decorative symbols, or 'TL;DR' style sections unless asked.\n"
        "- Keep formatting simple: paragraphs and bullet points only.\n\n"
        "Context:\n{context}"
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    document_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, document_chain)
    return rag_chain

#Format Citations
def format_sources(context_docs):
    sources = []
    for i, doc in enumerate(context_docs, start=1):
        meta = doc.metadata
        source_name = meta.get("source", "Unknown source")
        page = meta.get("page")
        if page is not None:
            sources.append(f"[{i}] {source_name} (page {page + 1})")
        else:
            sources.append(f"[{i}] {source_name}")
    return sources

#main fucntion
# if __name__ == "__main__":

    # --- Step A: Load sources (edit these paths/URLs to your own test data) ---
    documents = load_all_sources(
        pdf_paths=["data/sample.pdf"],
        text_paths=["data/sample.txt"],
        urls=["https://en.wikipedia.org/wiki/Retrieval-augmented_generation"],
    )

    # --- Step B: Chunk ---
    chunks = chunk_documents(documents)
    for i, chunk in enumerate(chunks):
        print(f"\n--- Chunk {i} ---")
        print(f"Source: {chunk.metadata.get('source')}")
        print(chunk.page_content[:150])

    # --- Step C: Embed + build vectorstore (only needs to run once) ---
    embeddings = get_embedding_model()
    vectorstore = build_vectorstore(chunks, embeddings)

    # --- Step D: On future runs, skip re-embedding and just load it ---
    # vectorstore = load_vectorstore(embeddings)

    # --- Step E: Build RAG chain ---
    llm = get_llm()
    rag_chain = build_rag_chain(vectorstore, llm)

    # --- Step F: Ask a question ---
    query = "What is retrieval-augmented generation?"
    response = rag_chain.invoke({"input": query})

    print("\n--- ANSWER ---")
    print(response["answer"])

    print("\n--- SOURCES ---")
    for source in format_sources(response["context"]):
        print(source)

