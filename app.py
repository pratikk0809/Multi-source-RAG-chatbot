import uuid
import streamlit as st
from pathlib import Path
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from rag_pipeline import (
    load_all_sources,
    chunk_documents,
    get_embedding_model,
    build_vectorstore,
    get_llm,
    build_rag_chain,
    format_sources,
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


def save_uploaded_files(uploaded_files):
    saved_paths = []
    for uploaded_file in uploaded_files:
        file_path = UPLOAD_DIR / uploaded_file.name
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        saved_paths.append(str(file_path))
    return saved_paths


def new_conversation():
    conv_id = str(uuid.uuid4())
    st.session_state.conversations[conv_id] = {
        "title": "New Chat",
        "messages": [],
        "rag_chain": None,
    }
    st.session_state.current_id = conv_id

st.markdown("""
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            padding-left: 3rem;
            padding-right: 3rem;
            max-width: 900px;
        }
        section[data-testid="stSidebar"] .block-container {
            padding-top: 1.5rem;
        }
        section[data-testid="stSidebar"] button {
            margin-bottom: 0.25rem;
        }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# SESSION STATE INIT
# ---------------------------------------------------------------------------
if "conversations" not in st.session_state:
    st.session_state.conversations = {}

if "current_id" not in st.session_state:
    new_conversation()

# ---------------------------------------------------------------------------
# SIDEBAR — Claude-style chat history
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Chats")

    if st.button("➕ New Chat", use_container_width=True):
        new_conversation()
        st.rerun()

    st.divider()

    st.header("Recents Chats")

    # most recent conversation on top
    for conv_id in reversed(list(st.session_state.conversations.keys())):
        conv = st.session_state.conversations[conv_id]
        is_active = conv_id == st.session_state.current_id

        col1, col2 = st.columns([5, 1])
        with col1:
            label = conv["title"]
            if st.button(label, key=f"switch_{conv_id}", use_container_width=True):
                st.session_state.current_id = conv_id
                st.rerun()
        with col2:
            if st.button("🗑️", key=f"delete_{conv_id}"):
                del st.session_state.conversations[conv_id]
                # if we deleted the active conversation, fall back safely
                if conv_id == st.session_state.current_id:
                    if st.session_state.conversations:
                        st.session_state.current_id = list(
                            st.session_state.conversations.keys())[-1]
                    else:
                        new_conversation()
                st.rerun()

# ---------------------------------------------------------------------------
# MAIN AREA
# ---------------------------------------------------------------------------

# must be the very first Streamlit call in the file
st.set_page_config(page_title="Multi-source RAG chatbot", page_icon="📚")

st.title("Multi-source RAG chatbot")  # fixed, never changes

current = st.session_state.conversations[st.session_state.current_id]

st.title(current["title"] if current["title"] !=
         "New Chat" else "What on your Mind!")

if current["rag_chain"] is None:
    st.caption(
        "💬 General chat mode — attach a PDF or TXT file to chat with your documents.")
else:
    st.caption("📚 RAG mode — answering from your uploaded documents.")

# display existing messages for the ACTIVE conversation only
for msg in current["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# chat input with attachment support
prompt = st.chat_input(
    "Message the assistant, or attach a file to add sources...",
    accept_file="multiple",
    file_type=["pdf", "txt"],
)

if prompt:
    user_text = prompt.text
    uploaded_files = prompt.files

    # --- If files attached, build/update this conversation's knowledge base ---
    if uploaded_files:
        pdf_paths, text_paths = [], []
        for f in uploaded_files:
            saved_path = save_uploaded_files([f])[0]
            if f.name.lower().endswith(".pdf"):
                pdf_paths.append(saved_path)
            elif f.name.lower().endswith(".txt"):
                text_paths.append(saved_path)

        with st.spinner("Reading your documents..."):
            try:
                documents = load_all_sources(
                    pdf_paths=pdf_paths, text_paths=text_paths)

                if not documents:
                    st.error("Couldn't extract any content from the uploaded file(s). "
                            "The file may be empty, corrupted, or a scanned/image-only PDF.")
                    st.stop()

                chunks = chunk_documents(documents)

                if not chunks:
                    st.error(
                        "The document(s) were loaded but produced no usable text chunks.")
                    st.stop()

                embeddings = get_embedding_model()
                vectorstore = build_vectorstore(
                    chunks, embeddings, collection_name=st.session_state.current_id
                )
                llm = get_llm()
                current["rag_chain"] = build_rag_chain(vectorstore, llm)

            except Exception as e:
                st.error(f"Something went wrong while processing your files: {e}")
                st.stop()

    # --- Set conversation title from first message ---
    if current["title"] == "New Chat" and user_text:
        current["title"] = user_text[:40] + \
            ("..." if len(user_text) > 40 else "")

    # --- Display + store user message ---
    current["messages"].append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.write(user_text)
        if uploaded_files:
            st.caption(f"📎 {', '.join(f.name for f in uploaded_files)}")

    # --- Build LangChain-format history (excluding the message just sent) ---
    chat_history = []
    for m in current["messages"][:-1]:
        if m["role"] == "user":
            chat_history.append(HumanMessage(content=m["content"]))
        else:
            chat_history.append(AIMessage(content=m["content"]))

    # --- Generate response: RAG if sources exist, plain chat otherwise ---
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                if current["rag_chain"] is not None:
                    response = current["rag_chain"].invoke({
                        "input": user_text,
                        "chat_history": chat_history,
                    })
                    answer = response["answer"]
                    sources = format_sources(response["context"])
                else:
                    llm = get_llm()
                    messages = (
                        [SystemMessage(content="You are a helpful, friendly assistant.")]
                        + chat_history
                        + [HumanMessage(content=user_text)]
                    )
                    response = llm.invoke(messages)
                    answer = response.content
                    sources = []

            except Exception as e:
                answer = None
                sources = []
                error_msg = str(e).lower()

                if "rate limit" in error_msg or "429" in error_msg:
                    st.error("Groq's rate limit was hit. Wait a few seconds and try again.")
                elif "401" in error_msg or "authentication" in error_msg:
                    st.error("Invalid Groq API key. Check your .env file.")
                elif "timeout" in error_msg:
                    st.error("The request timed out. Try again — Groq may be under heavy load.")
                else:
                    st.error(f"Something went wrong generating a response: {e}")

    if answer:
        st.write(answer)
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.write(s)

    if answer:
        current["messages"].append({"role": "assistant", "content": answer})
