"""
chainlit_app.py — Chainlit version of the Multi-Source RAG Chatbot.
Reuses the exact same rag_pipeline.py — only the UI layer changes.

NOTE: Persistent chat history (SQLAlchemyDataLayer) is currently disabled.
See earlier notes on the SQLite tags-binding bug in Chainlit's data layer
if you want to re-enable it later.
"""

import chainlit as cl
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


def save_uploaded_file(chainlit_file) -> str:
    """
    Chainlit's uploaded file object already has a `.path` on disk
    (unlike Streamlit's in-memory UploadedFile) — so we just copy it
    into our own uploads/ folder for consistency.
    """
    import shutil
    dest = UPLOAD_DIR / chainlit_file.name
    shutil.copy(chainlit_file.path, dest)
    return str(dest)


# ---------------------------------------------------------------------------
# STARTERS — clickable suggestion cards on the empty welcome screen
# ---------------------------------------------------------------------------
@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="What is Artificial Intelligence?",
            message="What is Artificial Intelligence, and how is it used today?",
        ),
        cl.Starter(
            label="Summarize a document I upload",
            message="Attach a PDF or TXT file and I'll summarize the key points for you.",
        ),
        cl.Starter(
            label="Ask about a topic",
            message="Explain a topic of your choice in simple terms.",
        ),
        cl.Starter(
            label="Chat casually",
            message="Hey! What can you help me with?",
        ),
    ]


# ---------------------------------------------------------------------------
# SESSION INIT — no message sent here on purpose, so the starter cards
# stay visible instead of being replaced by a chat bubble.
# ---------------------------------------------------------------------------
@cl.on_chat_start
async def start():
    cl.user_session.set("messages", [])
    cl.user_session.set("rag_chain", None)


# ---------------------------------------------------------------------------
# MAIN MESSAGE HANDLER
# ---------------------------------------------------------------------------
@cl.on_message
async def main(message: cl.Message):
    messages = cl.user_session.get("messages")
    rag_chain = cl.user_session.get("rag_chain")

    user_text = message.content

    # --- Handle attached files (build/update this session's RAG chain) ---
    if message.elements:
        pdf_paths, text_paths = [], []
        for element in message.elements:
            if isinstance(element, cl.File):
                saved_path = save_uploaded_file(element)
                if element.name.lower().endswith(".pdf"):
                    pdf_paths.append(saved_path)
                elif element.name.lower().endswith(".txt"):
                    text_paths.append(saved_path)

        async with cl.Step(name="Reading documents") as step:
            try:
                documents = load_all_sources(pdf_paths=pdf_paths, text_paths=text_paths)

                if not documents:
                    await cl.Message(
                        content="⚠️ Couldn't extract any content from the uploaded file(s). "
                                "It may be empty, corrupted, or a scanned/image-only PDF."
                    ).send()
                    return

                chunks = chunk_documents(documents)

                if not chunks:
                    await cl.Message(
                        content="⚠️ The document(s) loaded but produced no usable text chunks."
                    ).send()
                    return

                embeddings = get_embedding_model()
                session_id = cl.user_session.get("id")
                vectorstore = build_vectorstore(chunks, embeddings, collection_name=session_id)
                llm = get_llm()
                rag_chain = build_rag_chain(vectorstore, llm)
                cl.user_session.set("rag_chain", rag_chain)

                step.output = f"Indexed {len(chunks)} chunks from {len(documents)} document(s)."

            except Exception as e:
                await cl.Message(content=f"⚠️ Error processing files: {e}").send()
                return

    # --- Build LangChain-format chat history ---
    chat_history = []
    for m in messages:
        if m["role"] == "user":
            chat_history.append(HumanMessage(content=m["content"]))
        else:
            chat_history.append(AIMessage(content=m["content"]))

    messages.append({"role": "user", "content": user_text})

    # --- Generate response ---
    answer_msg = cl.Message(content="")
    await answer_msg.send()

    try:
        if rag_chain is not None:
            response = rag_chain.invoke({
                "input": user_text,
                "chat_history": chat_history,
            })
            full_answer = response["answer"]
            sources = format_sources(response["context"])
        else:
            llm = get_llm()
            lc_messages = (
                [SystemMessage(content="You are a helpful, friendly assistant.")]
                + chat_history
                + [HumanMessage(content=user_text)]
            )
            response = llm.invoke(lc_messages)
            full_answer = response.content
            sources = []

        for chunk_text in full_answer.split(" "):
            await answer_msg.stream_token(chunk_text + " ")
        await answer_msg.update()

        messages.append({"role": "assistant", "content": full_answer})

        if sources:
            source_text = "\n".join(sources)
            await cl.Message(
                content="**Sources**",
                elements=[cl.Text(name="sources", content=source_text, display="inline")],
            ).send()

    except Exception as e:
        error_str = str(e).lower()
        if "rate limit" in error_str or "429" in error_str:
            await cl.Message(content="⚠️ Groq's rate limit was hit. Try again shortly.").send()
        elif "401" in error_str or "authentication" in error_str:
            await cl.Message(content="⚠️ Invalid Groq API key. Check your .env file.").send()
        elif "timeout" in error_str:
            await cl.Message(content="⚠️ Request timed out. Groq may be under heavy load.").send()
        else:
            await cl.Message(content=f"⚠️ Something went wrong: {e}").send()

    cl.user_session.set("messages", messages)