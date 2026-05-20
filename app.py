import json
from pathlib import Path

import streamlit as st

from document_ingestion import process_document, get_vector_size
from retrieval import ask_rag
from rag_backend import clear_main_and_cache_vector_db


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="RAG-QDRANT Vector DB",
    page_icon="📄",
    layout="centered"
)

st.title("📄 RAG-QDRANT Vector DB")
st.write("Upload PDF, DOCX, or TXT files once, then ask document questions or chat normally.")


# ---------------- LOCAL DOCUMENT REGISTRY ----------------

DOC_REGISTRY_FILE = Path("processed_docs.json")


def load_processed_docs():
    if DOC_REGISTRY_FILE.exists():
        try:
            with open(DOC_REGISTRY_FILE, "r", encoding="utf-8") as file:
                return json.load(file)
        except Exception:
            return []

    return []


def save_processed_docs(files_info):
    with open(DOC_REGISTRY_FILE, "w", encoding="utf-8") as file:
        json.dump(files_info, file, indent=4)


def delete_processed_docs_registry():
    if DOC_REGISTRY_FILE.exists():
        DOC_REGISTRY_FILE.unlink()


# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "files_info" not in st.session_state:
    st.session_state.files_info = load_processed_docs()

if "doc_ids" not in st.session_state:
    st.session_state.doc_ids = [
        file["doc_id"]
        for file in st.session_state.files_info
        if file.get("doc_id")
    ]


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.header("📤 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    if st.button("Process Documents", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one file.")
        else:
            for uploaded_file in uploaded_files:
                try:
                    file_bytes = uploaded_file.getvalue()

                    with st.spinner(f"Processing {uploaded_file.name}..."):
                        result = process_document(
                            file_name=uploaded_file.name,
                            file_bytes=file_bytes
                        )

                    if result["doc_id"] not in st.session_state.doc_ids:
                        st.session_state.doc_ids.append(result["doc_id"])

                    already_added = any(
                        file["doc_id"] == result["doc_id"]
                        for file in st.session_state.files_info
                    )

                    if not already_added:
                        st.session_state.files_info.append({
                            "file_name": result["file_name"],
                            "doc_id": result["doc_id"],
                            "chunks": result["total_chunks"]
                        })

                        save_processed_docs(st.session_state.files_info)

                    st.success(
                        f"Processed: {result['file_name']} "
                        f"({result['total_chunks']} chunks)"
                    )

                except Exception as e:
                    st.error(f"Error processing {uploaded_file.name}: {str(e)}")

    st.divider()

    st.subheader("📚 Processed Files")

    if st.session_state.files_info:
        total_chunks = 0

        for file in st.session_state.files_info:
            total_chunks += file.get("chunks", 0)

            st.write(
                f"✅ {file.get('file_name')} — "
                f"{file.get('chunks', 0)} chunks"
            )

        st.info(f"Total documents: {len(st.session_state.files_info)}")
        st.info(f"Total chunks: {total_chunks}")
    else:
        st.write("No files processed yet.")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    with col2:
        if st.button("Clear Session", use_container_width=True):
            st.session_state.messages = []
            st.session_state.doc_ids = []
            st.session_state.files_info = []
            delete_processed_docs_registry()
            st.rerun()

    st.divider()
    st.subheader("Vector DB controls")

    confirm_erase_vector_db = st.checkbox(
        "I understand this will delete all documents chunks and cached answers. "
    )

    if st.button( " Erase main + cache vector DB", use_container_width=True):
        if not confirm_erase_vector_db:
            st.warning(" Please tick the checkbox before erasing vector DB data.")
        else:
            result= clear_main_and_cache_vector_db(
                vector_size=get_vector_size()
            )

            if result ["status"]=="success":
                st.session_state.messages = []
                st.session_state.doc_ids = []
                st.session_state.file_info = []

                delete_processed_docs_registry()

                st.success(result["message"])
                st.rerun()

            else:
                st.error (f"error clearing vector DB: {result['message']}")        





# ---------------- DISPLAY OLD CHAT ----------------

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

        if msg.get("sources"):
            with st.expander("Sources"):
                for source in msg["sources"]:
                    st.write(
                        f"File: {source.get('file_name')} | "
                        f"Chunk: {source.get('chunk_id')} | "
                        f"Score: {round(source.get('score', 0), 4)}"
                    )


# ---------------- CHAT INPUT ----------------

user_input = st.chat_input("Ask a question or chat normally...")
#max input  2000
# user understating multiple lng 
# 

if user_input:
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = ask_rag(
                    question=user_input,
                    doc_ids=st.session_state.doc_ids
                )

                answer = result.get("answer", "")
                mode = result.get("mode", "error")
                sources = result.get("sources", [])

                if mode == "cache":
                    st.caption(
                        f"⚡ Answer from cache vector DB | "
                        f"Score: {round(result.get('score', 0), 4)}"
                    )

                elif mode == "generated":
                    st.caption("✅ Answer generated from uploaded document")

                elif mode == "free_chat":
                    st.caption("💬 General conversation")

                elif mode == "no_context":
                    st.caption("⚠️ No relevant context found")

                else:
                    st.caption("⚠️ System message")

                st.write(answer)

                if sources:
                    with st.expander("Sources"):
                        for source in sources:
                            st.write(
                                f"File: {source.get('file_name')} | "
                                f"Chunk: {source.get('chunk_id')} | "
                                f"Score: {round(source.get('score', 0), 4)}"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as e:
                error_message = f"Something went wrong: {str(e)}"
                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })