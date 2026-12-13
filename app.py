import streamlit as st
from rag_engine import RAGEngine, read_document

st.set_page_config(page_title="Document Q&A | RAG", page_icon="📚", layout="wide")
st.title("📚 Retrieval-Augmented Answers")
st.caption("Ask questions about your own documents. Answers are grounded in retrieved passages with source citations.")

@st.cache_resource
def get_engine():
    return RAGEngine()

engine = get_engine()

with st.sidebar:
    st.header("1. Add documents")
    uploads = st.file_uploader(
        "Upload PDF, DOCX, TXT or Markdown files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True
    )
    if st.button("Process documents", type="primary", use_container_width=True):
        if not uploads:
            st.warning("Please upload at least one document.")
        else:
            all_chunks = []
            for upload in uploads:
                try:
                    text = read_document(upload.name, upload.getvalue())
                    chunks = engine.chunk_text(text, source=upload.name)
                    all_chunks.extend(chunks)
                except Exception as exc:
                    st.error(f"Could not read {upload.name}: {exc}")
            if all_chunks:
                engine.add_chunks(all_chunks)
                st.session_state["processed"] = True
                st.success(f"Processed {len(uploads)} file(s) into {len(all_chunks)} searchable chunks.")

    st.divider()
    st.header("2. Answer settings")
    use_ollama = st.checkbox("Use Ollama for a written answer (optional)", value=False)
    ollama_model = st.text_input("Ollama model", value="llama3.2", disabled=not use_ollama)
    st.caption("Without Ollama, the app returns the most relevant document passages directly.")

if "processed" not in st.session_state:
    st.session_state["processed"] = False

if not engine.chunks:
    st.info("Upload one or more documents in the sidebar, then select **Process documents**.")
else:
    st.success(f"{len(engine.chunks)} document chunks are ready.")
    question = st.text_input("Ask a question about your documents", placeholder="Example: What are the main points in the document?")
    if st.button("Get answer", type="primary", disabled=not question.strip()):
        result = engine.answer(question, use_ollama=use_ollama, ollama_model=ollama_model)
        st.subheader("Answer")
        st.write(result["answer"])
        st.subheader("Retrieved passages")
        if result["passages"]:
            for i, passage in enumerate(result["passages"], 1):
                with st.expander(f"[{i}] {passage['source']} — relevance {passage['score']:.3f}", expanded=True):
                    st.write(passage["text"])
                    st.caption(f"Citation: [{i}] {passage['source']}, chunk {passage['chunk_id']}")
        else:
            st.write("No passages were retrieved.")
