# Retrieval-Augmented Answers (RAG)

A small Streamlit application that answers questions from uploaded documents instead of relying on a model's general memory. It chunks documents, creates embeddings, retrieves relevant passages, and displays source citations.

## Features
- Upload PDF, DOCX, TXT and Markdown documents.
- Split text into overlapping chunks.
- Create semantic embeddings with `all-MiniLM-L6-v2`.
- Retrieve the most relevant passages using cosine similarity.
- Display retrieved evidence with filename and chunk citations.
- Return **"Not found in the documents"** when no sufficiently relevant passage is found.
- Optional Ollama integration for a concise natural-language answer grounded only in retrieved passages.

## Requirements
- Python 3.10 or newer
- Internet connection for the first download of the embedding model
- Optional: Ollama installed locally if you want generated answers

## Run locally
```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows:
.venv\\Scripts\\activate

# macOS/Linux:
source .venv/bin/activate

# 2. Install packages
pip install -r requirements.txt

# 3. Start the app
streamlit run app.py
```
Open the local URL shown in the terminal (usually http://localhost:8501).

## Optional Ollama answer generation
1. Install Ollama from https://ollama.com.
2. Download a model, for example: `ollama pull llama3.2`
3. Start Ollama.
4. In the app sidebar, enable **Use Ollama for a written answer**.

Without Ollama, the app still works as a semantic retrieval system and displays the retrieved source passages. This fallback avoids inventing an answer.

## How it works
1. **Load:** read the uploaded files.
2. **Chunk:** split text into chunks of about 900 characters with 150 characters of overlap.
3. **Embed:** convert each chunk into a vector using Sentence Transformers.
4. **Retrieve:** embed the question and rank chunks by cosine similarity.
5. **Answer:** show retrieved passages, or optionally ask Ollama to write an answer using only those passages.
6. **Cite:** display the source filename and chunk number for each passage.

## Project structure
```text
rag_assignment/
├── app.py
├── rag_engine.py
├── requirements.txt
├── README.md
└── sample_documents/
```

## Test checklist
- [ ] Upload a PDF or TXT document.
- [ ] Process documents and confirm that chunks are indexed.
- [ ] Ask a question whose answer is clearly in the document.
- [ ] Confirm that retrieved passages and citations are displayed.
- [ ] Ask an unrelated question and confirm the app says it was not found.
- [ ] If using Ollama, verify that generated claims include citations.

## Limitations
- The app processes text-based PDFs. Scanned PDFs may need OCR before upload.
- The similarity threshold is a simple relevance filter and may need tuning for a particular collection.
- The default mode returns evidence passages rather than pretending to generate a fluent answer. Enable Ollama for natural-language synthesis.
- Documents are processed in the running app session and are not permanently stored.
