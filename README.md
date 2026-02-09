---

Title: AI DocBuddy — Your friendly PDF assistant

Short description
A Streamlit app that turns multiple PDFs into a searchable knowledge base and lets you ask natural-language questions about the uploaded documents. This fork improves wording, clarifies the project flow, and supplies assets (images) to make the README more visual.

Badges
[![Streamlit](https://img.shields.io/badge/Streamlit-App-orange)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Table of contents

- About
- Highlights
- Project flow (reworked)
- Installation
- Usage
- Files & images
- Packaging / Downloadable release
- Contributing
- License

About
Multi-PDF Chat Agent ingests one or more PDF files, breaks them into chunks, stores vector embeddings in a FAISS index, and uses OpenAI LLM to answer user questions based on retrieved document context. This version emphasizes clearer UX flow and reproducible packaging of README + images.

Highlights

- Upload multiple PDFs at once
- Extract and chunk document text for embeddings
- FAISS vector store persisted locally
- Retrieval-augmented generation with OpenAI (LLM)
- Simple Streamlit UI for instant Q&A

Project flow (visual + steps)
High-level flow (revised):

1. User uploads multiple PDF files via the Streamlit sidebar.
2. The app extracts text from each page and concatenates it.
3. Text is split into chunks and embedded using OpenAIEmbeddings.
4. FAISS index is built and saved locally.
5. User asks a question → FAISS retrieves relevant chunks.
6. A QA chain uses an LLM and the retrieved context to produce an answer.
7. Answer is shown on the Streamlit main area.

Mermaid diagram (GitHub supports mermaid): paste this inside your README to render a flowchart:

```mermaid
flowchart LR
  A[Upload PDFs] --> B[Extract text]
  B --> C[Chunk text]
  C --> D[Create embeddings]
  D --> E[Build FAISS index]
  E --> F[User Question]
  F --> G[Similarity Search]
  G --> H[QA Chain with LLM]
  H --> I[Answer displayed]
```

Installation

1. Clone the repository:
   git clone https://github.com/<your-username>/Multi-PDFs_ChatApp_AI-Agent.git
   cd Multi-PDFs_ChatApp_AI-Agent

2. Create a virtual environment and install requirements:
   python -m venv venv
   source venv/bin/activate # macOS / Linux
   venv\Scripts\activate # Windows
   pip install -r requirements.txt

3. Create a .env in the project root and add your OpenAI API key:
   OPENAI_API_KEY=sk-...

4. Run the app:
   streamlit run app.py
   (or the file name of your Streamlit entrypoint, e.g., run_app.py)

Usage

- Open the app at the URL printed by Streamlit (usually http://localhost:8501).
- Upload PDFs in the sidebar and click "Submit & Process".
- Wait for processing to finish (status shown).
- Enter a question in the text input box and press Enter — the app retrieves docs and returns an answer.
