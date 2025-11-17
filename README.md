# Semantic Search Service

## Overview

This project implements a local, self-hosted document embedding, indexing, and search system using FastAPI, HuggingFace embeddings, FAISS vector search, and SQLite metadata storage. It supports PDF, TXT, and DOCX ingestion, chunking, semantic search, ranking, snippets, filters, and search suggestions.

## Why HuggingFace?

We chose HuggingFace because it aligns perfectly with the goal of making this project fully open-source, local, and accessible to everyone.

### Open Source & Free

HuggingFace provides a huge collection of open-source embedding models. They can be downloaded and used locally without any paid API or cloud dependency. This means anyone can run the semantic search system on their own machine—no credits, no subscriptions, no external servers.

### Offline, Fully Local

Unlike OpenAI embeddings, HuggingFace models run entirely offline.
This supports environments where:

- Internet access is restricted
- Data privacy is critical
- Developers want complete control over their stack

### Easy to Experiment & Customize

Because the models are open and local, users can:

- Swap models quickly
- Fine-tune their own versions
- Benchmark different embeddings
- Modify the code freely

This makes the system much more developer-friendly for experimentation and learning.

### Optimized & Lightweight Models
Models like:
``` bash
    sentence-transformers/all-MiniLM-L6-v2
```
are small, fast, and accurate—perfect for running on laptops or local servers without requiring a GPU.

## Project Strucutre
```bash
semantic-search/
│── README.md
│── requirements.txt
│── app/
│   ├── config.py
│   ├── db.py
│   ├── models.py
│   ├── schemas.py
│   ├── errors.py
│   ├── vectorstore.py
│   ├── routes/
│   │   ├── documents.py
│   │   ├── search.py
│   ├── services/
│   │   ├── document_service.py
│   │   ├── search_service.py
│   │   ├── suggestions.py
│   ├── utils/
│       ├── ingest.py
│       ├── gen_embeddings.py
├── uploads/
├── vector_index/
├── main.py
├── metadata.db
```

## System Architecture

### 1. Document Upload

-   Validates file size and type
-   Extracts text
-   Splits into chunks
-   Embeds content
-   Stores in FAISS and SQLite

### 2. Vector Store (FAISS)

-   IndexIDMap + IndexFlatIP
-   Cosine similarity
-   Persistent local storage for vectors and metadata

### 3. Semantic Search

-   Query → embedding
-   FAISS similarity search
-   Filtering and ranking
-   Snippet generation with highlighting

### 4. Suggestions

-   TF-IDF keyword extraction

## Error Handling

Includes: - File validation - Corrupted document detection - Database
safety - FAISS error handling - Global exception handling


## API Endpoints

### Documents

-   POST /documents/upload
-   POST /documents/bulk-upload
-   GET /documents
-   GET /documents/{id}
-   DELETE /documents/{id}

Note : for bulk upload click on "Add string Item in the Swagger" for adding multiple files

### Search

-   POST /search
-   GET /search/suggestions/keywords

## Setup and Run

### 1. Create Virtual Environment and Install Dependencies

```bash
# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### 2. Run the Application
``` bash
uvicorn main:app --reload
```
- The app will run on http://127.0.0.1:8000/.
- Access the Swagger UI for API documentation at: http://127.0.0.1:8000/docs.

## Notes

- Uploaded files will be saved in the uploads/ directory.
- The vector index and metadata will be stored in the vector_index/ directory.
- Deletions are supported via the FAISS IndexIDMap (vector IDs are managed internally).
- Large Hugging Face models will be downloaded on the first run.


## Future Enhancements

-   Production Grade logging accross the repo
-   Hybrid search
-   Multi-user access
-   Web/Streamlit UI
