# ai-rag-document-assistant
# AI RAG Document Assistant

A full-stack AI document assistant that allows users to upload documents and ask questions using Retrieval-Augmented Generation (RAG).

## Features

- Upload documents
- Store document content in PostgreSQL
- Generate embeddings using OpenAI
- Ask questions from uploaded documents
- FastAPI backend
- Modern frontend UI
- Railway deployment support

## Tech Stack

### Backend
- Python
- FastAPI
- PostgreSQL
- SQLAlchemy
- OpenAI API
- Uvicorn

### Frontend
- HTML
- CSS
- JavaScript

### Deployment
- Railway
- GitHub

## Project Structure

```txt
ai-rag-document-assistant/
├── Backend/
│   ├── main.py
│   ├── database.py
│   ├── rag.py
│   ├── embeddings.py
│   ├── requirements.txt
│   └── Procfile
│
├── Frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── .gitignore
├── LICENSE
└── README.md
