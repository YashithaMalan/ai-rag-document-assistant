import os
import io
import PyPDF2

from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from pydantic import BaseModel

from database import get_db, init_db, Document
from rag import store_document, ask_question


app = FastAPI(title="AI Portfolio App", version="1.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#
# base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# frontend_path = os.path.join(base_dir, "frontend")
# frontend_file = os.path.join(frontend_path, "index.html")
#
# print("Frontend path:", frontend_path)
#
#
# app.mount("/static", StaticFiles(directory=frontend_path), name="static")


# @app.on_event("startup")
# def startup():
#     init_db()


class QuestionRequest(BaseModel):
    question: str


class QuestionResponse(BaseModel):
    answer: str
    status: str


@app.get("/")
def home():
    return {"message": "AI Portfolio API is running!"}

#
# @app.get("/app", response_class=HTMLResponse)
# def get_frontend():
#     with open(frontend_file, "r", encoding="utf-8") as f:
#         return f.read()


@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    try:
        if not file.filename.lower().endswith((".pdf", ".txt")):
            raise HTTPException(
                status_code=400,
                detail="Only PDF and TXT files allowed"
            )

        content = await file.read()
        text = ""

        if file.filename.lower().endswith(".pdf"):
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(content))

            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"

        else:
            text = content.decode("utf-8", errors="ignore")

        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail="Could not extract text from file"
            )

        # IMPORTANT:
        # Clear old documents before saving new upload
        db.query(Document).delete()
        db.commit()

        num_chunks = store_document(text, file.filename, db)

        return {
            "message": "Document uploaded successfully",
            "filename": file.filename,
            "chunks_created": num_chunks
        }

    except HTTPException:
        raise

    except Exception as e:
        print("UPLOAD ERROR:", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask", response_model=QuestionResponse)
def ask(
    request: QuestionRequest,
    db: Session = Depends(get_db)
):
    try:
        if not request.question.strip():
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty"
            )

        answer = ask_question(request.question, db)

        return QuestionResponse(
            answer=answer,
            status="success"
        )

    except HTTPException:
        raise

    except Exception as e:
        print("ASK ERROR:", e)

        return QuestionResponse(
            answer=f"Backend error: {str(e)}",
            status="error"
        )


@app.delete("/documents")
def clear_documents(db: Session = Depends(get_db)):
    db.query(Document).delete()
    db.commit()

    return {"message": "All documents cleared"}