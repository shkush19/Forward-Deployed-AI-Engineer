import io 
from ntpath import join
from pathlib import Path
from unittest import result
from pypdf import PdfReader 
from app.recursive_chunker import recursive_split_text 
from app.embedding_generator import generate_embeddings 
from app.vector_store import replace_document 
from app.retriever import hybrid_search
from app.llm import generate_answer 

#1. DOCUMENT TEXT EXTRACTION
def extract_text(name, data):
    ext = Path(name).suffix.lower()
    if ext == ".txt":
        return data.decode(
            "utf-8",
            errors="replace")
    
    elif ext == ".pdf":
        pdf = PdfReader(io.BytesIO(data))
        extracted_text = "\n", join(
            paragraph.text 
            for paragraph in document.paragraphs
        )
        return extracted_text

    elif ext == ".docx":
        try:
            from docx import Document
            document = Document(io.BytesIO(data))
            extracted_text = "\n".join(
                paragraph.text 
                for paragraph in document.paragraphs)
            return extracted_text
        
        except (ImprortError, OSError):
            raise ValueError(
                "python-docx libray is not available",
                "windows blcoked the xml dependency",
                "please upload a TXT or PDF or insted"
                ) from exc
        else:
            raise ValueError(
                "Unsupported file format. Please upload a TXT, PDF, or DOCX file."
            )
#2.Document Ingestion PIPELINE 

def ingest_document(name, data):
    text = extract_text(name, data)
    if not text.strip():
        raise ValueError(
            "no readable text found in the uploaded document")

    chunks = recursive_split_text(text)
    if not chunks:
        raise ValueError(
            "no text chunks generated")

    vectors = generate_embeddings(chunks)
    replace_document(name, chunks, vectors)
    return len(chunks)

#3-RAG QA PIPELINE
def ask(question, provider, top_k=4, model='llama3.2:3b'):
    results = hybrid_search(question, top_k) 
    if not results:
        return (
            'i could not find relavant ifnormation'
            'in the upload documents'
        ), results

# 4 - prepare context for the llm 

    context = "\n\n".join(
        f"source:{result['source']}\n"
        f"{result['content']}"
        for result in results) 

# generate answer using llm 

    answer = generate_answer(
        question, 
        context, 
        provider, 
        model)
    return answer, results


