import os
import pdfplumber
from docx import Document

def read_pdf(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:    
                text += t + "\n"
    return text

def read_txt(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def read_docx(path):
    doc = Document(path)
    return "\n".join([para.text for para in doc.paragraphs])

def read_document(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return read_pdf(path)
    elif ext == ".txt":
        return read_txt(path)
    elif ext == ".docx":  # Added DOCX support
        return read_docx(path)
    else:
        raise ValueError("Unsupported file format")
