# src/utils.py
import os
from PyPDF2 import PdfReader

def load_text_from_pdf(path):
    """Extract text from PDFs"""
    try:
        reader = PdfReader(path)
        text = ""
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        print(f"Error loading PDF {path}: {e}")
        return ""

def load_text_from_txt(path):
    """Read plain text file"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"Error loading TXT {path}: {e}")
        return ""

def load_documents(data_folder="data"):
    """Load all .txt and .pdf files from data folder into a list of strings."""
    docs_text = []
    
    # Ensure the data folder exists
    if not os.path.exists(data_folder):
        print(f"Data folder '{data_folder}' not found. Please create it and add your files.")
        return docs_text
    
    for file in os.listdir(data_folder):
        file_path = os.path.join(data_folder, file)
        
        if file.endswith(".txt"):
            text = load_text_from_txt(file_path)
            if text:
                docs_text.append(text)
        elif file.endswith(".pdf"):
            text = load_text_from_pdf(file_path)
            if text:
                docs_text.append(text)
                
    return docs_text