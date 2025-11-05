# src/rag_pipeline.py
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from utils import load_documents # Changed to a relative import

def build_vector_db(data_folder="data", persist_dir="vector_db"):
    """Load, split, embed, and store text into ChromaDB"""

    # Step 1: Load documents (list of strings)
    docs = load_documents(data_folder)
    
    if not docs:
        print("No documents loaded. Vector DB not created.")
        return None
        
    print(f"Loaded {len(docs)} documents.")

    # Step 2: Split text. We join the text and split the resulting string.
    # Note: For better source tracking, you'd convert text to LangChain Documents first.
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_text("\n".join(docs))
    print(f"Split into {len(chunks)} chunks.")

    # Step 3: Embeddings
    # Use HuggingFaceEmbeddings for better compatibility and clarity
    embedding_function = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Step 4: Create Chroma collection
    if not os.path.exists(persist_dir):
        os.makedirs(persist_dir)

    db = Chroma(
        collection_name="rag_quiz",
        persist_directory=persist_dir,
        embedding_function=embedding_function
    )

    # Step 5: Add texts
    # We add raw text chunks here, Chroma handles converting them to Documents with ID
    db.add_texts(chunks)

    print(f"✅ Vector DB created/updated at '{persist_dir}' with {len(chunks)} chunks.")
    return db

if __name__ == "__main__":
    # Ensure you run this once to create the vector_db folder!
    build_vector_db()