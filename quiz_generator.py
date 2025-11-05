# src/quiz_generator.py

import os
from dotenv import load_dotenv

# --- LangChain Imports (Updated for 0.2+) ---
from langchain_groq import ChatGroq # Dedicated Groq LLM class
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings # Updated package for Embeddings
from langchain_core.messages import HumanMessage # Correct location for HumanMessage

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    # A cleaner error for the user
    raise ValueError("Please set GROQ_API_KEY in your .env file or environment variables.")

# -----------------------------
# Initialize embeddings
# -----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"  # lightweight, fast embeddings
)

# -----------------------------
# Initialize Chroma vector DB
# -----------------------------
persist_dir = "vector_db"
# This will load the existing DB created by rag_pipeline.py
db = Chroma(
    collection_name="rag_quiz",
    persist_directory=persist_dir,
    embedding_function=embeddings
)

# -----------------------------
# Initialize LLM (Groq)
# -----------------------------
llm = ChatGroq(
    # Using a fast and stable model from Groq
    model_name="llama-3.1-8b-instant", 
    temperature=0.3,
    groq_api_key=api_key 
)

# -----------------------------
# Function to generate a single MCQ
# -----------------------------
def generate_question(topic, existing_questions="", k=3):
    """
    Generate a multiple-choice question for a topic, with optional context 
    of previously asked questions to ensure variety.

    Args:
        topic (str): The topic for the question.
        existing_questions (str): A string of previous questions to avoid repetition.
        k (int): Number of relevant chunks to retrieve from vector DB.

    Returns:
        str: Generated multiple-choice question with answer and explanation.
    """
    # Step 1: Retrieve relevant chunks from vector DB
    context_chunks = db.similarity_search(topic, k=k)
    context_text = "\n".join([doc.page_content for doc in context_chunks]) if context_chunks else "No context available. Rely on general LLM knowledge."

    # Step 2: Create prompt for LLM
    # Added instruction to avoid repetition
    repetition_avoidance = f"Do not generate a question similar to these previously generated questions:\n{existing_questions}" if existing_questions else ""
    
    prompt = f"""
You are a computer science educator.
Based on the following context, generate **1 multiple-choice question** with 4 options (A, B, C, D).
Clearly mark the correct option with a prefix like **Answer: [A]** and provide a 1–2 sentence explanation.

{repetition_avoidance}

Context:
{context_text}
"""
    # Step 3: Get response
    response = llm.invoke([HumanMessage(content=prompt)])

    # Extract the generated text
    return response.content

# -----------------------------
# NEW Function to generate a full quiz
# -----------------------------
def generate_quiz(topic, num_questions=5):
    """
    Generates a list of multiple-choice questions for a topic.

    Args:
        topic (str): The topic for the quiz.
        num_questions (int): The number of questions to generate.

    Returns:
        list: A list of generated question strings.
    """
    quiz_output = []
    # String to track previous questions to pass to the next prompt
    existing_questions = ""
    
    for i in range(num_questions):
        # Generate the question, passing previous questions to encourage variety
        question = generate_question(topic, existing_questions=existing_questions)
        quiz_output.append(question)
        
        # Add the new question to the tracker
        existing_questions += f"\n-- Question {i+1} --\n{question}"

    return quiz_output

# -----------------------------
# Example usage (Test block)
# -----------------------------
if __name__ == "__main__":
    # Test generation of 3 questions
    topic = "Normalization in DBMS"
    quiz = generate_quiz(topic, num_questions=3) 
    
    print("\n----- Generated Quiz (Test) -----")
    for i, q in enumerate(quiz):
        print(f"\n--- QUESTION {i+1} ---")
        print(q)