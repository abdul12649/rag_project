# src/ui_app.py
import streamlit as st
# Import the new function
from quiz_generator import generate_quiz

# --- UI Configuration ---
st.set_page_config(page_title="RAG Quiz Generator", layout="wide")
st.title("📚 RAG Quiz Generator")
st.subheader("Generate Quizzes from Your Custom Data")

# --- User Inputs ---
with st.sidebar:
    st.header("Quiz Settings")
    
    # 1. Topic Input
    topic_input = st.text_input(
        "Enter the Topic:", 
        value="Normalization in DBMS"
    )
    
    # 2. Number of Questions Input
    num_questions = st.slider(
        "Number of Questions:", 
        min_value=1, 
        max_value=10, 
        value=5, 
        step=1
    )
    
    generate_button = st.button("Generate Quiz", type="primary")

# --- Quiz Generation Logic ---
if generate_button:
    if not topic_input:
        st.error("Please enter a topic before generating the quiz.")
    else:
        st.info(f"Generating a quiz of **{num_questions}** questions on **{topic_input}**...")
        
        # Use a spinner while the LLM is working
        with st.spinner("Talking to the LLM (This might take a moment)..."):
            try:
                # Call the new quiz function
                quiz = generate_quiz(topic_input, num_questions)
                
                # Display the results
                st.header("Generated Quiz")
                for i, question in enumerate(quiz):
                    st.markdown(f"### Question {i+1}")
                    st.markdown(question)
                    st.markdown("---")
            
            except Exception as e:
                st.error(f"An error occurred during quiz generation: {e}")
                st.warning("Please ensure your `.env` file contains a valid `GROQ_API_KEY` and the vector database has been built!")