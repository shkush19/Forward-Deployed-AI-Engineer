import streamlit as st
from ollama import Client

client = Client(host="http://localhost:11434")

st.set_page_config(
    page_title="Custom LLM model by MaxprimeAI Shikha Kushwaha",
    layout="centered",
)
st.title("Ms. Shikha Kushwaha - Ollama App - MaxprimeAI")
prompt = st.text_area("Enter your prompt:", height=20)
if st.button("Generate Response"):
    if not prompt.strip():
        st.warning("Please enter a prompt.")
    else:
        with st.spinner("Thinking..."):
            response = client.chat(
                model="deepseek-r1:1.5b",
                messages=[{"role": "user", "content": prompt}],
            )
        st.success("Response generated!")
        st.write(response.message.content)