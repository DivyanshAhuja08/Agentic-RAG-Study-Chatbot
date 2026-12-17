import requests
import streamlit as st
API_URL = "http://127.0.0.1:8000/chat"
st.title("Study Chatbot")
st.caption("Ask about Machine Learning, Python, Data Visualization")

if"messages" not in st.session_state:
    st.session_state.messages = []

# show the earlier messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["text"])

#Input box at the bottom
question = st.chat_input("Type your question: ")

if question:
    # show the user question
    st.session_state.messages.append({"role":"user","text":"question"})
    with st.chat_message("user"):
        st.write(question)

    # Send the question to fastAPI
    with st.chat_message("assistant"):
        with st.spinner("Thinking...."):
            try:
                response = requests.post(API_URL, json={"question": question}, timeout = 60)
                response.raise_for_status()
                data = response.json()
                text = f"{data["answer"]}\n\n*Tool used: {data['tool_used']}"
            except requests.RequestException:
                text = "no answer received. Check that FastAPI server is running, then"
            st.write(text)
        st.session_state.messages.append({"role": "assistant", "text": text})