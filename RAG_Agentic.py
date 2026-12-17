import os
from dotenv import load_dotenv
import numpy as np
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def save_vectors(pdf_file, vector_file):
    text = ""
    for page in PdfReader(pdf_file).pages:
        text+=(page.extract_text() or "") + "\n"
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_text(text)
    store = InMemoryVectorStore(embeddings)
    store.add_texts(chunks)
    store.dump(vector_file)
    print(f"Saved{len(chunks)} chunks from {pdf_file} to {vector_file}")

os.makedirs("vectors", exist_ok=True)
save_vectors("ML.pdf","vectors/machine_learning.json")
save_vectors("Python.pdf","vectors/python.json")
save_vectors("DV.pdf","vectors/data_visualization.json")
