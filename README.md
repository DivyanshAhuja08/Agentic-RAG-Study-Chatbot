# Agentic RAG Study Chatbot

Ask questions about machine learning, Python and data visualization in a Streamlit chat window. A LangGraph agent chooses a subject search tool, retrieves passages from local PDFs and asks Groq to answer from those passages. The interface shows which tools ran.

## How it works

1. `RAG_Agentic.py` extracts text with pypdf and splits it into chunks of up to 1,000 characters with 150 characters of overlap. It embeds each chunk with `sentence-transformers/all-MiniLM-L6-v2` and saves one JSON index per subject.
2. `app.py` sends the current question to the FastAPI endpoint in `main.py`.
3. `RAG_Agentic2.py` runs a LangGraph agent using `openai/gpt-oss-120b` through Groq. Each search returns the three closest passages from the selected subject index. The agent can call multiple tools or reply directly to greetings.

## Run locally

Use Python 3.12. Run these commands from the project root in PowerShell.

### 1. Set up the environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If you already have a `.env`, skip the copy command. Set `GROQ_API_KEY` in that file using a key from the [Groq console](https://console.groq.com/keys). Keep the key private.

### 2. Use the included study indexes

Continue to step 3 to use the 2,935 passages already indexed in `vectors/`. No PDFs or indexing step are required. The embedding model downloads on first use.

#### Optional rebuild

To replace the included indexes, place three text-based PDFs in the project root using these exact filenames. Rebuilding overwrites all three tracked JSON files. Review changes before committing because the files contain readable text. Restart the API after rebuilding.

| Subject | PDF | Generated index |
| --- | --- | --- |
| Machine learning | `ML.pdf` | `vectors/machine_learning.json` |
| Python | `Python.pdf` | `vectors/python.json` |
| Data visualization | `DV.pdf` | `vectors/data_visualization.json` |

To build all three custom indexes, run the following command after placing or replacing the PDFs.

```powershell
.\.venv\Scripts\python.exe RAG_Agentic.py
```

### 3. Start the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Wait for startup to finish. Open [the API docs](http://127.0.0.1:8000/docs) to try the endpoints. The API loads all three indexes at startup.

### 4. Start the chat interface

In a second PowerShell terminal in the same folder, run

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [Streamlit](http://localhost:8501) and try asking “What is the difference between a Python list and a tuple?”

For a terminal-only session, run `.\.venv\Scripts\python.exe RAG_Agentic2.py` after setup. Type `exit` to quit.

## API example

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat -ContentType 'application/json' -Body '{"question":"When should I use a scatter plot?"}'
```

The response includes `answer` and `tool_used`. The latter contains the names of the tools called or `no tool`. Use `GET /` to check that the API is running.

## Privacy and limitations

- Questions and retrieved passages are sent to Groq. Use materials you have permission to process and share with the service.
- The JSON indexes contain extracted text as well as embeddings.
- Each request is independent. Include the subject in follow-up questions.
- Scanned PDFs need OCR before indexing. Answers do not include page citations, so check important details against the original PDFs.
