import os
from dotenv import load_dotenv
import numpy as np
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import START, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
load_dotenv()

llm=ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="openai/gpt-oss-120b",
    temperature=0.2
)
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
def load_store(subject):
    filename = subject + ".json"
    path = os.path.join("vectors", filename)
    if not os.path.isfile(path):
        path = os.path.join("demo_vectors", filename)
    return InMemoryVectorStore.load(path, embeddings)


ml_store = load_store("machine_learning")
python_store = load_store("python")
viz_store = load_store("data_visualization")

def search(store,query):
    results=store.similarity_search(query,k=3)
    return "\n".join(r.page_content for r in results)

@tool
def machine_learning_tool(query: str) -> str:
    """Answer questions related to machine learning."""
    return search(ml_store, query)

@tool
def data_visualization_tool(query: str) -> str:
    """Answer questions related to data visualization."""
    return search(viz_store, query)

@tool
def python_tool(query: str) -> str:
    """Answer questions related to Python programming."""
    return search(python_store, query)

tools=[machine_learning_tool,data_visualization_tool,python_tool]

llm_with_tools=llm.bind_tools(tools)

def agent(state:MessagesState):
    instruction=SystemMessage(
        content=(
            """ Use the tools to answer the Subject questions,
             Answer only from tools results
              If answer is not there ,say you don't know
              Reply to greetings directly
              Write in plain text  without Markdown.
              """
        )
    )

    response= llm_with_tools.invoke([instruction]+state["messages"])
    return {"messages":[response]}

graph = StateGraph(MessagesState)

graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(tools))

graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)
graph.add_edge("tools", "agent")

app = graph.compile()

def ask(question):
    result=app.invoke({"messages":[HumanMessage(content=question)]})
    user=[msg.name for msg in result["messages"] if msg.type=="tool"]
    tool_used=", ".join(user) or "no tool"
    answer=result["messages"][-1].content
    return tool_used,answer
def chatbot():
    print("\n WELCOME TO MULTI-AI AGENT BOT")
    print("Ask about Machine Learning,Python,Data Visualization.")
    print("Type 'exit' to stop")
    while True:
        question=input("\nYou: ")
        if question.lower() in ("exit","quit"):
            break
        tool_used,answer=ask(question)
        print(f"Tool used: {tool_used}")
        print(f"AI: {answer}")

if __name__=="__main__":
    chatbot()
