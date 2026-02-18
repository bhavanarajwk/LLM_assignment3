# main.py

from fastapi import FastAPI, UploadFile, File, Query
from rag.chunking import fixed_chunking, recursive_chunking
from rag.vectorstore import create_vectorstore, load_vectorstore
from langchain_community.llms import Ollama

app = FastAPI()


@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    strategy: str = Query("recursive")
):
    content = await file.read()
    text = content.decode()

    # Choose chunking strategy
    if strategy == "fixed":
        chunks = fixed_chunking(text)
    else:
        chunks = recursive_chunking(text)

    create_vectorstore(chunks)

    return {
        "message": "Document indexed successfully",
        "strategy_used": strategy,
        "total_chunks": len(chunks)
    }


@app.post("/query")
def query_documents(question: str):
    # Load vector DB
    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Retrieve relevant chunks
    docs = retriever.invoke(question)


    if not docs:
        return {"error": "No relevant documents found."}

    # Combine context
    context = "\n\n".join([doc.page_content for doc in docs])

    # Call Ollama LLM
    llm = Ollama(model="llama3")

    prompt = f"""
You are a helpful assistant.
Use ONLY the context below to answer.

Context:
{context}

Question:
{question}

Answer:
"""

    answer = llm.invoke(prompt)

    return {
        "question": question,
        "answer": answer,
        "retrieved_context": [doc.page_content for doc in docs]
    }
