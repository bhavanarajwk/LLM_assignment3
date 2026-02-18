# rag/chunking.py
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Strategy 1: Fixed Chunking
def fixed_chunking(text, chunk_size=500, overlap=50):
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i+chunk_size])
    return chunks


# Strategy 2: Recursive Chunking (Better)
def recursive_chunking(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    return splitter.split_text(text)
