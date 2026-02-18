

from langchain_community.vectorstores import Chroma

from rag.embeddings import get_embeddings

PERSIST_DIRECTORY = "./chroma_db"

def create_vectorstore(chunks):
    embeddings = get_embeddings()
    
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIRECTORY
    )
    
    vectorstore.persist()
    return vectorstore


def load_vectorstore():
    embeddings = get_embeddings()
    
    return Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embeddings
    )
