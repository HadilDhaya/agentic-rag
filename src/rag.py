from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent


def load_documents():
    docs = []
    for path in (ROOT / "data").rglob("*"):
        if path.suffix.lower() == ".pdf":
            for i, page in enumerate(PdfReader(path).pages, start=1):
                docs.append(Document(page_content=page.extract_text() or "",
                                     metadata={"source": f"{path.name}, page {i}"}))
        elif path.suffix.lower() in {".txt", ".md"}:
            docs.append(Document(page_content=path.read_text(encoding="utf-8"),
                                 metadata={"source": path.name}))
    return docs


def build_retriever():
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(load_documents())
    if not chunks:
        raise ValueError("Aucun texte trouvé dans le dossier data/")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    store = Chroma.from_documents(chunks, embeddings)
    return store.as_retriever(search_kwargs={"k": 4})


retriever = build_retriever()


@tool
def search_documents(query: str) -> str:
    """Cherche dans la base documentaire interne (procédures, règles, FAQ)."""
    results = retriever.invoke(query)
    return "\n\n".join(f"[Source: {d.metadata['source']}]\n{d.page_content}"
                       for d in results)


if __name__ == "__main__":
    print(search_documents.invoke({"query": input("Question : ")}))