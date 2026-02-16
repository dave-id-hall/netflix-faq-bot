import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
CHROMA_DIR = BASE_DIR / "data" / "chroma"
COLLECTION = "netflix_faq"

def load_txt_files(raw_dir: Path) -> List[Document]:
    docs: List[Document] = []
    for p in sorted(raw_dir.glob("*.txt")):
        text = p.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        docs.append(Document(
            page_content=text,
            metadata={"source": p.name}
        ))
    return docs

def build_vectorstore() -> Chroma:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Missing OPENAI_API_KEY. Copy .env.example to .env and fill it in.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    docs = load_txt_files(RAW_DIR)
    if not docs:
        raise RuntimeError(
            f"No .txt files found in {RAW_DIR}. Add Netflix help articles as .txt first."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    vs = Chroma(
        collection_name=COLLECTION,
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    vs.reset_collection()
    vs.add_documents(chunks)
    return vs

if __name__ == "__main__":
    vs = build_vectorstore()
    print("✅ Ingestion complete.")
    print("Collection:", COLLECTION)
    print("Persist dir:", CHROMA_DIR)
