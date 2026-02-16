from pathlib import Path
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

BASE_DIR = Path(__file__).parent
CHROMA_DIR = BASE_DIR / "data" / "chroma"
COLLECTION = "netflix_faq"

SYSTEM = """You are an FAQ chatbot for Netflix help topics.
Answer ONLY using the provided context.
If the answer is not in the context, say:
"I don't know based on the Netflix FAQ content I have."

Rules:
- Be concise and helpful.
- Include the source filenames you used as: Sources: a.txt, b.txt
"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Question: {question}\n\nContext:\n{context}")
])

def format_docs(docs):
    # also collect sources for transparency
    sources = []
    parts = []
    for d in docs:
        src = (d.metadata or {}).get("source", "unknown")
        sources.append(src)
        parts.append(f"[{src}]\n{d.page_content}")
    context = "\n\n---\n\n".join(parts)
    return context, sorted(set(sources))

def main():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vs = Chroma(
        collection_name=COLLECTION,
        persist_directory=str(CHROMA_DIR),
        embedding_function=embeddings,
    )
    retriever = vs.as_retriever(search_kwargs={"k": 4})

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

    def retrieve_with_sources(q: str):
        docs = retriever.invoke(q)
        context, sources = format_docs(docs)
        return {"question": q, "context": context, "sources": sources}

    chain = (
        RunnablePassthrough.assign(**{"bundle": lambda x: retrieve_with_sources(x["question"])})
        .assign(**{
            "context": lambda x: x["bundle"]["context"],
            "sources": lambda x: x["bundle"]["sources"],
        })
        | PROMPT
        | llm
    )

    print("Netflix FAQ Bot ✅ (type 'exit' to quit)")
    while True:
        q = input("\nYou: ").strip()
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break

        out = chain.invoke({"question": q})
        answer = out.content.strip()        
        bundle = retrieve_with_sources(q)
        srcs = ", ".join(bundle["sources"]) if bundle["sources"] else "none"

        print("\nBot:", answer)
        print("Sources:", srcs)

if __name__ == "__main__":
    main()
