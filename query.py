import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# Load GROQ_API_KEY from .env
load_dotenv()

# ---------------------------------------------------------
# 1. Configuration (must match index.py)
# ---------------------------------------------------------
QDRANT_DB_PATH = r"./telangana_qdrant_db"
COLLECTION_NAME = "telangana_invest_2026"

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"

GROQ_MODEL = "openai/gpt-oss-120b"


def get_retriever():
    client = QdrantClient(path=QDRANT_DB_PATH)
    if not client.collection_exists(COLLECTION_NAME):
        raise ValueError(
            f"Collection '{COLLECTION_NAME}' not found. Run index.py first."
        )
    return client


def hybrid_search(client: QdrantClient, query: str, top_k: int = 5):
    """Run Dense + BM25 hybrid search using Reciprocal Rank Fusion (RRF)."""
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(
                query=models.Document(text=query, model=DENSE_MODEL),
                using="dense",
                limit=top_k * 2,
            ),
            models.Prefetch(
                query=models.Document(text=query, model=SPARSE_MODEL),
                using="bm25",
                limit=top_k * 2,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k * 2,  # Fetch extra so deduplication still leaves top_k
    )

    # Deduplicate overlapping/identical text chunks
    seen = set()
    unique_hits = []
    for point in results.points:
        text = point.payload.get("text", "").strip()
        key = text[:120]  # Fingerprint by opening characters
        if key in seen or not text:
            continue
        seen.add(key)
        unique_hits.append(point)
        if len(unique_hits) == top_k:
            break

    return unique_hits


def build_chain():
    llm = ChatGroq(
        model=GROQ_MODEL,
        temperature=0.1,
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert assistant for the Global Invest Telangana 2026 document. "
                "Answer the user's question strictly using the provided context. "
                "Always cite the page number(s) in brackets like [Page 12]. "
                "If the answer is not in the context, say clearly that it is not mentioned in the document.",
            ),
            (
                "human",
                "Context:\n{context}\n\nQuestion: {question}",
            ),
        ]
    )

    return prompt | llm


def main():
    if not os.getenv("GROQ_API_KEY"):
        raise EnvironmentError("GROQ_API_KEY is missing from your .env file.")

    client = get_retriever()
    chain = build_chain()

    print("\nGlobal Invest Telangana 2026 RAG is ready! (Type 'exit' to quit)\n")

    while True:
        question = input("Ask a question: ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        hits = hybrid_search(client, question, top_k=5)

        if not hits:
            print("\nNo relevant sections found in the document.\n")
            continue

        context_blocks = []
        pages_used = []
        for hit in hits:
            page = hit.payload.get("page", "?")
            text = hit.payload.get("text", "")
            pages_used.append(page)
            context_blocks.append(f"[Page {page}]\n{text}")

        context_str = "\n\n---\n\n".join(context_blocks)

        print("\nThinking...\n")
        response = chain.invoke({"context": context_str, "question": question})
        print(response.content)
        print(f"\nSources retrieved: Pages {sorted(set(p for p in pages_used if isinstance(p, int)))}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()