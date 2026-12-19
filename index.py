import re
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

# ---------------------------------------------------------
# 1. Configure paths & collection
# ---------------------------------------------------------
MD_PATH = Path(r"C:\Users\R.VENKAT\Desktop\Python codes\Global_Invest_Telangana\Invest_Telangana_Global_Summit.md")
QDRANT_DB_PATH = r"./telangana_qdrant_db"
COLLECTION_NAME = "telangana_invest_2026"

DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"


def load_and_chunk_markdown(md_path: Path):
    """Split Markdown by '## Page X' sections, then chunk each page."""
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown file not found at: {md_path}")

    text = md_path.read_text(encoding="utf-8")

    # Split on the page headers created by ingest.py
    page_blocks = re.split(r"(?=^## Page \d+)", text, flags=re.MULTILINE)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for block in page_blocks:
        block = block.strip()
        if not block or not block.startswith("## Page "):
            continue

        # Extract page number
        match = re.match(r"^## Page (\d+)\s*\n", block)
        page_num = int(match.group(1)) if match else None
        content = block[match.end():].strip() if match else block

        # Strip trailing horizontal rule
        content = re.sub(r"\n*---\s*$", "", content).strip()
        if len(content) < 50:  # Skip near-empty pages/stubs
            continue

        for sub_chunk in splitter.split_text(content):
            chunks.append(
                {
                    "text": sub_chunk,
                    "page": page_num,
                    "source": md_path.name,
                }
            )

    return chunks


def build_index():
    print(f"Loading and chunking: {MD_PATH}")
    chunks = load_and_chunk_markdown(MD_PATH)
    print(f"Created {len(chunks)} chunks.")

    # Initialize local persistent Qdrant client
    client = QdrantClient(path=QDRANT_DB_PATH)

    # Recreate collection cleanly if re-indexing
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    print(f"Setting up hybrid Qdrant collection '{COLLECTION_NAME}'...")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(
                size=384,  # Dimension for BAAI/bge-small-en-v1.5
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF
            )
        },
    )

    # Prepare points using FastEmbed models built into qdrant-client[fastembed]
    points = [
        models.PointStruct(
            id=idx,
            vector={
                "dense": models.Document(text=c["text"], model=DENSE_MODEL),
                "bm25": models.Document(text=c["text"], model=SPARSE_MODEL),
            },
            payload={
                "text": c["text"],
                "page": c["page"],
                "source": c["source"],
            },
        )
        for idx, c in enumerate(chunks, start=1)
    ]

    print("Embedding and uploading points (first run downloads models)...")
    batch_size = 64
    for i in range(0, len(points), batch_size):
        batch = points[i : i + batch_size]
        client.upsert(collection_name=COLLECTION_NAME, points=batch)
        print(f"  Indexed {min(i + batch_size, len(points))}/{len(points)}")

    print(f"Done! Vector database saved to: {Path(QDRANT_DB_PATH).resolve()}")


if __name__ == "__main__":
    build_index()