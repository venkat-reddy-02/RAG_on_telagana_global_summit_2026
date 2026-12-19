import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# ---------------------------------------------------------
# 1. Page Config & Environment
# ---------------------------------------------------------
load_dotenv()

st.set_page_config(
    page_title="Global Invest Telangana 2026 • AI Advisor",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

QDRANT_DB_PATH = r"./telangana_qdrant_db"
COLLECTION_NAME = "telangana_invest_2026"
DENSE_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"

# ---------------------------------------------------------
# 2. Custom Modern Glassmorphic CSS
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    /* Global dark canvas */
    .stApp {
        background: radial-gradient(circle at 12% 10%, rgba(16, 185, 129, 0.08), transparent 35%),
                    radial-gradient(circle at 88% 15%, rgba(245, 158, 11, 0.07), transparent 35%),
                    linear-gradient(180deg, #070b12 0%, #0b1120 100%);
        color: #e2e8f0;
        font-family: 'Inter', sans-serif;
    }

    /* Hide default Streamlit chrome */
    #MainMenu, footer, header { visibility: hidden; }

    /* Sidebar glass surface */
    section[data-testid="stSidebar"] {
        background: rgba(11, 17, 32, 0.85);
        border-right: 1px solid rgba(148, 163, 184, 0.12);
        backdrop-filter: blur(12px);
    }

    /* Hero banner */
    .hero-card {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.9), rgba(17, 24, 39, 0.65));
        border: 1px solid rgba(16, 185, 129, 0.25);
        border-radius: 20px;
        padding: 2rem 2.2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
    }
    .hero-eyebrow {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #34d399;
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(52, 211, 153, 0.3);
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        margin-bottom: 0.9rem;
    }
    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.35rem;
        font-weight: 700;
        line-height: 1.15;
        margin: 0;
        background: linear-gradient(90deg, #f8fafc 0%, #34d399 55%, #fbbf24 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.98rem;
        margin-top: 0.6rem;
        margin-bottom: 0;
        max-width: 680px;
    }

    /* Quick-prompt buttons */
    .stButton > button {
        background: rgba(30, 41, 59, 0.55);
        color: #e2e8f0;
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 0.55rem 0.95rem;
        font-size: 0.85rem;
        font-weight: 500;
        transition: all 0.2s ease;
        width: 100%;
        text-align: left;
    }
    .stButton > button:hover {
        background: rgba(16, 185, 129, 0.14);
        border-color: rgba(52, 211, 153, 0.55);
        color: #ffffff;
        transform: translateY(-1px);
    }

    /* Chat message cards */
    div[data-testid="stChatMessage"] {
        background: rgba(15, 23, 42, 0.62);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 16px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.85rem;
        backdrop-filter: blur(8px);
    }

    /* Citation pills */
    .cite-pill {
        display: inline-block;
        background: rgba(245, 158, 11, 0.14);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.35);
        border-radius: 999px;
        padding: 0.1rem 0.55rem;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 0.35rem;
        margin-top: 0.35rem;
    }

    /* Status metric card in sidebar */
    .stat-box {
        background: rgba(30, 41, 59, 0.45);
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
    }
    .stat-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748b;
        margin-bottom: 0.2rem;
    }
    .stat-value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.15rem;
        font-weight: 600;
        color: #f8fafc;
    }

    /* Source snippet card inside expander */
    .source-card {
        background: rgba(7, 11, 18, 0.65);
        border-left: 3px solid #10b981;
        border-radius: 8px;
        padding: 0.75rem 0.95rem;
        margin-bottom: 0.65rem;
        font-size: 0.86rem;
        color: #cbd5e1;
        line-height: 1.5;
    }
    .source-header {
        font-weight: 600;
        color: #34d399;
        font-size: 0.78rem;
        margin-bottom: 0.3rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Chat input styling */
    div[data-testid="stChatInput"] textarea {
        background: rgba(15, 23, 42, 0.9) !important;
        border: 1px solid rgba(52, 211, 153, 0.35) !important;
        border-radius: 14px !important;
        color: #f8fafc !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# 3. Cached Qdrant Client & Hybrid Search
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Connecting to local vector database...")
def load_qdrant():
    if not Path(QDRANT_DB_PATH).exists():
        return None, 0
    client = QdrantClient(path=QDRANT_DB_PATH)
    if not client.collection_exists(COLLECTION_NAME):
        return None, 0
    info = client.get_collection(COLLECTION_NAME)
    return client, info.points_count


def hybrid_search(client: QdrantClient, query: str, top_k: int = 5):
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
        limit=top_k * 2,
    )

    seen = set()
    unique_hits = []
    for point in results.points:
        text = point.payload.get("text", "").strip()
        key = text[:120]
        if key in seen or not text:
            continue
        seen.add(key)
        unique_hits.append(point)
        if len(unique_hits) == top_k:
            break
    return unique_hits


def generate_answer(question: str, hits, model_name: str, temperature: float):
    context_blocks = []
    for hit in hits:
        page = hit.payload.get("page", "?")
        text = hit.payload.get("text", "")
        context_blocks.append(f"[Page {page}]\n{text}")
    context_str = "\n\n---\n\n".join(context_blocks)

    llm = ChatGroq(
        model=model_name,
        temperature=temperature,
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert investment advisor for the Global Invest Telangana 2026 document. "
                "Answer clearly, concisely, and strictly using the provided context. "
                "Use clean Markdown formatting (bullet points, bold key figures). "
                "Always cite page numbers in brackets like [Page 12]. "
                "If the answer is not in the context, state clearly that it is not mentioned in the document.",
            ),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )

    chain = prompt | llm
    return chain.invoke({"context": context_str, "question": question}).content


# ---------------------------------------------------------
# 4. Sidebar Controls & System Status
# ---------------------------------------------------------
client, total_chunks = load_qdrant()

with st.sidebar:
    st.markdown("### ◆ Control Panel")
    status_text = "Online • Hybrid RRF" if client else "Not Found"
    st.markdown(
        f"""
        <div class="stat-box">
            <div class="stat-label">Vector Index Status</div>
            <div class="stat-value">{status_text}</div>
        </div>
        <div class="stat-box">
            <div class="stat-label">Indexed Chunks</div>
            <div class="stat-value">{total_chunks:,}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("**Retrieval & LLM Settings**")
    model_name = st.selectbox(
        "Groq Model",
        ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"],
        index=0,
    )
    top_k = st.slider("Retrieved Chunks (Top-K)", min_value=2, max_value=10, value=5)
    temperature = st.slider("Creativity (Temperature)", 0.0, 0.7, 0.1, 0.05)

    st.divider()
    if st.button("↺ Clear Conversation"):
        st.session_state.messages = []
        st.rerun()

    st.caption("Dense: BAAI/bge-small-en-v1.5  \nSparse: Qdrant/bm25")


# ---------------------------------------------------------
# 5. Hero Header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-eyebrow">● Hybrid RAG Intelligence</div>
        <h1 class="hero-title">Global Invest Telangana 2026</h1>
        <p class="hero-subtitle">
            Ask anything about policies, incentives, focus sectors, infrastructure, and investment opportunities—grounded with exact page citations from your indexed document.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Guardrails if DB or API key is missing
if not client:
    st.error("Qdrant index not found at `./telangana_qdrant_db`. Run `python index.py` first.")
    st.stop()

if not os.getenv("GROQ_API_KEY"):
    st.error("`GROQ_API_KEY` is missing. Add it to your `.env` file and restart.")
    st.stop()


# ---------------------------------------------------------
# 6. Chat State & Quick-Start Prompts
# ---------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

selected_prompt = None
if not st.session_state.messages:
    st.markdown("##### Suggested questions")
    cols = st.columns(3)
    starters = [
        "What are the top focus sectors highlighted for 2026?",
        "Summarize the key investment incentives and subsidies.",
        "What infrastructure or industrial parks are mentioned?",
    ]
    for col, prompt_text in zip(cols, starters):
        with col:
            if st.button(prompt_text):
                selected_prompt = prompt_text


# ---------------------------------------------------------
# 7. Render Conversation History
# ---------------------------------------------------------
for msg in st.session_state.messages:
    avatar = ":material/smart_toy:" if msg["role"] == "assistant" else ":material/person:"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("pages"):
            pills_html = "".join(
                f'<span class="cite-pill">Page {p}</span>' for p in msg["pages"]
            )
            st.markdown(pills_html, unsafe_allow_html=True)
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("View retrieved source excerpts"):
                for s in msg["sources"]:
                    safe_text = s["text"].replace("<", "&lt;").replace(">", "&gt;")
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <div class="source-header">Page {s['page']} • Score {s['score']:.3f}</div>
                            {safe_text}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )


# ---------------------------------------------------------
# 8. Handle User Input
# ---------------------------------------------------------
user_query = st.chat_input("Ask about Global Invest Telangana 2026...")
active_query = user_query or selected_prompt

if active_query:
    st.session_state.messages.append({"role": "user", "content": active_query})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(active_query)

    with st.chat_message("assistant", avatar=":material/smart_toy:"):
        with st.spinner("Searching document and synthesizing answer..."):
            hits = hybrid_search(client, active_query, top_k=top_k)

            if not hits:
                answer = "No relevant sections were found in the indexed document for that query."
                pages = []
                sources = []
            else:
                answer = generate_answer(active_query, hits, model_name, temperature)
                pages = sorted(
                    {
                        h.payload.get("page")
                        for h in hits
                        if isinstance(h.payload.get("page"), int)
                    }
                )
                sources = [
                    {
                        "page": h.payload.get("page", "?"),
                        "score": h.score if h.score is not None else 0.0,
                        "text": h.payload.get("text", ""),
                    }
                    for h in hits
                ]

        st.markdown(answer)
        if pages:
            pills_html = "".join(
                f'<span class="cite-pill">Page {p}</span>' for p in pages
            )
            st.markdown(pills_html, unsafe_allow_html=True)
        if sources:
            with st.expander("View retrieved source excerpts"):
                for s in sources:
                    safe_text = s["text"].replace("<", "&lt;").replace(">", "&gt;")
                    st.markdown(
                        f"""
                        <div class="source-card">
                            <div class="source-header">Page {s['page']} • Score {s['score']:.3f}</div>
                            {safe_text}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "pages": pages,
            "sources": sources,
        }
    )