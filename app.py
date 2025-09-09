# --- SQLite shim MUST be first (before importing chromadb) ---
import sys
try:
    import pysqlite3  # provided by pysqlite3-binary
    sys.modules["sqlite3"] = pysqlite3
    sys.modules["sqlite3.dbapi2"] = pysqlite3.dbapi2
except Exception:
    # Locally, if your system sqlite3 is already >=3.35, this is fine
    pass
import os
import glob
import streamlit as st
from openai import OpenAI
import chromadb
# PDF extraction
import fitz  # PyMuPDF
import pdfplumber
from dotenv import load_dotenv   # 👈 add this
# Load env file
load_dotenv()

# =========================
# CONFIG
# =========================
PDF_FOLDER = "rag"           # your PDFs live here
CHROMA_PATH = "chroma_db"    # local vector store folder
EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"

# =========================
# INIT
# =========================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=OPENAI_API_KEY)
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection("personal_docs")

# minimal state (no history)
if "sample_questions" not in st.session_state:
    st.session_state.sample_questions = None
if "top_k" not in st.session_state:
    st.session_state.top_k = 10
if "temperature" not in st.session_state:
    st.session_state.temperature = 0.2
if "last_query" not in st.session_state:
    st.session_state.last_query = None
if "last_answer" not in st.session_state:
    st.session_state.last_answer = None
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

def _safe_rerun():
    # streamlit >=1.27
    if hasattr(st, "rerun"):
        st.rerun()
    else:
        # older versions
        st.experimental_rerun()

# =========================
# PAGE SETUP + THEME
# =========================
st.set_page_config(page_title="Interactive Resume Chatbot", page_icon="💼", layout="wide")
st.markdown(
    """
    <style>
      .title { font-size:42px !important; font-weight:700; color:#C2185B; text-align:center; margin-bottom:-10px; }
      .subtitle { font-size:18px !important; color:#C2185B; text-align:center; }
      .bubble { padding:14px 16px; border-radius:14px; margin:8px 0; max-width:900px; line-height:1.5; }
      .bubble-user { background:#F2F3F4; color:#2C3E50; border:1px solid #E5E7E9; }
      .bubble-bot { background:#C2185B; color:white; border:1px solid #AD1457; }
      .note { font-size:12px; opacity:.85; margin-top:6px; }
    </style>
    <div class="title">Ask Me Anything</div>
    <div class="subtitle">An interactive resume chatbot for <b>Sahana Dhar</b></div>
    """,
    unsafe_allow_html=True
)

# =========================
# PDF LOADER + CHUNKING
# =========================
def extract_text(file_path: str) -> str:
    text = ""
    try:
        with fitz.open(file_path) as doc:
            for page in doc:
                text += page.get_text("text") or ""
    except Exception:
        pass
    if not text.strip():
        try:
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    text += page.extract_text() or ""
        except Exception:
            pass
    return text

def load_pdfs(folder=PDF_FOLDER):
    items = []
    for file in glob.glob("*.pdf"):
        items.append({"file": file, "text": extract_text(file)})
    return items

def chunk_text(text, chunk_size=800, overlap=120):
    chunks, start = [], 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def rebuild_vector_store(show_preview=True):
    try:
        collection.delete(where={})
    except Exception:
        pass
    docs = load_pdfs(PDF_FOLDER)
    if show_preview:
        with st.expander("🔍 Preview extracted text from PDFs"):
            for d in docs:
                st.subheader(d["file"])
                st.text_area("Extracted text", d["text"][:2000], height=200)

    ids, docs_texts, embs, metas = [], [], [], []
    for d in docs:
        chunks = chunk_text(d["text"])
        for ci, c in enumerate(chunks):
            if not c.strip():
                continue
            e = client.embeddings.create(model=EMBED_MODEL, input=c).data[0].embedding
            ids.append(f"{d['file']}::chunk_{ci}")
            docs_texts.append(c)
            embs.append(e)
            metas.append({"source": d["file"], "chunk_index": ci})
    if ids:
        collection.add(ids=ids, documents=docs_texts, embeddings=embs, metadatas=metas)
    return len(ids)

# ingest on first run
if collection.count() == 0:
    st.info("📚 First run: embedding your PDFs…")
    total = rebuild_vector_store(show_preview=True)
    st.success(f"✅ Stored {total} chunks in ChromaDB")

# =========================
# RETRIEVAL + ANSWERING
# =========================
def retrieve(query, k):
    q_emb = client.embeddings.create(model=EMBED_MODEL, input=query).data[0].embedding
    results = collection.query(query_embeddings=[q_emb], n_results=k)
    docs = results["documents"][0] if results and results.get("documents") else []
    metas = results["metadatas"][0] if results and results.get("metadatas") else []
    ctx = "\n\n".join(docs)
    sources = []
    for i, (d, m) in enumerate(zip(docs, metas)):
        sources.append({
            "source": m.get("source", "unknown.pdf"),
            "chunk_index": m.get("chunk_index", i),
            "snippet": d[:600] + ("…" if len(d) > 600 else "")
        })
    return ctx, sources

def answer_query(query):
    context, sources = retrieve(query, st.session_state.top_k)
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=st.session_state.temperature,
        messages=[
            {"role": "system", "content": "Answer to the best of your ability using the provided context. You are talking to a recruiter, so be professional."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
        ]
    ).choices[0].message.content
    return resp, sources, len(context)

# =========================
# SAMPLE QUESTIONS (robust)
# =========================
def generate_sample_questions():
    """
    Generate high-level sample questions, then KEEP ONLY questions that
    have decent retrieval coverage from your vector store.
    """
    import re

    DEFAULT_QS = [
        "What are your strongest technical skills?",
        "Tell me about a project you led and its impact.",
        "Which tools and frameworks are you most comfortable with?",
        "What industries have you worked in?",
        "How does your experience align with this role?",
        "What accomplishments are you most proud of?",
        "How do you approach problem solving and ambiguity?",
        "What types of teams or environments do you thrive in?",
    ]

    # small context slice
    examples = []
    res = collection.get(limit=6)
    if res and res.get("documents"):
        for d in res["documents"]:
            examples.append(d[:250])
            if len(examples) >= 6:
                break
    context = "\n\n---\n\n".join(examples) if examples else "Candidate resume, projects, and experience."

    sys_msg = (
        "You generate sample recruiter-friendly questions for a candidate.\n"
        "- Keep questions LOW-LEVEL and generally answerable from a typical resume.\n"
        "- Avoid exact dates, years, salaries, counts, or proprietary names unless explicitly in context.\n"
        "- Prefer short, general questions (max ~100 characters)."
    )
    user_msg = (
        f"Context:\n{context}\n\n"
        "Generate 10 short, broader questions a recruiter might ask. Ask what projects, what jobs, what roles, etc. "
        "Return as a simple bullet list (no numbering)."
    )

    # Ask LLM for candidates
    try:
        out = client.chat.completions.create(
            model=CHAT_MODEL, temperature=0.1,
            messages=[{"role": "system", "content": sys_msg},
                      {"role": "user", "content": user_msg}]
        )
        text = out.choices[0].message.content or ""
        candidates = [q.strip().lstrip("•-–— ").strip() for q in text.splitlines() if q.strip()]
    except Exception:
        candidates = []

    # Filter out overly specific questions
    def too_specific(q: str) -> bool:
        ql = q.lower()
        bad = ["when", "what year", "which year", "how many", "exact", "salary",
               "compensation", "pay", "visa", "citizenship", "clearance",
               "budget", "revenue", "kpi", "metric", "dollar"]
        if any(b in ql for b in bad): return True
        if re.search(r"\d", q): return True
        if len(q) > 120 or len(q) < 8: return True
        return False

    candidates = [q for q in candidates if not too_specific(q)]

    # ✅ Retrieval coverage filter: keep questions with enough context returned
    def coverage_score(q: str) -> int:
        ctx, _ = retrieve(q, k=5)
        return len(ctx)

    scored = sorted([(q, coverage_score(q)) for q in candidates], key=lambda x: x[1], reverse=True)
    kept = [q for q, score in scored if score >= 400]  # require ~400+ characters of context

    # Top up to 5 with defaults that also pass coverage
    for dq in DEFAULT_QS:
        if len(kept) >= 5:
            break
        if dq not in kept and coverage_score(dq) >= 300:
            kept.append(dq)

    # If still short, just fill from defaults (last resort)
    for dq in DEFAULT_QS:
        if len(kept) >= 5:
            break
        if dq not in kept:
            kept.append(dq)

    return kept[:3]

if st.session_state.sample_questions is None:
    st.session_state.sample_questions = generate_sample_questions()

# =========================
# TABS
# =========================
from collections import defaultdict

def fetch_all_chunks(batch_size=200):
    """Pull all ids/docs/metas from Chroma with pagination."""
    all_ids, all_docs, all_metas = [], [], []
    offset = 0
    while True:
        data = collection.get(
            include=["documents", "metadatas"], 
            limit=batch_size,
            offset=offset
        )
        ids = data.get("ids") or []            # Chroma returns ids regardless of include
        if not ids:
            break
        all_ids.extend(ids)
        all_docs.extend(data.get("documents") or [])
        all_metas.extend(data.get("metadatas") or [])
        if len(ids) < batch_size:
            break
        offset += batch_size
    return all_ids, all_docs, all_metas

def group_by_source(ids, docs, metas):
    groups = defaultdict(list)
    for i, (id_, doc, meta) in enumerate(zip(ids, docs, metas)):
        src = (meta or {}).get("source", "unknown.pdf")
        ci = (meta or {}).get("chunk_index", i)
        groups[src].append({"id": id_, "chunk_index": ci, "text": doc})
    # sort chunks within each source by chunk_index
    for src in groups:
        groups[src].sort(key=lambda x: (x["chunk_index"] if x["chunk_index"] is not None else 0))
    return groups

tab_chat, tab_sources, tab_settings = st.tabs(["💬 Chat", "📚 Sources", "⚙️ Settings"])

# -------------------------
# SETTINGS TAB
# -------------------------
with tab_settings:
    st.subheader("Assistant settings")
    st.session_state.temperature = st.slider("Creativity (temperature)", 0.0, 1.5, st.session_state.temperature, 0.1)
    st.session_state.top_k = st.slider("Retrieved Chunks (k)", 3, 20, st.session_state.top_k, 1)

    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 Regenerate sample questions"):
            st.session_state.sample_questions = generate_sample_questions()
            st.success("Sample questions refreshed.")
            _safe_rerun()
    with c2:
        if st.button("🧹 Rebuild vector store from PDFs"):
            total = rebuild_vector_store(show_preview=True)
            st.success(f"Rebuilt store with {total} chunks.")
            # new store → new samples
            st.session_state.sample_questions = generate_sample_questions()
            _safe_rerun()

    st.markdown("---")
    st.caption(f"📂 PDFs folder: `{PDF_FOLDER}`")
    st.caption(f"🔎 Vector store: ChromaDB at `{CHROMA_PATH}`")
    st.caption(f"🧠 Models: embed={EMBED_MODEL}, chat={CHAT_MODEL}")

# -------------------------
# SOURCES TAB
# -------------------------
with tab_sources:
    st.subheader("Indexed documents & chunks")

    with st.spinner("Loading sources…"):
        ids_all, docs_all, metas_all = fetch_all_chunks(batch_size=300)
        total_chunks = len(ids_all)
        groups = group_by_source(ids_all, docs_all, metas_all)

    # summary header
    st.write(f"Total chunks indexed: **{total_chunks}**  •  Total PDFs: **{len(groups)}**")

    # summary by source (compact)
    with st.expander("📊 Summary by PDF"):
        for src, items in sorted(groups.items(), key=lambda kv: kv[0].lower()):
            st.markdown(f"- **{src}** — {len(items)} chunks")

    st.markdown("---")

    # browse one source at a time
    all_sources = sorted(groups.keys(), key=lambda k: k.lower())
    if not all_sources:
        st.info("No chunks to preview yet.")
    else:
        c1, c2, c3 = st.columns([2,1,1])
        with c1:
            sel_src = st.selectbox("Browse a source (PDF):", all_sources, index=0)
        with c2:
            page_size = st.selectbox("Chunks per page:", [10, 20, 30, 50], index=1)
        total_for_src = len(groups[sel_src])
        max_page = max(1, (total_for_src + page_size - 1) // page_size)
        with c3:
            page = st.number_input("Page", min_value=1, max_value=max_page, value=1, step=1)

        start = (page - 1) * page_size
        end = min(start + page_size, total_for_src)
        st.caption(f"Showing chunks {start+1}–{end} of {total_for_src} from **{sel_src}**")

        for item in groups[sel_src][start:end]:
            title = f"{sel_src} — chunk {item['chunk_index']}"
            with st.expander(title):
                txt = item["text"] or ""
                preview = txt if len(txt) <= 1200 else (txt[:1200] + "…")
                st.write(preview)

# -------------------------
# CHAT TAB (single-turn; no history)
# -------------------------
with tab_chat:
    # sample question chips
    st.markdown("**Try a sample question:**")
    cols = st.columns(5)
    for i, q in enumerate(st.session_state.sample_questions or []):
        if cols[i % 5].button(q, key=f"q_{i}"):
            st.session_state.last_query = q
            ans, srcs, cov = answer_query(q)
            st.session_state.last_answer = ans
            st.session_state.last_sources = srcs

    # free-form input
    user_query = st.chat_input("Ask about Sahana's experience…")
    if user_query:
        st.session_state.last_query = user_query
        ans, srcs, cov = answer_query(user_query)
        st.session_state.last_answer = ans
        st.session_state.last_sources = srcs

    # render ONLY the latest exchange (no history)
    if st.session_state.last_query and st.session_state.last_answer:
        st.markdown(f"<div class='bubble bubble-user'>{st.session_state.last_query}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='bubble bubble-bot'>{st.session_state.last_answer}</div>", unsafe_allow_html=True)
        with st.expander("📖 Sources for this answer"):
            for s in st.session_state.last_sources:
                st.markdown(f"**{s['source']} — chunk {s['chunk_index']}**")
                st.write(s["snippet"])
        st.markdown("<div class='note'>Answers are based only on retrieved context.</div>", unsafe_allow_html=True)
