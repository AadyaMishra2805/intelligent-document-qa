import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import re

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="AI Q&A Assistant",
    page_icon="🤖",
    layout="wide"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

html, body, [class*="css"] {
    font-family: Arial, sans-serif;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

.main-title {
    font-size: 52px;
    font-weight: 700;
    margin-bottom: 10px;
}

.subtitle {
    color: #94a3b8;
    font-size: 18px;
    margin-bottom: 35px;
}

.section-title {
    font-size: 32px;
    font-weight: 700;
    margin-bottom: 20px;
}

.answer-card {
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 20px;
    background-color: #111827;
}

.rank-title {
    font-size: 24px;
    font-weight: 700;
    margin-bottom: 10px;
}

.confidence {
    color: #38bdf8;
    font-weight: 600;
    margin-bottom: 15px;
}

.answer-text {
    font-size: 16px;
    line-height: 1.8;
}

textarea {
    font-size: 16px !important;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------

st.markdown(
    '<div class="main-title">🤖 AI-Powered Intelligent Q&A Assistant</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Upload a PDF and ask intelligent questions from the document.</div>',
    unsafe_allow_html=True
)

# ---------------------------------------------------
# LAYOUT
# ---------------------------------------------------

left_col, right_col = st.columns([1, 2])

# ---------------------------------------------------
# LEFT SIDE
# ---------------------------------------------------

with left_col:

    st.markdown(
        '<div class="section-title">Upload File</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose PDF",
        type=["pdf"],
        label_visibility="collapsed"
    )

    query = st.text_area(
        "Ask Question",
        placeholder="Example: What are the attendance rules?",
        height=220
    )

# ---------------------------------------------------
# RIGHT SIDE
# ---------------------------------------------------

with right_col:

    st.markdown(
        '<div class="section-title">Top Ranked Answers</div>',
        unsafe_allow_html=True
    )

    if uploaded_file is not None and query:

        try:

            # ---------------------------------------------------
            # READ PDF
            # ---------------------------------------------------

            reader = PdfReader(uploaded_file)

            text = ""

            for page in reader.pages:

                extracted = page.extract_text()

                if extracted:
                    text += extracted + "\n"

            # ---------------------------------------------------
            # CLEAN TEXT
            # ---------------------------------------------------

            text = text.lower()

            # KEEP NEWLINES
            text = re.sub(r"[ \t]+", " ", text)

            # ---------------------------------------------------
            # CREATE FAQ CHUNKS
            # ---------------------------------------------------

            lines = text.split("\n")

            chunks = []

            current_chunk = ""

            for line in lines:

                line = line.strip()

                if not line:
                    continue

                # NEW QUESTION STARTS
                if line.startswith("q:") and current_chunk:

                    chunks.append(current_chunk.strip())

                    current_chunk = line

                else:
                    current_chunk += " " + line

            # ADD LAST CHUNK
            if current_chunk:
                chunks.append(current_chunk.strip())

            # REMOVE SMALL CHUNKS
            chunks = [
                chunk for chunk in chunks
                if len(chunk) > 20
            ]

            # ---------------------------------------------------
            # EMBEDDINGS
            # ---------------------------------------------------

            with st.spinner("Processing document..."):

                model = SentenceTransformer(
                    "all-MiniLM-L6-v2"
                )

                embeddings = model.encode(chunks)

                embeddings = np.array(
                    embeddings,
                    dtype=np.float32
                )

            # ---------------------------------------------------
            # FAISS INDEX
            # ---------------------------------------------------

            dimension = embeddings.shape[1]

            index = faiss.IndexFlatL2(dimension)

            index.add(embeddings)

            # ---------------------------------------------------
            # QUERY SEARCH
            # ---------------------------------------------------

            query_embedding = model.encode([query])

            query_embedding = np.array(
                query_embedding,
                dtype=np.float32
            )

            k = min(3, len(chunks))

            distances, indices = index.search(
                query_embedding,
                k
            )

            results_found = False

            # ---------------------------------------------------
            # DISPLAY RESULTS
            # ---------------------------------------------------

            for rank, idx in enumerate(indices[0]):

                chunk = chunks[idx]

                distance = distances[0][rank]

                confidence = round(
                    (1 / (1 + distance)) * 100,
                    2
                )

                if confidence < 20:
                    continue

                results_found = True

                st.markdown(
                    f"""
                    <div class="answer-card">

                    <div class="rank-title">
                    Rank {rank + 1}
                    </div>

                    <div class="confidence">
                    Confidence Score: {confidence}%
                    </div>

                    <div class="answer-text">
                    {chunk}
                    </div>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # ---------------------------------------------------
            # NO RESULTS
            # ---------------------------------------------------

            if not results_found:

                st.warning(
                    "No relevant answers found."
                )

        except Exception as e:

            st.error(f"Error: {e}")

    else:

        st.info(
            "Upload a PDF and ask a question to begin."
        )