import streamlit as st
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

st.set_page_config(page_title="Ask My PDF Bot", layout="centered")

st.title("📄 Ask My PDF Bot")
st.markdown("### 💬 Chat with your PDF like ChatGPT")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file is not None:

    with st.spinner("🔄 Reading PDF..."):
        text = ""
        pages_data = []

        pdf = fitz.open(stream=uploaded_file.read(), filetype="pdf")

        for i, page in enumerate(pdf):
            page_text = page.get_text("text")
            if page_text:
                text += page_text
                pages_data.append((page_text, i+1))  # store page number

    st.success("✅ PDF Loaded Successfully")

    # Chunking with page tracking
    chunks = []
    chunk_pages = []

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    for page_text, page_num in pages_data:
        page_chunks = splitter.split_text(page_text)
        chunks.extend(page_chunks)
        chunk_pages.extend([page_num] * len(page_chunks))

    st.write(f"📊 Total chunks: {len(chunks)}")

    # Embeddings
    with st.spinner("🧠 Creating embeddings..."):
        model = SentenceTransformer('all-MiniLM-L6-v2')
        chunk_embeddings = model.encode(chunks)

        dimension = chunk_embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(chunk_embeddings)

    st.success("✅ AI Ready")

    query = st.text_input("Ask a question from the PDF")

    if query:
        with st.spinner("🤖 Thinking..."):
            st.markdown(f"### 🧑‍💻 You: {query}")

            q = query.lower()

            # Special handling
            if "first" in q:
                idx = 0
            elif "second" in q:
                idx = 1 if len(chunks) > 1 else 0
            elif "third" in q:
                idx = 2 if len(chunks) > 2 else 0
            elif "last" in q:
                idx = len(chunks) - 1
            else:
                query_embedding = model.encode([query])
                D, I = index.search(query_embedding, k=3)
                idx = I[0][0]

            answer = chunks[idx]
            page_no = chunk_pages[idx]

            # Clean heading
            heading = answer.strip().split("\n")[0]

        st.markdown(f"""
### 🤖 Bot:
{heading}

📄 **Source: Page {page_no}**
""")