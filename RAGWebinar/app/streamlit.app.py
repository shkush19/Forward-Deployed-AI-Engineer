import os
import sys
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import streamlit as st
from app.pipeline import ingest_document as ingest, ask
from app.vector_store import get_source as get_sources, remove_source, get_chunks

st.set_page_config(page_title="MAXPRIME AI Knowledge Assistant", layout="wide")
st.markdown("""<style>.block-container{max-width:1120px;padding-top:2rem}
.hero{padding:1.3rem;border-radius:14px;background:linear-gradient(120deg,#102a43,#176b87);color:white}
.hero h1{color:white}.hero p{color:#dceaf2}</style>
<div class="hero"><h1>MAXPRIME AI Knowledge Assistant</h1>
<p>Ask questions across your documents using Retrieval-Augmented Generation.</p></div>""",unsafe_allow_html=True)

with st.sidebar:
    st.header("Configuration")
    provider=st.radio("LLM provider",["Ollama (local)","OpenAI-compatible API (cloud)"])
    model=st.text_input("Ollama model",os.getenv("OLLAMA_MODEL","llama3.2:3b"))
    top_k=st.slider("Retrieved chunks (Top-K)",1,8,4)
    st.caption("Hybrid retrieval combines semantic similarity and simple keyword overlap.")

chat,docs,about=st.tabs(["Ask questions", "Manage documents", "About"])
with docs:
    st.subheader("Upload knowledge documents")
    uploads=st.file_uploader("Upload TXT, PDF, or DOCX",type=["txt","pdf","docx"],accept_multiple_files=True)
    if st.button("Process uploaded documents",type="primary",disabled=not uploads):
        bar=st.progress(0)
        for i,f in enumerate(uploads):
            try: st.success(f"{f.name}: indexed {ingest(f.name,f.getvalue())} chunks.")
            except Exception as e: st.error(f"{f.name}: {e}")
            bar.progress((i+1)/len(uploads))
    st.divider()
    st.subheader("Indexed documents")
    for source in get_sources():
        a,b=st.columns([4,1]); a.write(source)
        if b.button("Delete",key="del_"+source):
            remove_source(source); st.rerun()

with chat:
    if "history" not in st.session_state: st.session_state.history=[]
    for m in st.session_state.history:
        with st.chat_message(m["role"]):
            st.markdown(m["text"])
            if m.get("sources"):
                with st.expander("Retrieved sources"):
                    for r in m["sources"]:
                        st.write(f"{r['source']} | hybrid {r['score']:.3f} | semantic {r['semantic_score']:.3f} | keyword {r['keyword_score']:.3f}")
                        st.caption(r["content"][:700])
    q=st.chat_input("Ask a question about your documents...")
    if q:
        st.session_state.history.append({"role":"user","text":q})
        with st.chat_message("user"): st.markdown(q)
        with st.chat_message("assistant"):
            try:
                if not get_chunks(): answer="Upload and process a document first."; results=[]
                else:
                    with st.spinner("Retrieving context and generating answer..."):
                        answer,results=ask(q,provider,top_k,model)
                st.markdown(answer)
                if results:
                    with st.expander("Retrieved sources"):
                        for r in results:
                            st.write(f"{r['source']} | hybrid {r['score']:.3f} | semantic {r['semantic_score']:.3f} | keyword {r['keyword_score']:.3f}")
                            st.caption(r["content"][:700])
                st.session_state.history.append({"role":"assistant","text":answer,"sources":results})
            except Exception as e:
                st.error(f"Generation failed: {e}")
                st.info("Check Ollama/model for local mode, or API secrets for cloud mode.")

with about:
    st.markdown("""
    **Workflow:** Upload -> extract text -> recursive chunking -> embeddings -> SQLite
    -> hybrid retrieval -> LLM answer.

    The keyword component is a simple token-overlap score, not BM25. The hybrid score
    is a ranking signal, not a probability. This is a learning prototype, not a
    production-ready enterprise system.
    """)
	