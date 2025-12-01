import logging
import streamlit as st
from typing import Dict
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_ollama import ChatOllama
from langchain_community.retrievers import BM25Retriever
import subprocess

# -----------------------------
# Logging
# -----------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DB_DIR = "vectorstore"

# -----------------------------
# Get Windows host IP for WSL2
# -----------------------------
def get_windows_host_ip():
    """Get Windows host IP when running in WSL2"""
    try:
        # Get default gateway IP (Windows host)
        result = subprocess.run(
            ['ip', 'route', 'show'],
            capture_output=True,
            text=True
        )
        for line in result.stdout.split('\n'):
            if 'default' in line:
                ip = line.split()[2]
                logger.info(f"🌐 Detected Windows host IP: {ip}")
                return ip
    except Exception as e:
        logger.warning(f"Could not detect Windows IP: {e}")
    return "localhost"

# Get the appropriate Ollama host
WINDOWS_HOST = get_windows_host_ip()
OLLAMA_HOST = f"http://{WINDOWS_HOST}:11434"

# -----------------------------
# RAG Engine
# -----------------------------
class RAGEngine:
    def __init__(self):
        logger.info("🔧 Initializing embeddings...")
        self.embedding_function = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-large",
            model_kwargs={"device": "cuda"},
            encode_kwargs={"normalize_embeddings": True},
        )

        logger.info("📚 Loading vectorstore...")
        self.vectorstore = Chroma(
            persist_directory=DB_DIR,
            embedding_function=self.embedding_function
        )

        logger.info("🔄 Setting up hybrid search...")
        try:
            all_docs = self.vectorstore.get()["documents"]
            all_metadatas = self.vectorstore.get()["metadatas"]
            self.documents = [Document(page_content=d, metadata=m) for d, m in zip(all_docs, all_metadatas)]

            if self.documents:
                texts = [d.page_content for d in self.documents]
                self.bm25_retriever = BM25Retriever.from_texts(texts, k=8)

                self.chroma_retriever = self.vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={"k": 8, "fetch_k": 24}
                )

                self.ensemble_retriever = [self.bm25_retriever, self.chroma_retriever]
                logger.info(f"✅ Hybrid search ready with {len(self.documents)} documents")
            else:
                logger.warning("⚠️ No documents found for BM25")
                self.ensemble_retriever = None
        except Exception as e:
            logger.error(f"Error initializing BM25: {e}")
            self.ensemble_retriever = None

        logger.info(f"🤖 Configuring LLM (Qwen 2.5 14B) at {OLLAMA_HOST}...")
        self.llm = ChatOllama(
            model="mistral-small:24b",
            temperature=0.1,
            num_ctx=4096,
            base_url=OLLAMA_HOST,
        )
        logger.info("✅ RAG Engine ready!")

    def query(self, question: str, top_k: int = 6) -> Dict:
        try:
            if self.ensemble_retriever:
                # Set k dynamically
                self.bm25_retriever.k = top_k
                
                # BM25 retrieval
                bm25_docs = self.bm25_retriever.invoke(question)
                
                # Chroma retrieval
                vec_docs = self.chroma_retriever.invoke(question)
                
                # Merge & deduplicate
                doc_map = {doc.page_content: doc for doc in bm25_docs + vec_docs}
                docs = list(doc_map.values())[:top_k]
            else:
                docs = self.vectorstore.similarity_search(question, k=top_k)

            context_parts = [
                f"Source: {doc.metadata.get('source')}, Page: {doc.metadata.get('page')}\n{doc.page_content}"
                for doc in docs
            ]
            context_str = "\n\n---\n\n".join(context_parts)
            sources = [f"{doc.metadata.get('source')} (p.{doc.metadata.get('page')})" for doc in docs]

            SYSTEM_PROMPT = f"""Tu es un assistant technique expert des procédés Prayon.
⚠️ RÈGLES STRICTES:
1. Base ta réponse UNIQUEMENT sur le CONTEXTE DOCUMENTAIRE ci-dessous
2. Identifie les TERMES EXACTS de la question
3. Réponds DIRECTEMENT et CONCISEMENT
4. Cite les sources pour chaque info

CONTEXTE DOCUMENTAIRE:
{context_str}

QUESTION: {question}
RÉPONSE:
"""
            response = self.llm.invoke(SYSTEM_PROMPT)
            return {"answer": response.content, "sources": list(set(sources)), "context": context_str, "confidence": 1.0}

        except Exception as e:
            logger.error(f"Error during retrieval/LLM: {e}")
            return {"answer": "Erreur lors de la recherche ou génération.", "sources": [], "context": "", "confidence": 0.0}

    def compare_topics(self, topic_a: str, topic_b: str) -> str:
        docs_a = self.vectorstore.similarity_search(topic_a, k=3)
        docs_b = self.vectorstore.similarity_search(topic_b, k=3)
        context_a = "\n".join([d.page_content for d in docs_a])
        context_b = "\n".join([d.page_content for d in docs_b])

        PROMPT = f"""Tu es un expert technique. Compare les deux sujets suivants.
SUJET A: {topic_a}
CONTEXTE A:
{context_a}
SUJET B: {topic_b}
CONTEXTE B:
{context_b}
Tâche: Produis un tableau comparatif ou liste structurée. Réponse en Français.
"""
        response = self.llm.invoke(PROMPT)
        return response.content

    def extract_parameters(self, process_name: str) -> str:
        docs = self.vectorstore.similarity_search(process_name, k=5)
        context = "\n".join([d.page_content for d in docs])

        PROMPT = f"""Tu es un expert technique. Extrais les paramètres opératoires clés pour le procédé {process_name}.
CONTEXTE:
{context}
Liste les paramètres techniques trouvés avec leurs valeurs et unités. Réponse en Français.
"""
        response = self.llm.invoke(PROMPT)
        return response.content


# -----------------------------
# Streamlit App
# -----------------------------
def main():
    st.set_page_config(
        page_title="RAG Agent - Prayon Technical Assistant",
        page_icon="🔍",
        layout="wide"
    )

    st.title("🔍 RAG Agent - Prayon Technical Assistant")
    st.markdown("*Ask technical questions about Prayon processes and documentation*")

    # Initialize RAG engine
    if "rag_engine" not in st.session_state:
        with st.spinner("🔧 Initializing RAG Engine..."):
            try:
                st.session_state.rag_engine = RAGEngine()
                st.success("✅ RAG Engine ready!")
            except Exception as e:
                st.error(f"❌ Error initializing RAG Engine: {e}")
                st.stop()

    rag = st.session_state.rag_engine

    # Main query
    st.header("💬 Ask a Question")
    question = st.chat_input("Votre question technique...")
    top_k = st.slider("Number of sources:", min_value=3, max_value=10, value=6)

    if question:
        with st.spinner("🔎 Searching..."):
            result = rag.query(question, top_k=top_k)

        st.subheader("📝 Answer")
        st.write(result["answer"])

        st.subheader("📚 Sources")
        if result["sources"]:
            for i, src in enumerate(result["sources"], 1):
                st.markdown(f"{i}. `{src}`")
        else:
            st.info("No sources found")

        with st.expander("📄 View Context"):
            st.text(result["context"])

    # Sidebar features
    st.sidebar.header("🛠️ Advanced Features")
    feature = st.sidebar.radio("Select Feature:", ["None", "Compare Topics", "Extract Parameters"])

    if feature == "Compare Topics":
        st.sidebar.subheader("🔄 Compare Topics")
        topic_a = st.sidebar.text_input("Topic A:")
        topic_b = st.sidebar.text_input("Topic B:")

        if st.sidebar.button("Compare"):
            if topic_a and topic_b:
                with st.spinner("Comparing topics..."):
                    comparison = rag.compare_topics(topic_a, topic_b)
                st.subheader(f"Comparison: {topic_a} vs {topic_b}")
                st.write(comparison)
            else:
                st.sidebar.warning("Please enter both topics")

    elif feature == "Extract Parameters":
        st.sidebar.subheader("⚙️ Extract Parameters")
        process_name = st.sidebar.text_input("Process Name:")

        if st.sidebar.button("Extract"):
            if process_name:
                with st.spinner("Extracting parameters..."):
                    params = rag.extract_parameters(process_name)
                st.subheader(f"Parameters for: {process_name}")
                st.write(params)
            else:
                st.sidebar.warning("Please enter a process name")

    st.sidebar.markdown("---")
    st.sidebar.info("💡 Tip: Use specific technical terms for better results")


if __name__ == "__main__":
    main()