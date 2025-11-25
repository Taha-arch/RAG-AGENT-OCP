import streamlit as st
import time
from rag_engine import RAGEngine

# Page Config
st.set_page_config(
    page_title="Agent RAG Prayon",
    page_icon="⚗️",
    layout="wide"
)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

if "rag_engine" not in st.session_state:
    try:
        st.session_state.rag_engine = RAGEngine()
        st.success("Moteur RAG initialisé avec succès!")
    except Exception as e:
        st.error(f"Erreur d'initialisation du moteur RAG: {e}")

# Sidebar
st.sidebar.title("⚙️ Configuration")
top_k = st.sidebar.slider("Nombre de documents (top_k)", 1, 5, 3)
temperature = st.sidebar.slider("Température (Créativité)", 0.0, 1.0, 0.2)
show_context = st.sidebar.checkbox("Afficher le contexte brut", value=False)

if st.sidebar.button("🗑️ Réinitialiser conversation"):
    st.session_state.messages = []
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### 💡 Questions suggérées")
questions_types = [
    "Quelle est la température optimale du procédé MARK IV?",
    "Quelles sont les principales pertes en P2O5?",
    "Comment fonctionne l'évaporateur à bas niveau?"
]

# Define process_answer function before it's used
def process_answer(question):
    with st.chat_message("assistant"):
        with st.spinner("Analyse des documents en cours..."):
            start_time = time.time()
            
            if "rag_engine" in st.session_state:
                response = st.session_state.rag_engine.query(question, top_k=top_k)
                
                answer = response["answer"]
                sources = response["sources"]
                context = response["context"]
                
                st.markdown(answer)
                
                with st.expander("📄 Sources"):
                    for source in sources:
                        st.markdown(f"- {source}")
                    if show_context:
                        st.markdown("---")
                        st.markdown("**Contexte brut:**")
                        st.text(context)
                
                # Add to history
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": answer,
                    "sources": sources
                })
                
                duration = time.time() - start_time
                st.caption(f"Temps de réponse: {duration:.2f}s")
            else:
                st.error("Le moteur RAG n'est pas disponible.")

def ask_question(q):
    st.session_state.messages.append({"role": "user", "content": q})
    process_answer(q)

for q in questions_types:
    if st.sidebar.button(q):
        ask_question(q)

# Main Interface with Tabs
st.title("🤖 Agent Technique Prayon")

tab1, tab2, tab3 = st.tabs(["💬 Chat", "⚖️ Comparateur", "📊 Extracteur Paramètres"])

with tab1:
    st.markdown("Posez vos questions sur les procédés chimiques.")

    # Display Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message:
                with st.expander("📄 Sources"):
                    for source in message["sources"]:
                        st.markdown(f"- {source}")

    # Input
    if prompt := st.chat_input("Votre question technique..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        process_answer(prompt)

with tab2:
    st.header("Comparateur de Sujets")
    col1, col2 = st.columns(2)
    with col1:
        topic_a = st.text_input("Sujet A (ex: MARK IV)")
    with col2:
        topic_b = st.text_input("Sujet B (ex: MARK V)")
        
    if st.button("Comparer"):
        if topic_a and topic_b:
            with st.spinner("Comparaison en cours..."):
                if "rag_engine" in st.session_state:
                    comparison = st.session_state.rag_engine.compare_topics(topic_a, topic_b)
                    st.markdown(comparison)
                else:
                    st.error("Moteur RAG non initialisé.")
        else:
            st.warning("Veuillez remplir les deux champs.")

with tab3:
    st.header("Extracteur de Paramètres")
    process_name = st.text_input("Nom du procédé (ex: Évaporation)")
    
    if st.button("Extraire"):
        if process_name:
            with st.spinner("Extraction en cours..."):
                if "rag_engine" in st.session_state:
                    params = st.session_state.rag_engine.extract_parameters(process_name)
                    st.markdown(params)
                else:
                    st.error("Moteur RAG non initialisé.")
        else:
            st.warning("Veuillez entrer un nom de procédé.")
