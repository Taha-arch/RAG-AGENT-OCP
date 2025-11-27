import logging
import time
from typing import List, Dict, Any
import os

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_core.documents import Document

# Configuration Logging
logger = logging.getLogger(__name__)

# Configuration Paths
DB_DIR = "vectorstore"

class RAGEngine:
    def __init__(self):
        self.db_dir = DB_DIR

        logger.info("🔧 Initialisation des embeddings...")
        self.embedding_function = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-large",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        logger.info("📚 Chargement du vectorstore...")
        self.vectorstore = Chroma(
            persist_directory=self.db_dir,
            embedding_function=self.embedding_function
        )
        
        # --- HYBRID SEARCH SETUP ---
        logger.info("🔄 Initialisation de la recherche hybride (BM25 + Vector)...")
        try:
            # 1. Fetch all documents from vectorstore to build BM25 index
            all_docs = self.vectorstore.get()['documents']
            all_metadatas = self.vectorstore.get()['metadatas']
            
            # Reconstruct Document objects
            documents = [
                Document(page_content=content, metadata=meta) 
                for content, meta in zip(all_docs, all_metadatas)
            ]
            
            if documents:
                # 2. Create BM25 Retriever (Keyword Search)
                self.bm25_retriever = BM25Retriever.from_documents(documents)
                self.bm25_retriever.k = 8  # Default top_k
                
                # 3. Create Semantic Retriever (Vector Search)
                self.chroma_retriever = self.vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={"k": 8, "fetch_k": 24}
                )
                
                # 4. Create Ensemble Retriever (Hybrid)
                # Weights: 0.6 for Semantic (more weight), 0.4 for Keywords
                self.ensemble_retriever = EnsembleRetriever(
                    retrievers=[self.bm25_retriever, self.chroma_retriever],
                    weights=[0.4, 0.6]
                )
                logger.info(f"✅ Recherche hybride prête avec {len(documents)} documents")
            else:
                logger.warning("⚠️ Aucun document trouvé dans le vectorstore pour BM25")
                self.ensemble_retriever = None
                
        except Exception as e:
            logger.error(f"Erreur initialisation BM25: {e}")
            self.ensemble_retriever = None

        logger.info("🤖 Configuration du LLM Mistral...")
        # Configuration Mistral via Ollama  
        self.llm = ChatOllama(
            model="mistral-cpu",
            temperature=0.1,      # Low temperature for focused, precise responses
            num_ctx=4096,         # More context for complex analysis
            top_p=0.9,
            repeat_penalty=1.3,   # Higher penalty to reduce redundancy
            base_url="http://localhost:11434",
            timeout=120,          # Longer timeout for detailed responses
            num_predict=600,      # Concise but complete answers
        )
        logger.info("✅ RAG Engine prêt!")
        
    def query(self, question: str, top_k: int = 6) -> Dict[str, Any]:
        """
        Main query method using Hybrid Search.
        """
        logger.info(f"Question reçue: {question}")
        
        try:
            logger.info("🔎 Recherche hybride (BM25 + Vector)...")
            start_time = time.time()
            
            if self.ensemble_retriever:
                # Update k for both retrievers dynamically
                self.bm25_retriever.k = top_k
                self.chroma_retriever.search_kwargs["k"] = top_k
                
                # Perform Hybrid Search
                docs = self.ensemble_retriever.invoke(question)
            else:
                # Fallback to simple vector search if BM25 failed
                logger.warning("⚠️ Fallback sur recherche vectorielle simple")
                docs = self.vectorstore.max_marginal_relevance_search(
                    question, k=top_k, fetch_k=top_k*3
                )
            
            # Add scores (Ensemble doesn't return scores, so we use 0.0)
            docs_with_scores = [(doc, 0.0) for doc in docs]
            
            logger.info(f"✅ Retrieval terminé en {time.time() - start_time:.2f}s - {len(docs)} docs retenus")
        except Exception as e:
            logger.error(f"Erreur retrieval: {e}")
            return {
                "answer": "Erreur lors de la recherche dans la base de connaissances.",
                "sources": [],
                "context": "",
                "confidence": 0.0
            }

        # Filter and Format Context
        relevant_docs = []
        context_parts = []
        sources = []
        total_score = 0.0
        
        for doc, score in docs_with_scores:
            logger.info(f"Doc trouvé: {doc.metadata.get('source')} - Score: {score}")
            
            relevant_docs.append(doc)
            context_parts.append(f"Source: {doc.metadata.get('source')}, Page: {doc.metadata.get('page')}\nContenu:\n{doc.page_content}")
            sources.append(f"{doc.metadata.get('source')} (p.{doc.metadata.get('page')})")
            total_score += score

        if not relevant_docs:
             return {
                "answer": "Je ne trouve pas d'information pertinente dans les documents.",
                "sources": [],
                "context": "",
                "confidence": 0.0
            }

        context_str = "\n\n---\n\n".join(context_parts)
        logger.info(f"📝 Contexte construit : {len(context_str)} caractères")
        
        # 2. Prompt Construction
        SYSTEM_PROMPT = """Tu es un assistant technique expert des procédés Prayon.

⚠️ RÈGLES STRICTES:

1. Base ta réponse UNIQUEMENT sur le CONTEXTE DOCUMENTAIRE ci-dessous
2. Identifie les TERMES EXACTS de la question - ne confonds pas les concepts similaires
3. Réponds de manière DIRECTE et CONCISE - évite les répétitions
4. NE GÉNÈRE PAS de méta-commentaires sur ta méthode de réponse
5. Cite les sources (document, page) pour chaque information

📋 FORMAT:
- Questions descriptives: Explique le mécanisme, les paramètres clés, et les relations
- Questions factuelles: Donne la valeur exacte avec la source
- Utilise des listes à puces pour la clarté

CONTEXTE DOCUMENTAIRE:
{context}

Réponds en français, de manière technique et précise.
"""
        
        messages = [
            SystemMessage(content=SYSTEM_PROMPT.format(context=context_str)),
            HumanMessage(content=f"QUESTION: {question}\n\nRÉPONSE TECHNIQUE:")
        ]

        # 3. Generation
        try:
            logger.info("🤖 Envoi à Mistral...")
            start_llm = time.time()
            response = self.llm.invoke(messages)
            logger.info(f"✅ Réponse reçue en {time.time() - start_llm:.2f}s")
            answer = response.content
        except Exception as e:
            logger.error(f"Erreur génération LLM: {e}")
            return {
                "answer": "Erreur lors de la génération de la réponse. Vérifiez qu'Ollama est bien lancé.",
                "sources": sources,
                "context": context_str,
                "confidence": 0.0
            }

        return {
            "answer": answer,
            "sources": list(set(sources)), # Deduplicate
            "context": context_str,
            "confidence": 1.0 # Placeholder
        }

    def compare_topics(self, topic_a: str, topic_b: str) -> str:
        """
        Compare two topics based on retrieved documents.
        """
        logger.info(f"Comparaison: {topic_a} vs {topic_b}")
        
        # Retrieve for A
        docs_a = self.vectorstore.similarity_search(topic_a, k=3)
        context_a = "\n".join([d.page_content for d in docs_a])
        
        # Retrieve for B
        docs_b = self.vectorstore.similarity_search(topic_b, k=3)
        context_b = "\n".join([d.page_content for d in docs_b])
        
        PROMPT = """Tu es un expert technique. Compare les deux sujets suivants en te basant sur le contexte fourni.
        
        SUJET A: {topic_a}
        CONTEXTE A:
        {context_a}
        
        SUJET B: {topic_b}
        CONTEXTE B:
        {context_b}
        
        Tâche: Produis un tableau comparatif ou une liste structurée mettant en évidence les différences et similitudes techniques (températures, pressions, équipements, etc.).
        Réponse en Français.
        """
        
        messages = [HumanMessage(content=PROMPT.format(
            topic_a=topic_a, context_a=context_a,
            topic_b=topic_b, context_b=context_b
        ))]
        
        try:
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"Erreur comparaison: {e}")
            return "Erreur lors de la génération du comparatif."

    def extract_parameters(self, process_name: str) -> str:
        """
        Extract operating parameters for a given process.
        """
        logger.info(f"Extraction paramètres: {process_name}")
        
        docs = self.vectorstore.similarity_search(process_name, k=5)
        context = "\n".join([d.page_content for d in docs])
        
        PROMPT = """Tu es un expert technique. Extrais les paramètres opératoires clés pour le procédé suivant.
        
        PROCÉDÉ: {process_name}
        CONTEXTE:
        {context}
        
        Tâche: Liste les paramètres techniques trouvés (Température, Pression, Débit, Concentration, etc.) avec leurs valeurs et unités.
        Format attendu:
        - Paramètre : Valeur (Unité) - Contexte/Remarque
        
        Si aucune valeur n'est trouvée, indique-le.
        Réponse en Français.
        """
        
        messages = [HumanMessage(content=PROMPT.format(process_name=process_name, context=context))]
        
        try:
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            logger.error(f"Erreur extraction: {e}")
            return "Erreur lors de l'extraction des paramètres."

if __name__ == "__main__":
    # Simple test
    rag = RAGEngine()
    print("RAG Engine Initialized")
