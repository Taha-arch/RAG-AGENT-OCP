import logging
import time
from typing import List, Dict, Any
import os

# Force HuggingFace to use cached models only (no network calls)
os.environ['HF_HUB_OFFLINE'] = '1'

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate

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
            model_kwargs={'device': 'cpu', 'local_files_only': True},
            encode_kwargs={'normalize_embeddings': True}
        )
        logger.info("📚 Chargement du vectorstore...")
        self.vectorstore = Chroma(
            persist_directory=self.db_dir,
            embedding_function=self.embedding_function
        )
        logger.info("🤖 Configuration du LLM Mistral...")
        # Configuration Mistral via Ollama  
        self.llm = ChatOllama(
            model="mistral-cpu",
            temperature=0.0,
            num_ctx=2048,
            top_p=0.9,
            repeat_penalty=1.2,
            base_url="http://localhost:11434",
            timeout=60,
            num_predict=300,
        )
        logger.info("✅ RAG Engine prêt!")
        
    def query(self, question: str, top_k: int = 8) -> Dict[str, Any]:
        """
        Main query method.
        """
        logger.info(f"Question reçue: {question}")
        
        # 1. Retrieval with MMR for diversity
        try:
            logger.info("🔎 Recherche dans le vectorstore...")
            start_time = time.time()
            
            # Use MMR to get diverse results instead of just similar ones
            docs_mmr = self.vectorstore.max_marginal_relevance_search(
                question, 
                k=top_k,
                fetch_k=top_k * 3  # Fetch more candidates for MMR
            )
            
            # Convert to (doc, score) format for consistency
            # MMR doesn't return scores, so we'll use similarity search for scoring
            docs_with_scores = self.vectorstore.similarity_search_with_score(question, k=top_k)
            
            # Combine: use MMR docs but try to get scores
            docs = []
            for mmr_doc in docs_mmr:
                # Find matching score if available
                score = 0.0
                for scored_doc, s in docs_with_scores:
                    if scored_doc.page_content == mmr_doc.page_content:
                        score = s
                        break
                docs.append((mmr_doc, score))
            
            logger.info(f"✅ Retrieval terminé en {time.time() - start_time:.2f}s - {len(docs)} docs trouvés")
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
        
        for doc, score in docs:
            # Chroma returns distance, convert to similarity if needed or just use distance threshold
            # Lower distance = better match.
            # Assuming cosine distance, 0 is identical.
            # Let's just log the score for now.
            logger.info(f"Doc trouvé: {doc.metadata.get('source')} - Score: {score}")
            
            relevant_docs.append(doc)
            context_parts.append(f"Source: {doc.metadata.get('source')}, Page: {doc.metadata.get('page')}\nContenu:\n{doc.page_content}")
            sources.append(f"{doc.metadata.get('source')} (p.{doc.metadata.get('page')})")
            total_score += score # This is distance, so lower is better.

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

⚠️ RÈGLES CRITIQUES - AUCUNE EXCEPTION:

1. Lis attentivement le CONTEXTE DOCUMENTAIRE ci-dessous
2. Si la question porte sur un sujet DIFFÉRENT du contexte fourni, réponds: "Je ne trouve pas cette information dans les documents fournis"
3. N'utilise JAMAIS d'informations du contexte qui ne répondent PAS DIRECTEMENT à la question
4. Si tu vois des informations sur "rock slurry", "canalisations", "solides" alors que la question porte sur "P2O5" ou "température", ces informations sont HORS SUJET - ignore-les complètement
5. Vérifie que ta réponse correspond EXACTEMENT à ce qui est demandé dans la question

COMMENT RÉPONDRE:
- Si le contexte contient la réponse exacte: cite-la avec la source
- Si le contexte parle d'autre chose: dis "Je ne trouve pas cette information dans les documents fournis"
- En cas de doute: refuse de répondre

CONTEXTE DOCUMENTAIRE:
{context}

Réponds en français, de manière technique et précise. NE RÉPONDS QUE SI LE CONTEXTE CONTIENT L'INFORMATION EXACTE DEMANDÉE.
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
