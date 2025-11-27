# Agent RAG Local - Gestion des Connaissances Techniques

Ce projet implémente un agent RAG (Retrieval Augmented Generation) local pour répondre à des questions techniques sur les procédés chimiques Prayon.

## Architecture

- **Backend**: Ollama (Mistral 7B), LangChain, ChromaDB
- **Frontend**: Streamlit
- **Ingestion**: PyPDF2, Sentence-Transformers (Camembert)

## Installation

1.  **Prérequis**:
    - Python 3.8+
    - Ollama installé et lancé (`ollama serve`)
    - Modèle Mistral : `ollama pull mistral:7b-instruct-q4_K_M`

2.  **Installation des dépendances**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Utilisation**:
    - Placer les PDF dans `data/raw/`
    - Lancer l'ingestion : `python src/ingest.py`
    - Lancer l'interface : `streamlit run src/app.py`

## Structure

- `src/ingest.py`: Script d'ingestion des documents.
- `src/rag_engine.py`: Moteur RAG.
- `src/app.py`: Interface utilisateur.
