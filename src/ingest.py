import os
import logging
from typing import List, Dict
import fitz  # pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Configuration Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/rag_agent.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Configuration Paths
DATA_DIR = "data/raw"
DB_DIR = "vectorstore"

def extract_text_from_pdf(pdf_path: str) -> List[Dict]:
    """
    Extract text from PDF with page numbers using pymupdf (better quality).
    """
    doc_content = []
    try:
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")  # Extract as plain text
            if text.strip():  # Only add non-empty pages
                doc_content.append({
                    "page_content": text,
                    "metadata": {
                        "source": os.path.basename(pdf_path),
                        "page": page_num + 1,
                        "type_doc": "technique"
                    }
                })
        doc.close()
        logger.info(f"✅ Extracted {len(doc_content)} pages from {os.path.basename(pdf_path)}")
    except Exception as e:
        logger.error(f"Erreur lecture PDF {pdf_path}: {e}")
    return doc_content

def ingest_documents():
    """
    Main ingestion process.
    """
    logger.info("Démarrage de l'ingestion...")
    
    # 1. Load Documents
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
        logger.warning(f"Dossier {DATA_DIR} créé. Veuillez y déposer vos PDFs.")
        return

    pdf_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.pdf')]
    if not pdf_files:
        logger.warning(f"Aucun PDF trouvé dans {DATA_DIR}")
        return

    raw_documents = []
    for pdf_file in pdf_files:
        path = os.path.join(DATA_DIR, pdf_file)
        logger.info(f"Traitement de {pdf_file}...")
        extracted_data = extract_text_from_pdf(path)
        for data in extracted_data:
            raw_documents.append(Document(
                page_content=data["page_content"],
                metadata=data["metadata"]
            ))
            
    logger.info(f"Extraction terminée: {len(raw_documents)} pages traitées.")

    # 2. Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=300,
        separators=["\n\n", "\n", ". ", ".", " ", ""]
    )
    
    chunks = text_splitter.split_documents(raw_documents)
    logger.info(f"Chunking terminé: {len(chunks)} chunks générés.")

    # 3. Embeddings & Storage
    logger.info("Génération des embeddings et indexation (cela peut prendre du temps)...")
    embedding_function = HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-large",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_function,
        persist_directory=DB_DIR
    )
    
    logger.info(f"Ingestion terminée avec succès! {len(chunks)} chunks indexés dans {DB_DIR}")

if __name__ == "__main__":
    ingest_documents()
