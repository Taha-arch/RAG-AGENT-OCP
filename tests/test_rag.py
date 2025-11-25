import unittest
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from ingest import extract_text_from_pdf
# Note: We cannot easily test RAGEngine without Ollama running and embeddings model downloaded.
# We will test basic file operations and structure.

class TestRAG(unittest.TestCase):
    def setUp(self):
        self.test_pdf_path = "data/raw/test.pdf"
        # Create a dummy PDF if possible or skip if not present
        
    def test_directory_structure(self):
        self.assertTrue(os.path.exists("data/raw"))
        self.assertTrue(os.path.exists("src"))
        self.assertTrue(os.path.exists("src/ingest.py"))
        self.assertTrue(os.path.exists("src/rag_engine.py"))
        self.assertTrue(os.path.exists("src/app.py"))

    def test_requirements(self):
        with open("requirements.txt", "r") as f:
            reqs = f.read()
        self.assertIn("langchain", reqs)
        self.assertIn("chromadb", reqs)
        self.assertIn("ollama", reqs)

    def test_rag_query(self):
        """
        Test a real RAG query. Requires Ollama running.
        """
        try:
            from rag_engine import RAGEngine
            rag = RAGEngine()
            # Use a generic question likely to have an answer or at least not crash
            response = rag.query("test", top_k=1)
            self.assertIn("answer", response)
            self.assertIn("sources", response)
            print(f"\nTest Query Response: {response['answer']}")
        except Exception as e:
            self.fail(f"RAG Engine failed: {e}")

if __name__ == '__main__':
    unittest.main()
