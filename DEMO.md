# Scénario de Démo - Agent RAG Prayon

Ce document décrit les étapes pour démontrer les capacités de l'agent RAG lors du hackathon.

## 1. Préparation
- S'assurer que Ollama tourne : `ollama serve`
- S'assurer que le modèle est chargé : `ollama run mistral-cpu` (puis `/bye`)
- Avoir les PDFs dans `data/raw/`
- Avoir lancé l'ingestion : `python src/ingest.py`
- Lancer l'app : `streamlit run src/app.py`

## 2. Scénarios de Test

### Scénario A : Recherche Factuelle Précise
**Question** : "Quelle est la température optimale du procédé MARK IV ?"
**Attendu** :
- Réponse : ~72-74°C (selon documents)
- Source : Citée correctement (ex: Manuel Opératoire p.12)
- Confiance : Élevée

### Scénario B : Compréhension de Procédé
**Question** : "Explique le fonctionnement du LLFC."
**Attendu** :
- Réponse : Explication du "Low Level Flash Cooler" (refroidissement par évaporation sous vide...)
- Source : Citée

### Scénario C : Gestion des manques
**Question** : "Quelle est la recette de la tarte aux pommes ?"
**Attendu** :
- Réponse : "Je ne trouve pas cette information dans les documents disponibles" ou refus poli car hors contexte.

### Scénario D : Comparaison (Si feature implémentée)
**Question** : "Compare le MARK IV et le MARK V."
**Attendu** :
- Tableau ou liste comparative.

## 3. Discours Démo
1.  **Intro** : "Bonjour, voici l'Assistant Technique Prayon. Il permet aux opérateurs d'accéder instantanément à la connaissance technique."
2.  **Démo** : Poser la question A. Montrer la vitesse et la source.
3.  **Deep Dive** : Poser la question B. Montrer la capacité de synthèse.
4.  **Sécurité** : Poser une question hors sujet. Montrer que l'IA ne délire pas.
5.  **Conclusion** : "100% Local, Sécurisé, et Spécialisé."
