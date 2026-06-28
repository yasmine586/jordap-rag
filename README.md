@"
# JORADP RAG — Assistant juridique pour le Journal Officiel algérien

## Description
Pipeline RAG (Retrieval-Augmented Generation) permettant d'interroger l'ensemble des Journaux Officiels algériens (1962-2026) en français et en arabe.

## Architecture du projet
- **src/scraping.py** : Téléchargement parallèle des PDFs JO par année
- **src/ocr_pipeline.py** : Extraction OCR (PaddleOCR) + correction RTL pour l'arabe
- **src/chunking.py** : 4 méthodes de découpage (structurel, fixe, sentence, hiérarchique)
- **src/indexing_benchmark.py** : Indexation BM25 / Dense (Qdrant) / Hybride (RRF)
- **src/rag.py** : Pipeline complet avec cross-encoder et génération Groq
- **src/api.py** : API REST FastAPI
- **frontend/app_ui.py** : Interface Streamlit
- **eval/** : Golden dataset et benchmark Hit@1/3/5, MRR

## Installation
1. Clone le dépôt
2. `pip install -r requirements.txt`
3. Copie `.env.example` vers `.env` et ajoute ta clé `GROQ_API_KEY`
4. Lance l'API : `python src/api.py`
5. Lance l'UI : `streamlit run frontend/app_ui.py`

## Résultats de benchmark
(à remplir après avoir lancé les tests)
"@ | Out-File -FilePath README.md -Encoding utf8