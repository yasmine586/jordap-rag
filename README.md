@"
# JORADP RAG — Assistant juridique pour le Journal Officiel algérien

## Description
Pipeline RAG permettant d'interroger l'ensemble des Journaux Officiels algériens (1962-2026) en français et en arabe.

## Architecture du projet
- **src/scraping.py** : Téléchargement parallèle des PDFs JO par année
- **src/ocr_pipeline.py** : Extraction OCR (PaddleOCR) + correction RTL pour l'arabe
- **src/chunking.py** : Découpage hiérarchique (parents/enfants)
- **src/indexing_benchmark.py** : Indexation BM25 / Dense (Qdrant) / Hybride
- **src/rag.py** : Pipeline complet avec cross-encoder et génération Groq
- **src/api.py** : API REST FastAPI
- **frontend/app_ui.html** : Interface HTML/CSS statique

## Installation et génération des données
**Important :** Les données (PDFs et bases vectorielles) ne sont pas incluses dans ce dépôt car elles sont trop volumineuses. Tu dois les générer localement :

1. Installe les dépendances : `pip install -r requirements.txt`
2. Copie `.env.example` vers `.env` et ajoute ta clé `GROQ_API_KEY`
3. Lance le scraper pour télécharger les PDFs : `python src/scraping.py`
4. Lance l'OCR : `python src/ocr_pipeline.py`
5. Construis les index (BM25 + Qdrant) : `python src/indexing_benchmark.py --build`

## Lancement
1. Démarre l'API : `python src/api.py`
2. Ouvre le fichier `frontend/app_ui.html` dans ton navigateur (ou utilise Live Server sur VS Code).
"@ | Out-File -FilePath README.md -Encoding utf8