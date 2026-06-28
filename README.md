# JORADP RAG — Assistant juridique pour le Journal Officiel algérien

Pipeline RAG permettant d'interroger l'ensemble des Journaux Officiels algériens (1962–2026) en français et en arabe.

## Architecture du projet

- `src/scraping.py` — téléchargement parallèle des PDFs du JO, par année
- `src/ocr_pipeline.py` — extraction OCR (PaddleOCR) + correction RTL pour l'arabe
- `src/chunking.py` — découpage hiérarchique (parents/enfants)
- `src/indexing_benchmark.py` — indexation BM25 / Dense (Qdrant) / Hybride
- `src/rag.py` — pipeline complet avec cross-encoder et génération Groq
- `src/api.py` — API REST FastAPI
- `frontend/app_ui.html` — interface HTML/CSS statique

## Installation et génération des données

**Important :** les données (PDFs et bases vectorielles) ne sont pas incluses dans ce dépôt car trop volumineuses. Elles doivent être générées localement.

**1. Installer les dépendances**

```bash
pip install -r requirements.txt
```

**2. Configurer les variables d'environnement**

```bash
cp .env.example .env
```

Puis renseigne ta clé `GROQ_API_KEY` dans le fichier `.env`.

**3. Télécharger les PDFs du Journal Officiel**

```bash
python src/scraping.py
```

**4. Lancer l'OCR**

```bash
python src/ocr_pipeline.py
```

**5. Construire les index (BM25 + Qdrant)**

```bash
python src/indexing_benchmark.py --build
```

## Lancement

**1. Démarrer l'API**

```bash
python src/api.py
```

**2. Ouvrir l'interface**

Ouvre `frontend/app_ui.html` dans ton navigateur (ou utilise l'extension Live Server sur VS Code).
