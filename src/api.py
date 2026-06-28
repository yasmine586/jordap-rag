#!/usr/bin/env python3
"""
api.py — API REST FastAPI pour le RAG JORADP
=============================================
Expose le pipeline phase5_rag_v3.py via HTTP.

Lancement :
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Endpoints :
    POST /repondre        — question → réponse + sources
    GET  /health          — vérification état + nb chunks
    GET  /docs            — Swagger auto-généré par FastAPI
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

# ── FastAPI ────────────────────────────────────────────────────────────────────
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
    import uvicorn
except ImportError:
    print("[ERREUR] FastAPI ou uvicorn manquant.")
    print("  pip install fastapi uvicorn")
    sys.exit(1)

# ── Imports pipeline RAG ───────────────────────────────────────────────────────
# On importe tout depuis phase5_rag_v3 (qui re-exporte ce qu'il faut de phase4)
from phase5_rag_v3 import (
    repondre,
    charger_parents,
    FiltresRetrieval,
    DEFAULT_COLLECTION,
    DEFAULT_TOP_K,
    GROQ_API_KEY,
)
import phase4_benchmark_v4 as _p4
from phase4_benchmark_v4 import IndexBM25, IndexDense, IndexHybride

# ================================================================
# CHARGEMENT DES INDEX AU DÉMARRAGE (une seule fois en mémoire)
# ================================================================

print("=" * 60)
print("Chargement des index et modèles RAG...")
print("(les modèles lourds sont chargés ici, pas à chaque requête)")
print("=" * 60)

# IMPORTANT : aligner COLLECTION_DENSE sur la collection utilisée
# (par défaut phase4 utilise "jo_dense", mais notre index s'appelle "jo_hierarchical")
_p4.COLLECTION_DENSE = DEFAULT_COLLECTION

_index_bm25   = IndexBM25(DEFAULT_COLLECTION)
_index_dense  = IndexDense()

if not _index_bm25.charger():
    print(f"[ERREUR] Index BM25 introuvable pour '{DEFAULT_COLLECTION}'.")
    print(f"  Lancez d'abord : python phase4_benchmark_v4.py --collection {DEFAULT_COLLECTION} --build")
    sys.exit(1)

if not _index_dense.charger():
    print("[ERREUR] Index Dense (Qdrant) introuvable.")
    print(f"  Lancez d'abord : python phase4_benchmark_v4.py --collection {DEFAULT_COLLECTION} --build")
    sys.exit(1)

_index_hybride = IndexHybride(_index_bm25, _index_dense)
_parents       = charger_parents()

print(f"  Index chargés : {len(_index_bm25.chunks)} chunks.")
print("API prête.\n")


# ================================================================
# INITIALISATION FASTAPI
# ================================================================

app = FastAPI(
    title="JORADP RAG API",
    description="API de recherche juridique dans les journaux officiels algériens (FR/AR).",
    version="1.0",
)

# CORS : autorise le front-end (Streamlit ou autre) à appeler l'API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Restreindre en production (ex: ["http://localhost:8501"])
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ================================================================
# SCHÉMAS PYDANTIC (entrée / sortie)
# ================================================================

class QuestionInput(BaseModel):
    """Corps de la requête POST /repondre."""
    question:           str
    top_k:              Optional[int]  = DEFAULT_TOP_K
    annee:              Optional[int]  = None   # ex: 2022 — filtre metadata JO
    langue:             Optional[str]  = None   # "fr" ou "ar" (auto-détecté si absent)
    strict_confidence:  Optional[bool] = False  # refuse de répondre si confiance faible
    no_reranker:        Optional[bool] = False  # désactive le cross-encoder (plus rapide)
    filtre_annee_actif: Optional[bool] = True   # extrait l'année depuis la question

    class Config:
        json_schema_extra = {
            "example": {
                "question": "Quelles sont les conditions pour être ingénieur principal des laboratoires universitaires ?",
                "top_k": 3,
                "annee": None,
                "langue": None,
                "strict_confidence": False,
                "no_reranker": False,
            }
        }


class SourceOutput(BaseModel):
    """Une source retournée par le retrieval."""
    numero:         int
    annee:          Optional[int]
    numero_jo:      Optional[str]
    titre:          str
    score_rrf:      Optional[float]
    score_rrf_brut: Optional[float]
    fallback_annee: bool
    extrait:        str   # 200 premiers caractères du texte source


class ReponseOutput(BaseModel):
    """Corps de la réponse POST /repondre."""
    question:   str
    langue:     str
    reponse:    str
    sources:    List[SourceOutput]
    nb_sources: int
    confiance:  str                  # haute | moyenne | faible | rejet
    score_top1: Optional[float]
    retrieval:  Dict[str, Any]       # méta-données retrieval (scores, pool, etc.)


# ================================================================
# ENDPOINTS
# ================================================================

@app.post("/repondre", response_model=ReponseOutput, summary="Poser une question juridique")
async def endpoint_repondre(body: QuestionInput):
    """
    Interroge le corpus JORADP et retourne une réponse en FR ou AR.

    - **question** : la question en français ou en arabe
    - **top_k** : nombre de sources à récupérer (défaut: 3)
    - **annee** : forcer le filtre sur une année de JO (optionnel)
    - **langue** : forcer la langue retrieval/réponse (optionnel, auto-détectée sinon)
    - **strict_confidence** : si True, refuse de répondre en cas de confiance faible
    - **no_reranker** : si True, désactive le cross-encoder (plus rapide)
    """
    if not GROQ_API_KEY:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY manquante dans .env")

    if not body.question or not body.question.strip():
        raise HTTPException(status_code=422, detail="La question ne peut pas être vide.")

    filtres = FiltresRetrieval(
        langue             = body.langue,
        annee_jo           = body.annee,
        filtre_annee_actif = body.filtre_annee_actif,
        seuil_rrf          = 0.025,
        strict_confidence  = body.strict_confidence or False,
        use_reranker       = not (body.no_reranker or False),
    )

    resultat: Dict = repondre(
        question           = body.question.strip(),
        index_hybride      = _index_hybride,
        parents            = _parents,
        top_k              = body.top_k or DEFAULT_TOP_K,
        filtres            = filtres,
        expansion_contexte = True,
    )

    # Normalise les sources pour correspondre au schéma SourceOutput
    sources_out: List[SourceOutput] = [
        SourceOutput(
            numero         = s.get("numero", i + 1),
            annee          = s.get("annee"),
            numero_jo      = str(s.get("numero_jo")) if s.get("numero_jo") is not None else None,
            titre          = s.get("titre", ""),
            score_rrf      = s.get("score_rrf"),
            score_rrf_brut = s.get("score_rrf_brut"),
            fallback_annee = s.get("fallback_annee", False),
            extrait        = s.get("extrait", ""),
        )
        for i, s in enumerate(resultat.get("sources", []))
    ]

    return ReponseOutput(
        question   = resultat["question"],
        langue     = resultat["langue"],
        reponse    = resultat["reponse"],
        sources    = sources_out,
        nb_sources = resultat.get("nb_sources", len(sources_out)),
        confiance  = resultat.get("confiance", "inconnue"),
        score_top1 = resultat.get("score_top1"),
        retrieval  = resultat.get("retrieval", {}),
    )


@app.get("/health", summary="Vérification de l'état de l'API")
async def health():
    """Retourne l'état de l'API et le nombre de chunks chargés."""
    return {
        "status":       "ok",
        "collection":   DEFAULT_COLLECTION,
        "nb_chunks":    len(_index_bm25.chunks),
        "groq_key_ok":  bool(GROQ_API_KEY),
    }


# ================================================================
# POINT D'ENTRÉE
# ================================================================

if __name__ == "__main__":
    uvicorn.run(
    app,
    host    = "0.0.0.0",
    port    = 8000,
    reload  = False,
    workers = 1,
)