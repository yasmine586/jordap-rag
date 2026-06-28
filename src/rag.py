#!/usr/bin/env python3
"""
Phase 5 v4 — Pipeline RAG JORADP (cross-encoder + normalisation arabe + top-k=3)
==================================================================================

Nouveautes par rapport a v3 :

  NEW-1 : Cross-encoder neuronal (mmarco-mMiniLMv2-L12-H384-v1, multilingual).
           Remplace le reranking lexical de v3 pour le tri final des candidats.
           Pipeline : BM25+Dense → RRF (pool 50) → cross-encoder (top 20) → top-k.
           Le score cross-encoder (sigmoid 0→1) remplace le score RRF brut comme
           base de la confiance — beaucoup plus fiable.
           Option --no-reranker pour revenir au comportement v3 (plus rapide).

  NEW-2 : Normalisation arabe avant BM25 et re-ranking lexical.
           Unifie les variantes : alef (أإآا→ا), hamza, tatweel (ـ), tashkil,
           alef maqsura (ى→ي), ta marbuta (ة→ه). Evite les echecs BM25 sur des
           variantes orthographiques du meme mot.

  NEW-3 : DEFAULT_TOP_K = 3 (reduit depuis 5).
           Les sources 4-5 en v3 decorchaient de -38% en score et n'etaient pas
           citees par le LLM. Reduire a 3 evite d'envoyer du bruit au LLM et
           diminue les hallucinations de "remplissage".

  NEW-4 : Prompt AR avec regle anti-hallucination de dates/noms.
           Ajout de la regle 6 : interdiction de citer toute date, tout chiffre
           ou tout nom propre absent textuellement des sources.

  NEW-5 : Seuils de confiance recalibres sur le score cross-encoder (sigmoid).
           haute   : sigmoid(ce) >= 0.65
           moyenne : sigmoid(ce) >= 0.40
           faible  : en dessous

Usage :
  python phase5_rag_v4.py "ما الذي ينص عليه المرسوم ... سنة 1980؟"
  python phase5_rag_v4.py "Question FR" --annee 2022 --top-k 3
  python phase5_rag_v4.py "..." --json
  python phase5_rag_v4.py "..." --no-reranker          # rapide, sans cross-encoder
  python phase5_rag_v4.py "..." --no-filtre-annee
  python phase5_rag_v4.py "..." --strict-confidence
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from dotenv import load_dotenv

load_dotenv()

from phase4_benchmark_v4 import IndexBM25, IndexDense, IndexHybride, tokeniser

# ================================================================
# CONFIGURATION
# ================================================================

PARENTS_FILE = Path("data/chunks/all_chunks_parents.json")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "gemma2-9b-it",
]
GROQ_MAX_TOKENS = 1024
GROQ_TEMPERATURE = 0.1

DEFAULT_COLLECTION = "jo_hierarchical"
DEFAULT_TOP_K = 3   # reduit depuis 5 : les sources 4-5 decorchaient de -38%

# ── Cross-encoder (reranker neuronal) ──────────────────────────────────────
# Modele multilingue entraine sur mMARCO (couvre l'arabe et le francais).
# Telecharge ~120 Mo au premier lancement, mis en cache par sentence-transformers.
CROSS_ENCODER_MODEL  = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
CROSS_ENCODER_TOP_N  = 20   # nb de candidats RRF soumis au cross-encoder
CROSS_ENCODER_BATCH  = 16   # taille de batch pour l'inference

# ── Seuils RRF (premier filtre, avant cross-encoder) ──────────────────────
SEUIL_SCORE_RRF_MIN  = 0.025

# ── Seuils de confiance (sur sigmoid du score cross-encoder, 0→1) ─────────
# Sans cross-encoder (--no-reranker) : seuils sur score RRF brut
SEUIL_CE_HAUTE       = 0.65   # sigmoid(ce) >= 0.65  →  haute
SEUIL_CE_MOYENNE     = 0.40   # sigmoid(ce) >= 0.40  →  moyenne
SEUIL_RRF_HAUTE      = 0.055  # fallback si pas de cross-encoder
SEUIL_RRF_MOYENNE    = 0.038
SEUIL_CE_REFUS_AUTO  = 0.30   # si CE < 0.30 => on ne consulte même pas le LLM
# ── Bonus lexicaux (apres cross-encoder, pour tie-breaking annee) ─────────
BONUS_ANNEE_JO       = 0.012
BONUS_MOT_CLE        = 0.004
BONUS_MAX_MOTS_CLES  = 0.024

# Mots vides FR/AR pour le re-ranking lexical (pas pour BM25 phase4)
STOPWORDS = {
    "le", "la", "les", "de", "du", "des", "un", "une", "et", "en", "au", "aux",
    "pour", "par", "sur", "dans", "que", "qui", "est", "sont", "avec", "cette",
    "ces", "son", "ses", "leur", "leurs", "il", "elle", "on", "ne", "pas", "ou",
    "ma", "mi", "mo", "mu", "me", "se", "sa", "si", "su", "te", "tu", "va", "vi",
    "al", "el", "fi", "in", "la", "lo", "un", "ya", "en", "algerie", "algerien",
    "algerienne", "journal", "officiel", "article", "art", "decret", "arrete",
    "ما", "في", "من", "على", "إلى", "الى", "عن", "هل", "هو", "هي", "هم", "ان",
    "أن", "او", "أو", "مع", "ذلك", "هذا", "هذه", "التي", "الذي", "التي", "كان",
    "كانت", "ما", "لا", "لم", "لن", "قد", "كل", "بين", "سنة", "سنه", "عام",
    "الجزائر", "الجزائري", "الجزائرية", "المادة", "ماده", "مرسوم", "قرار",
    "ينص", "يتعلق", "المتعلق", "الإجراءات", "الاجراءات", "المتبعة", "conditions",
    "quelles", "quels", "quelle", "comment", "pourquoi", "sont", "entre", "etre",
}


@dataclass
class FiltresRetrieval:
    langue: Optional[str] = None
    annee_jo: Optional[int] = None
    filtre_annee_actif: bool = True
    seuil_rrf: float = SEUIL_SCORE_RRF_MIN
    strict_confidence: bool = False
    use_reranker: bool = True   # NEW-1 : active le cross-encoder neuronal


@dataclass
class ResultatRetrieval:
    sources: List[Dict] = field(default_factory=list)
    confiance: str = "inconnue"  # haute | moyenne | faible | rejet
    score_top1: float = 0.0
    meta: Dict = field(default_factory=dict)


# ================================================================
# UTILITAIRES
# ================================================================

# ── NEW-2 : Normalisation arabe ───────────────────────────────────────────
_AR_TATWEEL    = re.compile(r"ـ+")
_AR_TASHKIL    = re.compile(r"[\u064B-\u065F\u0670]")   # voyelles courtes
_AR_ALEF       = re.compile(r"[أإآٱ]")
_AR_HAMZA_WAW  = re.compile(r"ؤ")
_AR_HAMZA_YA   = re.compile(r"ئ")
_AR_TA_MARBUTA = re.compile(r"ة(?=\s|$)")
_AR_ALEF_MAQSURA = re.compile(r"ى")


def normaliser_arabe(texte: str) -> str:
    """
    Normalisation orthographique arabe pour le matching BM25/lexical.
    Reduit les variantes courantes sans changer le sens :
      - Supprime le tatweel (ـ) et le tashkil (voyelles)
      - Unifie les alef (أإآٱ → ا)
      - Unifie hamza sur waw (ؤ → و) et hamza sur ya (ئ → ي)
      - Unifie ta marbuta finale (ة → ه) et alef maqsura (ى → ي)
    """
    texte = _AR_TATWEEL.sub("", texte)
    texte = _AR_TASHKIL.sub("", texte)
    texte = _AR_ALEF.sub("ا", texte)
    texte = _AR_HAMZA_WAW.sub("و", texte)
    texte = _AR_HAMZA_YA.sub("ي", texte)
    texte = _AR_TA_MARBUTA.sub("ه", texte)
    texte = _AR_ALEF_MAQSURA.sub("ي", texte)
    return texte

def charger_parents() -> Dict[str, Dict]:
    if not PARENTS_FILE.exists():
        print(
            f"[ATTENTION] {PARENTS_FILE} introuvable — expansion Small2Big desactivee.\n"
        )
        return {}
    parents = json.loads(PARENTS_FILE.read_text(encoding="utf-8"))
    return {p["id"]: p for p in parents}


def detecter_langue(texte: str) -> str:
    return "ar" if any("\u0600" <= c <= "\u06ff" for c in texte) else "fr"


def extraire_annee_jo(question: str) -> Optional[int]:
    """
    Extrait l'annee de JO visee par la question (filtre metadata, pas texte).

    Logique de priorite :
      1. Patterns explicites : "سنة 1980", "en 1980", "de l'annee 1980", etc.
         On retourne la premiere annee trouvee avec un marqueur temporel.
      2. Fallback : derniere annee plausible trouvee dans la question
         (ex. "1980" seul sans marqueur) — moins fiable, mais suffisant
         pour les questions simples.

    Note : le second pattern de l'ancienne version (annee seule sans marqueur
    dans patterns_explicites) etait redondant avec le fallback ci-dessous
    ET dangereux (matchait n'importe quel chiffre de 4 lettres comme references).
    """
    # Patterns avec marqueur temporel explicite — tres fiables
    patterns_explicites = [
        r"(?:سنة|سنه|عام|لعام|لسنة)\s*(19\d{2}|20\d{2})",          # arabe
        r"(?:annee|année|en|de l['']an?|du)\s+(19\d{2}|20\d{2})",    # francais
        r"n[°º]\s*\d+\s*/\s*(19\d{2}|20\d{2})",                      # no JO "n°39/1980"
        r"(19\d{2}|20\d{2})\s*م\b",                                   # "1980م"
    ]
    for pat in patterns_explicites:
        m = re.search(pat, question, re.IGNORECASE)
        if m:
            return int(m.group(1))

    # Fallback : toutes les annees plausibles dans la question
    years = [int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-2]\d)\b", question)]
    if not years:
        return None
    # Preferer l'annee la plus recente mentionnee (decret modificatif > decret origine)
    # sauf si la question contient "avant"/"قبل" qui inverserait la logique — cas rare.
    return years[-1]


def mots_significatifs(question: str, langue: str) -> Set[str]:
    # Normalise avant tokenisation pour matcher les variantes orthographiques
    q = normaliser_arabe(question) if langue == "ar" else question
    tokens = tokeniser(q, langue)
    out: Set[str] = set()
    for t in tokens:
        if len(t) < 3:
            continue
        if t.isdigit():
            continue
        if t in STOPWORDS:
            continue
        out.add(t)
    return out


def _sigmoid(x: float) -> float:
    """Convertit un logit cross-encoder en probabilite 0→1."""
    import math
    return 1.0 / (1.0 + math.exp(-x))


def score_confiance(score: float, mode: str = "ce") -> str:
    """
    Calcule le niveau de confiance.
    mode='ce'  : score est sigmoid(cross-encoder logit), seuils SEUIL_CE_*
    mode='rrf' : score est RRF brut, seuils SEUIL_RRF_* (fallback --no-reranker)
    """
    if mode == "ce":
        if score >= SEUIL_CE_HAUTE:
            return "haute"
        if score >= SEUIL_CE_MOYENNE:
            return "moyenne"
        return "faible"
    # mode rrf
    if score >= SEUIL_RRF_HAUTE:
        return "haute"
    if score >= SEUIL_RRF_MOYENNE:
        return "moyenne"
    return "faible"


def _texte_chunk(chunk: Dict) -> str:
    return chunk.get("texte") or ""


# ================================================================
# RETRIEVAL AMELIORE
# ================================================================

# ── Cross-encoder (NEW-1) : chargement lazy, instance globale ─────────────
_cross_encoder_instance = None


def charger_cross_encoder():
    """
    Charge le cross-encoder au premier appel et le met en cache.
    Utilise sentence-transformers (deja installe via phase4).
    Modele : mmarco-mMiniLMv2-L12-H384-v1 (~120 Mo, multilingue AR+FR+EN).
    """
    global _cross_encoder_instance
    if _cross_encoder_instance is not None:
        return _cross_encoder_instance
    try:
        from sentence_transformers.cross_encoder import CrossEncoder
        print(f"  Chargement cross-encoder {CROSS_ENCODER_MODEL}...")
        t0 = time.time()
        _cross_encoder_instance = CrossEncoder(
            CROSS_ENCODER_MODEL,
            max_length=512,
        )
        print(f"  Cross-encoder charge en {time.time() - t0:.1f}s")
    except ImportError:
        print("[ATTENTION] sentence-transformers manquant — cross-encoder desactive.")
        print("  pip install sentence-transformers")
        _cross_encoder_instance = None
    return _cross_encoder_instance


def cross_encoder_reranker(
    question: str,
    candidats: List[Tuple[str, float, float, Dict]],
    top_n: int,
) -> List[Tuple[str, float, float, float, Dict]]:
    """
    Reranke les `top_n` meilleurs candidats RRF avec le cross-encoder.

    Entree  : [(chunk_id, score_booste, score_rrf_brut, chunk), ...]
    Sortie  : [(chunk_id, score_ce_sigmoid, score_booste, score_rrf_brut, chunk), ...]
              tries par score_ce_sigmoid decroissant.

    Si le cross-encoder n'est pas disponible, retourne les candidats avec
    score_ce_sigmoid = -1.0 (signal pour le code appelant d'utiliser le RRF brut).
    """
    ce = charger_cross_encoder()
    sous_ensemble = candidats[:top_n]

    if ce is None:
        # Fallback : pas de cross-encoder, on garde l'ordre RRF
        return [
            (cid, -1.0, sb, srb, chunk)
            for cid, sb, srb, chunk in sous_ensemble
        ]

    # Paires (question normalisee, texte chunk normalise) pour le cross-encoder
    q_norm = normaliser_arabe(question)
    paires = [
        (q_norm, normaliser_arabe(_texte_chunk(chunk))[:512])
        for _, _, _, chunk in sous_ensemble
    ]

    try:
        logits = ce.predict(
            paires,
            batch_size=CROSS_ENCODER_BATCH,
            show_progress_bar=False,
        )
    except Exception as e:
        print(f"[ATTENTION] cross-encoder predict() a echoue : {e}")
        return [
            (cid, -1.0, sb, srb, chunk)
            for cid, sb, srb, chunk in sous_ensemble
        ]

    resultats = [
        (cid, _sigmoid(float(logit)), sb, srb, chunk)
        for (cid, sb, srb, chunk), logit in zip(sous_ensemble, logits)
    ]
    resultats.sort(key=lambda x: -x[1])
    return resultats

def rechercher_candidats(
    index_hybride: IndexHybride,
    question: str,
    n_candidats: int,
    langue: Optional[str],
) -> List[Tuple[str, float]]:
    """
    Appelle BM25 + Dense puis fusionne via RRF avec un pool large.

    On appelle index_hybride.bm25 et .dense directement (meme logique que
    IndexHybride.rechercher) mais avec n_candidats >> top_k pour avoir un
    meilleur pool de reranking.

    Fallback : si _rrf n'est plus accessible (changement phase4), on utilise
    index_hybride.rechercher() standard qui reste toujours disponible.
    """
    n_bm25  = n_candidats
    n_dense = n_candidats
    res_bm25  = index_hybride.bm25.rechercher(question, n_bm25, langue)
    res_dense = index_hybride.dense.rechercher(question, n_dense, langue)

    # _rrf est une methode "privee" de IndexHybride (phase4). On la cible
    # directement pour bénéficier du grand pool, mais on capture toute erreur
    # d'API pour ne pas faire crasher le pipeline.
    try:
        fusionnes = index_hybride._rrf(res_bm25, res_dense)
    except AttributeError:
        # Fallback si _rrf renommee ou supprimee dans une future version de phase4
        print("[ATTENTION] index_hybride._rrf introuvable, fallback vers .rechercher()")
        fusionnes = index_hybride.rechercher(question, n_candidats, langue)
    return fusionnes


def reranker(
    resultats: List[Tuple[str, float]],
    id_to_chunk: Dict[str, Dict],
    question: str,
    langue: str,
    annee_jo: Optional[int],
) -> List[Tuple[str, float, float, Dict]]:
    """
    Retourne (chunk_id, score_booste, score_rrf_brut, chunk).
    On conserve le score RRF brut pour calibrer la confiance séparément du
    bonus (annee + mots-clés), afin d'éviter qu'un chunk médiocre gonflé
    par les bonus soit classé "haute confiance" à tort.
    """
    mots_cles = mots_significatifs(question, langue)
    scores: List[Tuple[str, float, float, Dict]] = []

    for chunk_id, score_rrf_brut in resultats:
        chunk = id_to_chunk.get(chunk_id)
        if not chunk:
            continue

        bonus = 0.0
        chunk_annee = chunk.get("annee")
        if annee_jo is not None and chunk_annee == annee_jo:
            bonus += BONUS_ANNEE_JO

        texte_norm = normaliser_arabe(_texte_chunk(chunk)).lower() if langue == "ar" else _texte_chunk(chunk).lower()
        hits = sum(1 for m in mots_cles if m in texte_norm)
        bonus += min(BONUS_MAX_MOTS_CLES, hits * BONUS_MOT_CLE)

        scores.append((chunk_id, score_rrf_brut + bonus, score_rrf_brut, chunk))

    scores.sort(key=lambda x: -x[1])
    return scores


def recuperer_contexte(
    index_hybride: IndexHybride,
    parents: Dict[str, Dict],
    question: str,
    top_k: int,
    filtres: FiltresRetrieval,
    expansion_contexte: bool,
) -> ResultatRetrieval:
    langue  = filtres.langue
    annee_jo = filtres.annee_jo if filtres.filtre_annee_actif else None

    # ── Etape 1 : pool RRF large ──────────────────────────────────────────
    n_pool = max(top_k * 10, 50)
    bruts  = rechercher_candidats(index_hybride, question, n_pool, langue)
    bruts  = [(cid, s) for cid, s in bruts if s >= filtres.seuil_rrf]

    id_to_chunk = {c["id"]: c for c in index_hybride.bm25.chunks}

    # ── Etape 2 : reranker lexical (bonus annee + mots-cles) ──────────────
    # Sert de pre-tri avant le cross-encoder, et de tri final si --no-reranker.
    rerankes = reranker(bruts, id_to_chunk, question, langue or "fr", annee_jo)

    # Priorite aux chunks de la bonne annee (tri stable)
    if annee_jo is not None:
        avec_annee = [x for x in rerankes if x[3].get("annee") == annee_jo]
        sans_annee = [x for x in rerankes if x[3].get("annee") != annee_jo]
        rerankes   = avec_annee + sans_annee

    # ── Etape 3 : cross-encoder neuronal (NEW-1) ──────────────────────────
    mode_confiance = "rrf"   # sera remplace par "ce" si le cross-encoder fonctionne
    if filtres.use_reranker:
        ce_resultats = cross_encoder_reranker(question, rerankes, CROSS_ENCODER_TOP_N)
        # ce_resultats : [(cid, ce_sigmoid, score_booste, score_rrf_brut, chunk)]
        # Si ce_sigmoid == -1 (cross-encoder indispo), on garde l'ordre RRF
        if ce_resultats and ce_resultats[0][1] >= 0:
            # Re-trier les TOP_N par score CE, le reste garde l'ordre RRF booste
            reste = rerankes[CROSS_ENCODER_TOP_N:]
            # Convertir reste au format 5-tuple avec ce_sigmoid=-1 pour uniformite
            reste_5 = [(cid, -1.0, sb, srb, chunk) for cid, sb, srb, chunk in reste]
            rerankes_5 = ce_resultats + reste_5
            mode_confiance = "ce"
        else:
            # Cross-encoder indispo : convertir en 5-tuple avec ce=-1
            rerankes_5 = [(cid, -1.0, sb, srb, chunk) for cid, sb, srb, chunk in rerankes]
    else:
        rerankes_5 = [(cid, -1.0, sb, srb, chunk) for cid, sb, srb, chunk in rerankes]

    # ── Etape 4 : selection finale top-k avec filtres ─────────────────────
    MIN_SOURCES_ANNEE_AVANT_FALLBACK = max(2, top_k // 2)

    sources: List[Dict] = []
    parents_deja_inclus: set = set()
    textes_deja_inclus:  set = set()
    rejetees_filtre_annee = 0
    nb_sources_bonne_annee = 0

    for chunk_id, ce_sigmoid, score_booste, score_brut, chunk in rerankes_5:
        if len(sources) >= top_k:
            break

        chunk_annee = chunk.get("annee")
        if annee_jo is not None and chunk_annee != annee_jo:
            if nb_sources_bonne_annee >= MIN_SOURCES_ANNEE_AVANT_FALLBACK:
                rejetees_filtre_annee += 1
                continue

        parent_id = chunk.get("parent_id")
        if expansion_contexte and parent_id and parent_id in parents:
            if parent_id in parents_deja_inclus:
                continue
            parent = parents[parent_id]
            texte  = parent.get("texte", _texte_chunk(chunk))
            titre  = chunk.get("parent_titre") or chunk.get("titre", "")
            parents_deja_inclus.add(parent_id)
        else:
            texte = _texte_chunk(chunk)
            titre = chunk.get("titre", "")

        texte_cle = texte[:200]
        if texte_cle in textes_deja_inclus:
            continue
        textes_deja_inclus.add(texte_cle)

        if annee_jo is not None and chunk_annee == annee_jo:
            nb_sources_bonne_annee += 1

        sources.append({
            "texte":          texte,
            "annee":          chunk_annee,
            "numero_jo":      chunk.get("numero_jo"),
            "type_texte":     chunk.get("type_texte", ""),
            "titre":          titre,
            "langue":         chunk.get("langue", "fr"),
            "score_ce":       round(ce_sigmoid, 4) if ce_sigmoid >= 0 else None,
            "score_rrf":      round(score_booste, 4),
            "score_rrf_brut": round(score_brut, 4),
            "id_origine":     chunk_id,
            "fallback_annee": (annee_jo is not None and chunk_annee != annee_jo),
        })

    # ── Etape 5 : calcul de la confiance ──────────────────────────────────
    if not sources:
        return ResultatRetrieval(sources=[], confiance="rejet", score_top1=0.0, meta={})

    top = sources[0]
    if mode_confiance == "ce" and top["score_ce"] is not None:
        score_pour_confiance = top["score_ce"]
        score_affiche        = top["score_ce"]
    else:
        score_pour_confiance = top["score_rrf_brut"]
        score_affiche        = top["score_rrf"]
        mode_confiance       = "rrf"

    confiance = score_confiance(score_pour_confiance, mode=mode_confiance)

    return ResultatRetrieval(
        sources=sources,
        confiance=confiance,
        score_top1=score_affiche,
        meta={
            "langue_filtre":          langue,
            "annee_jo_filtre":        annee_jo,
            "candidats_pool":         len(bruts),
            "nb_sources_bonne_annee": nb_sources_bonne_annee,
            "rejetees_apres_annee":   rejetees_filtre_annee,
            "seuil_rrf":              filtres.seuil_rrf,
            "mode_confiance":         mode_confiance,
            "score_top1_ce":          round(top["score_ce"], 4) if top["score_ce"] is not None else None,
            "score_top1_rrf_brut":    round(top["score_rrf_brut"], 4),
        },
    )


# ================================================================
# GENERATION
# ================================================================

def appeler_groq(prompt: str, model_index: int = 0) -> Optional[str]:
    import requests

    if not GROQ_API_KEY:
        print("[ERREUR] GROQ_API_KEY manquante dans .env")
        sys.exit(1)
    if model_index >= len(GROQ_MODELS):
        return None

    model = GROQ_MODELS[model_index]
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": GROQ_MAX_TOKENS,
        "temperature": GROQ_TEMPERATURE,
        "top_p": 0.9,
    }
    try:
        r = requests.post(GROQ_URL, headers=headers, json=payload, timeout=30)
        if r.status_code == 429:
            wait = float(r.headers.get("retry-after", 15))
            wait = min(wait, 60)
            print(f"  Rate limit {model}, pause {wait:.0f}s puis fallback modele suivant...")
            time.sleep(wait)
            # On passe au modele suivant apres le rate-limit : rappeler le meme
            # modele est inutile, il sera toujours throttle. On incremente.
            return appeler_groq(prompt, model_index + 1)
        if r.status_code != 200:
            print(f"  {model} a echoue (HTTP {r.status_code}), fallback...")
            return appeler_groq(prompt, model_index + 1)
        choices = r.json().get("choices") or []
        if not choices:
            return appeler_groq(prompt, model_index + 1)
        return choices[0].get("message", {}).get("content", "").strip()
    except requests.exceptions.Timeout:
        print(f"  Timeout {model} (30s), fallback...")
        return appeler_groq(prompt, model_index + 1)
    except Exception as e:
        print(f"  Erreur Groq ({model}) : {e}")
        return appeler_groq(prompt, model_index + 1)


def construire_prompt(question: str, sources: List[Dict], langue: str) -> str:
    blocs = []
    for i, s in enumerate(sources, 1):
        if langue == "ar":
            ref = f"[المصدر {i}] JO {s.get('annee', '?')} n°{s.get('numero_jo', '?')}"
            if s.get("fallback_annee"):
                ref += " [تنبيه: هذا المصدر من سنة مختلفة عن السنة المطلوبة]"
        else:
            ref = f"[Source {i}] JO {s.get('annee', '?')} n°{s.get('numero_jo', '?')}"
            if s.get("fallback_annee"):
                ref += " [ATTENTION : source d'une autre annee que celle demandee]"
        if s.get("titre"):
            ref += f" — {s['titre'][:100]}"
        blocs.append(f"{ref}\n{s['texte'][:1500]}")
    contexte = "\n\n---\n\n".join(blocs)

    if langue == "ar":
        return f"""أنت مساعد قانوني متخصص في القانون الجزائري. أجب على السؤال التالي بالاستناد فقط إلى المصادر المقدمة أدناه.

قواعد صارمة:
1. أجب فقط بناءً على المصادر المقدمة، لا تستخدم أي معرفة عامة خارجية.
2. لكل معلومة في إجابتك، أشر إلى المصدر باستخدام الصيغة [المصدر N].
3. إذا كانت المصادر لا تحتوي على معلومات كافية للإجابة، قل ذلك بوضوح بدلاً من التخمين.
4. أجب بالعربية فقط — ممنوع استخدام كلمات إنجليزية أو فرنسية أو أي حروف لاتينية في الإجابة.
5. اذكر التفاصيل الموجودة في المصادر: التاريخ، الأطراف، موضوع المرسوم، والنشر في الجريدة الرسمية إن وُجد.
6. ممنوع منعاً باتاً ذكر أي تاريخ أو رقم أو اسم طرف لم يرد حرفياً في نص المصادر أدناه — لا تستنتج ولا تكمّل من ذاكرتك.
7. لا تنسخ النصوص القانونية حرفياً — لخّص بأسلوبك الخاص مع الإشارة للمصدر.

المصادر:
{contexte}

السؤال: {question}

الإجابة (مع الإشارة إلى المصادر):"""

    return f"""Tu es un assistant juridique specialise en droit algerien. Reponds a la question suivante en te basant UNIQUEMENT sur les sources fournies ci-dessous.

Regles strictes :
1. Reponds uniquement a partir des sources fournies, n'utilise aucune connaissance generale externe.
2. Pour chaque information de ta reponse, indique la source avec la notation [Source N].
3. Si les sources ne contiennent pas assez d'information pour repondre, dis-le clairement plutot que de deviner.
4. Reponds en francais uniquement.
5. Cite les details disponibles : dates, parties, objet du texte, publication au JO si present.
6. INTERDIT de mentionner toute date, tout chiffre ou tout nom de partie qui n'apparait pas textuellement dans les sources ci-dessous.
7. Ne recopie pas les textes juridiques mot pour mot — reformule et synthétise, en citant [Source N].

Sources :
{contexte}

Question : {question}

Reponse (avec citation des sources) :"""


def repondre(
    question: str,
    index_hybride: IndexHybride,
    parents: Dict[str, Dict],
    top_k: int = DEFAULT_TOP_K,
    filtres: Optional[FiltresRetrieval] = None,
    expansion_contexte: bool = True,
) -> Dict:
    langue_detectee = (filtres.langue if filtres else None) or detecter_langue(question)
    if filtres is None:
        filtres = FiltresRetrieval(langue=langue_detectee)
    elif filtres.langue is None:
        filtres.langue = langue_detectee

    if filtres.annee_jo is None and filtres.filtre_annee_actif:
        filtres.annee_jo = extraire_annee_jo(question)

    retrieval = recuperer_contexte(
        index_hybride, parents, question, top_k, filtres, expansion_contexte
    )
    sources = retrieval.sources

        # ── Bloc 1 : AUCUNE SOURCE ─────────────────────────────────────────────
    if not sources:
        msg_vide = (
            "لم يتم العثور على أي مصدر ذي صلة بهذا السؤال في قاعدة البيانات."
            if langue_detectee == "ar"
            else "Aucune source pertinente n'a ete trouvee dans la base pour cette question."
        )
        return {
            "question": question,
            "langue": langue_detectee,
            "reponse": msg_vide,
            "sources": [],
            "nb_sources": 0,
            "confiance": "rejet",
            "retrieval": retrieval.meta,
        }

    # ---- ICI : après le bloc `if not sources` -----------------------------
    # Ce code n'est exécuté que s'il y a des sources (sinon on est déjà sorti)
    top_ce = retrieval.meta.get("score_top1_ce")
    if top_ce is not None and top_ce < SEUIL_CE_REFUS_AUTO:
        msg_refus = (
            "لا تتوفر معلومات كافية وذات صلة في المصادر المتاحة للإجابة على هذا السؤال."
            if langue_detectee == "ar"
            else "Je ne dispose pas d'informations suffisamment pertinentes dans les sources disponibles pour répondre à cette question."
        )
        return {
            "question": question,
            "langue": langue_detectee,
            "reponse": msg_refus,
            "sources": [],
            "nb_sources": 0,
            "confiance": "rejet",
            "score_top1": top_ce,
            "retrieval": retrieval.meta,
        }

    # Ensuite vient le bloc `if filtres.strict_confidence ...`
    if filtres.strict_confidence and retrieval.confiance == "faible":
        msg_faible = (
            "تم العثور على مصادر لكن درجة الثقة منخفضة — لا يمكن توليد إجابة موثوقة. "
            "حاول صياغة السؤال بشكل أدق (سنة الجريدة، الموضوع، رقم المرسوم)."
            if langue_detectee == "ar"
            else "Sources trouvees mais confiance faible — reponse non generee. "
            "Precisez l'annee JO, le sujet ou le numero de texte."
        )
        return {
            "question": question,
            "langue": langue_detectee,
            "reponse": msg_faible,
            "sources": [
                {
                    "numero":         i + 1,
                    "annee":          s.get("annee"),
                    "numero_jo":      s.get("numero_jo"),
                    "titre":          s.get("titre", ""),
                    "score_rrf":      s.get("score_rrf"),
                    "score_rrf_brut": s.get("score_rrf_brut"),
                    "fallback_annee": s.get("fallback_annee", False),
                    "extrait":        s["texte"][:200].replace("\n", " "),
                }
                for i, s in enumerate(sources)
            ],
            "nb_sources":  len(sources),
            "confiance":   retrieval.confiance,
            "score_top1":  retrieval.score_top1,
            "retrieval":   retrieval.meta,
        }

    prompt = construire_prompt(question, sources, langue_detectee)
    reponse_brute = appeler_groq(prompt)

    if reponse_brute is None:
        msg_err = (
            "تعذر توليد الإجابة (خطأ في خدمة Groq)."
            if langue_detectee == "ar"
            else "Impossible de generer la reponse (erreur Groq)."
        )
        reponse_brute = msg_err

    return {
        "question": question,
        "langue": langue_detectee,
        "reponse": reponse_brute,
        "sources": [
            {
                "numero":          i + 1,
                "annee":           s.get("annee"),
                "numero_jo":       s.get("numero_jo"),
                "titre":           s.get("titre", ""),
                "score_rrf":       s.get("score_rrf"),        # avec bonus
                "score_rrf_brut":  s.get("score_rrf_brut"),  # sans bonus
                "fallback_annee":  s.get("fallback_annee", False),
                "extrait":         s["texte"][:200].replace("\n", " "),
            }
            for i, s in enumerate(sources)
        ],
        "nb_sources":  len(sources),
        "confiance":   retrieval.confiance,
        "score_top1":  retrieval.score_top1,
        "retrieval":   retrieval.meta,
    }


def afficher_resultat(resultat: Dict):
    print("\n" + "=" * 70)
    print(f"QUESTION ({resultat['langue'].upper()}) : {resultat['question']}")
    conf  = resultat.get("confiance", "?")
    score = resultat.get("score_top1")
    meta  = resultat.get("retrieval") or {}
    mode  = meta.get("mode_confiance", "rrf")

    if score is not None:
        ce_str  = f"CE={meta['score_top1_ce']}" if meta.get("score_top1_ce") is not None else ""
        rrf_str = f"RRF_brut={meta.get('score_top1_rrf_brut', '?')}"
        detail  = f"{ce_str}, {rrf_str}" if ce_str else rrf_str
        print(f"CONFIANCE : {conf} [{mode}] (top-1 : {detail})")

    if meta.get("annee_jo_filtre"):
        nb_ok = meta.get("nb_sources_bonne_annee", "?")
        print(f"FILTRE ANNEE JO : {meta['annee_jo_filtre']} ({nb_ok} sources correspondantes)")
    if meta.get("langue_filtre"):
        print(f"FILTRE LANGUE   : {meta['langue_filtre']}")
    if meta.get("candidats_pool") is not None:
        print(f"POOL CANDIDATS  : {meta['candidats_pool']} chunks apres seuil RRF")
    print("=" * 70)
    print(f"\n{resultat['reponse']}\n")

    if resultat["sources"]:
        print("-" * 70)
        print(f"SOURCES ({resultat['nb_sources']}) :")
        for s in resultat["sources"]:
            fallback = " [FALLBACK hors-annee]" if s.get("fallback_annee") else ""
            ce_s     = f"CE={s['score_ce']}, " if s.get("score_ce") is not None else ""
            print(
                f"  [Source {s['numero']}] JO {s.get('annee','?')} "
                f"n°{s.get('numero_jo','?')} — {s.get('titre','')[:55]} "
                f"({ce_s}RRF={s.get('score_rrf')}, brut={s.get('score_rrf_brut')})"
                f"{fallback}"
            )
    print("=" * 70)
    # Ajouter après la liste des sources :
    annees = sorted(set(s.get("annee") for s in resultat["sources"] if s.get("annee")))
    if len(annees) > 1:
        print(f"  [INFO] Sources issues de {len(annees)} années différentes : {annees}")


def main():
    parser = argparse.ArgumentParser(
        description="Phase 5 v4 — Pipeline RAG JORADP (cross-encoder + normalisation AR)"
    )
    parser.add_argument("question", type=str, help="Question juridique (FR ou AR)")
    parser.add_argument(
        "--collection", type=str, default=DEFAULT_COLLECTION,
        help=f"Collection chunking (defaut: {DEFAULT_COLLECTION})",
    )
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K,
        help=f"Nombre de sources (defaut: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--lang", type=str, default=None, choices=["fr", "ar"],
        help="Force la langue retrieval/reponse",
    )
    parser.add_argument(
        "--annee", type=int, default=None,
        help="Force le filtre annee JO (metadata), ex. 1980",
    )
    parser.add_argument(
        "--no-filtre-annee", action="store_true",
        help="Desactive l'extraction/filtre annee depuis la question",
    )
    parser.add_argument(
        "--seuil-rrf", type=float, default=SEUIL_SCORE_RRF_MIN,
        help=f"Seuil RRF minimal (defaut: {SEUIL_SCORE_RRF_MIN})",
    )
    parser.add_argument(
        "--strict-confidence", action="store_true",
        help="Ne pas appeler le LLM si confiance faible",
    )
    parser.add_argument(
        "--no-reranker", action="store_true",
        help="Desactive le cross-encoder (plus rapide, qualite v3)",
    )
    parser.add_argument(
        "--no-context-expansion", action="store_true",
        help="Desactive l'expansion Small2Big (texte enfant)",
    )
    parser.add_argument("--json", action="store_true", help="Sortie JSON")
    args = parser.parse_args()

    if not GROQ_API_KEY:
        print("[ERREUR] GROQ_API_KEY manquante dans .env")
        sys.exit(1)

    import phase4_benchmark_v4 as p4

    p4.COLLECTION_DENSE = args.collection

    index_bm25 = IndexBM25(args.collection)
    index_dense = IndexDense()
    if not index_bm25.charger() or not index_dense.charger():
        print(f"[ERREUR] Index manquants pour '{args.collection}'.")
        print(f"  python phase4_benchmark_v4.py --collection {args.collection} --build")
        sys.exit(1)

    index_hybride = IndexHybride(index_bm25, index_dense)
    parents = charger_parents() if not args.no_context_expansion else {}

    filtres = FiltresRetrieval(
        langue=args.lang,
        annee_jo=args.annee,
        filtre_annee_actif=not args.no_filtre_annee,
        seuil_rrf=args.seuil_rrf,
        strict_confidence=args.strict_confidence,
        use_reranker=not args.no_reranker,
    )

    resultat = repondre(
        args.question,
        index_hybride,
        parents,
        top_k=args.top_k,
        filtres=filtres,
        expansion_contexte=not args.no_context_expansion,
    )

    if args.json:
        print(json.dumps(resultat, ensure_ascii=False, indent=2))
    else:
        afficher_resultat(resultat)


if __name__ == "__main__":
    main()