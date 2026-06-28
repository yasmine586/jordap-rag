#!/usr/bin/env python3
"""
Phase 4 — Benchmark de 3 methodes d'indexation sur le JORADP
=============================================================

Methodes comparees :
  A) BM25           : indexation par mots-cles (Elasticsearch-like)
  B) Dense          : vecteurs semantiques (multilingual-e5-small + Qdrant)
  C) Hybride        : BM25 + Dense fusionnes par Reciprocal Rank Fusion (RRF)

Livrable : tableau comparatif Hit@1 / Hit@3 / Hit@5 / MRR
           sur le golden dataset charge depuis data/golden_dataset/question.json

Installation :
  pip install sentence-transformers qdrant-client rank-bm25 tqdm

Usage :
  python phase4_benchmark.py --chunks data/chunks/all_chunks_fixed.json --collection jo_fixed --build
  python phase4_benchmark.py --build      # utilise les valeurs par défaut (all_chunks.json / jo_dense)
  python phase4_benchmark.py --bench
  python phase4_benchmark.py --search "creation SARL" --method hybride
"""

import json
import math
import time
import pickle
import argparse
import re
import sys
import hashlib
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

# ================================================================
# VERIFICATION DES DEPENDANCES
# ================================================================

def verifier_dependances():
    """Vérifie que tous les packages requis sont installés."""
    manquants = []
    for pkg, import_name in [
        ("rank-bm25",            "rank_bm25"),
        ("sentence-transformers","sentence_transformers"),
        ("qdrant-client",        "qdrant_client"),
        ("tqdm",                 "tqdm"),
    ]:
        try:
            __import__(import_name)
        except ImportError:
            manquants.append(pkg)
    if manquants:
        print("[ERREUR] Packages manquants. Installe-les avec :")
        print(f"  pip install {' '.join(manquants)}")
        sys.exit(1)


# ================================================================
# CONFIGURATION (valeurs par défaut, redéfinies par les arguments)
# ================================================================

CHUNKS_FILE = Path("data/chunks/all_chunks.json")
COLLECTION_DENSE = "jo_dense"

GOLDEN_FILE     = Path("data/golden_dataset/questions.json")
INDEX_DIR       = Path("data/index")
QDRANT_PATH     = Path("data/qdrant")
# Rapport rangé avec les chunks évalués, pas dans un dossier "results"
# séparé : data/chunks/rapport_chunking/rapport_<collection>.json
RAPPORT_DIR     = Path("data/chunks/rapport_chunking")
RAPPORT_FILE    = RAPPORT_DIR / "rapport_benchmark_indexation.json"

MODEL_NAME = "intfloat/multilingual-e5-small"
VECTOR_DIM = 384
BATCH_SIZE         = 64
TOP_K              = 5
RRF_K              = 20

# ================================================================
# CHARGEMENT DU GOLDEN DATASET
# ================================================================

def charger_golden_dataset() -> List[Dict]:
    """Charge le golden dataset depuis le fichier JSON externe."""
    if not GOLDEN_FILE.exists():
        print(f"[ERREUR] Golden dataset introuvable : {GOLDEN_FILE}")
        sys.exit(1)
    data = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        print(f"[ERREUR] {GOLDEN_FILE} doit contenir une liste non vide.")
        sys.exit(1)

    n_gt = sum(1 for q in data if q.get("source_chunk_id"))
    print(f"  {len(data)} questions chargees depuis {GOLDEN_FILE}")
    print(f"  Evaluation : {n_gt} avec ground truth (source_chunk_id), "
          f"{len(data) - n_gt} sans critere\n")
    return data


# ================================================================
# UTILITAIRES COMMUNS
# ================================================================

def charger_chunks() -> List[Dict]:
    global CHUNKS_FILE
    if not CHUNKS_FILE.exists():
        print(f"[ERREUR] {CHUNKS_FILE} introuvable. Lance phase3_v2.py d'abord.")
        sys.exit(1)
    print(f"Chargement des chunks depuis {CHUNKS_FILE}...")
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    print(f"  {len(chunks)} chunks charges\n")
    return chunks


def tokeniser(texte: str, langue: str = "fr") -> List[str]:
    """
    Tokenisation simple pour BM25.
    FR : minuscules + suppression stopwords basiques
    AR : minuscules arabes + suppression des mots outils
    """
    texte = texte.lower()

    if langue == "ar":
        texte = re.sub(r"[^\u0600-\u06ff\s]", " ", texte)
        tokens = texte.split()
        stopwords_ar = {
            "في", "من", "على", "إلى", "عن", "مع", "هذا", "هذه", "التي",
            "الذي", "ان", "أن", "كان", "كانت", "وهو", "وهي", "أو", "و",
            "ب", "ل", "ف", "ك", "لا", "ما", "هو", "هي",
        }
        return [t for t in tokens if t not in stopwords_ar and len(t) > 2]
    else:
        texte = re.sub(r"[^a-z0-9àâäéèêëîïôùûüç\s]", " ", texte)
        tokens = texte.split()
        stopwords_fr = {
            "le", "la", "les", "de", "du", "des", "un", "une", "et", "en",
            "au", "aux", "que", "qui", "par", "sur", "dans", "pour", "est",
            "son", "sa", "ses", "ce", "se", "si", "ne", "pas", "plus",
            "ou", "il", "elle", "ils", "elles", "je", "tu", "nous", "vous",
            "avec", "comme", "mais", "donc", "car", "ni", "or",
        }
        return [t for t in tokens if t not in stopwords_fr and len(t) > 2]


def _ngrams(tokens: List[str], n: int = 3) -> set:
    """N-grammes de mots consécutifs (set, pour le calcul de recouvrement)."""
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def _recouvrement_ngrammes(ref: str, chunk_text: str, langue: str = "fr", n: int = 3) -> float:
    """
    Score de pertinence combinant deux signaux, normalises par min(ref, chunk) :
      - score_mots   : recouvrement bag-of-words (robuste aux petits chunks
                        et aux coupures de frontiere)
      - score_ng     : recouvrement de trigrammes (continuite textuelle,
                        evite qu'un simple squelette administratif partage
                        - "Decret executif portant... agence nationale...
                        conseil..." - suffise a valider un chunk hors-sujet)

    Le score final est la MOYENNE des deux, pas le max ni le score_mots
    seul : un bon score_mots sans aucune continuite de trigrammes (texte
    different qui partage juste du vocabulaire juridique generique) est
    tire vers le bas ; un petit chunk pertinent mais coupe a la frontiere
    (score_ng bas par manque de trigrammes possibles, score_mots haut)
    reste tire vers le haut par son bon score_mots. Aucun des deux signaux
    seul n'etait fiable (cf. historique : pur trigramme normalise par ref
    => biais anti-petits-chunks ; pur trigramme normalise par min => chute
    a 0 sur petits chunks en bordure ; pur bag-of-words => faux positifs
    sur formules administratives generiques).
    """
    tokens_ref = tokeniser(ref, langue)
    tokens_chunk = tokeniser(chunk_text, langue)

    set_ref = set(tokens_ref)
    set_chunk = set(tokens_chunk)
    denom_mots = min(len(set_ref), len(set_chunk))
    if denom_mots == 0:
        return 0.0
    score_mots = len(set_ref & set_chunk) / denom_mots

    if len(tokens_ref) < n or len(tokens_chunk) < n:
        # Trop court pour des trigrammes : le bag-of-words est le seul
        # signal disponible, mais on le penalise legerement (pas de
        # confirmation de continuite possible) pour rester prudent sur
        # les chunks ultra-courts.
        return score_mots * 0.85

    ngrams_ref = _ngrams(tokens_ref, n)
    ngrams_chunk = _ngrams(tokens_chunk, n)
    denom_ng = min(len(ngrams_ref), len(ngrams_chunk))
    score_ng = (len(ngrams_ref & ngrams_chunk) / denom_ng) if denom_ng else 0.0

    return (score_mots + score_ng) / 2


# Seuil de recouvrement au-dela duquel un chunk est considere pertinent.
# Remonte de 0.30 a 0.35 par rapport a l'ancienne version : avec la
# nouvelle formule (moyenne bag-of-words + trigrammes, normalisee par
# min(ref, chunk)), un faux positif typique - deux textes qui partagent
# uniquement un squelette administratif generique ("Decret executif
# portant... agence nationale... conseil...") sans etre sur le meme sujet
# - mesure autour de 0.33. 0.35 garde une marge de securite contre ce cas
# tout en laissant les vrais petits chunks pertinents (qui scorent 1.0
# meme coupes a la frontiere) largement au-dessus.
# Surchargeable sans toucher au code :
#   set SEUIL_RECOUVREMENT=0.40   (PowerShell : $env:SEUIL_RECOUVREMENT="0.40")
import os
SEUIL_RECOUVREMENT = float(os.environ.get("SEUIL_RECOUVREMENT", "0.35"))


def _chunk_est_pertinent(chunk: Dict, q: Dict) -> bool:
    # 1. Comparaison par ID exact (prioritaire, si disponible)
    if q.get("source_chunk_id") and chunk.get("id") == q.get("source_chunk_id"):
        return True

    # 2. Fallback : recouvrement de n-grammes sur le texte COMPLET (pas
    # seulement un préfixe). L'ancienne version comparait uniquement les
    # 300 premiers caractères de reference_text et du chunk en substring
    # exact — un critère trop rigide : un simple décalage entre la fenêtre
    # du golden dataset et les bornes du chunk réel (inévitable puisque
    # les méthodes de chunking ne découpent jamais aux mêmes endroits)
    # suffisait à faire échouer le matching même quand le chunk contenait
    # bel et bien le passage pertinent, d'où le pattern tout-ou-rien
    # observé (BM25/Dense/Hybride à 0.00 ou 1.00 ensemble, jamais entre
    # les deux).
    ref = q.get("reference_text", "") or q.get("source_texte_preview", "")
    if not ref:
        return False
    chunk_text = chunk.get("texte", "")
    if not chunk_text:
        return False

    langue = q.get("langue", "fr")
    score = _recouvrement_ngrammes(ref, chunk_text, langue)
    return score >= SEUIL_RECOUVREMENT


def hit_at_k(chunks_retournes: List[Dict], q: Dict, k: int) -> float:
    """
    Hit@k : 1.0 si au moins 1 chunk pertinent dans les k premiers, sinon 0.0.
    """
    return 1.0 if any(_chunk_est_pertinent(c, q) for c in chunks_retournes[:k]) else 0.0


def reciprocal_rank(chunks_retournes: List[Dict], q: Dict) -> float:
    """
    Reciprocal Rank : 1/rang du premier chunk pertinent, 0 si non trouve.
    """
    for rang, chunk in enumerate(chunks_retournes, 1):
        if _chunk_est_pertinent(chunk, q):
            return 1.0 / rang
    return 0.0


# ================================================================
# METHODE A — BM25
# ================================================================

class IndexBM25:
    def __init__(self, collection_name: str):
        self.collection_name = collection_name
        self.chunks = []
        self.bm25 = None
        self._charge = False
        self.index_file = INDEX_DIR / f"bm25_index_{collection_name}.pkl"

    def construire(self, chunks: List[Dict]):
        from rank_bm25 import BM25Okapi
        print("Construction index BM25...")
        t0 = time.time()
        self.chunks = chunks
        corpus_tokens = [tokeniser(c["texte"], c.get("langue", "fr")) for c in chunks]
        self.bm25 = BM25Okapi(corpus_tokens)
        self._charge = True
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        with open(self.index_file, "wb") as f:
            pickle.dump({"chunks": self.chunks, "bm25": self.bm25}, f)
        print(f"  Index BM25 construit en {time.time()-t0:.1f}s")
        print(f"  Sauvegarde : {self.index_file}\n")

    def charger(self) -> bool:
        if not self.index_file.exists():
            return False
        print(f"Chargement index BM25 depuis {self.index_file}...")
        with open(self.index_file, "rb") as f:
            data = pickle.load(f)
        self.chunks = data["chunks"]
        self.bm25 = data["bm25"]
        self._charge = True
        print(f"  {len(self.chunks)} chunks charges\n")
        return True


    def rechercher(
        self,
        question: str,
        top_k: int = TOP_K,
        langue: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        """Retourne [(chunk_id, score_bm25), ...]"""
        if not self._charge:
            raise RuntimeError("Index BM25 non charge.")

        tokens_q = tokeniser(question, langue or "fr")
        scores   = self.bm25.get_scores(tokens_q)

        indices = range(len(self.chunks))
        if langue:
            indices = [i for i, c in enumerate(self.chunks) if c.get("langue") == langue]

        resultats = sorted(
            [(i, scores[i]) for i in indices if scores[i] > 0],
            key=lambda x: -x[1],
        )[:top_k]

        return [(self.chunks[i]["id"], score) for i, score in resultats]

    def rechercher_chunks(
        self, question: str, top_k: int = TOP_K, langue: Optional[str] = None
    ) -> List[Dict]:
        id_map = {c["id"]: c for c in self.chunks}
        return [
            id_map[cid]
            for cid, _ in self.rechercher(question, top_k, langue)
            if cid in id_map
        ]


# ================================================================
# METHODE B — DENSE (multilingual-e5-small + Qdrant)
# ================================================================

class IndexDense:
    """
    Indexation par vecteurs semantiques.
    """

    def __init__(self):
        self.model   = None
        self.client  = None
        self.chunks  : List[Dict] = []

    def _charger_modele(self):
        if self.model is not None:
            return
        from sentence_transformers import SentenceTransformer
        print(f"Chargement modele {MODEL_NAME}...")
        print("  (Premier lancement : ~2.2 Go a telecharger)\n")
        t0 = time.time()
        self.model = SentenceTransformer(MODEL_NAME)
        print(f"  Modele charge en {time.time()-t0:.1f}s\n")

    def _init_qdrant(self):
        if self.client is not None:
            return
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams
        QDRANT_PATH.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(QDRANT_PATH))

        collections = [c.name for c in self.client.get_collections().collections]
        if COLLECTION_DENSE not in collections:
            self.client.create_collection(
                collection_name=COLLECTION_DENSE,
                vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
            )

    def _encoder(self, textes: List[str], est_query: bool = False) -> List[List[float]]:
        """Encode avec le prefixe E5 obligatoire."""
        prefixe = "query: " if est_query else "passage: "
        textes_p = [prefixe + t.replace("\n", " ").strip()[:512] for t in textes]
        vecteurs = self.model.encode(
            textes_p,
            normalize_embeddings=True,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
        )
        return vecteurs.tolist()

    def construire(self, chunks: List[Dict]):
        from qdrant_client.models import PointStruct
        from tqdm import tqdm

        self._charger_modele()
        self._init_qdrant()
        self.chunks = chunks

        nb_existants = self.client.count(COLLECTION_DENSE).count
        if nb_existants == len(chunks):
            print(f"Index Dense deja complet ({nb_existants} vecteurs). Rien a faire.\n")
            return

        print(f"Construction index Dense ({len(chunks)} chunks)...")
        t0 = time.time()

        for debut in tqdm(range(0, len(chunks), BATCH_SIZE), desc="Indexation Dense"):
            batch    = chunks[debut : debut + BATCH_SIZE]
            textes   = [c["texte"] for c in batch]
            vecteurs = self._encoder(textes, est_query=False)

            points = [
                PointStruct(
                    id=int(hashlib.sha256(c["id"].encode()).hexdigest()[:15], 16),
                    vector=v,
                    payload={
                        "chunk_id":    c["id"],
                        "texte":       c["texte"],
                        "langue":      c.get("langue", ""),
                        "annee":       c.get("annee"),
                        "numero_jo":   c.get("numero_jo"),
                        "type_texte":  c.get("type_texte", ""),
                        "numero_texte":c.get("numero_texte"),
                        "titre":       c.get("titre", ""),
                        "nb_tokens":   c.get("nb_tokens", 0),
                    },
                )
                for c, v in zip(batch, vecteurs)
            ]
            self.client.upsert(collection_name=COLLECTION_DENSE, points=points, wait=True)

        print(f"  Index Dense construit en {time.time()-t0:.1f}s")
        print(f"  {self.client.count(COLLECTION_DENSE).count} vecteurs dans Qdrant\n")

    def charger(self) -> bool:
        self._init_qdrant()
        nb = self.client.count(COLLECTION_DENSE).count
        if nb == 0:
            return False
        print(f"Index Dense : {nb} vecteurs dans Qdrant\n")
        return True

    def _search_qdrant(
        self,
        vecteur_q: List[float],
        top_k: int,
        langue: Optional[str],
    ):
        filtre = None
        if langue:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            filtre = Filter(
                must=[FieldCondition(key="langue", match=MatchValue(value=langue))]
            )

        reponse = self.client.query_points(
            collection_name=COLLECTION_DENSE,
            query=vecteur_q,
            limit=top_k,
            query_filter=filtre,
            with_payload=True,
        )
        return reponse.points

    def rechercher(
        self,
        question: str,
        top_k: int = TOP_K,
        langue: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        """Retourne [(chunk_id, score_cosine), ...]"""
        self._charger_modele()
        vecteur_q = self._encoder([question], est_query=True)[0]
        resultats  = self._search_qdrant(vecteur_q, top_k, langue)
        return [(r.payload["chunk_id"], r.score) for r in resultats]

    def rechercher_chunks(
        self, question: str, top_k: int = TOP_K, langue: Optional[str] = None
    ) -> List[Dict]:
        """Retourne les chunks avec la cle 'id' normalisee pour l'evaluation."""
        self._charger_modele()
        vecteur_q = self._encoder([question], est_query=True)[0]
        resultats  = self._search_qdrant(vecteur_q, top_k, langue)
        chunks = []
        for r in resultats:
            c = dict(r.payload)
            c["id"] = c["chunk_id"]  # <-- FIX : normalise l'ID pour le benchmark
            chunks.append(c)
        return chunks


# ================================================================
# METHODE C — HYBRIDE (BM25 + Dense avec RRF)
# ================================================================

class IndexHybride:
    """
    Fusion des resultats BM25 et Dense par Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, index_bm25: IndexBM25, index_dense: IndexDense):
        self.bm25  = index_bm25
        self.dense = index_dense

    def _rrf(
        self,
        liste_bm25:  List[Tuple[str, float]],
        liste_dense: List[Tuple[str, float]],
        k: int = RRF_K,
    ) -> List[Tuple[str, float]]:
        """Reciprocal Rank Fusion des deux listes de resultats."""
        scores: Dict[str, float] = defaultdict(float)

        for rang, (chunk_id, _) in enumerate(liste_bm25):
            scores[chunk_id] += 1.0 / (k + rang + 1)

        for rang, (chunk_id, _) in enumerate(liste_dense):
            scores[chunk_id] += 1.0 / (k + rang + 1)

        return sorted(scores.items(), key=lambda x: -x[1])

    def rechercher(
        self,
        question: str,
        top_k: int = TOP_K,
        langue: Optional[str] = None,
    ) -> List[Tuple[str, float]]:
        """Retourne [(chunk_id, score_rrf), ...]"""
        n_candidats = top_k * 3

        res_bm25  = self.bm25.rechercher(question,  n_candidats, langue)
        res_dense = self.dense.rechercher(question, n_candidats, langue)

        fusionnes = self._rrf(res_bm25, res_dense)
        return fusionnes[:top_k]

    def rechercher_chunks(
        self, question: str, top_k: int = TOP_K, langue: Optional[str] = None
    ) -> List[Dict]:
        resultats = self.rechercher(question, top_k, langue)
        chunk_ids = [cid for cid, _ in resultats]

        id_to_chunk: Dict[str, Dict] = {}
        for cid in chunk_ids:
            for c in self.bm25.chunks:
                if c["id"] == cid:
                    id_to_chunk[cid] = c
                    break

        return [id_to_chunk[cid] for cid in chunk_ids if cid in id_to_chunk]


# ================================================================
# BENCHMARK
# ================================================================

def lancer_benchmark(
    index_bm25: IndexBM25,
    index_dense: IndexDense,
    index_hybride: IndexHybride,
) -> dict:
    """
    Lance le benchmark sur le golden dataset et retourne le rapport complet.
    """
    golden_dataset = charger_golden_dataset()

    print("\n" + "=" * 70)
    print("BENCHMARK — COMPARAISON DES 3 METHODES D'INDEXATION")
    print("=" * 70)
    print(f"Questions  : {len(golden_dataset)}")
    print(f"Metriques  : Hit@1, Hit@3, Hit@5, MRR\n")

    methodes = {
        "BM25":    index_bm25,
        "Dense":   index_dense,
        "Hybride": index_hybride,
    }

    resultats_par_methode: Dict[str, Dict] = {
        m: {"h1": [], "h3": [], "h5": [], "rr": []} for m in methodes
    }
    details = []

    for q in golden_dataset:
        mode_eval = "GT" if q.get("source_chunk_id") else "KW"
        ligne = {
            "id":         q["id"],
            "question":   q["question"][:60],
            "categorie":  q.get("titre", ""),   # <-- FIX : ton JSON a 'titre'
            "langue":     q.get("langue"),
            "mode_eval":  mode_eval,
            "methodes":   {},
        }

        for nom, index in methodes.items():
            try:
                chunks = index.rechercher_chunks(
                    q["question"], top_k=5, langue=q.get("langue")
                )

                h1 = hit_at_k(chunks, q, 1)
                h3 = hit_at_k(chunks, q, 3)
                h5 = hit_at_k(chunks, q, 5)
                rr = reciprocal_rank(chunks, q)

                resultats_par_methode[nom]["h1"].append(h1)
                resultats_par_methode[nom]["h3"].append(h3)
                resultats_par_methode[nom]["h5"].append(h5)
                resultats_par_methode[nom]["rr"].append(rr)

                ligne["methodes"][nom] = {
                    "Hit@1": h1, "Hit@3": h3, "Hit@5": h5, "RR": rr,
                    "top1_extrait": chunks[0]["texte"][:120].replace("\n", " ") if chunks else "",
                }
            except Exception as e:
                import traceback
                for key in ("h1", "h3", "h5", "rr"):
                    resultats_par_methode[nom][key].append(0.0)
                err_msg = f"{type(e).__name__}: {e}"
                ligne["methodes"][nom] = {"erreur": err_msg}
                print(f"\n  [ERREUR {nom} – {q['id']}] {err_msg}", flush=True)
                if not any(
                    "erreur" in d["methodes"].get(nom, {})
                    for d in details
                ):
                    traceback.print_exc()

        details.append(ligne)

    # ── Affichage question par question ──────────────────────────
    col_q  = 44
    col_ev = 4
    col_m  = 16

    print(f"\n{'ID':<<5} {'Question':<{col_q}} {'Ev':<{col_ev}}", end="")
    for nom in ["BM25", "Dense", "Hybride"]:
        print(f"  {nom:^{col_m}}", end="")
    print()
    print(f"{'':5} {'':^{col_q}} {'':^{col_ev}}", end="")
    for _ in ["BM25", "Dense", "Hybride"]:
        print(f"  {'H@1 H@3 H@5  RR':^{col_m}}", end="")
    print()
    print("-" * (5 + col_q + col_ev + 3 * (col_m + 2)))

    for ligne in details:
        print(
            f"{ligne['id']:<5} "
            f"{ligne['question']:<{col_q}} "
            f"{ligne['mode_eval']:<{col_ev}}",
            end="",
        )
        for nom in ["BM25", "Dense", "Hybride"]:
            m = ligne["methodes"].get(nom, {})
            if "erreur" in m:
                print(f"  {'ERR':^{col_m}}", end="")
            else:
                print(
                    f"  {int(m['Hit@1'])}"
                    f"   {int(m['Hit@3'])}"
                    f"   {int(m['Hit@5'])}"
                    f"  {m['RR']:.2f}   ",
                    end="",
                )
        print()

    # ── Moyennes finales ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print("RESULTATS FINAUX (moyenne sur toutes les questions)")
    print("=" * 70)

    rapport_final = {}
    for nom in ["BM25", "Dense", "Hybride"]:
        s = resultats_par_methode[nom]
        n = len(s["h1"]) or 1
        moy_h1  = sum(s["h1"]) / n * 100
        moy_h3  = sum(s["h3"]) / n * 100
        moy_h5  = sum(s["h5"]) / n * 100
        moy_mrr = sum(s["rr"]) / n
        rapport_final[nom] = {
            "Hit@1": moy_h1, "Hit@3": moy_h3, "Hit@5": moy_h5, "MRR": moy_mrr
        }
        print(
            f"\n  {nom:<10} : "
            f"Hit@1={moy_h1:.0f}%  "
            f"Hit@3={moy_h3:.0f}%  "
            f"Hit@5={moy_h5:.0f}%  "
            f"MRR={moy_mrr:.3f}"
        )

    gagnant = max(rapport_final, key=lambda n: rapport_final[n]["MRR"])
    print(f"\n  → Methode recommandee : {gagnant} (MRR le plus eleve)")

    # Analyse par categorie (titre)
    print(f"\n  MRR par categorie (Hybride) :")
    cats: Dict[str, List[float]] = defaultdict(list)
    for ligne in details:
        m = ligne["methodes"].get("Hybride", {})
        if "erreur" not in m:
            cats[ligne["categorie"]].append(m["RR"])
    for cat, rr_scores in sorted(cats.items()):
        if not rr_scores:
            continue
        moy = sum(rr_scores) / len(rr_scores)
        barre = "█" * int(moy * 10)
        print(f"    {cat:<30} MRR={moy:.2f}  {barre}")

    # ── Sauvegarde du rapport ────────────────────────────────────
    RAPPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    rapport_complet = {
        "methode_chunking": COLLECTION_DENSE,
        "fichier_chunks":   str(CHUNKS_FILE),
        "nb_chunks_total":  len(index_bm25.chunks),
        "longueur_moy_chunk_tokens": (
            sum(len(c.get("texte", "")) for c in index_bm25.chunks)
            // 4 // max(len(index_bm25.chunks), 1)
        ),
        "methodes":      rapport_final,
        "gagnant":       gagnant,
        "nb_questions":  len(golden_dataset),
        "details":       details,
    }
    RAPPORT_FILE.write_text(
        json.dumps(rapport_complet, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n  Rapport sauvegarde : {RAPPORT_FILE}")

    return rapport_complet


# ================================================================
# RECHERCHE INTERACTIVE
# ================================================================

def recherche_interactive(
    index_bm25, index_dense, index_hybride,
    question: str, methode: str, langue: Optional[str]
):
    methodes = {
        "bm25":    index_bm25,
        "dense":   index_dense,
        "hybride": index_hybride,
    }
    index = methodes.get(methode.lower(), index_hybride)
    chunks = index.rechercher_chunks(question, top_k=5, langue=langue)

    print(f"\n{'='*60}")
    print(f"Methode  : {methode.upper()}")
    print(f"Question : {question}")
    if langue:
        print(f"Langue   : {langue}")
    print(f"{'='*60}\n")

    if not chunks:
        print("Aucun resultat.")
        return

    for i, c in enumerate(chunks, 1):
        print(f"--- Resultat {i} ---")
        print(f"  Source  : JO {c.get('annee')} n°{c.get('numero_jo')} | {c.get('langue','').upper()}")
        print(f"  Type    : {c.get('type_texte','')}")
        print(f"  Titre   : {c.get('titre','')[:80]}")
        print(f"  Extrait : {c.get('texte','')[:250].replace(chr(10),' ')}...")
        print()


# ================================================================
# COMPARAISON DE TOUTES LES METHODES DE CHUNKING DEJA BENCHMARKEES
# ================================================================

def comparer_methodes_chunking():
    """
    Lit tous les rapports data/chunks/rapport_chunking/rapport_*.json
    et affiche un tableau comparatif (une ligne par méthode de chunking,
    colonnes = MRR pour BM25/Dense/Hybride).
    """
    if not RAPPORT_DIR.exists():
        print(f"[ERREUR] Dossier introuvable : {RAPPORT_DIR}")
        print("         Lance d'abord --build --bench pour au moins une méthode.")
        sys.exit(1)

    fichiers = sorted(RAPPORT_DIR.glob("rapport_*.json"))
    if not fichiers:
        print(f"[ERREUR] Aucun rapport trouvé dans {RAPPORT_DIR}")
        sys.exit(1)

    rapports = []
    for f in fichiers:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            data["_fichier"] = f.name
            rapports.append(data)
        except Exception as e:
            print(f"  ⚠️  {f.name} ignoré : {e}")

    print("\n" + "=" * 78)
    print("COMPARAISON DES METHODES DE CHUNKING")
    print("=" * 78)
    print(f"{len(rapports)} méthode(s) trouvée(s) dans {RAPPORT_DIR}\n")

    col = 14
    print(f"{'Méthode':<22}{'Long.moy':>10}{'BM25 MRR':>{col}}{'Dense MRR':>{col}}{'Hybride MRR':>{col}}{'Gagnant':>16}")
    print("-" * 88)
    for r in rapports:
        nom = r.get("methode_chunking", r["_fichier"])
        m = r.get("methodes", {})
        long_moy    = r.get("longueur_moy_chunk_tokens", "?")
        bm25_mrr    = m.get("BM25", {}).get("MRR", 0.0)
        dense_mrr   = m.get("Dense", {}).get("MRR", 0.0)
        hybride_mrr = m.get("Hybride", {}).get("MRR", 0.0)
        gagnant     = r.get("gagnant", "?")
        print(f"{nom:<22}{str(long_moy):>10}{bm25_mrr:>{col}.3f}{dense_mrr:>{col}.3f}{hybride_mrr:>{col}.3f}{gagnant:>16}")

    print("-" * 88)

    # Meilleure méthode de chunking globale, selon le MRR Hybride
    meilleure = max(
        rapports,
        key=lambda r: r.get("methodes", {}).get("Hybride", {}).get("MRR", 0.0),
    )
    print(
        f"\n  → Meilleure méthode de chunking (MRR Hybride) : "
        f"{meilleure.get('methode_chunking', meilleure['_fichier'])}"
    )
    print("=" * 78)


# ================================================================
# MAIN
# ================================================================

def main():
    global CHUNKS_FILE, COLLECTION_DENSE, RAPPORT_FILE  # déclaration globale pour modifier les variables

    parser = argparse.ArgumentParser(description="Phase 4 — Benchmark indexation JORADP")
    parser.add_argument("--build",  action="store_true", help="Construire les 3 index")
    parser.add_argument("--bench",  action="store_true", help="Lancer le benchmark")
    parser.add_argument("--compare", action="store_true",
                        help="Comparer toutes les methodes de chunking deja benchmarkees")
    parser.add_argument("--search", type=str, default=None, help="Recherche interactive")
    parser.add_argument("--method", type=str, default="hybride",
                        choices=["bm25", "dense", "hybride"], help="Methode de recherche")
    parser.add_argument("--lang",   type=str, default=None, help="Filtrer par langue (fr/ar)")
    # NOUVEAUX ARGUMENTS
    parser.add_argument("--chunks", type=str, default=None,
                        help="Chemin vers le fichier de chunks (ex: data/chunks/all_chunks_fixed.json)")
    parser.add_argument("--collection", type=str, default=None,
                        help="Nom de la collection Qdrant (ex: jo_fixed)")
    args = parser.parse_args()

    # --compare ne nécessite pas les dépendances d'indexation/embedding,
    # il lit juste les rapports déjà sauvegardés sur disque.
    if args.compare:
        comparer_methodes_chunking()
        return

    verifier_dependances()

    # Mise à jour des variables globales avec les arguments (ou valeurs par défaut)
    if args.chunks:
        CHUNKS_FILE = Path(args.chunks)
    else:
        CHUNKS_FILE = Path("data/chunks/all_chunks.json")

    if args.collection:
        COLLECTION_DENSE = args.collection
    else:
        COLLECTION_DENSE = "jo_dense"

    # Un rapport par méthode de chunking évaluée (nommé selon la collection),
    # pour pouvoir comparer fixe_512 / semantique / par_article / etc. côte
    # à côte sans que chaque run écrase le précédent.
    RAPPORT_DIR.mkdir(parents=True, exist_ok=True)
    RAPPORT_FILE = RAPPORT_DIR / f"rapport_{COLLECTION_DENSE}.json"

    # Comportement par défaut : build + bench si aucun mode spécifique
    if not any([args.build, args.bench, args.search]):
        args.build = True
        args.bench = True

    print("=" * 70)
    print("PHASE 4 — INDEXATION & BENCHMARK COMPARATIF")
    print(f"Fichier chunks : {CHUNKS_FILE}")
    print(f"Collection     : {COLLECTION_DENSE}")
    print(f"Rapport        : {RAPPORT_FILE}")
    print("Methodes : BM25 | Dense (multilingual-e5-small) | Hybride (RRF)")
    print("Metriques : Hit@1 / Hit@3 / Hit@5 / MRR")
    print("=" * 70 + "\n")

    chunks = charger_chunks()

    index_bm25 = IndexBM25(COLLECTION_DENSE)
    index_dense   = IndexDense()

    if args.build:
        if not index_bm25.charger():
            index_bm25.construire(chunks)
        else:
            print("Index BM25 deja present, recharge.\n")

        if not index_dense.charger():
            try:
                index_dense.construire(chunks)
            except Exception as e:
                print(f"\n[ERREUR] Construction index Dense echouee : {type(e).__name__}: {e}")
                print("  → Le benchmark Dense et Hybride ne sera pas disponible.\n")
    else:
        ok_bm25 = index_bm25.charger()
        ok_dense = index_dense.charger()
        if not ok_bm25 or not ok_dense:
            print("[ERREUR] Index manquants. Lance d'abord : python phase4_benchmark.py --build")
            sys.exit(1)

    index_hybride = IndexHybride(index_bm25, index_dense)

    if args.bench:
        lancer_benchmark(index_bm25, index_dense, index_hybride)

    if args.search:
        recherche_interactive(
            index_bm25, index_dense, index_hybride,
            args.search, args.method, args.lang
        )

    print("\nProchaine etape : python phase4_benchmark.py --compare  (une fois plusieurs methodes testees)")


if __name__ == "__main__":
    main()