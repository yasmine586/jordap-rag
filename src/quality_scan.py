#!/usr/bin/env python3
"""
scan_qualite_pdfs.py
====================
Scanne tous les PDFs du corpus JORADP et évalue leur qualité OCR.
Focus particulier : PDFs anciens (< 2001) et corpus arabe.

Modes :
  --mode pdfs      : analyse les PDFs bruts (détection textuel/scanné)
  --mode extraits  : analyse les textes déjà extraits (data/extrait_clean/)
  --mode full      : les deux (défaut)

Sortie :
  results/rapport_qualite.json   → données complètes
  results/rapport_qualite.csv    → tableur

Usage :
  python scan_qualite_pdfs.py
  python scan_qualite_pdfs.py --mode extraits --annee_max 2005
  python scan_qualite_pdfs.py --langue ar
"""

import re
import sys
import json
import csv
import time
import argparse
import statistics
from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict, field
from typing import Optional

# ──────────────────────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────────────────────
DATA_PDF      = Path("data/pdfs_poc")
DATA_EXTRAIT  = Path("data/extrait_clean/textes")
DATA_META     = Path("data/extrait_clean/meta")
OUT_DIR       = Path("results")
OUT_JSON      = OUT_DIR / "rapport_qualite.json"
OUT_CSV       = OUT_DIR / "rapport_qualite.csv"

# Seuils de qualité
SEUIL_TEXTUEL_CHARS_PAGE = 200   # < 200 chars/page → scanné
SEUIL_BRUIT_MAX          = 0.15  # > 15% bruit → mauvaise qualité
SEUIL_LIGNE_MEDIANE_MIN  = 30    # < 30 chars/ligne médiane → fragmentation OCR
SEUIL_REPETITION_MAX     = 0.10  # > 10% lignes répétées → corruption
SEUIL_ARABE_MIN          = 0.60  # < 60% chars arabes dans un fichier AR → problème

# Plages d'années
PERIODE_ANCIENNE = (1962, 2000)  # PDFs scannés, qualité OCR difficile
PERIODE_TRANSITION = (2001, 2010)
PERIODE_RECENTE = (2011, 2026)

# ──────────────────────────────────────────────────────────────
# STRUCTURE DE RÉSULTAT
# ──────────────────────────────────────────────────────────────
@dataclass
class RapportPDF:
    # Identité
    fichier_pdf:    str = ""
    fichier_texte:  str = ""
    langue:         str = ""
    annee:          int = 0
    numero:         int = 0
    periode:        str = ""

    # Infos PDF brut
    type_pdf:       str = ""        # textual | scanned | corrupted | inconnu
    nb_pages:       int = 0
    taille_ko:      float = 0.0
    has_fonts:      bool = False

    # Métriques texte extrait
    nb_chars:       int = 0
    nb_lignes:      int = 0
    ligne_mediane:  float = 0.0
    ligne_max:      int = 0
    ratio_bruit:    float = 0.0
    ratio_arabe:    float = 0.0    # pertinent pour langue=ar
    ratio_latin:    float = 0.0
    ratio_repetition: float = 0.0  # lignes répétées → corruption OCR
    score_inversion:  float = 0.0  # texte arabe inversé RTL→LTR

    # Score synthétique
    score_qualite:  float = 0.0    # 0 (catastrophique) → 100 (parfait)
    niveau:         str = ""       # EXCELLENT | BON | MOYEN | MAUVAIS | CORROMPU
    problemes:      list = field(default_factory=list)
    priorite_retraitement: str = ""  # HAUTE | MOYENNE | BASSE | AUCUNE

    erreur:         str = ""

# ──────────────────────────────────────────────────────────────
# HELPERS : ANALYSE TEXTE
# ──────────────────────────────────────────────────────────────
_RE_ARABE    = re.compile(r'[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]')
_RE_LATIN    = re.compile(r'[a-zA-ZàâäéèêëîïôùûüçÀÂÄÉÈÊËÎÏÔÙÛÜÇ]')
_RE_ALPHANUM = re.compile(r'[a-zA-Z\u0600-\u06ff0-9]')

def _detecter_periode(annee: int) -> str:
    if PERIODE_ANCIENNE[0] <= annee <= PERIODE_ANCIENNE[1]:
        return "ancienne"
    elif PERIODE_TRANSITION[0] <= annee <= PERIODE_TRANSITION[1]:
        return "transition"
    else:
        return "recente"

def _analyser_texte(texte: str, langue: str) -> dict:
    """Extrait toutes les métriques qualité d'un texte."""
    if not texte or not texte.strip():
        return {"nb_chars": 0, "nb_lignes": 0, "erreur": "texte vide"}

    lignes = texte.split('\n')
    lignes_non_vides = [l for l in lignes if l.strip()]

    if not lignes_non_vides:
        return {"nb_chars": 0, "nb_lignes": 0, "erreur": "texte vide (que des espaces)"}

    nb_chars = len(texte)
    longueurs = [len(l) for l in lignes_non_vides]

    # Médiane et max des longueurs de lignes
    ligne_mediane = statistics.median(longueurs) if longueurs else 0
    ligne_max     = max(longueurs) if longueurs else 0

    # Ratio de bruit (chars non-alphanumériques)
    chars_bruit = sum(1 for c in texte if not _RE_ALPHANUM.match(c) and c not in ' \n\t،؟!.,:-()[]{}')
    ratio_bruit = chars_bruit / nb_chars if nb_chars else 0

    # Ratio arabe / latin
    nb_arabe = len(_RE_ARABE.findall(texte))
    nb_latin = len(_RE_LATIN.findall(texte))
    ratio_arabe = nb_arabe / max(nb_chars, 1)
    ratio_latin = nb_latin / max(nb_chars, 1)

    # Détection répétitions (lignes identiques → corruption OCR)
    cpt = Counter(l.strip() for l in lignes_non_vides if len(l.strip()) > 10)
    nb_rep = sum(v - 1 for v in cpt.values() if v > 1)
    ratio_repetition = nb_rep / max(len(lignes_non_vides), 1)

    # Détection texte arabe inversé (chaque mot est écrit à l'envers)
    score_inversion = 0.0
    if langue == "ar":
        sample = ' '.join(lignes_non_vides[:50])
        mots_arabes = _RE_ARABE.findall(sample)
        if mots_arabes:
            # Chercher des patterns de fin de mots arabes communs écrits à l'envers
            # ex: ماع au lieu de عام, لوالا au lieu de الاول
            inversions_communes = ['ماع', 'ءاثال', 'رئاز', 'تارار', 'موسر', 'ضيرا', 'نيناو']
            nb_inv = sum(sample.count(w) for w in inversions_communes)
            score_inversion = min(nb_inv / max(len(mots_arabes) / 10, 1), 1.0)

    return {
        "nb_chars":        nb_chars,
        "nb_lignes":       len(lignes_non_vides),
        "ligne_mediane":   round(ligne_mediane, 1),
        "ligne_max":       ligne_max,
        "ratio_bruit":     round(ratio_bruit, 4),
        "ratio_arabe":     round(ratio_arabe, 4),
        "ratio_latin":     round(ratio_latin, 4),
        "ratio_repetition":round(ratio_repetition, 4),
        "score_inversion": round(score_inversion, 4),
    }

def _calculer_score(r: RapportPDF) -> tuple[float, str, list, str]:
    """
    Calcule score qualité 0-100, niveau, liste de problèmes, et priorité retraitement.
    """
    score = 100.0
    problemes = []

    # Texte inexistant
    if r.nb_chars == 0:
        return 0.0, "CORROMPU", ["Texte vide ou extraction impossible"], "HAUTE"

    # PDF scanné (info complémentaire, pas un malus en soi)
    if r.type_pdf == "scanned":
        score -= 5  # léger malus car qualité OCR généralement moindre

    # --- Fragmentation lignes (symptôme OCR deux colonnes mal géré)
    if r.ligne_mediane < 10:
        score -= 40
        problemes.append(f"Fragmentation critique : médiane {r.ligne_mediane} chars/ligne (< 10)")
    elif r.ligne_mediane < SEUIL_LIGNE_MEDIANE_MIN:
        score -= 20
        problemes.append(f"Fragmentation : médiane {r.ligne_mediane} chars/ligne (< {SEUIL_LIGNE_MEDIANE_MIN})")
    elif r.ligne_mediane < 50:
        score -= 5
        problemes.append(f"Lignes courtes : médiane {r.ligne_mediane} chars/ligne")

    # --- Bruit
    if r.ratio_bruit > 0.30:
        score -= 35
        problemes.append(f"Bruit excessif : {r.ratio_bruit:.1%} chars parasites")
    elif r.ratio_bruit > SEUIL_BRUIT_MAX:
        score -= 15
        problemes.append(f"Bruit élevé : {r.ratio_bruit:.1%} chars parasites")
    elif r.ratio_bruit > 0.05:
        score -= 5

    # --- Répétitions (corruption OCR fenêtre glissante)
    if r.ratio_repetition > 0.30:
        score -= 35
        problemes.append(f"Corruption répétitions : {r.ratio_repetition:.1%} lignes dupliquées")
    elif r.ratio_repetition > SEUIL_REPETITION_MAX:
        score -= 15
        problemes.append(f"Répétitions : {r.ratio_repetition:.1%} lignes dupliquées")

    # --- Texte arabe inversé
    if r.score_inversion > 0.20:
        score -= 40
        problemes.append(f"Texte arabe inversé RTL→LTR (score: {r.score_inversion:.2f})")
    elif r.score_inversion > 0.05:
        score -= 15
        problemes.append(f"Inversion partielle du texte arabe (score: {r.score_inversion:.2f})")

    # --- Ratio arabe pour fichiers AR
    if r.langue == "ar":
        if r.ratio_arabe < 0.20:
            score -= 40
            problemes.append(f"Ratio arabe très faible : {r.ratio_arabe:.1%} (attendu > 60%)")
        elif r.ratio_arabe < SEUIL_ARABE_MIN:
            score -= 20
            problemes.append(f"Ratio arabe insuffisant : {r.ratio_arabe:.1%} (attendu > 60%)")

    # --- Volume minimal
    if r.nb_chars < 500:
        score -= 20
        problemes.append(f"Texte très court : {r.nb_chars} chars (PDF quasi vide ?)")
    elif r.nb_chars < 2000:
        score -= 5

    # Normalisation
    score = max(0.0, min(100.0, score))

    # Niveau qualitatif
    if score >= 85:
        niveau = "EXCELLENT"
    elif score >= 65:
        niveau = "BON"
    elif score >= 40:
        niveau = "MOYEN"
    elif score >= 10:
        niveau = "MAUVAIS"
    else:
        niveau = "CORROMPU"

    # Priorité de retraitement
    if score < 20 or r.score_inversion > 0.15 or r.ratio_repetition > 0.25:
        priorite = "HAUTE"
    elif score < 50:
        priorite = "MOYENNE"
    elif score < 75:
        priorite = "BASSE"
    else:
        priorite = "AUCUNE"

    return round(score, 1), niveau, problemes, priorite

# ──────────────────────────────────────────────────────────────
# ANALYSE PDF BRUT
# ──────────────────────────────────────────────────────────────
def analyser_pdf_brut(pdf_path: Path) -> dict:
    """Analyse un PDF brut : type, pages, polices, sample texte."""
    try:
        import fitz
    except ImportError:
        return {"type_pdf": "inconnu", "erreur": "pymupdf non installé"}

    try:
        doc = fitz.open(str(pdf_path))
        nb_pages = len(doc)
        taille_ko = round(pdf_path.stat().st_size / 1024, 1)

        # Vérifier les polices (présence = PDF textuel)
        has_fonts = False
        total_chars = 0
        sample_texte = []

        pages_verif = min(3, nb_pages)
        for i in range(pages_verif):
            page = doc[i]
            # Polices
            fonts = page.get_fonts()
            if fonts:
                has_fonts = True
            # Texte
            texte_page = page.get_text("text").strip()
            total_chars += len(texte_page)
            if texte_page:
                sample_texte.append(texte_page[:200])

        doc.close()

        # Classification
        chars_par_page = total_chars / pages_verif if pages_verif else 0
        if not has_fonts or chars_par_page < SEUIL_TEXTUEL_CHARS_PAGE:
            type_pdf = "scanned"
        else:
            type_pdf = "textual"

        return {
            "type_pdf":       type_pdf,
            "nb_pages":       nb_pages,
            "taille_ko":      taille_ko,
            "has_fonts":      has_fonts,
            "chars_par_page": round(chars_par_page, 1),
            "sample":         " | ".join(sample_texte)[:300],
        }
    except Exception as e:
        return {"type_pdf": "inconnu", "erreur": str(e)}

# ──────────────────────────────────────────────────────────────
# PARSE NOM FICHIER
# ──────────────────────────────────────────────────────────────
def _parse_nom(nom: str) -> tuple[str, int, int]:
    """
    'fr_2024_001' → ('fr', 2024, 1)
    'ar_1965_013' → ('ar', 1965, 13)
    """
    parts = nom.split('_')
    if len(parts) >= 3:
        try:
            return parts[0], int(parts[1]), int(parts[2])
        except ValueError:
            pass
    return "?", 0, 0

# ──────────────────────────────────────────────────────────────
# MODE : ANALYSE DES TEXTES EXTRAITS
# ──────────────────────────────────────────────────────────────
def analyser_extraits(
    langue_filtre: Optional[str] = None,
    annee_min: int = 0,
    annee_max: int = 9999,
) -> list[RapportPDF]:
    """Analyse les fichiers .txt dans data/extrait_clean/textes/"""
    if not DATA_EXTRAIT.exists():
        print(f"[ERREUR] Dossier introuvable : {DATA_EXTRAIT}")
        return []

    fichiers = sorted(DATA_EXTRAIT.glob("*.txt"))
    if not fichiers:
        print(f"[ERREUR] Aucun .txt dans {DATA_EXTRAIT}")
        return []

    print(f"\n{'='*60}")
    print(f"ANALYSE DES TEXTES EXTRAITS ({len(fichiers)} fichiers)")
    print(f"{'='*60}")

    rapports = []
    for i, f in enumerate(fichiers):
        stem = f.stem  # ex: 'fr_2024_001'
        langue, annee, numero = _parse_nom(stem)

        # Filtres
        if langue_filtre and langue != langue_filtre:
            continue
        if not (annee_min <= annee <= annee_max):
            continue

        print(f"[{i+1}/{len(fichiers)}] {stem}...", end='\r', flush=True)

        r = RapportPDF(
            fichier_texte = stem,
            langue        = langue,
            annee         = annee,
            numero        = numero,
            periode       = _detecter_periode(annee),
        )

        # Charger métadonnées OCR si disponibles
        meta_path = DATA_META / f"{stem}.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text('utf-8'))
                r.type_pdf = meta.get('type_pdf', '')
                r.nb_pages = meta.get('pages') or 0
                r.fichier_pdf = meta.get('fichier', '')
            except Exception:
                pass

        # Lire le texte
        try:
            texte = f.read_text('utf-8', errors='replace')
        except Exception as e:
            r.erreur = str(e)
            rapports.append(r)
            continue

        # Analyser le texte
        metriques = _analyser_texte(texte, langue)
        if 'erreur' in metriques:
            r.erreur = metriques['erreur']
        else:
            r.nb_chars        = metriques['nb_chars']
            r.nb_lignes       = metriques['nb_lignes']
            r.ligne_mediane   = metriques['ligne_mediane']
            r.ligne_max       = metriques['ligne_max']
            r.ratio_bruit     = metriques['ratio_bruit']
            r.ratio_arabe     = metriques['ratio_arabe']
            r.ratio_latin     = metriques['ratio_latin']
            r.ratio_repetition= metriques['ratio_repetition']
            r.score_inversion = metriques['score_inversion']

        # Score qualité
        r.score_qualite, r.niveau, r.problemes, r.priorite_retraitement = _calculer_score(r)
        rapports.append(r)

    print(f"\n✅ {len(rapports)} fichiers analysés")
    return rapports

# ──────────────────────────────────────────────────────────────
# MODE : ANALYSE DES PDFs BRUTS
# ──────────────────────────────────────────────────────────────
def analyser_pdfs_bruts(
    langue_filtre: Optional[str] = None,
    annee_min: int = 0,
    annee_max: int = 9999,
) -> list[RapportPDF]:
    """Analyse les PDFs bruts dans data/pdfs/"""
    if not DATA_PDF.exists():
        print(f"[ERREUR] Dossier introuvable : {DATA_PDF}")
        return []

    # Collecter tous les PDFs
    patterns = [f"{DATA_PDF}/fr/**/*.pdf", f"{DATA_PDF}/ar/**/*.pdf"]
    fichiers = []
    for lang in ('fr', 'ar'):
        lang_dir = DATA_PDF / lang
        if lang_dir.exists():
            fichiers.extend(lang_dir.rglob("*.pdf"))

    if not fichiers:
        print(f"[ERREUR] Aucun PDF dans {DATA_PDF}")
        return []

    print(f"\n{'='*60}")
    print(f"ANALYSE DES PDFs BRUTS ({len(fichiers)} fichiers)")
    print(f"{'='*60}")

    rapports = []
    for i, pdf_path in enumerate(sorted(fichiers)):
        # Extraire infos depuis le chemin : data/pdfs/fr/2024/2024_001.pdf
        parts = pdf_path.parts
        try:
            langue = parts[-3]          # 'fr' ou 'ar'
            annee  = int(parts[-2])     # '2024'
            stem   = pdf_path.stem      # '2024_001'
            numero = int(stem.split('_')[1]) if '_' in stem else 0
        except Exception:
            langue, annee, numero = '?', 0, 0

        if langue_filtre and langue != langue_filtre:
            continue
        if not (annee_min <= annee <= annee_max):
            continue

        print(f"[{i+1}/{len(fichiers)}] {langue}/{annee}/{pdf_path.name}...", end='\r', flush=True)

        r = RapportPDF(
            fichier_pdf = str(pdf_path.relative_to(DATA_PDF)) if DATA_PDF in pdf_path.parents else pdf_path.name,
            langue      = langue,
            annee       = annee,
            numero      = numero,
            periode     = _detecter_periode(annee),
            taille_ko   = round(pdf_path.stat().st_size / 1024, 1),
        )

        # Analyser PDF brut
        infos = analyser_pdf_brut(pdf_path)
        r.type_pdf   = infos.get('type_pdf', 'inconnu')
        r.nb_pages   = infos.get('nb_pages', 0)
        r.has_fonts  = infos.get('has_fonts', False)
        if infos.get('erreur'):
            r.erreur = infos['erreur']
        else:
            # Analyser le sample de texte si disponible (PDFs textuels)
            sample = infos.get('sample', '')
            if sample and r.type_pdf == 'textual':
                metriques = _analyser_texte(sample, langue)
                r.ratio_arabe = metriques.get('ratio_arabe', 0)
                r.ratio_bruit = metriques.get('ratio_bruit', 0)
                r.nb_chars    = metriques.get('nb_chars', 0)

        r.score_qualite, r.niveau, r.problemes, r.priorite_retraitement = _calculer_score(r)
        rapports.append(r)

    print(f"\n✅ {len(rapports)} PDFs analysés")
    return rapports

# ──────────────────────────────────────────────────────────────
# RAPPORT & AFFICHAGE
# ──────────────────────────────────────────────────────────────
def afficher_resume(rapports: list[RapportPDF], titre: str = ""):
    if not rapports:
        print("Aucun rapport à afficher.")
        return

    scores = [r.score_qualite for r in rapports if r.score_qualite > 0]
    niveaux = Counter(r.niveau for r in rapports)
    priorites = Counter(r.priorite_retraitement for r in rapports)

    print(f"\n{'='*70}")
    print(f"  RÉSUMÉ QUALITÉ — {titre or 'JORADP'}")
    print(f"{'='*70}")
    print(f"  Fichiers analysés    : {len(rapports)}")
    if scores:
        print(f"  Score moyen          : {sum(scores)/len(scores):.1f} / 100")
        print(f"  Score médian         : {statistics.median(scores):.1f} / 100")
        print(f"  Score min / max      : {min(scores):.1f} / {max(scores):.1f}")
    print()
    print("  Répartition qualité  :")
    for niveau in ['EXCELLENT', 'BON', 'MOYEN', 'MAUVAIS', 'CORROMPU']:
        n = niveaux.get(niveau, 0)
        barre = '█' * int(n / max(len(rapports), 1) * 30)
        print(f"    {niveau:<12} {barre:<30} {n:4d} ({n/max(len(rapports),1)*100:.0f}%)")
    print()
    print("  Priorité retraitement:")
    for prio in ['HAUTE', 'MOYENNE', 'BASSE', 'AUCUNE']:
        n = priorites.get(prio, 0)
        print(f"    {prio:<10} {n:4d}")

    # Focus par période et langue
    print()
    print("  Score moyen par période & langue :")
    grp = defaultdict(list)
    for r in rapports:
        if r.score_qualite > 0:
            grp[(r.periode, r.langue)].append(r.score_qualite)
    for (periode, langue), sc in sorted(grp.items()):
        moy = sum(sc) / len(sc)
        print(f"    {periode:<12} {langue:<4}  {moy:5.1f}  (n={len(sc)})")

def afficher_les_pires(rapports: list[RapportPDF], n: int = 20):
    pires = sorted(rapports, key=lambda r: r.score_qualite)[:n]
    print(f"\n{'='*70}")
    print(f"  TOP {n} PIRES QUALITÉS (focus anciens & arabe)")
    print(f"{'='*70}")
    print(f"  {'Fichier':<30} {'Lg':3} {'An':5} {'Score':6} {'Niveau':<12} {'Problème principal'}")
    print(f"  {'-'*70}")
    for r in pires:
        prob = r.problemes[0][:40] if r.problemes else r.erreur[:40] if r.erreur else "-"
        fichier = (r.fichier_texte or r.fichier_pdf or "?")[:28]
        print(f"  {fichier:<30} {r.langue:<3} {r.annee:<5} {r.score_qualite:6.1f} {r.niveau:<12} {prob}")

def afficher_priorite_haute(rapports: list[RapportPDF]):
    urgents = [r for r in rapports if r.priorite_retraitement == "HAUTE"]
    if not urgents:
        print("\n✅ Aucun fichier à retraiter en priorité haute.")
        return
    urgents.sort(key=lambda r: (r.annee, r.langue))
    print(f"\n{'='*70}")
    print(f"  PRIORITÉ HAUTE — {len(urgents)} fichiers à retraiter")
    print(f"{'='*70}")
    for r in urgents:
        fichier = r.fichier_texte or r.fichier_pdf or "?"
        print(f"  [{r.langue}|{r.annee}] {fichier} — score {r.score_qualite:.0f}")
        for pb in r.problemes[:2]:
            print(f"         → {pb}")

def sauvegarder(rapports: list[RapportPDF]):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # JSON complet
    data = [asdict(r) for r in rapports]
    OUT_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')

    # CSV synthétique
    cols = [
        'fichier_texte', 'fichier_pdf', 'langue', 'annee', 'periode',
        'type_pdf', 'nb_pages', 'taille_ko',
        'nb_chars', 'nb_lignes', 'ligne_mediane',
        'ratio_bruit', 'ratio_arabe', 'ratio_repetition', 'score_inversion',
        'score_qualite', 'niveau', 'priorite_retraitement',
    ]
    with OUT_CSV.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        writer.writeheader()
        for r in sorted(rapports, key=lambda x: x.score_qualite):
            row = asdict(r)
            row['problemes'] = '; '.join(row.get('problemes', []))
            writer.writerow({k: row.get(k, '') for k in cols})

    print(f"\n  Rapport JSON : {OUT_JSON}")
    print(f"  Rapport CSV  : {OUT_CSV}")

# ──────────────────────────────────────────────────────────────
# STATISTIQUES SPÉCIFIQUES
# ──────────────────────────────────────────────────────────────
def stats_par_annee(rapports: list[RapportPDF]):
    """Affiche la progression de qualité par décennie."""
    decennies = defaultdict(list)
    for r in rapports:
        if r.annee and r.score_qualite > 0:
            decade = (r.annee // 10) * 10
            decennies[decade].append(r.score_qualite)

    print(f"\n{'='*70}")
    print(f"  QUALITÉ PAR DÉCENNIE")
    print(f"{'='*70}")
    print(f"  {'Décennie':<12} {'Score moy':>10} {'N':>5}  Barre")
    print(f"  {'-'*60}")
    for decade in sorted(decennies.keys()):
        scores = decennies[decade]
        moy = sum(scores) / len(scores)
        barre = '█' * int(moy / 5)
        print(f"  {decade}s         {moy:>10.1f} {len(scores):>5}  {barre}")

def stats_ocr_arabe(rapports: list[RapportPDF]):
    """Focus problèmes spécifiques arabe."""
    ar = [r for r in rapports if r.langue == 'ar']
    if not ar:
        return
    print(f"\n{'='*70}")
    print(f"  DIAGNOSTIC CORPUS ARABE ({len(ar)} fichiers)")
    print(f"{'='*70}")
    inv = [r for r in ar if r.score_inversion > 0.05]
    frag = [r for r in ar if r.ligne_mediane < SEUIL_LIGNE_MEDIANE_MIN]
    cor  = [r for r in ar if r.ratio_repetition > SEUIL_REPETITION_MAX]
    low_ar = [r for r in ar if r.ratio_arabe < SEUIL_ARABE_MIN and r.ratio_arabe > 0]
    print(f"  Texte inversé RTL→LTR      : {len(inv):4d} ({len(inv)/max(len(ar),1)*100:.0f}%)")
    print(f"  Fragmentation OCR           : {len(frag):4d} ({len(frag)/max(len(ar),1)*100:.0f}%)")
    print(f"  Corruption répétitions      : {len(cor):4d} ({len(cor)/max(len(ar),1)*100:.0f}%)")
    print(f"  Faible ratio arabe (< 60%)  : {len(low_ar):4d} ({len(low_ar)/max(len(ar),1)*100:.0f}%)")
    if inv:
        annees_inv = sorted(set(r.annee for r in inv))
        print(f"\n  Années avec inversion : {annees_inv[:10]}{'...' if len(annees_inv)>10 else ''}")

# ──────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Scan qualité PDFs JORADP")
    parser.add_argument('--mode',     choices=['pdfs', 'extraits', 'full'], default='full')
    parser.add_argument('--langue',   choices=['fr', 'ar'], default=None)
    parser.add_argument('--annee_min', type=int, default=0)
    parser.add_argument('--annee_max', type=int, default=9999)
    parser.add_argument('--top',      type=int, default=20, help="Nb pires fichiers affichés")
    args = parser.parse_args()

    t0 = time.time()
    rapports = []

    if args.mode in ('extraits', 'full') and DATA_EXTRAIT.exists():
        rapports += analyser_extraits(
            langue_filtre=args.langue,
            annee_min=args.annee_min,
            annee_max=args.annee_max,
        )

    if args.mode in ('pdfs', 'full') and DATA_PDF.exists():
        # Seulement les PDFs qui n'ont pas de texte extrait
        deja_analyses = {(r.langue, r.annee, r.numero) for r in rapports}
        rapports_pdf = analyser_pdfs_bruts(
            langue_filtre=args.langue,
            annee_min=args.annee_min,
            annee_max=args.annee_max,
        )
        # Ne garder que ceux sans analyse texte
        # ✅ APRÈS
        rapports += [
            r for r in rapports_pdf
            if (r.langue, r.annee, r.numero) not in deja_analyses
        ]

    if not rapports:
        print("[ERREUR] Aucun fichier trouvé. Vérifiez data/pdfs/ et data/extrait_clean/")
        sys.exit(1)

    # Déduplication (même fichier dans les deux modes)
    vus = set()
    rapports_uniques = []
    for r in rapports:
        key = r.fichier_texte or r.fichier_pdf
        if key not in vus:
            vus.add(key)
            rapports_uniques.append(r)
    rapports = rapports_uniques

    # ── Affichage ──
    afficher_resume(rapports)
    stats_par_annee(rapports)
    stats_ocr_arabe(rapports)
    afficher_les_pires(rapports, n=args.top)
    afficher_priorite_haute(rapports)

    # ── Sauvegarde ──
    sauvegarder(rapports)

    print(f"\n  Durée totale : {time.time() - t0:.1f}s")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    main()