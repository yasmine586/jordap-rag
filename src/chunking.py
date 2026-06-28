#!/usr/bin/env python3
"""
Phase 3 — Chunking du Journal Officiel Algérien (script unifié)
===============================================================

4 méthodes disponibles via --method :
  structurel   : découpe par article juridique, fallback fixe (baseline)
  fixe         : chunking fixe récursif, agnostique à la structure
  sentence     : groupement de phrases avec overlap sémantique
  hierarchical : parent-enfant (parent=800 tok, enfant=150 tok)

Usage :
  python phase3_chunking.py --method structurel
  python phase3_chunking.py --method fixe
  python phase3_chunking.py --method sentence
  python phase3_chunking.py --method hierarchical
  python phase3_chunking.py --all          # lance les 4 méthodes en séquence
  python phase3_chunking.py --compare      # compare les fichiers déjà générés

Sorties :
  data/chunks/all_chunks.json              (structurel)
  data/chunks/all_chunks_fixed.json        (fixe)
  data/chunks/all_chunks_sentence.json     (sentence)
  data/chunks/all_chunks_children.json     (hierarchical — indexé)
  data/chunks/all_chunks_parents.json      (hierarchical — contexte)

Bugs corrigés vs scripts séparés :
  [BUG-1] phase3_hierarchical : patterns _SEP_FR/_SEP_AR étaient des stubs
           («...» littéraux) → jamais de segmentation en textes juridiques,
           tous les chunks tombaient en mode «Bloc N» fixe.
  [BUG-2] phase3.py + phase3_hierarchical : chunker_fixe utilisait
           `debut = max(debut+1, fin-overlap)` → en fin de texte répétitif
           (pied de page OCR), avancement de 1 caractère/itération, générant
           des centaines de blocs quasi-identiques.  FIX : avance_min garantit
           un pas de (max_chars - overlap_chars) minimum.
  [BUG-3] parent_texte entier stocké dans chaque enfant → JSON x2 plus lourd,
           payload Qdrant pollué. Supprimé : seul parent_id est conservé.

Robustesse (v2) :
  [ROB-1] Pré-traitement central : pieds de page JO, lignes dupliquées,
           répétitions glissantes (artefacts pdfplumber).
  [ROB-2] Découpage phrase OCR : plafond sur les « phrases » géantes sans ponctuation.
  [ROB-3] Enfants hiérarchiques : fusion sans re-split récursif (_s0_s0_s0…).
  [ROB-4] Filtrage post-chunk des segments trop courts / quasi-vides.
"""

import re
import json
import time
import statistics
import argparse
from pathlib import Path
from typing import List, Dict, Tuple, Optional

try:
    from tqdm import tqdm
    TQDM_OK = True
except ImportError:
    TQDM_OK = False

# ================================================================
# CONFIGURATION GLOBALE
# ================================================================

INPUT_DIR = Path("data/extrait_clean/textes")   # <-- vérifier ce chemin selon votre arbo
META_DIR  = Path("data/extrait_clean/meta")
OUTPUT_DIR = Path("data/chunks")

# Structurel & fixe
MAX_TOKENS_STR     = 600
MIN_TOKENS_STR     = 80
OVERLAP_TOKENS_STR = 40

# Fixe récursif
MAX_TOKENS_FIXED     = 600  # FIX-2 : 500→600 pour réduire sur-fragmentation arabe
MIN_TOKENS_FIXED     = 80
OVERLAP_TOKENS_FIXED = 50

# Sentence grouping
MAX_TOKENS_SENT     = 300        # FR
MAX_TOKENS_SENT_AR  = 400        # FIX-3 : arabe a besoin de fenêtres plus larges
MIN_TOKENS_SENT     = 40
OVERLAP_SENTENCES   = 2

# Hiérarchique
MAX_TOKENS_PARENT = 800
MIN_TOKENS_PARENT = 80
MAX_TOKENS_CHILD  = 150
MIN_TOKENS_CHILD  = 30
OVERLAP_SENT_HIER = 1

CHARS_PER_TOKEN_FR = 4
CHARS_PER_TOKEN_AR = 4  # FIX-1 : aligné sur FR (3 sous-fragmentait l'arabe ~×1.33)

# OCR / bruit — plafond d'une « phrase » avant hard-cut
MAX_PHRASE_TOKENS_OCR = 120

# ================================================================
# UTILITAIRES COMMUNS (un seul exemplaire)
# ================================================================

# Pieds de page et en-têtes JO récurrents (pdfplumber / OCR)
_FOOTER_LINE_RE = re.compile(
    r"(?:"
    r"Imprimerie\s+Officielle"
    r"|Les\s+Vergers.*ALGER.?GARE"
    r"|Bir-Mourad\s+Ra[iï]s"
    r"|rue\s+Trollier"
    r"|Directeur\s+de\s+l['']Imprimerie"
    r"|Insertion\s+et\s+Abonnement"
    r"|الجريد[ةه]\s+الرسمي[ةه]"
    r"|Imprimerie\s+Officielle\s+de\s+l['']Alg[eé]rie"
    r")",
    re.IGNORECASE,
)
_TOC_LINE_RE = re.compile(
    r"(?:\.\.\.|…)\s*\d+\s*$|^\s*\d+\s*$",
    re.MULTILINE,
)


def _normaliser_espaces(texte: str) -> str:
    texte = texte.replace("\r\n", "\n").replace("\r", "\n")
    texte = re.sub(r"[ \t]+\n", "\n", texte)
    texte = re.sub(r"\n{4,}", "\n\n\n", texte)
    return texte.strip()


def _est_ligne_pied_page(ligne: str) -> bool:
    s = ligne.strip()
    if len(s) < 8:
        return False
    if _FOOTER_LINE_RE.search(s):
        return True
    # Ligne quasi entièrement « Imprimerie… » répétée
    if s.lower().count("imprimerie officielle") >= 2:
        return True
    return False


def _lignes_quasi_identiques(a: str, b: str) -> bool:
    """Détecte le décalage caractère-par-caractère des pieds de page pdfplumber."""
    a, b = a.strip(), b.strip()
    if not a or not b:
        return False
    if a == b:
        return True
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    if len(short) < 15:
        return False
    if short in long:
        return True
    # Préfixe/suffixe commun très élevé (sliding window)
    n = min(len(a), len(b), 80)
    if n >= 20 and a[:n] == b[:n] and abs(len(a) - len(b)) <= 25:
        return True
    return False


def _dedupliquer_lignes_consecutives(texte: str) -> str:
    lignes = texte.split("\n")
    out: List[str] = []
    prev = ""
    for ligne in lignes:
        s = ligne.strip()
        if not s:
            if out and out[-1] != "":
                out.append("")
            continue
        if _est_ligne_pied_page(s):
            continue
        if prev and _lignes_quasi_identiques(prev, s):
            continue
        out.append(ligne.rstrip())
        prev = s
    return "\n".join(out).strip()


def _reduire_repetitions_inline(texte: str) -> str:
    """Colle « Imprimerie… Imprimerie… » répété sur une même ligne."""
    def _dedup_run(m: re.Match) -> str:
        parts = re.split(r"\s{0,2}(?=Imprimerie\s+Officielle)", m.group(0), flags=re.I)
        seen = set()
        kept = []
        for p in parts:
            key = re.sub(r"\s+", " ", p.strip().lower())[:60]
            if key and key not in seen:
                seen.add(key)
                kept.append(p.strip())
        return " ".join(kept) if kept else m.group(0)

    return re.sub(
        r"(?:Imprimerie\s+Officielle[^\n]{0,120}){2,}",
        _dedup_run,
        texte,
        flags=re.IGNORECASE,
    )


def _trim_footer_segment(texte: str) -> str:
    """Retire un pied de page collé en fin de segment."""
    lignes = texte.split("\n")
    while lignes and _est_ligne_pied_page(lignes[-1]):
        lignes.pop()
    if lignes:
        last = lignes[-1]
        m = _FOOTER_LINE_RE.search(last)
        if m and m.start() > 40:
            lignes[-1] = last[: m.start()].strip()
    return "\n".join(lignes).strip()


def preparer_texte(texte: str, lang: str) -> str:
    """Nettoyage amont commun à toutes les méthodes de chunking."""
    if not texte or not texte.strip():
        return ""
    t = _normaliser_espaces(texte)
    t = _reduire_repetitions_inline(t)
    t = _dedupliquer_lignes_consecutives(t)
    return t


def lire_document(txt_path: Path) -> Tuple[str, dict, str, Optional[int], Optional[int]]:
    """Lit le .txt, applique le pré-traitement, charge les métadonnées."""
    stem = txt_path.stem
    lang, annee, num = parse_stem(stem)
    meta = load_meta(stem)
    brut = txt_path.read_text(encoding="utf-8")
    texte = preparer_texte(brut, lang)
    return texte, meta, lang, annee, num


def segment_est_exploitable(texte: str, lang: str, min_tok: int = 20) -> bool:
    if not texte or not texte.strip():
        return False
    return estimer_tokens(texte, lang) >= min_tok


def _split_longue_unite(texte: str, lang: str, max_tok: int) -> List[str]:
    """Hard-cut d'un bloc OCR sans ponctuation (en-tête JO, etc.)."""
    max_chars = max_tok * (CHARS_PER_TOKEN_FR if lang == "fr" else CHARS_PER_TOKEN_AR)
    if estimer_tokens(texte, lang) <= max_tok:
        return [texte.strip()] if texte.strip() else []
    parts: List[str] = []
    start = 0
    while start < len(texte):
        end = min(start + max_chars, len(texte))
        if end < len(texte):
            for pos in range(end - 1, start + max_chars // 2, -1):
                if texte[pos] in (" ", "\n", "،", ";"):
                    end = pos
                    break
        part = texte[start:end].strip()
        if part:
            parts.append(part)
        start = end if end > start else start + max_chars
    return parts


def _fusionner_chunks_dict(chunks: List[Dict], lang: str, min_tok: int) -> List[Dict]:
    """Fusionne les micro-chunks sans re-split récursif (évite _s0_s0_s0…)."""
    if not chunks:
        return []
    out: List[Dict] = []
    pending = dict(chunks[0])
    for c in chunks[1:]:
        if pending["nb_tokens"] < min_tok:
            pending["texte"] = (pending["texte"] + "\n" + c["texte"]).strip()
            pending["nb_tokens"] = estimer_tokens(pending["texte"], lang)
        else:
            out.append(pending)
            pending = dict(c)
    if pending:
        if out and pending["nb_tokens"] < min_tok:
            out[-1]["texte"] = (out[-1]["texte"] + "\n" + pending["texte"]).strip()
            out[-1]["nb_tokens"] = estimer_tokens(out[-1]["texte"], lang)
        else:
            out.append(pending)
    return out


def _dedupliquer_chunks_fichier(chunks: List[Dict], prefix_len: int = 150) -> List[Dict]:
    """Supprime les chunks quasi-identiques dans un même fichier."""
    seen: set = set()
    out: List[Dict] = []
    for c in chunks:
        key = ((c.get("texte") or "")[:prefix_len]).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out

def estimer_tokens(texte: str, lang: str) -> int:
    cpt = CHARS_PER_TOKEN_FR if lang == "fr" else CHARS_PER_TOKEN_AR
    return max(1, len(texte) // cpt)


def load_meta(fichier_stem: str) -> dict:
    p = META_DIR / f"{fichier_stem}.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def parse_stem(stem: str) -> Tuple[str, Optional[int], Optional[int]]:
    """Extrait (langue, annee, numero) depuis le nom de fichier ex: fr_2022_012."""
    parts = stem.split("_")
    lang  = parts[0] if parts else "fr"
    annee = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
    num   = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None
    return lang, annee, num


def nettoyer_titre(titre: str) -> str:
    return re.sub(r"\s+", " ", titre).strip()[:120]


# ── Détection du type de texte juridique ───────────────────────

_TYPE_PATTERNS_FR = [
    ("loi",                 r"\bloi\s+n[°o]?\s*\d{2,4}[-‑]\d+"),
    ("ordonnance",          r"\bordonnance\s+n[°o]?\s*\d{2,4}[-‑]\d+"),
    ("decret_presidentiel", r"\bdecret\s+presidentiel\s+n[°o]?\s*\d{2,4}[-‑]\d+"),
    ("decret_executif",     r"\bdecret\s+executif\s+n[°o]?\s*\d{2,4}[-‑]\d+"),
    ("arrete",              r"\barrete\s+(?:interministeriel|interminist[eé]riel|du|n[°o]?)"),
    ("decision",            r"\bdecision\s+n[°o]?\s*\d"),
    ("avis",                r"\bavis\b"),
    ("convention",          r"\bconvention\b"),
    ("accord",              r"\baccord\b"),
    ("nomination",          r"\bnomination\b"),
    ("autre",               r"."),
]
_TYPE_PATTERNS_AR = [
    ("loi",                 r"قانون\s+رقم"),
    ("ordonnance",          r"(?:أمر|امر)\s+رقم\s+\d"),
    ("decret_presidentiel", r"مرسوم\s+رئاسي\s+رقم"),
    ("decret_executif",     r"مرسوم\s+تنفيذي\s+رقم"),
    ("arrete",              r"قرار\s+(?:مشترك|وزاري|رقم|\d)"),
    ("decision",            r"مقرر\s+رقم"),
    ("nomination",          r"تعيين"),
    ("autre",               r"."),
]


def detecter_type_texte(texte: str, lang: str) -> str:
    patterns = _TYPE_PATTERNS_FR if lang == "fr" else _TYPE_PATTERNS_AR
    sample = texte[:600].lower()
    for type_nom, pat in patterns:
        if re.search(pat, sample, re.IGNORECASE):
            return type_nom
    return "autre"


def extraire_numero_texte(texte: str, lang: str) -> Optional[str]:
    if lang == "fr":
        m = re.search(r"n[°o]\s*(\d{2,4}[-‑]\d+)", texte[:400], re.IGNORECASE)
    else:
        m = re.search(r"رقم\s+(\d{2,4}[-‑]\d+)", texte[:400])
    return m.group(1) if m else None


# ── Segmentation en textes juridiques individuels ──────────────

# Patterns complets (non-stubs) — correction du BUG-1
_SEP_FR = re.compile(
    r"(?:\n|\A)"
    r"(?:"
    r"D[eé]cret\s+(?:pr[eé]sidentiel|ex[eé]cutif)\s+n[°o°]"
    r"|Arr[eê]t[eé]\s+(?:interministériel|interminist[eé]riel|du\s+\d|n[°o°])"
    r"|Loi\s+n[°o°]"
    r"|Ordonnance\s+n[°o°]"
    r"|D[eé]cision\s+n[°o°]"
    r"|Avis\b"
    r")",
    re.IGNORECASE,
)
_SEP_AR = re.compile(
    r"(?:"
    r"مرسوم\s+(?:رئاسي|تنفيذي)\s+رقم"
    r"|قرار\s+(?:مشترك|وزاري|رقم)"
    r"|قانون\s+رقم"
    r"|(?:أمر|امر)\s+رقم\s+\d"
    r"|مقرر\s+رقم"
    r")",
)


def segmenter_en_textes(contenu: str, lang: str) -> List[str]:
    """Découpe un fichier JO en textes juridiques individuels (décret, loi, arrêté…)."""
    sep = _SEP_FR if lang == "fr" else _SEP_AR
    positions = []
    for m in sep.finditer(contenu):
        vrai_debut = m.start() + (1 if contenu[m.start()] == "\n" else 0)
        positions.append(vrai_debut)
    if not positions:
        return [contenu] if contenu.strip() else []
    textes: List[str] = []
    for i, pos in enumerate(positions):
        fin = positions[i + 1] if i + 1 < len(positions) else len(contenu)
        segment = contenu[pos:fin].strip()
        if len(segment) > 100:
            textes.append(segment)

    # Fusionner les segments trop courts (sommaire, avis une ligne) avec le suivant
    fusionnes: List[str] = []
    buf = ""
    for seg in textes:
        tok = estimer_tokens(seg, lang)
        if tok < MIN_TOKENS_STR // 2 or _TOC_LINE_RE.search(seg[:200]):
            buf = (buf + "\n" + seg).strip() if buf else seg
            continue
        if buf:
            fusionnes.append((buf + "\n" + seg).strip())
            buf = ""
        else:
            fusionnes.append(seg)
    if buf:
        if fusionnes:
            fusionnes[-1] = (fusionnes[-1] + "\n" + buf).strip()
        else:
            fusionnes.append(buf)

    return fusionnes if fusionnes else ([contenu] if contenu.strip() else [])


# ── Patterns articles ───────────────────────────────────────────

_ART_FR = re.compile(
    r"(?:\n|\A)(?:Art(?:icle)?\.?\s*(?:\d+|1er))\s*[.—\-]",
    re.IGNORECASE,
)
_ART_AR = re.compile(
    r"الماد[ةه]\s+(?:\d+|الأولى|الاولى|الثانية|الثالثة)\s*[:.،—\-]"
)


# ================================================================
# MÉTHODE 1 — STRUCTURELLE
# ================================================================

def _chunker_par_article(texte: str, lang: str,
                         min_tok: int, max_tok: int) -> List[Dict]:
    pat = _ART_FR if lang == "fr" else _ART_AR
    matches = list(pat.finditer(texte))
    if not matches:
        return []

    positions = []
    for m in matches:
        vrai_debut = m.start() + (1 if texte[m.start()] == "\n" else 0)
        titre = nettoyer_titre(m.group().lstrip("\n"))
        positions.append((vrai_debut, titre))

    segments = []
    for i, (pos, titre) in enumerate(positions):
        fin = positions[i + 1][0] if i + 1 < len(positions) else len(texte)
        segments.append((titre, texte[pos:fin].strip()))

    # Fusion des articles trop courts
    fusionnes: List[Tuple[str, str]] = []
    buf_titre = buf_texte = ""
    buf_tokens = 0
    for titre, contenu in segments:
        tok = estimer_tokens(contenu, lang)
        if not buf_texte:
            buf_titre, buf_texte, buf_tokens = titre, contenu, tok
        else:
            buf_texte += "\n" + contenu
            buf_tokens += tok
        if buf_tokens >= min_tok:
            fusionnes.append((buf_titre, buf_texte))
            buf_titre = buf_texte = ""
            buf_tokens = 0
    if buf_texte:
        if fusionnes:
            t, c = fusionnes[-1]
            if estimer_tokens(c, lang) + buf_tokens <= max_tok:
                fusionnes[-1] = (t, c + "\n" + buf_texte)
            else:
                fusionnes.append((buf_titre, buf_texte))
        else:
            fusionnes.append((buf_titre, buf_texte))

    # Construction des chunks, subdivision si trop longs
    chunks = []
    for titre, contenu in fusionnes:
        tok = estimer_tokens(contenu, lang)
        if tok <= max_tok:
            chunks.append({"titre": titre, "texte": contenu,
                           "nb_tokens": tok, "methode": "structurel"})
        else:
            for i, c in enumerate(_chunker_fixe(contenu, lang, max_tok,
                                                min_tok, OVERLAP_TOKENS_STR)):
                c["titre"]  = f"{titre} (partie {i+1})"
                c["methode"] = "structurel+split"
                chunks.append(c)
    return chunks


def _chunker_fixe(texte: str, lang: str,
                  max_tok: int, min_tok: int, overlap_tok: int) -> List[Dict]:
    """
    Chunking fixe avec coupe préférentielle sur \n ou '. '.
    BUG-2 CORRIGÉ : avance_min garantit un pas minimum de (max_chars - overlap_chars)
    pour éviter la boucle quasi-infinie sur texte répétitif.
    """
    max_chars     = max_tok     * (CHARS_PER_TOKEN_FR if lang == "fr" else CHARS_PER_TOKEN_AR)
    overlap_chars = overlap_tok * (CHARS_PER_TOKEN_FR if lang == "fr" else CHARS_PER_TOKEN_AR)
    seuil_coupe   = int(max_chars * 0.70)
    avance_min    = max(1, max_chars - overlap_chars)  # FIX BUG-2

    chunks_bruts = []
    debut = position = 0
    while debut < len(texte):
        fin = min(debut + max_chars, len(texte))
        if fin < len(texte):
            coupe = texte.rfind("\n", debut + seuil_coupe, fin)
            if coupe == -1:
                coupe = texte.rfind(". ", debut + seuil_coupe, fin)
            if coupe != -1:
                fin = coupe + 1
        segment = texte[debut:fin].strip()
        segment = _trim_footer_segment(segment)
        if segment and segment_est_exploitable(segment, lang, min_tok // 2):
            chunks_bruts.append({"titre": f"Bloc {position+1}", "texte": segment,
                                  "nb_tokens": estimer_tokens(segment, lang),
                                  "methode": "fixe"})
            position += 1
        debut = max(debut + avance_min, fin - overlap_chars)

    # Post-fusion des micro-chunks
    chunks_bruts = _dedupliquer_chunks_fichier(chunks_bruts)
    return _fusionner_minichunks(chunks_bruts, lang, min_tok)


def _fusionner_minichunks(chunks: List[Dict], lang: str, min_tok: int) -> List[Dict]:
    if not chunks:
        return []
    result = []
    pending = dict(chunks[0])
    for c in chunks[1:]:
        if pending["nb_tokens"] < min_tok:
            pending["texte"]     += "\n" + c["texte"]
            pending["nb_tokens"]  = estimer_tokens(pending["texte"], lang)
        else:
            result.append(pending)
            pending = dict(c)
    if pending:
        if result and pending["nb_tokens"] < min_tok:
            result[-1]["texte"]     += "\n" + pending["texte"]
            result[-1]["nb_tokens"]  = estimer_tokens(result[-1]["texte"], lang)
        else:
            result.append(pending)
    return result


def chunker_structurel(txt_path: Path) -> Tuple[List[Dict], Dict]:
    texte, meta, lang, annee, num = lire_document(txt_path)
    stem = txt_path.stem
    if not texte.strip():
        return [], {"fichier": txt_path.name, "langue": lang, "annee": annee,
                    "nb_chunks": 0, "chunks_structurels": 0, "chunks_fixes": 0}
    type_texte = detecter_type_texte(texte, lang)
    num_texte  = extraire_numero_texte(texte, lang)

    textes_jur = segmenter_en_textes(texte, lang)
    all_chunks: List[Dict] = []
    idx = 0
    n_struct = n_fixe = 0

    for tj in textes_jur:
        chunks = _chunker_par_article(tj, lang, MIN_TOKENS_STR, MAX_TOKENS_STR)
        if chunks:
            n_struct += len(chunks)
        else:
            chunks = _chunker_fixe(tj, lang, MAX_TOKENS_STR, MIN_TOKENS_STR, OVERLAP_TOKENS_STR)
            n_fixe += len(chunks)
        for i, c in enumerate(chunks):
            all_chunks.append({
                "id": f"{stem}_chunk_{idx:04d}", "texte": c["texte"],
                "langue": lang, "annee": annee, "numero_jo": num,
                "type_texte": type_texte, "numero_texte": num_texte,
                "titre": c["titre"], "position": idx, "position_texte": i,
                "nb_tokens": c["nb_tokens"], "methode": c["methode"],
                "source_fichier": txt_path.name,
                "type_pdf": meta.get("type_pdf"), "ocr_moteur": meta.get("ocr_moteur"),
            })
            idx += 1

    all_chunks = _dedupliquer_chunks_fichier(all_chunks)
    stats = {"fichier": txt_path.name, "langue": lang, "annee": annee,
             "nb_chunks": len(all_chunks), "chunks_structurels": n_struct, "chunks_fixes": n_fixe}
    return all_chunks, stats


# ================================================================
# MÉTHODE 2 — FIXE RÉCURSIF
# ================================================================

_SEP_FIXED_FR = ["\n\n", "\n", ". ", "! ", "? ", "; ", " "]
_SEP_FIXED_AR = ["\n\n", "\n", "، ", ". ", "؟ ", "! ", " "]


def _split_et_merge(texte: str, sep: str, max_chars: int) -> List[str]:
    if sep not in texte:
        return [texte]
    parties = texte.split(sep)
    merged: List[str] = []
    courant = ""
    for i, partie in enumerate(parties):
        segment = (sep if i > 0 else "") + partie
        if len(courant) + len(segment) <= max_chars:
            courant += segment
        else:
            if courant.strip():
                merged.append(courant)
            courant = segment.lstrip()
    if courant.strip():
        merged.append(courant)
    return merged


def _split_recursive(texte: str, lang: str, max_chars: int) -> List[str]:
    if not texte.strip():
        return []
    if len(texte) <= max_chars:
        return [texte.strip()]
    separateurs = _SEP_FIXED_FR if lang == "fr" else _SEP_FIXED_AR
    pending = [texte]
    for sep in separateurs:
        suivant = []
        for chunk in pending:
            if len(chunk) <= max_chars:
                suivant.append(chunk)
            elif sep in chunk:
                suivant.extend(_split_et_merge(chunk, sep, max_chars))
            else:
                suivant.append(chunk)
        pending = suivant
        if all(len(c) <= max_chars for c in pending):
            break
    result = []
    for chunk in pending:
        c = chunk.strip()
        if not c:
            continue
        if len(c) > max_chars:
            for i in range(0, len(c), max_chars):
                part = c[i:i + max_chars].strip()
                if part:
                    result.append(part)
        else:
            result.append(c)
    return [r for r in result if r.strip()]


def _ajouter_overlap_fixe(chunks: List[str], overlap_chars: int) -> List[str]:
    if overlap_chars <= 0 or len(chunks) <= 1:
        return chunks
    result = [chunks[0]]
    for i in range(1, len(chunks)):
        tail = chunks[i - 1][-overlap_chars:]
        for j, ch in enumerate(tail):
            if ch in (" ", "\n"):
                tail = tail[j:].strip()
                break
        else:
            tail = tail.strip()
        result.append((tail + "\n" + chunks[i]) if tail and not chunks[i].startswith(tail) else chunks[i])
    return result


def _fusionner_minichunks_fixe(chunks: List[str], lang: str, min_chars: int) -> List[str]:
    if not chunks:
        return []
    result = []
    pending = chunks[0]
    for chunk in chunks[1:]:
        if len(pending) < min_chars:
            pending += "\n" + chunk
        else:
            result.append(pending)
            pending = chunk
    if pending:
        if result and len(pending) < min_chars:
            result[-1] += "\n" + pending
        else:
            result.append(pending)
    return result


def chunker_fixe_recursif(txt_path: Path) -> Tuple[List[Dict], Dict]:
    texte, meta, lang, annee, num = lire_document(txt_path)
    stem = txt_path.stem
    if not texte.strip():
        return [], {"fichier": txt_path.name, "langue": lang, "annee": annee, "nb_chunks": 0}
    type_texte = detecter_type_texte(texte, lang)
    num_texte  = extraire_numero_texte(texte, lang)

    max_chars     = MAX_TOKENS_FIXED     * (CHARS_PER_TOKEN_FR if lang == "fr" else CHARS_PER_TOKEN_AR)
    overlap_chars = OVERLAP_TOKENS_FIXED * (CHARS_PER_TOKEN_FR if lang == "fr" else CHARS_PER_TOKEN_AR)
    min_chars     = MIN_TOKENS_FIXED     * (CHARS_PER_TOKEN_FR if lang == "fr" else CHARS_PER_TOKEN_AR)

    segments = _split_recursive(texte, lang, max_chars)
    segments = _fusionner_minichunks_fixe(segments, lang, min_chars)
    segments = _ajouter_overlap_fixe(segments, overlap_chars)

    chunks = []
    for i, seg in enumerate(segments):
        seg = _trim_footer_segment(seg)
        if not seg.strip() or not segment_est_exploitable(seg, lang, MIN_TOKENS_FIXED // 2):
            continue
        chunks.append({
            "id": f"{stem}_chunk_{i:04d}", "texte": seg.strip(),
            "langue": lang, "annee": annee, "numero_jo": num,
            "type_texte": type_texte, "numero_texte": num_texte,
            "titre": f"Bloc {i+1}", "position": i, "position_texte": i,
            "nb_tokens": estimer_tokens(seg, lang), "methode": "fixe_recursif",
            "source_fichier": txt_path.name,
            "type_pdf": meta.get("type_pdf"), "ocr_moteur": meta.get("ocr_moteur"),
        })

    chunks = _dedupliquer_chunks_fichier(chunks)
    stats = {"fichier": txt_path.name, "langue": lang, "annee": annee, "nb_chunks": len(chunks)}
    return chunks, stats


# ================================================================
# MÉTHODE 3 — SENTENCE GROUPING
# ================================================================

_SENT_FR_RE = re.compile(
    r"(?<=[.!?;])\s+(?=[A-ZÀÂÉÈÊËÎÏÔÙÛÜÇ\d«])|(?<=\n)\n+", re.VERBOSE
)
_SENT_AR_RE = re.compile(
    r"(?<=[.،؟!])\s+(?=[\u0600-\u06FF\d])|(?<=\n)\n+", re.VERBOSE
)


def _decouper_phrases_sent(texte: str, lang: str) -> List[str]:
    pat = _SENT_FR_RE if lang == "fr" else _SENT_AR_RE
    phrases = pat.split(texte)
    phrases = [p.strip() for p in phrases if p.strip() and len(p.strip()) >= 5]

    # OCR sans ponctuation : découper par lignes puis par blocs vides
    if len(phrases) < 5 and len(texte) > 500:
        lignes = [l.strip() for l in texte.splitlines() if l.strip() and len(l.strip()) >= 5]
        if len(lignes) >= 5:
            phrases = lignes
        else:
            blocs = [b.strip() for b in re.split(r"\n\s*\n", texte) if b.strip()]
            if len(blocs) >= 2:
                phrases = blocs

    max_tok_sent = MAX_TOKENS_SENT if lang == "fr" else MAX_TOKENS_SENT_AR
    result: List[str] = []
    for p in phrases:
        if estimer_tokens(p, lang) > MAX_PHRASE_TOKENS_OCR:
            result.extend(_split_longue_unite(p, lang, MAX_PHRASE_TOKENS_OCR))
        elif estimer_tokens(p, lang) > max_tok_sent:
            result.extend(_split_longue_unite(p, lang, max_tok_sent))
        else:
            result.append(p)
    return [r for r in result if r and segment_est_exploitable(r, lang, 5)]


def _grouper_phrases(phrases: List[str], lang: str) -> List[Tuple[List[str], List[str]]]:
    max_tok_sent = MAX_TOKENS_SENT if lang == "fr" else MAX_TOKENS_SENT_AR  # FIX-3
    groupes = []
    overlap_actuel: List[str] = []
    i = 0
    while i < len(phrases):
        groupe_overlap = list(overlap_actuel)
        groupe_propre: List[str] = []
        tok_courant = sum(estimer_tokens(p, lang) for p in groupe_overlap)
        if tok_courant >= max_tok_sent:
            groupe_overlap = []
            overlap_actuel = []
            tok_courant = 0
        while i < len(phrases):
            tok_p = estimer_tokens(phrases[i], lang)
            if tok_courant + tok_p <= max_tok_sent:
                groupe_propre.append(phrases[i])
                tok_courant += tok_p
                i += 1
            else:
                break
        if not groupe_propre and i < len(phrases):
            groupe_propre.append(phrases[i])
            i += 1
        total = sum(estimer_tokens(p, lang) for p in groupe_overlap + groupe_propre)
        if total < MIN_TOKENS_SENT and groupes:
            prev_ov, prev_pr = groupes[-1]
            groupes[-1] = (prev_ov, prev_pr + groupe_propre)
            tout = prev_ov + prev_pr + groupe_propre
            overlap_actuel = tout[-OVERLAP_SENTENCES:] if len(tout) >= OVERLAP_SENTENCES else tout
            continue
        groupes.append((groupe_overlap, groupe_propre))
        overlap_actuel = groupe_propre[-OVERLAP_SENTENCES:] if groupe_propre else []
    return groupes


def _fusionner_et_resplitter(chunks: List[Dict], lang: str,
                              min_tok: int, max_tok: int) -> List[Dict]:
    if not chunks:
        return chunks
    max_chars = max_tok * (CHARS_PER_TOKEN_FR if lang == "fr" else CHARS_PER_TOKEN_AR)
    for _ in range(5):
        fusion = True
        while fusion:
            fusion = False
            i = 0
            while i < len(chunks):
                if chunks[i]["nb_tokens"] < min_tok:
                    if i + 1 < len(chunks):
                        chunks[i]["texte"] += "\n" + chunks[i+1]["texte"]
                        chunks[i]["nb_tokens"] = estimer_tokens(chunks[i]["texte"], lang)
                        del chunks[i+1]
                        fusion = True
                        continue
                    elif i > 0:
                        chunks[i-1]["texte"] += "\n" + chunks[i]["texte"]
                        chunks[i-1]["nb_tokens"] = estimer_tokens(chunks[i-1]["texte"], lang)
                        del chunks[i]
                        fusion = True
                        i -= 1
                        continue
                i += 1
        result = []
        for c in chunks:
            if c["nb_tokens"] > max_tok:
                start = 0
                j = 0
                while start < len(c["texte"]):
                    end = min(start + max_chars, len(c["texte"]))
                    if end < len(c["texte"]):
                        for pos in range(end - 1, start + max_chars // 2, -1):
                            if c["texte"][pos] in (" ", "\n"):
                                end = pos
                                break
                    part = c["texte"][start:end].strip()
                    if part:
                        nc = dict(c)
                        nc["id"] = f"{c['id']}_s{j}"
                        nc["texte"] = part
                        nc["nb_tokens"] = estimer_tokens(part, lang)
                        result.append(nc)
                        j += 1
                    start = end
            else:
                result.append(c)
        chunks = result
        if not any(c["nb_tokens"] < min_tok or c["nb_tokens"] > max_tok for c in chunks):
            break
    return chunks


def chunker_sentence(txt_path: Path) -> Tuple[List[Dict], Dict]:
    texte, meta, lang, annee, num = lire_document(txt_path)
    stem = txt_path.stem
    if not texte.strip():
        return [], {"fichier": txt_path.name, "langue": lang, "annee": annee,
                    "nb_phrases": 0, "nb_chunks": 0}
    type_texte = detecter_type_texte(texte, lang)
    num_texte  = extraire_numero_texte(texte, lang)

    phrases = _decouper_phrases_sent(texte, lang)
    groupes = _grouper_phrases(phrases, lang)

    chunks = []
    for i, (ov, propres) in enumerate(groupes):
        tous = ov + propres
        txt = " ".join(tous).strip()
        txt = _trim_footer_segment(txt)
        if not txt or not segment_est_exploitable(txt, lang, MIN_TOKENS_SENT // 2):
            continue
        chunks.append({
            "id": f"{stem}_chunk_{i:04d}", "texte": txt,
            "langue": lang, "annee": annee, "numero_jo": num,
            "type_texte": type_texte, "numero_texte": num_texte,
            "titre": f"Groupe {i+1} ({len(propres)} phrases)",
            "position": i, "position_texte": i,
            "nb_tokens": estimer_tokens(txt, lang),
            "nb_phrases": len(propres), "nb_phrases_overlap": len(ov),
            "methode": "sentence_grouping",
            "source_fichier": txt_path.name,
            "type_pdf": meta.get("type_pdf"), "ocr_moteur": meta.get("ocr_moteur"),
        })

    max_tok_sent = MAX_TOKENS_SENT if lang == "fr" else MAX_TOKENS_SENT_AR
    chunks = _fusionner_et_resplitter(chunks, lang, MIN_TOKENS_SENT, max_tok_sent)
    chunks = _dedupliquer_chunks_fichier(chunks)

    stats = {"fichier": txt_path.name, "langue": lang, "annee": annee,
             "nb_phrases": len(phrases), "nb_chunks": len(chunks)}
    return chunks, stats


# ================================================================
# MÉTHODE 4 — HIÉRARCHIQUE (parent → enfant)
# ================================================================

def _chunker_fixe_parent(texte: str, lang: str) -> List[Tuple[str, str]]:
    """
    Fallback fixe pour la construction des parents.
    BUG-2 CORRIGÉ : avance_min garantit un pas minimum pour éviter la
    stagnation sur texte répétitif (pied de page OCR).
    Filet de déduplication en post-traitement.
    """
    max_chars     = MAX_TOKENS_PARENT * (CHARS_PER_TOKEN_FR if lang == "fr" else CHARS_PER_TOKEN_AR)
    overlap_chars = 40 * (CHARS_PER_TOKEN_FR if lang == "fr" else CHARS_PER_TOKEN_AR)
    seuil_coupe   = int(max_chars * 0.70)
    avance_min    = max(1, max_chars - overlap_chars)

    chunks_bruts = []
    debut = position = 0
    while debut < len(texte):
        fin = min(debut + max_chars, len(texte))
        if fin < len(texte):
            coupe = texte.rfind("\n", debut + seuil_coupe, fin)
            if coupe == -1:
                coupe = texte.rfind(". ", debut + seuil_coupe, fin)
            if coupe != -1:
                fin = coupe + 1
        segment = texte[debut:fin].strip()
        segment = _trim_footer_segment(segment)
        if segment and segment_est_exploitable(segment, lang, MIN_TOKENS_PARENT // 2):
            chunks_bruts.append((f"Bloc {position+1}", segment))
            position += 1
        debut = max(debut + avance_min, fin - overlap_chars)

    # Fusion micro-chunks
    fusionnes: List[Tuple[str, str]] = []
    for titre, seg in chunks_bruts:
        if not fusionnes or estimer_tokens(fusionnes[-1][1], lang) >= MIN_TOKENS_PARENT:
            fusionnes.append((titre, seg))
        else:
            t, c = fusionnes[-1]
            fusionnes[-1] = (t, c + "\n" + seg)

    # Déduplication des quasi-doublons (filet de sécurité)
    dedupliques: List[Tuple[str, str]] = []
    for titre, seg in fusionnes:
        if dedupliques:
            taille = min(len(dedupliques[-1][1]), len(seg), 200)
            if taille > 0 and dedupliques[-1][1][:taille] == seg[:taille]:
                continue
        dedupliques.append((titre, seg))
    return dedupliques


def _construire_parents(txt_path: Path) -> Tuple[List[Dict], str, Optional[int], Optional[int], dict, str, Optional[str]]:
    texte, meta, lang, annee, num = lire_document(txt_path)
    stem = txt_path.stem
    if not texte.strip():
        return [], lang, annee, num, meta, "autre", None
    type_texte = detecter_type_texte(texte, lang)
    num_texte  = extraire_numero_texte(texte, lang)

    textes_jur = segmenter_en_textes(texte, lang)
    parents = []
    idx = 0

    for tj in textes_jur:
        articles = _chunker_par_article(tj, lang, MIN_TOKENS_PARENT, MAX_TOKENS_PARENT)
        if not articles:
            # articles retourne List[Dict], convertir en List[Tuple] pour _chunker_fixe_parent style
            blocs = _chunker_fixe_parent(tj, lang)
        else:
            blocs = [(c["titre"], c["texte"]) for c in articles]

        for titre_art, texte_art in blocs:
            tok = estimer_tokens(texte_art, lang)
            if tok > MAX_TOKENS_PARENT:
                sous = _chunker_fixe_parent(texte_art, lang)
                for j, (_, sous_texte) in enumerate(sous):
                    parents.append({
                        "id": f"{stem}_parent_{idx:04d}",
                        "texte": sous_texte, "langue": lang, "annee": annee,
                        "numero_jo": num, "type_texte": type_texte,
                        "numero_texte": num_texte,
                        "titre": f"{titre_art} (partie {j+1})",
                        "position": idx,
                        "nb_tokens": estimer_tokens(sous_texte, lang),
                        "methode": "hierarchical_parent",
                        "source_fichier": txt_path.name,
                        "type_pdf": meta.get("type_pdf"),
                        "ocr_moteur": meta.get("ocr_moteur"),
                    })
                    idx += 1
            else:
                parents.append({
                    "id": f"{stem}_parent_{idx:04d}",
                    "texte": texte_art, "langue": lang, "annee": annee,
                    "numero_jo": num, "type_texte": type_texte,
                    "numero_texte": num_texte, "titre": titre_art,
                    "position": idx, "nb_tokens": tok,
                    "methode": "hierarchical_parent",
                    "source_fichier": txt_path.name,
                    "type_pdf": meta.get("type_pdf"),
                    "ocr_moteur": meta.get("ocr_moteur"),
                })
                idx += 1

    return parents, lang, annee, num, meta, type_texte, num_texte


_SENT_HIER_FR = re.compile(
    r"(?<=[.!?;])\s+(?=[A-ZÀÂÉÈÊËÎÏÔÙÛÜÇ\d«])|(?<=\n)\n+"
)
_SENT_HIER_AR = re.compile(
    r"(?<=[.،؟!])\s+(?=[\u0600-\u06FF\d])|(?<=\n)\n+"
)


def _decouper_phrases_hier(texte: str, lang: str) -> List[str]:
    pat = _SENT_HIER_FR if lang == "fr" else _SENT_HIER_AR
    phrases = pat.split(texte)
    phrases = [p.strip() for p in phrases if p.strip() and len(p.strip()) >= 3]
    if len(phrases) < 3 and len(texte) > 200:
        lignes = [l.strip() for l in texte.splitlines()
                  if l.strip() and len(l.strip()) >= 3 and not _est_ligne_pied_page(l.strip())]
        if len(lignes) >= 3:
            phrases = lignes
    result: List[str] = []
    for p in phrases:
        if estimer_tokens(p, lang) > MAX_PHRASE_TOKENS_OCR:
            result.extend(_split_longue_unite(p, lang, MAX_PHRASE_TOKENS_OCR))
        else:
            result.append(p)
    return result


def _hard_cut_phrase(phrase: str, lang: str, max_tok: int) -> List[str]:
    max_chars = max_tok * (CHARS_PER_TOKEN_FR if lang == "fr" else CHARS_PER_TOKEN_AR)
    if len(phrase) <= max_chars:
        return [phrase]
    parts = []
    start = 0
    while start < len(phrase):
        end = min(start + max_chars, len(phrase))
        if end < len(phrase):
            for pos in range(end - 1, start + max_chars // 2, -1):
                if phrase[pos] in (" ", "\n"):
                    end = pos
                    break
        parts.append(phrase[start:end].strip())
        start = end
    return [p for p in parts if p]


def _grouper_phrases_indices(n: int, tokens_phrases: List[int],
                              max_tok: int, overlap: int) -> List[List[int]]:
    groupes = []
    i = 0
    while i < n:
        groupe = [i]
        total = tokens_phrases[i]
        j = i + 1
        while j < n and total + tokens_phrases[j] <= max_tok:
            groupe.append(j)
            total += tokens_phrases[j]
            j += 1
        groupes.append(groupe)
        avance = max(1, len(groupe) - overlap)
        i += avance
    return groupes


def _construire_enfants(parent: Dict, lang: str) -> List[Dict]:
    parent_id   = parent["id"]
    parent_txt  = parent["texte"]

    def _meta(child_idx: int, texte_enfant: str) -> Dict:
        return {
            "id":              f"{parent_id}_child_{child_idx:04d}",
            "texte":           texte_enfant,
            "parent_id":       parent_id,        # FIX BUG-3 : plus de parent_texte entier
            "parent_titre":    parent["titre"],
            "langue":          lang,
            "annee":           parent["annee"],
            "numero_jo":       parent["numero_jo"],
            "type_texte":      parent["type_texte"],
            "numero_texte":    parent["numero_texte"],
            "nb_tokens":       estimer_tokens(texte_enfant, lang),
            "methode":         "hierarchical_child",
            "source_fichier":  parent["source_fichier"],
            "type_pdf":        parent["type_pdf"],
            "ocr_moteur":      parent["ocr_moteur"],
        }

    phrases = _decouper_phrases_hier(parent_txt, lang)
    if not phrases:
        return [_meta(0, parent_txt[:MAX_TOKENS_CHILD * CHARS_PER_TOKEN_FR].strip())]

    phrases_split = []
    for p in phrases:
        if estimer_tokens(p, lang) > MAX_TOKENS_CHILD:
            phrases_split.extend(_hard_cut_phrase(p, lang, MAX_TOKENS_CHILD))
        else:
            phrases_split.append(p)
    phrases = phrases_split
    n = len(phrases)
    tok_phrases = [estimer_tokens(p, lang) for p in phrases]
    groupes_idx = _grouper_phrases_indices(n, tok_phrases, MAX_TOKENS_CHILD, OVERLAP_SENT_HIER)

    # Fusion des groupes trop petits
    while True:
        fusionne = False
        i = 0
        while i < len(groupes_idx):
            total = sum(tok_phrases[k] for k in groupes_idx[i])
            if total < MIN_TOKENS_CHILD:
                if i + 1 < len(groupes_idx):
                    groupes_idx[i+1] = groupes_idx[i] + groupes_idx[i+1]
                    del groupes_idx[i]
                    fusionne = True
                elif i > 0:
                    groupes_idx[i-1] = groupes_idx[i-1] + groupes_idx[i]
                    del groupes_idx[i]
                    fusionne = True
                    i -= 1
                else:
                    i += 1
            else:
                i += 1
        if not fusionne or len(groupes_idx) <= 1:
            break

    enfants = []
    for child_idx, idx_list in enumerate(groupes_idx):
        texte_enfant = " ".join(phrases[k] for k in idx_list).strip()
        texte_enfant = _trim_footer_segment(texte_enfant)
        if texte_enfant and segment_est_exploitable(texte_enfant, lang, MIN_TOKENS_CHILD // 2):
            enfants.append(_meta(child_idx, texte_enfant))

    # Fusion sans re-split récursif (évite les IDs _s0_s0_s0…)
    enfants = _fusionner_chunks_dict(enfants, lang, MIN_TOKENS_CHILD)
    # Re-numéroter les IDs après fusion
    for i, e in enumerate(enfants):
        e["id"] = f"{parent_id}_child_{i:04d}"
        e["nb_tokens"] = estimer_tokens(e["texte"], lang)
    return enfants


def chunker_hierarchical(txt_path: Path) -> Tuple[List[Dict], List[Dict], Dict]:
    parents, lang, annee, num, meta, type_texte, num_texte = _construire_parents(txt_path)
    enfants: List[Dict] = []
    for p in parents:
        enfants.extend(_construire_enfants(p, lang))
    enfants = _dedupliquer_chunks_fichier(enfants)
    stats = {
        "fichier": txt_path.name, "langue": lang, "annee": annee,
        "nb_parents": len(parents), "nb_enfants": len(enfants),
        "ratio": round(len(enfants) / len(parents), 1) if parents else 0,
    }
    return parents, enfants, stats


# ================================================================
# COMPARAISON DES MÉTHODES (ex phase3_compare.py)
# ================================================================

def _barre(val: float, maxi: float, w: int = 25) -> str:
    n = int(val / maxi * w) if maxi > 0 else 0
    return "█" * n + "░" * (w - n)


def comparer_methodes():
    FICHIERS = [
        ("Structurel",    OUTPUT_DIR / "all_chunks.json",          80, 600),
        ("Fixe récursif", OUTPUT_DIR / "all_chunks_fixed.json",    80, 600),
        ("Sentence",      OUTPUT_DIR / "all_chunks_sentence.json", 40, 300),
        ("Hiérarchique",  OUTPUT_DIR / "all_chunks_children.json", 30, 150),
    ]

    resultats = []
    for nom, fpath, min_tok, max_tok in FICHIERS:
        if not fpath.exists():
            print(f"  ✗ Absent : {fpath}")
            resultats.append((nom, None, min_tok, max_tok))
            continue
        chunks = json.loads(fpath.read_text(encoding="utf-8"))
        print(f"  ✓ {fpath.name} : {len(chunks):,d} chunks")
        resultats.append((nom, chunks, min_tok, max_tok))

    if not any(r[1] for r in resultats):
        print("Aucun fichier de chunks trouvé. Lance d'abord --all ou --method <m>.")
        return

    max_chunks = max(len(r[1]) for r in resultats if r[1])

    print("\n" + "═" * 78)
    print("  COMPARAISON DES MÉTHODES DE CHUNKING — JORADP")
    print("═" * 78)

    for nom, chunks, min_tok, max_tok in resultats:
        if chunks is None:
            print(f"\n  ⚠  {nom} — fichier introuvable")
            continue
        tokens = [c["nb_tokens"] for c in chunks]
        total = len(chunks)
        moy = statistics.mean(tokens)
        med = statistics.median(tokens)
        ect = statistics.stdev(tokens) if len(tokens) > 1 else 0
        sous_min = sum(1 for t in tokens if t < min_tok) / total * 100
        gros     = sum(1 for t in tokens if t > max_tok) / total * 100
        langues  = {}
        for c in chunks:
            langues[c.get("langue","?")] = langues.get(c.get("langue","?"), 0) + 1

        print(f"\n  {'━'*74}")
        print(f"  {nom}")
        print(f"  {'━'*74}")
        print(f"  Chunks         : {total:>7,d}  {_barre(total, max_chunks)}")
        print(f"  Tokens moyen   : {moy:>7.0f}")
        print(f"  Tokens médiane : {med:>7.0f}  (écart-type : {ect:.0f})")
        print(f"  Tokens min/max : {min(tokens):>4d} / {max(tokens):>5d}")
        alerte_min = "⚠  attention" if sous_min > 5 else "✓ OK"
        alerte_max = "⚠  attention" if gros > 2 else "✓ OK"
        print(f"  < {min_tok} tok (micro)  : {sous_min:>5.1f}%  {alerte_min}")
        print(f"  > {max_tok} tok (gros)   : {gros:>5.1f}%  {alerte_max}")
        print(f"  Langues : {langues}")

    print("\n" + "═" * 78)
    print("  Commandes de benchmark :")
    for nom, fpath, _, _ in FICHIERS:
        slug = fpath.stem.replace("all_chunks", "jo").replace("_", "_")
        print(f"    python phase4_benchmark.py --chunks {fpath} --collection {slug} --build --bench")
    print("    python phase4_benchmark.py --compare")
    print("═" * 78)


# ================================================================
# RAPPORT DE DISTRIBUTION
# ================================================================

def rapport_distribution(chunks: List[Dict], label: str = "") -> str:
    tranches = {"<80": 0, "80-200": 0, "200-400": 0, "400-600": 0, ">600": 0}
    for c in chunks:
        t = c["nb_tokens"]
        if   t < 80:   tranches["<80"]     += 1
        elif t < 200:  tranches["80-200"]  += 1
        elif t < 400:  tranches["200-400"] += 1
        elif t < 600:  tranches["400-600"] += 1
        else:          tranches[">600"]    += 1
    total = len(chunks)
    hdr = f"Distribution tokens{' ('+label+')' if label else ''} :"
    lignes = [hdr]
    for lbl, n in tranches.items():
        bar = "█" * int(n / total * 30) if total else ""
        lignes.append(f"  {lbl:>8} tokens : {n:5d} ({n/total*100:4.1f}%)  {bar}")
    return "\n".join(lignes)


# ================================================================
# RUNNER GÉNÉRIQUE
# ================================================================

def run_methode(methode: str):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fichiers = sorted(INPUT_DIR.glob("*.txt"))
    if not fichiers:
        print(f"[ERREUR] Aucun .txt dans {INPUT_DIR}")
        print("         Vérifiez le chemin INPUT_DIR en haut du script.")
        return

    print(f"\n{len(fichiers)} fichiers — MÉTHODE : {methode.upper()}")
    print("=" * 65)
    t0 = time.time()

    if methode == "structurel":
        output = OUTPUT_DIR / "all_chunks.json"
        rapport = OUTPUT_DIR / "rapport_chunking.json"
        tous_chunks, toutes_stats = [], []
        for f in fichiers:
            chunks, stats = chunker_structurel(f)
            tous_chunks.extend(chunks)
            toutes_stats.append(stats)
            flag = ("struct" if stats["chunks_fixes"] == 0
                    else "fixe" if stats["chunks_structurels"] == 0
                    else "mixte")
            print(f"  {f.name:<40} {stats['nb_chunks']:4d} chunks [{flag}]")
        output.write_text(json.dumps(tous_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        rapport.write_text(json.dumps(toutes_stats, ensure_ascii=False, indent=2), encoding="utf-8")
        total = len(tous_chunks)
        print(f"\n{'='*65}\nTotal : {total} chunks | moy {sum(c['nb_tokens'] for c in tous_chunks)/total:.0f} tok")
        print(rapport_distribution(tous_chunks))
        print(f"Sortie : {output}")

    elif methode == "fixe":
        output = OUTPUT_DIR / "all_chunks_fixed.json"
        rapport = OUTPUT_DIR / "rapport_chunking_fixed.json"
        tous_chunks, toutes_stats = [], []
        for f in fichiers:
            chunks, stats = chunker_fixe_recursif(f)
            tous_chunks.extend(chunks)
            toutes_stats.append(stats)
            print(f"  {f.name:<40} {stats['nb_chunks']:4d} chunks [fixe_recursif]")
        output.write_text(json.dumps(tous_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        rapport.write_text(json.dumps(toutes_stats, ensure_ascii=False, indent=2), encoding="utf-8")
        total = len(tous_chunks)
        print(f"\n{'='*65}\nTotal : {total} chunks | moy {sum(c['nb_tokens'] for c in tous_chunks)/total:.0f} tok")
        print(rapport_distribution(tous_chunks))
        print(f"Sortie : {output}")

    elif methode == "sentence":
        output = OUTPUT_DIR / "all_chunks_sentence.json"
        rapport = OUTPUT_DIR / "rapport_chunking_sentence.json"
        tous_chunks, toutes_stats = [], []
        for f in fichiers:
            chunks, stats = chunker_sentence(f)
            tous_chunks.extend(chunks)
            toutes_stats.append(stats)
            print(f"  {f.name:<40} {stats['nb_phrases']:4d} phrases → {stats['nb_chunks']:4d} chunks")
        output.write_text(json.dumps(tous_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        rapport.write_text(json.dumps(toutes_stats, ensure_ascii=False, indent=2), encoding="utf-8")
        total = len(tous_chunks)
        print(f"\n{'='*65}\nTotal : {total} chunks | moy {sum(c['nb_tokens'] for c in tous_chunks)/total:.0f} tok")
        print(rapport_distribution(tous_chunks))
        print(f"Sortie : {output}")

    elif methode == "hierarchical":
        out_parents  = OUTPUT_DIR / "all_chunks_parents.json"
        out_children = OUTPUT_DIR / "all_chunks_children.json"
        rapport      = OUTPUT_DIR / "rapport_chunking_hierarchical.json"
        tous_parents, tous_enfants, toutes_stats = [], [], []
        iterator = tqdm(fichiers, unit="fichier", dynamic_ncols=True) if TQDM_OK else fichiers
        for f in iterator:
            if TQDM_OK:
                iterator.set_description(f"⏳ {f.name[:35]}")
            parents, enfants, stats = chunker_hierarchical(f)
            tous_parents.extend(parents)
            tous_enfants.extend(enfants)
            toutes_stats.append(stats)
            ligne = (f"  {f.name:<40} {stats['nb_parents']:4d} parents "
                     f"→ {stats['nb_enfants']:5d} enfants (×{stats['ratio']})")
            (tqdm.write if TQDM_OK else print)(ligne)
        out_parents.write_text(json.dumps(tous_parents, ensure_ascii=False, indent=2), encoding="utf-8")
        out_children.write_text(json.dumps(tous_enfants, ensure_ascii=False, indent=2), encoding="utf-8")
        rapport.write_text(json.dumps(toutes_stats, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n{'='*65}")
        print(f"Parents  : {len(tous_parents)} | moy {sum(c['nb_tokens'] for c in tous_parents)/len(tous_parents):.0f} tok")
        print(f"Enfants  : {len(tous_enfants)} | moy {sum(c['nb_tokens'] for c in tous_enfants)/len(tous_enfants):.0f} tok")
        print(rapport_distribution(tous_enfants, "enfants"))
        print(f"Sorties : {out_parents} | {out_children}")

    print(f"\nTemps total : {time.time()-t0:.1f}s")
    print(f"\nPour benchmarker :")
    slug = {"structurel": "jo_structural", "fixe": "jo_fixed",
            "sentence": "jo_sentence", "hierarchical": "jo_hierarchical"}.get(methode, methode)
    fchunks = {
        "structurel":    "data/chunks/all_chunks.json",
        "fixe":          "data/chunks/all_chunks_fixed.json",
        "sentence":      "data/chunks/all_chunks_sentence.json",
        "hierarchical":  "data/chunks/all_chunks_children.json",
    }.get(methode, "data/chunks/all_chunks.json")
    print(f"  python phase4_benchmark.py --chunks {fchunks} --collection {slug} --build --bench")


# ================================================================
# MAIN
# ================================================================

def main():
    global INPUT_DIR
    parser = argparse.ArgumentParser(
        description="Phase 3 — Chunking JORADP (script unifié)"
    )
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--method", choices=["structurel", "fixe", "sentence", "hierarchical"],
                     help="Méthode de chunking à lancer")
    grp.add_argument("--all",     action="store_true",
                     help="Lance les 4 méthodes en séquence")
    grp.add_argument("--compare", action="store_true",
                     help="Compare les fichiers de chunks déjà générés")
    parser.add_argument("--input", type=str, default=None,
                        help="Dossier des .txt (défaut : data/extrait_clean/text)")
    args = parser.parse_args()

    if args.input:
        INPUT_DIR = Path(args.input)

    if args.compare:
        comparer_methodes()
    elif args.all:
        for m in ["structurel", "fixe", "sentence", "hierarchical"]:
            run_methode(m)
            print()
    else:
        run_methode(args.method)


if __name__ == "__main__":
    main()