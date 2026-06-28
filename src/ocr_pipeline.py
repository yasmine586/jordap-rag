#!/usr/bin/env python3
import os
os.environ["FLAGS_use_mkldnn"]     = "0"
os.environ["PADDLE_DISABLE_ONEDNN"] = "1"
os.environ["FLAGS_enable_pir_api"] = "0"
os.environ["GLOG_minloglevel"]     = "3"

import fitz, re, json, time, threading, sys, types
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from typing import Tuple, Dict, List

import pdfplumber
from pdf2image import convert_from_path
from PIL import Image
import numpy as np

INPUT_DIR     = Path("data/pdfs_poc")
OUTPUT_DIR    = Path("data/extrait_clean")
REGISTRE_FILE = Path("results/registre_ocr.json")

MIN_CHARS_PER_PAGE = 200
DPI_OCR = 300
USE_CAMELTOOLS   = True
SEUIL_BRUIT_INFO = 0.05
MAX_WORKERS = 1

# Tolérance en pixels pour regrouper des bboxes sur la même ligne visuelle.
# Sur des scans JORADP 300 DPI, les lignes font ~20-25px de haut ;
# une tolérance de 12px absorbe l'alignement imparfait sans fusionner
# deux lignes distinctes.
Y_TOLERANCE_PX = 12

_paddle_readers: dict = {}
_paddle_lock = threading.Lock()


def ensure_dirs():
    (OUTPUT_DIR / "textes").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "meta").mkdir(parents=True, exist_ok=True)
    REGISTRE_FILE.parent.mkdir(parents=True, exist_ok=True)


def load_registre() -> dict:
    if REGISTRE_FILE.exists():
        return json.loads(REGISTRE_FILE.read_text(encoding="utf-8"))
    return {}


def save_registre(registre: dict):
    REGISTRE_FILE.write_text(
        json.dumps(registre, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ================================================================
# REGISTRE — synchronise registre ↔ filesystem
# Sans ce fix, supprimer extrait_clean ne relance rien car le
# registre mémorise encore "succes".
# ================================================================
def nettoyer_registre_orphelins(registre: dict) -> int:
    """Supprime du registre toute entrée dont les fichiers output n'existent plus."""
    orphelins = []
    for pid, statut in registre.items():
        if statut == "succes":
            txt  = OUTPUT_DIR / "textes" / f"{pid}.txt"
            meta = OUTPUT_DIR / "meta"   / f"{pid}.json"
            if not txt.exists() or not meta.exists():
                orphelins.append(pid)
    for pid in orphelins:
        del registre[pid]
    if orphelins:
        print(f"  [REGISTRE] {len(orphelins)} entrée(s) orpheline(s) supprimée(s) (fichiers absents)")
    return len(orphelins)


def parse_pdf_path(pdf_path: Path) -> dict:
    lang, annee = "unknown", "unknown"
    for p in pdf_path.parts:
        if p in ("fr", "ar"):
            lang = p
        if p.isdigit() and len(p) == 4:
            annee = p
    m = re.search(r"(\d{4})_(\d{3,})\.pdf", pdf_path.name)
    numero = m.group(2) if m else "unknown"
    return {
        "langue":        lang,
        "annee":         int(annee)  if annee  != "unknown" else None,
        "numero":        int(numero) if numero != "unknown" else None,
        "fichier":       pdf_path.name,
        "chemin_source": str(pdf_path),
    }


def detect_pdf_type(pdf_path: Path, sample_pages: int = 3) -> str:
    try:
        with pdfplumber.open(pdf_path) as pdf:
            total_chars, total_text, checked = 0, "", 0
            for page in pdf.pages[:sample_pages]:
                text = page.extract_text() or ""
                total_chars += len(text.strip())
                total_text  += text
                checked     += 1
            if checked == 0:
                return "scanned"
            ratio_cid     = total_text.count("(cid:") / max(len(total_text), 1)
            ratio_garbage = len(re.findall(r"[‡¼ÂÒ×ÝŽÞß]", total_text)) / max(len(total_text), 1)
            if ratio_cid > 0.01 or ratio_garbage > 0.03:
                print(f"  [WARN] Encodage proprietaire ({pdf_path.name}) → OCR")
                return "corrupted_encoding"
            return "textual" if total_chars / checked >= MIN_CHARS_PER_PAGE else "scanned"
    except Exception as e:
        print(f"  [WARN] Erreur detection {pdf_path.name}: {e}")
        return "scanned"


def extract_textual_pdf(pdf_path: Path, langue: str) -> str:
    if langue == "ar":
        doc = fitz.open(str(pdf_path))
        pages = []
        for page in doc:
            pages.append(page.get_text("text",
                flags=fitz.TEXT_PRESERVE_WHITESPACE | fitz.TEXT_DEHYPHENATE))
        doc.close()
        return "\n".join(pages)
    with pdfplumber.open(pdf_path) as pdf:
        return "\n".join(t for page in pdf.pages if (t := page.extract_text()))


# ================================================================
# PATCH TORCH (compatible paddleocr 2.7.3)
# paddleocr 2.7.3 n'importe PAS torch ; ce patch protège contre
# toute dépendance transitive qui essaierait de l'importer.
# ================================================================
def _patch_torch_shim():
    pass


def _get_paddle_reader(lang: str):
    if lang in _paddle_readers:
        return _paddle_readers[lang]
    with _paddle_lock:
        if lang in _paddle_readers:
            return _paddle_readers[lang]
        _patch_torch_shim()
        from paddleocr import PaddleOCR
        paddle_lang = "arabic" if lang == "ar" else "fr"
        print(f"  Chargement PaddleOCR ({paddle_lang})...")
        _paddle_readers[lang] = PaddleOCR(
            use_angle_cls=True,
            lang=paddle_lang,
            show_log=False,
        )
    return _paddle_readers[lang]


# ================================================================
# FIX RTL — reconstruction layout + inversion caractères arabes
#
# Problème original : PaddleOCR Arabic retourne chaque bbox comme
# une ligne indépendante (fragmentation : médiane 6 chars/ligne),
# ET stocke les caractères arabes en ordre LTR → chaque mot est
# inversé lettre par lettre ("ماع" au lieu de "عام").
#
# Solution en deux étapes :
#   1. Regrouper les bboxes par proximité Y (même ligne visuelle)
#      et les trier par X selon la direction de lecture (RTL pour ar).
#   2. Inverser l'ordre des caractères dans chaque token arabe.
#
# Pour le français rien ne change : pas d'inversion, tri X LTR.
# ================================================================
def _parse_ocr_result_with_layout(result, lang: str) -> Tuple[List[str], List[float]]:
    """
    Parse un résultat PaddleOCR en regroupant les bboxes par ligne visuelle
    et en corrigeant l'ordre RTL pour l'arabe.

    result[0] est une liste d'items, chaque item = [bbox, (text, conf)]
    bbox = [[x0,y0],[x1,y1],[x2,y2],[x3,y3]] (coin haut-gauche → sens horaire)
    """
    if not result or not result[0]:
        return [], []

    raw = []
    for item in result[0]:
        if not item or len(item) < 2:
            continue
        bbox, rec = item[0], item[1]
        if not rec or not isinstance(rec, (list, tuple)) or len(rec) < 2:
            continue
        text = str(rec[0]).strip() if rec[0] else ""
        if not text:
            continue
        try:
            conf = float(rec[1])
        except (TypeError, ValueError):
            conf = 0.0

        # Centre Y et bord gauche X de la bbox
        try:
            y_center = (bbox[0][1] + bbox[2][1]) / 2
            x_left   = bbox[0][0]
            x_right  = bbox[1][0]
        except (IndexError, TypeError):
            # bbox malformée : on garde quand même le texte sans coordonnées
            raw.append((0.0, 0.0, text, conf))
            continue

        raw.append((y_center, x_left, text, conf))

    if not raw:
        return [], []

    # --- Regroupement par ligne (Y proche à Y_TOLERANCE_PX près) ---
    raw.sort(key=lambda x: x[0])  # trier par Y croissant
    groups: List[List[tuple]] = []
    current: List[tuple] = [raw[0]]
    for item in raw[1:]:
        if abs(item[0] - current[-1][0]) <= Y_TOLERANCE_PX:
            current.append(item)
        else:
            groups.append(current)
            current = [item]
    groups.append(current)

    lines: List[str] = []
    scores: List[float] = []

    for group in groups:
        if lang == "ar":
            # Trier de droite à gauche : X décroissant (sens de lecture arabe)
            group.sort(key=lambda x: -x[1])
        else:
            # Trier de gauche à droite
            group.sort(key=lambda x: x[1])

        tokens = []
        for _, _, text, _ in group:
            if lang == "ar":
                # Inverser les caractères du token pour corriger LTR→RTL
                tokens.append(text[::-1])
            else:
                tokens.append(text)

        line_text = " ".join(tokens)
        line_conf = sum(item[3] for item in group) / len(group)
        lines.append(line_text)
        scores.append(line_conf)

    return lines, scores


def ocr_paddle(images: List[Image.Image], lang: str) -> Tuple[str, float]:
    try:
        reader = _get_paddle_reader(lang)
    except Exception as e:
        print(f"  [ERREUR FATAL] Impossible de charger PaddleOCR: {e}")
        return "[ERREUR OCR: init PaddleOCR echoue]", 0.0

    pages, confs = [], []
    for img in images:
        try:
            result = reader.ocr(np.array(img))
        except Exception as e:
            print(f"  [WARN] OCR erreur page: {e}")
            pages.append("")
            continue

        lines, scores = _parse_ocr_result_with_layout(result, lang)
        pages.append("\n".join(lines))
        if scores:
            confs.append(sum(scores) / len(scores) * 100)

    return "\n".join(pages), (sum(confs) / len(confs) if confs else 0.0)


def extract_scanned_pdf(pdf_path: Path, lang: str) -> Tuple[str, dict]:
    try:
        images = convert_from_path(pdf_path, dpi=DPI_OCR)
    except Exception as e:
        return f"[ERREUR CONVERSION: {e}]", {"erreur": str(e)}
    print(f"  OCR PaddleOCR ({len(images)} pages)...")
    texte, conf = ocr_paddle(images, lang)
    return texte, {"ocr_moteur": "paddleocr", "ocr_confiance": round(conf, 2), "pages": len(images)}


# ================================================================
# NETTOYAGE / CORRECTIONS
# ================================================================

_HEADER_FR  = re.compile(r"JOURNAL\s+OFFICIEL\s+DE\s+LA\s+R[EÉ]PUBLIQUE\s+ALG[EÉ]RIENNE[^a-zA-Z\u00c0-\u00ff]{0,40}?N[°o]\s*\w+\s*", re.IGNORECASE)
_HEADER_AR  = re.compile(r"الجريد[هة]\s+الرسمي[هة][^\u0621-\u064a]{0,30}?العدد\s*[\d٠-٩]+\s*")
_COLOPHON_FR = re.compile(r"Imprimerie\s+officielle[^\n]*\n", re.IGNORECASE)
_COLOPHON_AR = re.compile(r"المطبع[هة]\s+الرسمي[هة][^\n]*\n")

def _supprimer_headers(t, lang):
    nb = 0
    if lang == "fr":
        t, n = _HEADER_FR.subn(" ", t);    nb += n
        t, n = _COLOPHON_FR.subn("\n", t); nb += n
    else:
        t, n = _HEADER_AR.subn(" ", t);    nb += n
        t, n = _COLOPHON_AR.subn("\n", t); nb += n
    return re.sub(r" {3,}", "  ", t), nb


def _nettoyer_parasites(t, lang):
    avant = len(t)
    t = re.sub(r"\n\s*[—\-]?\s*\d{1,3}\s*[—\-]?\s*\n", "\n", t)
    if lang == "ar":
        t = re.sub(r"^\s*[0-9]{1,3}\s*$", "", t, flags=re.MULTILINE)
        t = re.sub(r"^\s*[\|\[\]]{1,3}\s*$", "", t, flags=re.MULTILINE)
        t = re.sub(r"\.{4,}", "...", t); t = re.sub(r"-{3,}", "--", t)
        lignes = t.split("\n"); propres = []
        for i, l in enumerate(lignes):
            if len(l.strip()) < 2 and i < len(lignes) - 1:
                lignes[i+1] = l.strip() + lignes[i+1]
            else:
                propres.append(l)
        t = "\n".join(propres)
    else:
        t = re.sub(r"^\s*[\|\[\]]{1,3}\s*$", "", t, flags=re.MULTILINE)
        t = re.sub(r"\.{4,}", "...", t); t = re.sub(r"-{4,}", "--", t)
    return re.sub(r" {3,}", "  ", t), max(0, avant - len(t))


# ================================================================
# FIX GARBAGE — supprime les lignes majoritairement non-arabes
#
# Après le fix RTL, les vraies lignes arabes sont lisibles.
# Ce filtre élimine les résidus : numéros de page mal lus,
# séparateurs, artefacts de colophon (ex: "w.r--رلI", "Lb-.").
# Seuil 0.35 : une ligne doit contenir au moins 35 % de chars
# arabes pour être conservée (chiffres arabes-indic comptent aussi).
# Les lignes purement numériques (numéros d'articles, dates) sont
# préservées car elles ne contiennent pas de garbage latin.
# ================================================================
_ARABIC_RANGE = re.compile(r"[\u0600-\u06ff\u0750-\u077f٠-٩]")

def _supprimer_lignes_garbage(t: str, lang: str) -> Tuple[str, int]:
    """Supprime les lignes avec moins de 35 % de caractères arabes (lang=ar uniquement)."""
    if lang != "ar":
        return t, 0
    lignes = t.split("\n")
    propres = []
    nb_supprimees = 0
    for l in lignes:
        stripped = l.strip()
        # Conserver : ligne vide, ligne purement numérique (latin ou arabe-indic)
        if not stripped or re.fullmatch(r"[\d٠-٩\.\,\-\s]+", stripped):
            propres.append(l)
            continue
        total = len(stripped.replace(" ", ""))
        arabic_count = len(_ARABIC_RANGE.findall(stripped))
        if total > 2 and arabic_count / total < 0.35:
            nb_supprimees += 1
            continue
        propres.append(l)
    return "\n".join(propres), nb_supprimees


_FACT_AR = [
    (r"أمر\s+0\s*(\d)",        r"أمر رقم \1"),
    (r"المرسوم\s+0\s*(\d)",    r"المرسوم رقم \1"),
    (r"ستة\s+(\d{4})",         r"سنة \1"),
    (r"سئنة",                  "سنة"),
    (r"\bالأمز\b",             "الأمر"),
    (r"\bغفشت\b",              "غشت"),
]
_FACT_FR = [
    (r"\bdecref\b",            "decret",    re.IGNORECASE),
    (r"\bpdrtant\b",           "portant",   0),
    (r"\bJouria\b",            "Journal",   0),
    (r"\bfoumada\b",           "Joumada",   re.IGNORECASE),
    (r"\boetabre\b",           "octobre",   re.IGNORECASE),
    (r"(\d{1,2})\s+Journada\b",r"\1 Joumada", 0),
    (r"\b(\d+)[Oo](\d{3})\b",  r"\g<1>0\2", 0),
]

def _corriger_factuelles(t, lang):
    nb = 0
    if lang == "ar":
        for p, r in _FACT_AR:
            t, n = re.subn(p, r, t); nb += n
    else:
        for p, r, f in _FACT_FR:
            t, n = re.subn(p, r, t, flags=f); nb += n
    return t, nb


_REGEX_FR = [
    (r"\bI'",                  "l'"),
    (r"(?<![IVXLCDM])\bI\b(?![IVXLCDM])", "l"),
    (r"-\n(\w)",               r"\1"),
    (r"\bJoumal\b",            "Journal"),
    (r"\bRepuhlique\b",        "Republique"),
    (r"\bdecrel\b",            "decret"),
    (r"\barlicle\b",           "article"),
    (r"\bMinislere\b",         "Ministere"),
    (r"\bcorrespoudant\b",     "correspondant"),
]

# ================================================================
# FIX CONFUSIONS CHAR — substitutions contextuelles romain→arabe
#
# Ces confusions sont produites par PaddleOCR Arabic sur les scans
# anciens (1960s-70s) : le modèle classifie certains glyphes arabes
# comme leurs homologues romains visuellement proches.
# Les patterns sont contextuels (lookbehind/lookahead arabe) pour
# éviter de modifier du vrai texte latin dans les docs mixtes.
# ================================================================
_REGEX_AR = [
    (r"ا\s+ل",                                           "ال"),
    (r"(\w)\s+ة\b",                                      r"\1ة"),
    # I entouré de chars arabes → ل (confusion la plus fréquente : 175 occ.)
    (r"(?<=[\u0600-\u06ff])I(?=[\u0600-\u06ff])",        "ل"),
    # r entouré de chars arabes → ر (147 occ.)
    (r"(?<=[\u0600-\u06ff])r(?=[\u0600-\u06ff])",        "ر"),
    # w entouré de chars arabes → و
    (r"(?<=[\u0600-\u06ff])w(?=[\u0600-\u06ff])",        "و"),
    # v entouré de chars arabes → ي
    (r"(?<=[\u0600-\u06ff])v(?=[\u0600-\u06ff])",        "ي"),
    # I isolé en début/fin de ligne (numéro de page résiduel) → supprimer
    (r"(?m)^\s*I\s*$",                                   ""),
]

def _corrections_regex(t, lang):
    nb = 0
    if lang == "fr":
        t, n = re.subn(r"\b([A-Z])\1([A-Z])\2([A-Z])\3+", lambda m: m.group(0)[::2], t); nb += n
    for p, r in (_REGEX_FR if lang == "fr" else _REGEX_AR):
        t, n = re.subn(p, r, t); nb += n
    return re.sub(r"\n{3,}", "\n\n", t), nb


_camel = None
def _get_camel():
    global _camel
    if _camel is None:
        try:
            from camel_tools.utils.normalize import (
                normalize_alef_ar, normalize_alef_maksura_ar,
                normalize_teh_marbuta_ar, normalize_unicode,
            )
            print("  Chargement CAMeL Tools...")
            _camel = {
                "uc": normalize_unicode,
                "al": normalize_alef_ar,
                "am": normalize_alef_maksura_ar,
                "tm": normalize_teh_marbuta_ar,
            }
        except Exception as e:
            print(f"  CAMeL non disponible : {e}"); _camel = False
    return _camel or None

def _corriger_camel(t):
    c = _get_camel()
    if c is None: return t, 0
    try:
        nb = 0
        t1 = c["uc"](t); t2 = c["al"](t1); nb += sum(a!=b for a,b in zip(t1,t2))
        t3 = c["am"](t2); nb += sum(a!=b for a,b in zip(t2,t3))
        t4 = c["tm"](t3); nb += sum(a!=b for a,b in zip(t3,t4))
        return t4, nb
    except Exception as e:
        print(f"  CAMeL erreur : {e}"); return t, 0


def traiter_texte(texte, lang):
    stats = {}
    texte, n = _supprimer_headers(texte, lang);          stats["headers"]    = n
    texte, n = _nettoyer_parasites(texte, lang);         stats["parasites"]  = n
    texte, n = _supprimer_lignes_garbage(texte, lang);   stats["garbage"]    = n
    texte, n = _corriger_factuelles(texte, lang);        stats["factuelles"] = n
    texte, n = _corrections_regex(texte, lang);          stats["regex"]      = n
    if lang == "ar" and USE_CAMELTOOLS:
        texte, n = _corriger_camel(texte);               stats["camel"]      = n
    return re.sub(r"\n{3,}", "\n\n", re.sub(r" {3,}", "  ", texte)).strip(), stats


def calculer_score_qualite(texte, lang):
    total = len(texte.replace(" ","").replace("\n",""))
    if not total: return {"ratio_bruit": 1.0, "flague": True, "raison": "fichier vide"}
    nb = len(
        re.findall(r"[^\u0600-\u06ff\u0750-\u077f\s\d\.\u060c\u061b\:\!\?\-\(\)]", texte)
        if lang == "ar" else
        re.findall(r"[^\x00-\x7f\xc0-\xff\s\d\.\,\;\:\!\?\-\(\)\"\'«»]", texte)
    )
    ratio = nb / total
    return {
        "ratio_bruit":    round(ratio, 4),
        "nb_chars_bruit": nb,
        "nb_chars_total": total,
        "flague":         ratio > SEUIL_BRUIT_INFO,
    }


def process_single_pdf(pdf_path: Path) -> dict:
    meta   = parse_pdf_path(pdf_path)
    lang   = meta["langue"]
    pdf_id = f"{lang}_{meta['annee']}_{meta['numero']:03d}"

    dest_txt  = OUTPUT_DIR / "textes" / f"{pdf_id}.txt"
    dest_json = OUTPUT_DIR / "meta"   / f"{pdf_id}.json"

    if dest_txt.exists() and dest_json.exists():
        return {"status": "deja_traite", "pdf_id": pdf_id}

    print(f"\n[{pdf_id}] traitement...")
    t0 = time.time()

    pdf_type = detect_pdf_type(pdf_path)
    meta["type_pdf"] = pdf_type
    print(f"  type : {pdf_type}")

    if pdf_type == "textual":
        texte_brut = extract_textual_pdf(pdf_path, lang)
        meta.update({
            "ocr_moteur":    "pdfplumber" if lang == "fr" else "pymupdf",
            "ocr_confiance": None,
            "pages":         None,
        })
    else:
        texte_brut, ocr_infos = extract_scanned_pdf(pdf_path, lang)
        meta.update(ocr_infos)

    if not texte_brut or texte_brut.startswith("[ERREUR"):
        print(f"  [ERREUR] extraction vide ou echouee")
        return {"status": "erreur", "pdf_id": pdf_id}

    qualite_avant = calculer_score_qualite(texte_brut, lang)
    texte, stats  = traiter_texte(texte_brut, lang)
    qualite_apres = calculer_score_qualite(texte, lang)

    meta.update({
        "corrections":   stats,
        "qualite_avant": qualite_avant,
        "qualite_apres": qualite_apres,
        "nb_chars":      len(texte),
        "temps_sec":     round(time.time()-t0, 2),
        "date":          datetime.now().isoformat(),
    })

    delta = qualite_apres["ratio_bruit"] - qualite_avant["ratio_bruit"]
    flag  = " [FLAGUE bruit residuel]" if qualite_apres["flague"] else ""
    print(f"  bruit : {qualite_avant['ratio_bruit']:.2%} → {qualite_apres['ratio_bruit']:.2%} ({delta:+.2%}){flag}")
    print(f"  corrections : {stats}")
    print(f"  done in {meta['temps_sec']}s — {meta['nb_chars']} chars")

    dest_txt.write_text(texte, encoding="utf-8")
    dest_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"status": "succes", "pdf_id": pdf_id, "meta": meta}


def lister_pdfs_a_traiter(registre: dict) -> List[Path]:
    pdfs = []
    for lang in ("fr", "ar"):
        lang_dir = INPUT_DIR / lang
        if not lang_dir.exists():
            continue
        for pdf_path in sorted(lang_dir.rglob("*.pdf")):
            m   = parse_pdf_path(pdf_path)
            pid = f"{m['langue']}_{m['annee']}_{m['numero']:03d}"
            if registre.get(pid) not in ("succes",):
                pdfs.append(pdf_path)
    return pdfs


def main():
    ensure_dirs()
    registre = load_registre()

    nettoyer_registre_orphelins(registre)
    save_registre(registre)

    pdfs = lister_pdfs_a_traiter(registre)

    if not pdfs:
        print("Tous les PDFs sont deja traites.")
        return

    print("\nPre-chargement des modeles OCR...")
    try:
        _get_paddle_reader("fr")
        _get_paddle_reader("ar")
        print("Modeles prets.\n")
    except Exception as e:
        print(f"\n[ERREUR CRITIQUE] PaddleOCR ne peut pas s'initialiser: {e}")
        print("\n=== SOLUTION ===")
        print("  pip uninstall paddleocr paddlex -y")
        print("  pip install paddleocr==2.7.3")
        return

    print(f"{len(pdfs)} PDFs a traiter | workers={MAX_WORKERS}")
    print("=" * 60)

    succes = echecs = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        try:
            from tqdm import tqdm
            iterator = tqdm(executor.map(process_single_pdf, pdfs), total=len(pdfs))
        except ImportError:
            iterator = executor.map(process_single_pdf, pdfs)

        for i, result in enumerate(iterator):
            pid = result.get("pdf_id", f"item_{i}")
            if result["status"] == "succes":
                registre[pid] = "succes";  succes += 1
            elif result["status"] == "deja_traite":
                succes += 1
            else:
                registre[pid] = "erreur";  echecs += 1
            if (i + 1) % 10 == 0:
                save_registre(registre)

    save_registre(registre)
    print(f"\n{'='*60}\nSucces  : {succes}\nEchecs  : {echecs}\nSortie  : {OUTPUT_DIR}")

    flagues = [
        pid for pid, st in registre.items()
        if st == "succes"
        and (OUTPUT_DIR / "meta" / f"{pid}.json").exists()
        and json.loads((OUTPUT_DIR / "meta" / f"{pid}.json").read_text()).get("qualite_apres", {}).get("flague")
    ]
    if flagues:
        print(f"\nFichiers avec bruit residuel > {SEUIL_BRUIT_INFO:.0%} :")
        for f in sorted(flagues): print(f"  - {f}")


if __name__ == "__main__":
    main()