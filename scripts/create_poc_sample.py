#!/usr/bin/env python3
"""
Cree un echantillon POC de 40 PDFs strategiquement choisis (diversifies) :
  - Recents textuels (2022-2024) : 20 PDFs
  - Anciens scannes (1995-2005) : 12 PDFs  
  - Historiques (1962-1990)      : 8 PDFs

La diversification par annee et langue est essentielle pour evaluer
correctement l'OCR, le chunking et la recherche semantique.
"""

import shutil
import random
from pathlib import Path

SOURCE = Path("data/pdfs")
DEST   = Path("data/pdfs_poc")

random.seed(42)
DEST.mkdir(parents=True, exist_ok=True)

selected = []

def pick_files(lang, years, count_per_year):
    """Selectionne N PDFs par annee (maximum count_per_year par an), melanges."""
    picked = []
    for year in years:
        year_dir = SOURCE / lang / str(year)
        if not year_dir.exists():
            continue
        files = sorted(year_dir.glob("*.pdf"))
        if not files:
            continue
        n = min(count_per_year, len(files))
        picked.extend(random.sample(files, n))
    return picked

# ============================================================
# 1. RECENTS TEXTUELS (2022-2024) : 20 PDFs
#    Idéal pour evaluer pdfplumber et les chunks d'articles
# ============================================================
print("📄 Recents textuels (2022-2024)...")
fr_recent = pick_files("fr", [2022, 2023, 2024], 3)   # 3 par an = 9 FR
ar_recent = pick_files("ar", [2022, 2023, 2024], 3)   # 3 par an = 9 AR
# On a 18, on prend 2 de plus pour arriver à 20 (ex: 1 FR + 1 AR supplementaires)
extra_fr = pick_files("fr", [2022], 1)
extra_ar = pick_files("ar", [2022], 1)
fr_recent.extend(extra_fr)
ar_recent.extend(extra_ar)
selected.extend([(p, "recent") for p in fr_recent + ar_recent])

# ============================================================
# 2. ANCIENS SCANNES (1995-2005) : 12 PDFs
#    OCR difficile, melange FR/AR, plusieurs annees charnieres
# ============================================================
print("📄 Anciens scannes (1995-2005)...")
years_old = [1995, 1998, 2000, 2002, 2005]
fr_old = pick_files("fr", years_old, 1)   # 1 par an = 5 FR
ar_old = pick_files("ar", years_old, 1)   # 1 par an = 5 AR
# On a 10, on prend 2 supplementaires (ex: 2000 et 2005)
extra_fr_old = pick_files("fr", [2000, 2005], 1)
extra_ar_old = pick_files("ar", [2000, 2005], 1)
fr_old.extend(extra_fr_old)
ar_old.extend(extra_ar_old)
selected.extend([(p, "ancien") for p in fr_old + ar_old])

# ============================================================
# 3. HISTORIQUES (1962-1990) : 8 PDFs
#    Tres anciens, scans de qualite variable, structure differente
# ============================================================
print("📄 Historiques (1962-1990)...")
hist_years = [1962, 1965, 1970, 1975, 1980, 1985, 1988, 1990]
fr_hist = pick_files("fr", hist_years, 1)   # 1 par an si disponible
ar_hist = pick_files("ar", hist_years, 1)
# On prend au maximum 8 au total (4 FR + 4 AR par exemple)
hist_all = fr_hist + ar_hist
if len(hist_all) > 8:
    # Equilibrer FR/AR si possible
    fr_sample = fr_hist[:4] if len(fr_hist) >= 4 else fr_hist
    ar_sample = ar_hist[:4] if len(ar_hist) >= 4 else ar_hist
    hist_all = fr_sample + ar_sample
    if len(hist_all) > 8:
        hist_all = random.sample(hist_all, 8)
selected.extend([(p, "historique") for p in hist_all])

# Copie
print(f"\n📁 Copie vers {DEST}...")
for pdf, category in selected:
    rel = pdf.relative_to(SOURCE)
    dest = DEST / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf, dest)

# Stats
nb_fr = len(list(DEST.glob("fr/**/*.pdf")))
nb_ar = len(list(DEST.glob("ar/**/*.pdf")))
total_size = sum(f.stat().st_size for f in DEST.rglob("*.pdf")) / 1024 / 1024

print("\n" + "=" * 50)
print(f"✅ ECHANTILLON POC PRET (40 PDFs)")
print(f"   Total : {len(selected)} PDFs")
print(f"   FR : {nb_fr} | AR : {nb_ar}")
print(f"   Taille : {total_size:.1f} Mo")
print(f"\n   Composition :")
print(f"   - Recents (2022-2024)    : {len([s for s in selected if s[1]=='recent'])}")
print(f"   - Anciens (1995-2005)    : {len([s for s in selected if s[1]=='ancien'])}")
print(f"   - Historiques (1962-1990): {len([s for s in selected if s[1]=='historique'])}")
print(f"\n   Chemin : {DEST.resolve()}")
print("=" * 50)
print("\nProchaines etapes :")
print("  1. Modifie phase2_ocr_pipeline.py : INPUT_DIR = Path('data/pdfs_poc')")
print("  2. python phase2_ocr_pipeline.py")
print("  3. python phase3_v2.py")
print("  4. python phase4_benchmark.py --build --bench")