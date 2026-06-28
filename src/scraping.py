"""
SCRAPER JORADP — VERSION PARALLÈLE PAR ANNÉES
==============================================
Différence clé vs versions précédentes :
  - Avant : années scannées UNE PAR UNE (séquentiel)
             → 1962 finie avant de commencer 1963
  - Maintenant : toutes les années scannées EN PARALLÈLE
             → 1962, 1963, 1964... tournent simultanément
             → Gain : ×4 à ×8 sur le temps de scan

Architecture :
  - 1 sémaphore global (CONCURRENT = 5) contrôle le total
    de requêtes simultanées vers le serveur → légalement prudent
  - asyncio.gather() sur toutes les années à la fois
  - Arrêt par échecs consécutifs (pas de MAX_NUMEROS fixe)
  - Reprise automatique si interrompu

Installation : pip install aiohttp aiofiles
Lancer       : python scraper_parallel.py
"""

import asyncio
import aiohttp
import aiofiles
import json
import logging
import time
from datetime import datetime
from pathlib import Path

# ══════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════

ANNEE_DEBUT          = 1962
ANNEE_FIN            = 2026
CONCURRENT           = 5     # requêtes simultanées TOTAL (partagé entre toutes les années)
DELAI_OK             = 0.5   # réduit vs 1.0 : le sémaphore contrôle déjà la charge
DELAI_404            = 0.1   # très court sur les 404
TIMEOUT              = 15
STOP_APRES_N_MANQUES = 5     # échecs consécutifs avant de passer à l'année suivante

# Nombre d'années traitées en parallèle
# 65 ans × 5 connexions = trop si toutes en même temps
# On limite à 10 années simultanées = bon équilibre
ANNEES_PARALLELES = 10

OUTPUT_DIR    = Path("data/pdfs")
RESULTS_FILE  = Path("results/pdfs_trouves.json")
REGISTRE_FILE = Path("results/registre_telecharges.json")
LOG_FILE      = Path("logs/scraper_parallel.log")

PATTERNS = {
    "fr": "https://www.joradp.dz/FTP/jo-francais/{annee}/F{annee}{num:03d}.pdf",
    "ar": "https://www.joradp.dz/FTP/jo-arabe/{annee}/A{annee}{num:03d}.pdf",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer":    "https://www.joradp.dz/HAR/Index.htm",
    "Accept":     "application/pdf,*/*",
}

# ══════════════════════════════════════════════════════════════════
#  LOGGING
# ══════════════════════════════════════════════════════════════════

Path("logs").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("scraper_parallel")

# Thread-safe stats (modifiées depuis plusieurs coroutines simultanées)
class Stats:
    def __init__(self):
        self.testees  = 0
        self.trouvees = 0
        self._404     = 0
        self.erreurs  = 0
        self._lock    = asyncio.Lock()

    async def add(self, field, n=1):
        async with self._lock:
            setattr(self, field, getattr(self, field) + n)

# ══════════════════════════════════════════════════════════════════
#  REGISTRE (reprise si interrompu)
# ══════════════════════════════════════════════════════════════════

def charger_registre() -> set:
    if REGISTRE_FILE.exists():
        with open(REGISTRE_FILE, encoding="utf-8") as f:
            return set(json.load(f))
    return set()

def sauvegarder_registre(registre: set):
    with open(REGISTRE_FILE, "w", encoding="utf-8") as f:
        json.dump(list(registre), f, ensure_ascii=False)

# ══════════════════════════════════════════════════════════════════
#  PHASE 1 — SCAN PARALLÈLE
# ══════════════════════════════════════════════════════════════════

async def tester_url(session, semaphore, annee, num, langue, stats: Stats):
    """
    Requête HEAD légère pour vérifier si un PDF existe.
    Le sémaphore global limite le total de requêtes simultanées.
    """
    url = PATTERNS[langue].format(annee=annee, num=num)

    async with semaphore:
        try:
            timeout = aiohttp.ClientTimeout(total=TIMEOUT)
            async with session.head(url, timeout=timeout) as r:
                await stats.add("testees")

                if r.status == 200:
                    taille = r.headers.get("Content-Length")
                    await stats.add("trouvees")
                    log.info(
                        f"✅ {annee} N°{num:03d} [{langue.upper()}]"
                        + (f"  {int(taille)//1024} Ko" if taille else "")
                    )
                    await asyncio.sleep(DELAI_OK)
                    return {
                        "url":    url,
                        "annee":  annee,
                        "num":    num,
                        "langue": langue,
                        "taille": int(taille) if taille else None,
                    }

                elif r.status == 404:
                    await stats.add("_404")
                    await asyncio.sleep(DELAI_404)
                    return None

                else:
                    log.warning(f"⚠️  HTTP {r.status} → {url}")
                    await stats.add("erreurs")
                    await asyncio.sleep(DELAI_OK)
                    return None

        except (asyncio.TimeoutError, aiohttp.ClientError) as e:
            await stats.add("erreurs")
            await asyncio.sleep(DELAI_OK)
            return None


async def scanner_annee(session, semaphore, annee, stats: Stats):
    """
    Scanne une année sans limite MAX arbitraire.
    Arrêt après STOP_APRES_N_MANQUES numéros consécutifs absents.
    Tourne en parallèle avec les autres années grâce au sémaphore global.
    """
    pdfs_annee           = []
    consecutive_missing  = 0
    num                  = 1
    a_trouve_au_moins_un = False

    while True:
        # FR et AR testés en parallèle pour ce numéro
        resultats = await asyncio.gather(
            tester_url(session, semaphore, annee, num, "fr", stats),
            tester_url(session, semaphore, annee, num, "ar", stats),
        )

        found = any(r is not None for r in resultats)

        if found:
            a_trouve_au_moins_un = True
            consecutive_missing  = 0
            pdfs_annee.extend([r for r in resultats if r is not None])
        else:
            if a_trouve_au_moins_un:
                consecutive_missing += 1
                if consecutive_missing >= STOP_APRES_N_MANQUES:
                    log.info(
                        f"  🛑 {annee} — fin détectée à N°{num:03d} "
                        f"({STOP_APRES_N_MANQUES} manques consécutifs)"
                    )
                    break
            else:
                # Pas encore trouvé → on essaie jusqu'à N°20 avant d'abandonner
                if num > 20:
                    log.info(f"  🔕 {annee} — aucun numéro jusqu'à N°{num}, année vide")
                    break

        num += 1

    log.info(f"  📁 {annee} → {len(pdfs_annee)} PDFs trouvés")
    return pdfs_annee


async def phase_scan():
    """
    ═══════════════════════════════════════════════════════════
    DIFFÉRENCE PRINCIPALE vs versions précédentes :

    Avant (séquentiel) :
        for annee in range(1962, 2027):          ← une par une
            await scanner_annee(annee)

    Maintenant (parallèle par batch) :
        for batch in batches:                    ← 10 années à la fois
            await asyncio.gather(*[scanner_annee(a) for a in batch])

    Le sémaphore global (5 slots) est partagé entre TOUTES les
    coroutines simultanées → jamais plus de 5 requêtes en vol,
    quelle que soit l'année en cours.
    ═══════════════════════════════════════════════════════════
    """
    log.info("═" * 60)
    log.info("  PHASE 1 — SCAN PARALLÈLE PAR ANNÉES")
    log.info(f"  {ANNEE_DEBUT} → {ANNEE_FIN} | {CONCURRENT} connexions globales")
    log.info(f"  {ANNEES_PARALLELES} années traitées simultanément")
    log.info("═" * 60)

    semaphore = asyncio.Semaphore(CONCURRENT)   # sémaphore GLOBAL partagé
    stats     = Stats()
    tous_pdfs = []
    t0        = time.time()

    toutes_annees = list(range(ANNEE_DEBUT, ANNEE_FIN + 1))

    # Découper en batches de ANNEES_PARALLELES années
    batches = [
        toutes_annees[i : i + ANNEES_PARALLELES]
        for i in range(0, len(toutes_annees), ANNEES_PARALLELES)
    ]

    connector = aiohttp.TCPConnector(limit=CONCURRENT, limit_per_host=CONCURRENT)
    async with aiohttp.ClientSession(headers=HEADERS, connector=connector) as session:

        for i, batch in enumerate(batches, 1):
            log.info(f"\n  ─── Batch {i}/{len(batches)} : années {batch[0]}–{batch[-1]} ───")

            # Lancer toutes les années du batch EN PARALLÈLE
            resultats_batch = await asyncio.gather(*[
                scanner_annee(session, semaphore, annee, stats)
                for annee in batch
            ])

            for pdfs_annee in resultats_batch:
                tous_pdfs.extend(pdfs_annee)

            # Progression
            elapsed          = time.time() - t0
            annees_faites    = (i * ANNEES_PARALLELES)
            annees_restantes = max(0, len(toutes_annees) - annees_faites)
            if annees_faites > 0 and annees_restantes > 0:
                temps_restant = (elapsed / annees_faites) * annees_restantes
                log.info(
                    f"  📊 Total trouvés: {stats.trouvees} | "
                    f"Testées: {stats.testees} | "
                    f"Restant: ~{int(temps_restant // 60)}min"
                )

            # Sauvegarde intermédiaire à chaque batch
            with open(RESULTS_FILE, "w", encoding="utf-8") as f:
                json.dump(tous_pdfs, f, ensure_ascii=False, indent=2)
            log.info(f"  💾 Sauvegarde intermédiaire : {len(tous_pdfs)} PDFs")

    # Sauvegarde finale
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(tous_pdfs, f, ensure_ascii=False, indent=2)

    elapsed_total = time.time() - t0
    log.info(f"\n  ✅ Scan terminé en {int(elapsed_total // 60)}min {int(elapsed_total % 60)}s")
    log.info(f"  📄 {stats.trouvees} PDFs trouvés sur {stats.testees} URLs testées")

    return tous_pdfs


# ══════════════════════════════════════════════════════════════════
#  PHASE 2 — TÉLÉCHARGEMENT (inchangé, déjà optimal)
# ══════════════════════════════════════════════════════════════════

async def telecharger_pdf(session, semaphore, item, registre, stats):
    url    = item["url"]
    annee  = item["annee"]
    num    = item["num"]
    langue = item["langue"]
    dest   = OUTPUT_DIR / langue / str(annee) / f"{annee}_{num:03d}.pdf"

    if url in registre or dest.exists():
        stats["skipped"] += 1
        return

    dest.parent.mkdir(parents=True, exist_ok=True)

    async with semaphore:
        try:
            timeout = aiohttp.ClientTimeout(total=60)
            async with session.get(url, timeout=timeout) as r:
                if r.status == 200:
                    contenu = await r.read()
                    async with aiofiles.open(dest, "wb") as f:
                        await f.write(contenu)
                    stats["telecharges"] += 1
                    registre.add(url)
                    if stats["telecharges"] % 50 == 0:
                        sauvegarder_registre(registre)
                        log.info(f"  💾 {stats['telecharges']} téléchargés...")
                    log.info(f"  ⬇️  {annee} N°{num:03d} [{langue.upper()}] → {len(contenu)//1024} Ko")
                else:
                    stats["erreurs"] += 1
        except Exception as e:
            stats["erreurs"] += 1
            log.warning(f"  ✗ {url} → {str(e)[:60]}")
        finally:
            await asyncio.sleep(DELAI_OK)


async def phase_telechargement(pdfs: list):
    log.info("\n" + "═" * 60)
    log.info("  PHASE 2 — TÉLÉCHARGEMENT")
    log.info(f"  {len(pdfs)} PDFs à télécharger")
    log.info("═" * 60)

    registre  = charger_registre()
    stats     = {"telecharges": 0, "skipped": 0, "erreurs": 0}
    semaphore = asyncio.Semaphore(CONCURRENT)
    t0        = time.time()

    connector = aiohttp.TCPConnector(limit=CONCURRENT, limit_per_host=CONCURRENT)
    async with aiohttp.ClientSession(headers=HEADERS, connector=connector) as session:
        batch_size = 100
        for i in range(0, len(pdfs), batch_size):
            batch = pdfs[i : i + batch_size]
            await asyncio.gather(*[
                telecharger_pdf(session, semaphore, item, registre, stats)
                for item in batch
            ])
            pct     = min(100, round((i + len(batch)) / len(pdfs) * 100))
            elapsed = time.time() - t0
            log.info(
                f"\n  📊 {pct}% | Téléchargés: {stats['telecharges']} | "
                f"Skippés: {stats['skipped']} | Temps: {int(elapsed//60)}min\n"
            )

    sauvegarder_registre(registre)
    elapsed_total = time.time() - t0
    log.info(f"\n  ✅ TÉLÉCHARGEMENT TERMINÉ en {int(elapsed_total//60)}min")
    log.info(f"  Téléchargés: {stats['telecharges']} | Skippés: {stats['skipped']}")


# ══════════════════════════════════════════════════════════════════
#  RAPPORT
# ══════════════════════════════════════════════════════════════════

def generer_rapport(pdfs: list):
    par_annee = {}
    for pdf in pdfs:
        a, l = pdf["annee"], pdf["langue"]
        par_annee.setdefault(a, {"fr": 0, "ar": 0, "taille_mb": 0})
        par_annee[a][l] += 1
        if pdf.get("taille"):
            par_annee[a]["taille_mb"] += pdf["taille"] / 1024 / 1024

    log.info(f"\n  {'Année':<8} {'FR':>6} {'AR':>6} {'Total':>8} {'Taille':>10}")
    log.info(f"  {'─'*8} {'─'*6} {'─'*6} {'─'*8} {'─'*10}")
    for annee in sorted(par_annee):
        d     = par_annee[annee]
        total = d["fr"] + d["ar"]
        log.info(f"  {annee:<8} {d['fr']:>6} {d['ar']:>6} {total:>8} {d['taille_mb']:>8.1f}MB")

    total_pdfs = sum(d["fr"] + d["ar"] for d in par_annee.values())
    total_mb   = sum(d["taille_mb"] for d in par_annee.values())
    log.info(f"\n  TOTAL : {total_pdfs} PDFs | ~{total_mb:.0f} MB")

    with open("results/rapport_final.json", "w", encoding="utf-8") as f:
        json.dump({
            "date":       datetime.now().isoformat(),
            "total_pdfs": total_pdfs,
            "taille_mb":  round(total_mb, 1),
            "par_annee":  par_annee,
        }, f, ensure_ascii=False, indent=2)


# ══════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════

async def main():
    log.info("╔" + "═" * 58 + "╗")
    log.info("║" + "  SCRAPER JORADP — PARALLÈLE PAR ANNÉES".center(58) + "║")
    log.info("║" + f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}".center(58) + "║")
    log.info("╚" + "═" * 58 + "╝\n")

    if RESULTS_FILE.exists():
        log.info(f"  📂 Scan existant trouvé → chargement direct")
        with open(RESULTS_FILE, encoding="utf-8") as f:
            pdfs = json.load(f)
        log.info(f"  ✅ {len(pdfs)} PDFs chargés (supprime {RESULTS_FILE} pour relancer le scan)")
    else:
        pdfs = await phase_scan()

    if not pdfs:
        log.error("Aucun PDF trouvé. Vérifie la connexion et les patterns d'URL.")
        return

    await phase_telechargement(pdfs)
    generer_rapport(pdfs)
    log.info("\n  ✅ SCRAPER TERMINÉ — PDFs dans data/pdfs/")


if __name__ == "__main__":
    asyncio.run(main())