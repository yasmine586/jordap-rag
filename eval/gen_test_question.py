#!/usr/bin/env python3
"""
gen_test_question.py — Generateur de questions de test ancrees dans l'index JORADP
====================================================================================
Tire N chunks aleatoires de l'index BM25, envoie chaque texte a Groq et lui demande
de formuler une question precise dont la reponse se trouve dans ce chunk.

Usage :
  python gen_test_question.py                    # 1 question, langue auto
  python gen_test_question.py -n 5               # 5 questions
  python gen_test_question.py -n 3 --lang fr     # 3 questions en francais
  python gen_test_question.py -n 3 --lang ar     # 3 questions en arabe
  python gen_test_question.py --annee 1980       # chunks de 1980 seulement
  python gen_test_question.py --json             # sortie JSON pour pipeline eval
  python gen_test_question.py --seed 42          # reproductible
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# Reutilise le chargeur d'index de phase4 (deja installe)
from phase4_benchmark_v4 import IndexBM25

# ── Configuration ─────────────────────────────────────────────────────────────
DEFAULT_COLLECTION = "jo_hierarchical"
GROQ_API_KEY       = os.environ.get("GROQ_API_KEY")
GROQ_URL           = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL         = "llama-3.3-70b-versatile"
GROQ_MAX_TOKENS    = 300
TEXTE_MIN_CHARS    = 150    # ignorer les chunks trop courts pour generer une question
TEXTE_MAX_CHARS    = 1200   # tronquer les chunks trop longs pour le prompt


# ── Prompts de generation (version amelioree avec exemples) ─────────────────
PROMPT_FR = """\
Tu es un expert en droit algérien. Voici un extrait d'un texte juridique publié \
au Journal officiel algérien (JO {annee}, n°{numero_jo}) :

---
{texte}
---

Formule UNE SEULE question précise dont la réponse se trouve exactement dans cet extrait.

Contraintes impératives :
- La question doit porter sur une procédure, une obligation, une définition, un rôle, une compétence, ou un mécanisme juridique.
- Elle doit nécessiter une compréhension du contexte, pas un simple relevé d'information.
- La réponse ne doit pas être une date, un nombre, un montant, ou un numéro (de loi, d'article, etc.).
- Ne posez pas de question dont la réponse est déjà donnée en une phrase évidente.
- Ne mentionnez pas "l'extrait" ou "le texte" dans la question.
- Formulez comme le ferait un juriste ou un chercheur.

Exemples de bonnes questions :
- "Quelles sont les attributions du directeur de l'administration centrale en matière de gestion des biens des wakfs ?"
- "Selon l'article 5, quelles sont les conditions requises pour bénéficier de l'exonération fiscale ?"

Réponds UNIQUEMENT avec la question, sans introduction ni explication.
"""

PROMPT_AR = """\
أنت خبير في القانون الجزائري. فيما يلي مقتطف من نص قانوني نُشر في الجريدة الرسمية \
الجزائرية (JO {annee}، العدد {numero_jo}) :

---
{texte}
---

اصغ سؤالاً واحداً دقيقاً تكون إجابته موجودة في هذا المقتطف.

شروط إلزامية :
- يجب أن يتعلق السؤال بإجراء، أو التزام، أو تعريف، أو دور، أو اختصاص، أو آلية قانونية.
- يجب أن يستدعي السؤال فهماً للسياق، وليس مجرد استخراج معلومة سطحية.
- يجب ألا تكون الإجابة تاريخاً، أو رقماً، أو مبلغاً، أو عدداً (لقانون، أو مادة، إلخ).
- لا تطرح سؤالاً تكون إجابته جملة واضحة جداً في النص.
- لا تذكر "المقتطف" أو "النص" في السؤال.
- صغ السؤال كما يطرحه فقيه أو باحث.

أمثلة على أسئلة جيدة :
- "ما هي اختصاصات المدير المركزي فيما يتعلق بتسيير أملاك الأوقاف؟"
- "حسب المادة 5، ما هي الشروط المطلوبة للاستفادة من الإعفاء الضريبي؟"

أجب فقط بالسؤال، بدون مقدمة أو شرح.
"""


# ── Utilitaires ───────────────────────────────────────────────────────────────
def detecter_langue(texte: str) -> str:
    ar_chars = sum(1 for c in texte if "\u0600" <= c <= "\u06ff")
    return "ar" if ar_chars / max(len(texte), 1) > 0.3 else "fr"


def appeler_groq(prompt: str) -> str | None:
    import requests
    if not GROQ_API_KEY:
        print("[ERREUR] GROQ_API_KEY manquante dans .env", file=sys.stderr)
        sys.exit(1)
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type":  "application/json",
    }
    payload = {
        "model":       GROQ_MODEL,
        "messages":    [{"role": "user", "content": prompt}],
        "max_tokens":  GROQ_MAX_TOKENS,
        "temperature": 0.3,   # plus bas pour plus de rigueur
    }
    try:
        r = requests.post(GROQ_URL, headers=headers, json=payload, timeout=30)
        if r.status_code == 429:
            wait = min(float(r.headers.get("retry-after", 20)), 60)
            print(f"  Rate limit, pause {wait:.0f}s...", file=sys.stderr)
            time.sleep(wait)
            return appeler_groq(prompt)
        if r.status_code != 200:
            print(f"  Groq HTTP {r.status_code}", file=sys.stderr)
            return None
        choices = r.json().get("choices") or []
        return choices[0]["message"]["content"].strip() if choices else None
    except Exception as e:
        print(f"  Erreur Groq : {e}", file=sys.stderr)
        return None


# ── Generation sans filtre (on s'en remet au prompt) ──────────────────────
def generer_question(chunk: dict, langue: str) -> str | None:
    texte    = (chunk.get("texte") or "").strip()
    annee    = chunk.get("annee", "?")
    num_jo   = chunk.get("numero_jo", "?")
    texte_tr = texte[:TEXTE_MAX_CHARS]

    if langue == "ar":
        prompt = PROMPT_AR.format(texte=texte_tr, annee=annee, numero_jo=num_jo)
    else:
        prompt = PROMPT_FR.format(texte=texte_tr, annee=annee, numero_jo=num_jo)

    question = appeler_groq(prompt)
    # Le filtre est désactivé : on accepte toutes les questions produites
    return question


def filtrer_chunks(
    chunks: list[dict],
    langue: str | None,
    annee: int | None,
) -> list[dict]:
    """Garde les chunks assez longs et correspondant aux filtres optionnels."""
    result = []
    for c in chunks:
        texte = (c.get("texte") or "").strip()
        if len(texte) < TEXTE_MIN_CHARS:
            continue
        if annee is not None and c.get("annee") != annee:
            continue
        if langue is not None and c.get("langue") != langue:
            continue
        result.append(c)
    return result


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Genere des questions de test ancrees dans l'index JORADP"
    )
    parser.add_argument(
        "-n", type=int, default=1,
        help="Nombre de questions a generer (defaut: 1)",
    )
    parser.add_argument(
        "--lang", choices=["fr", "ar"], default=None,
        help="Langue cible (defaut: langue du chunk tire)",
    )
    parser.add_argument(
        "--annee", type=int, default=None,
        help="Filtrer les chunks par annee JO (ex: 1980)",
    )
    parser.add_argument(
        "--collection", default=DEFAULT_COLLECTION,
        help=f"Collection BM25 (defaut: {DEFAULT_COLLECTION})",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Graine aleatoire pour reproductibilite",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Sortie JSON (pour pipeline d'evaluation)",
    )
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    # Charger l'index BM25 (chunks deja en memoire)
    print("Chargement index BM25...", file=sys.stderr)
    index = IndexBM25(args.collection)
    if not index.charger():
        print(f"[ERREUR] Index '{args.collection}' introuvable.", file=sys.stderr)
        print("  Lancez d'abord : python phase4_benchmark_v4.py --build", file=sys.stderr)
        sys.exit(1)
    print(f"  {len(index.chunks)} chunks charges", file=sys.stderr)

    # Filtrer selon les criteres
    candidats = filtrer_chunks(index.chunks, args.lang, args.annee)
    if not candidats:
        print(
            f"[ERREUR] Aucun chunk disponible avec les filtres "
            f"(lang={args.lang}, annee={args.annee}).",
            file=sys.stderr,
        )
        sys.exit(1)
    print(f"  {len(candidats)} chunks eligibles apres filtres", file=sys.stderr)

    # Tirer N chunks sans remise (ou avec remise si N > disponibles)
    n = args.n
    echantillon = random.sample(candidats, min(n, len(candidats)))
    if n > len(candidats):
        print(
            f"  [ATTENTION] Seulement {len(candidats)} chunks dispo, "
            f"generation de {len(candidats)} questions.",
            file=sys.stderr,
        )
        n = len(candidats)

    resultats = []
    for i, chunk in enumerate(echantillon, 1):
        langue_chunk = args.lang or detecter_langue(chunk.get("texte", ""))
        print(
            f"\n[{i}/{n}] JO {chunk.get('annee','?')} n°{chunk.get('numero_jo','?')} "
            f"— {chunk.get('titre','')[:60]} ({langue_chunk})",
            file=sys.stderr,
        )

        question = generer_question(chunk, langue_chunk)
        if not question:
            print("  Echec generation — chunk ignore.", file=sys.stderr)
            continue

        entry = {
            "question":      question,
            "langue":        langue_chunk,
            "annee_jo":      chunk.get("annee"),
            "numero_jo":     chunk.get("numero_jo"),
            "chunk_id":      chunk.get("id"),
            "chunk_titre":   chunk.get("titre", ""),
            "chunk_extrait": chunk.get("texte", "")[:300],
        }
        resultats.append(entry)

        if not args.json:
            print(f"\n  Q : {question}")
            print(f"  Source : JO {entry['annee_jo']} n°{entry['numero_jo']}")
            print(f"  Extrait: {entry['chunk_extrait'][:120]}...")

    if args.json:
        print(json.dumps(resultats, ensure_ascii=False, indent=2))
    else:
        print(f"\n{'='*60}")
        print(f"  {len(resultats)} question(s) generee(s).")


if __name__ == "__main__":
    main()