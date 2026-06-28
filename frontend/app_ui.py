#!/usr/bin/env python3
"""
app_ui.py — Interface Streamlit pour le RAG JORADP
====================================================
Lancement (après avoir démarré l'API) :
    streamlit run app_ui.py

Prérequis :
    pip install streamlit requests
    # Et dans un autre terminal :
    python api.py   (ou: uvicorn api:app --port 8000)
"""

import requests
import streamlit as st

# ── Configuration ─────────────────────────────────────────────────────────────
API_URL     = "http://localhost:8000"
API_TIMEOUT = 60   # secondes (Groq peut être lent en cas de rate-limit)

# ── Mise en page ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "JORADP — Assistant juridique",
    page_icon  = "⚖️",
    layout     = "wide",
)

# ── CSS minimal pour l'arabe (RTL) ────────────────────────────────────────────
st.markdown("""
<style>
.ar-text {
    direction: rtl;
    text-align: right;
    font-family: 'Segoe UI', Tahoma, Arial, sans-serif;
    font-size: 1.05rem;
    line-height: 1.8;
}
.source-card {
    background: #f8f9fa;
    border-left: 4px solid #0066cc;
    padding: 0.6rem 0.9rem;
    border-radius: 4px;
    margin-bottom: 0.5rem;
}
.source-card-ar {
    border-left: none;
    border-right: 4px solid #0066cc;
    text-align: right;
    direction: rtl;
}
.badge-haute    { color: #155724; background: #d4edda; padding: 2px 8px; border-radius: 12px; font-size: 0.85rem; }
.badge-moyenne  { color: #856404; background: #fff3cd; padding: 2px 8px; border-radius: 12px; font-size: 0.85rem; }
.badge-faible   { color: #721c24; background: #f8d7da; padding: 2px 8px; border-radius: 12px; font-size: 0.85rem; }
.badge-rejet    { color: #383d41; background: #e2e3e5; padding: 2px 8px; border-radius: 12px; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)


# ── En-tête ───────────────────────────────────────────────────────────────────
col_logo, col_title = st.columns([1, 8])
with col_logo:
    st.markdown("## ⚖️")
with col_title:
    st.title("Assistant juridique — Journal officiel algérien")
    st.caption("Recherche sémantique dans le corpus JORADP · Français & العربية")

st.divider()


# ── Vérification API ──────────────────────────────────────────────────────────
@st.cache_data(ttl=30, show_spinner=False)
def verifier_api() -> dict | None:
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None

sante = verifier_api()
if sante is None:
    st.error(
        "⚠️ L'API RAG n'est pas accessible sur `http://localhost:8000`.\n\n"
        "Lancez d'abord : `python api.py` dans un autre terminal."
    )
    st.stop()
else:
    st.success(
        f"API connectée · {sante.get('nb_chunks', '?')} chunks · "
        f"Collection : `{sante.get('collection', '?')}`",
        icon="✅"
    )


# ── Formulaire de recherche ───────────────────────────────────────────────────
with st.form("form_question", clear_on_submit=False):
    question = st.text_area(
        "Posez votre question (français ou عربية) :",
        height = 90,
        placeholder = (
            "Ex : Quelles sont les conditions pour bénéficier de l'exonération fiscale ?\n"
            "أو : ما هي اختصاصات المجلس الأعلى للتربية والتعليم ؟"
        ),
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        top_k = st.slider("Nombre de sources", min_value=1, max_value=8, value=3)
    with col2:
        annee_raw = st.text_input(
            "Filtrer par année JO (optionnel)",
            value    = "",
            max_chars= 4,
            placeholder = "ex: 2022",
        )
    with col3:
        mode = st.radio(
            "Mode retrieval",
            options  = ["Cross-encoder (précis)", "RRF seul (rapide)"],
            index    = 0,
            help     = "Le cross-encoder est plus lent (~8s) mais bien plus précis.",
        )

    col_adv1, col_adv2 = st.columns(2)
    with col_adv1:
        strict = st.checkbox(
            "Mode strict — refuser si confiance faible",
            value = False,
            help  = "Si coché, aucune réponse n'est générée en cas de confiance intermédiaire.",
        )
    with col_adv2:
        filtre_annee = st.checkbox(
            "Extraire l'année depuis la question",
            value = True,
            help  = "Détecte automatiquement 'en 2022' ou 'سنة 1980' dans la question.",
        )

    submitted = st.form_submit_button("🔍 Rechercher", type="primary", use_container_width=True)


# ── Appel API et affichage ────────────────────────────────────────────────────
if submitted:
    if not question.strip():
        st.warning("Veuillez entrer une question.")
        st.stop()

    # Préparation payload
    annee_int: int | None = None
    if annee_raw.strip().isdigit() and len(annee_raw.strip()) == 4:
        annee_int = int(annee_raw.strip())

    payload = {
        "question":           question.strip(),
        "top_k":              top_k,
        "annee":              annee_int,
        "langue":             None,
        "strict_confidence":  strict,
        "no_reranker":        (mode == "RRF seul (rapide)"),
        "filtre_annee_actif": filtre_annee,
    }

    # Appel API
    with st.spinner("Recherche en cours… (chargement des modèles si premier appel)"):
        try:
            resp = requests.post(
                f"{API_URL}/repondre",
                json    = payload,
                timeout = API_TIMEOUT,
            )
        except requests.exceptions.ConnectionError:
            st.error("Connexion impossible à l'API. Vérifiez que `python api.py` est lancé.")
            st.stop()
        except requests.exceptions.Timeout:
            st.error(f"Délai dépassé ({API_TIMEOUT}s). Le service Groq est peut-être surchargé.")
            st.stop()
    st.write("Status:", resp.status_code)
    st.write("Body:", resp.text[:500])
    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text or f"Erreur HTTP {resp.status_code}"
        st.error(f"Erreur API ({resp.status_code}) : {detail}")
        st.stop()

    data     = resp.json()
    langue   = data.get("langue", "fr")
    confiance= data.get("confiance", "?")
    reponse  = data.get("reponse", "")
    sources  = data.get("sources", [])
    score    = data.get("score_top1")
    meta     = data.get("retrieval", {})
    is_ar    = (langue == "ar")

    # ── Bandeau de confiance ──────────────────────────────────────────────────
    badge_class = f"badge-{confiance}" if confiance in ("haute", "moyenne", "faible", "rejet") else "badge-faible"
    conf_label  = {
        "haute":   "✅ Haute confiance",
        "moyenne": "⚠️ Confiance moyenne",
        "faible":  "⚠️ Confiance faible",
        "rejet":   "🚫 Hors sujet / rejeté",
    }.get(confiance, confiance)

    score_str = f"  ·  CE = {score:.4f}" if score is not None else ""
    pool_str  = f"  ·  {meta.get('candidats_pool', '?')} candidats analysés" if meta else ""

    st.markdown(
        f'<span class="{badge_class}">{conf_label}</span>'
        f'<span style="color:#888; font-size:0.85rem">{score_str}{pool_str}</span>',
        unsafe_allow_html=True,
    )

    # ── Réponse ───────────────────────────────────────────────────────────────
    st.markdown("### Réponse" if not is_ar else "### الإجابة")
    if is_ar:
        st.markdown(f'<div class="ar-text">{reponse}</div>', unsafe_allow_html=True)
    else:
        st.markdown(reponse)

    # ── Sources ───────────────────────────────────────────────────────────────
    if sources:
        st.markdown(f"### Sources ({len(sources)})")
        for src in sources:
            fallback_tag = " ⚠️ *autre année*" if src.get("fallback_annee") else ""
            jo_label     = f"JO {src.get('annee', '?')} n°{src.get('numero_jo', '?')}"
            titre        = src.get("titre", "")
            extrait      = src.get("extrait", "")
            score_rrf    = src.get("score_rrf")

            header = f"**[Source {src.get('numero')}]** {jo_label}{fallback_tag}"
            if titre:
                header += f" — {titre[:70]}"
            if score_rrf is not None:
                header += f" *(RRF={score_rrf:.4f})*"

            with st.expander(header, expanded=False):
                if is_ar:
                    st.markdown(f'<div class="ar-text">{extrait}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(extrait)
    else:
        st.info("Aucune source disponible pour cette réponse.")

    # ── Détails retrieval (optionnel) ─────────────────────────────────────────
    if meta:
        with st.expander("🔧 Détails retrieval (debug)", expanded=False):
            st.json(meta)