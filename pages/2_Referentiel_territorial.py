"""Recherche dans le référentiel des codes territoriaux marocains."""

from __future__ import annotations

import unicodedata

import streamlit as st

from src.territorial_reference import DEFAULT_REFERENCE_PATH, load_territorial_reference


st.set_page_config(page_title="Atlas Vision · Référentiel territorial", page_icon="🗺️",
                   layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], button, input { font-family:'Inter',ui-sans-serif,system-ui,sans-serif !important; }
.stApp { background:#0B1220; color:#e7edf7; }
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display:none !important; }
[data-testid="stHeader"] { background:rgba(11,18,32,.86); }
.block-container { max-width:1440px; padding:1.35rem clamp(1rem,3vw,3rem) 3rem; }
.atlas-brand { display:flex; align-items:center; gap:.7rem; color:#e7edf7; font-weight:800; font-size:1.12rem; }
.atlas-mark { display:grid; place-items:center; width:36px; height:36px; border-radius:11px;
              background:rgba(22,163,74,.16); color:#4ade80; border:1px solid rgba(34,197,94,.28); }
.kicker { color:#4ade80; text-transform:uppercase; letter-spacing:.14em; font-weight:700; font-size:.69rem; }
.stApp h1,.stApp h2,.stApp h3 { color:#e7edf7; }
div[data-testid="stMetric"] { background:#152238; border:1px solid #24334a; border-radius:13px; }
@media(max-width:800px) { .block-container { padding:1rem .85rem 2rem; } }
</style>
""", unsafe_allow_html=True)

brand, analyse, transcription, reference = st.columns([2, 1, 1.15, 1.25], vertical_alignment="center")
with brand:
    st.markdown("<div class='atlas-brand'><span class='atlas-mark'>✦</span>Atlas Vision</div>",
                unsafe_allow_html=True)
def nav_link(column, target: str, label: str, icon: str) -> None:
    with column:
        try:
            st.page_link(target, label=label, icon=icon)
        except KeyError:
            # AppTest can execute an individual multipage script outside the
            # router; the normal Streamlit multipage app uses page_link above.
            st.markdown(f"<span>{icon} &nbsp; {label}</span>", unsafe_allow_html=True)


nav_link(analyse, "app.py", "Analyse", "🚘")
nav_link(transcription, "pages/1_Transcrire_plaques.py", "Transcriptions", "📝")
nav_link(reference, "pages/2_Referentiel_territorial.py", "Référentiel", "🗺️")

st.markdown("<div class='kicker'>IMMATRICULATION · MAROC</div>", unsafe_allow_html=True)
st.title("Référentiel territorial")
st.caption("Recherchez un code d’immatriculation ou un nom de préfecture/province.")

try:
    entries = load_territorial_reference(DEFAULT_REFERENCE_PATH)
except FileNotFoundError:
    st.error("Référentiel introuvable : placez `codes_immatriculation_maroc.json` dans `data/` ou à la racine du projet.")
    st.stop()
except ValueError as exc:
    st.error(f"Le fichier du référentiel ne peut pas être lu : {exc}")
    st.stop()

rows = [{"Code": item.code, "Lieu de rattachement": item.place,
         "Statut": "Historique" if item.historical else "Actuel"}
        for item in entries.values()]

search_col, sort_col = st.columns([2.2, 1], vertical_alignment="bottom")
with search_col:
    query = st.text_input("Rechercher", placeholder="Ex. 61 ou Casablanca…")
with sort_col:
    sort_by = st.selectbox("Trier par", ["Code", "Lieu de rattachement"])

def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in value if not unicodedata.combining(char))

if query.strip():
    needle = normalize(query.strip())
    rows = [row for row in rows if needle in normalize(row["Code"])
            or needle in normalize(row["Lieu de rattachement"])]
if sort_by == "Code":
    rows.sort(key=lambda row: int(row["Code"]))
else:
    rows.sort(key=lambda row: normalize(row["Lieu de rattachement"]))

metric_a, metric_b = st.columns(2)
metric_a.metric("Correspondances affichées", len(rows))
metric_b.metric("Codes historiques affichés", sum(row["Statut"] == "Historique" for row in rows))
st.dataframe(
    rows,
    hide_index=True,
    width="stretch",
    height=min(680, 110 + 36 * max(1, len(rows))),
    column_config={
        "Code": st.column_config.TextColumn("Code territorial", width="small"),
        "Lieu de rattachement": st.column_config.TextColumn("Préfecture ou province", width="large"),
        "Statut": st.column_config.TextColumn("Statut", width="medium"),
    },
)
