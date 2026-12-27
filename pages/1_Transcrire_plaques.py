"""Page de transcription manuelle pour constituer le corpus OCR marocain."""

import csv
import re
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'data' / 'recognition' / 'annotation_queue.csv'
CROP_DIR = ROOT / 'data' / 'recognition' / 'annotation_crops'
PLATE = re.compile(r'^\s*[0-9]{1,5}\s*\|\s*[ء-ي]\s*\|\s*[0-9]{1,2}\s*$')

st.set_page_config(page_title='Atlas Vision · Transcriptions', page_icon='📝', layout='wide',
                   initial_sidebar_state='collapsed')
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], button, input { font-family:'Inter',ui-sans-serif,system-ui,sans-serif !important; }
.stApp { background:#0B1220; color:#e7edf7; }
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display:none !important; }
[data-testid="stHeader"] { background:rgba(11,18,32,.86); }
.block-container { max-width:1440px; padding:1.35rem clamp(1rem,3vw,3rem) 3rem; }
.alpr-brand { display:flex; align-items:center; gap:.7rem; color:#e7edf7; font-weight:800; font-size:1.12rem; }
.alpr-mark { display:grid; place-items:center; width:36px; height:36px; border-radius:11px;
             background:rgba(22,163,74,.16); color:#4ade80; border:1px solid rgba(34,197,94,.28); }
.stApp h1,.stApp h2,.stApp h3 { color:#e7edf7; }
div[data-testid="stMetric"], div[data-testid="stForm"] { background:#111D2E; border:1px solid #24334a; border-radius:14px; }
div[data-testid="stButton"] button[kind="primary"] { background:#16A34A; border-color:#16A34A; color:white; border-radius:10px; }
@media(max-width:800px) { .block-container { padding:1rem .85rem 2rem; } }
</style>
""", unsafe_allow_html=True)
brand_col, analysis_col, transcription_col, reference_col = st.columns([2, 1, 1.15, 1.25], vertical_alignment='center')
with brand_col:
    st.markdown("<div class='alpr-brand'><span class='alpr-mark'>✦</span>Atlas Vision</div>",
                unsafe_allow_html=True)
with analysis_col:
    st.page_link('app.py', label='Analyse', icon='🚘')
with transcription_col:
    st.page_link('pages/1_Transcrire_plaques.py', label='Transcriptions', icon='📝')
with reference_col:
    st.page_link('pages/2_Referentiel_territorial.py', label='Référentiel', icon='🗺️')
st.title('Transcrire les plaques')
st.write('Chaque référence confirmée devient un exemple d’entraînement. Lis le numéro de gauche à droite.')


def read_rows():
    with MANIFEST.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save_rows(rows):
    with MANIFEST.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['crop', 'source', 'reference', 'status'])
        writer.writeheader()
        writer.writerows(rows)


if not MANIFEST.is_file():
    st.error('File de transcription absente. Lancez src.prepare_ocr_annotation.')
    st.stop()

rows = read_rows()
pending = [i for i, row in enumerate(rows) if row['status'] == 'pending']
verified = sum(row['status'] == 'verified' for row in rows)
unreadable = sum(row['status'] == 'unreadable' for row in rows)
done = len(rows) - len(pending)
col_a, col_b, col_c = st.columns(3)
col_a.metric('À transcrire', len(pending))
col_b.metric('Confirmées', verified)
col_c.metric('Illisibles', unreadable)
st.progress(done / len(rows) if rows else 0, text=f'{done} / {len(rows)} traitées')

if not pending:
    st.success('Toutes les plaques ont été traitées.')
else:
    if 'annotation_index' not in st.session_state or st.session_state.annotation_index not in pending:
        st.session_state.annotation_index = pending[0]
    index = st.session_state.annotation_index
    row = rows[index]
    left, right = st.columns([1.4, 1], gap='large')
    with left:
        st.image(Image.open(CROP_DIR / row['crop']), caption=f"Source : {row['source']}",
                 width='stretch')
    with right:
        st.markdown(f'### Plaque {index + 1} sur {len(rows)}')
        with st.form(f'plate_{index}'):
            reference = st.text_input('Transcription · numéro | lettre | région',
                                      value=row['reference'], placeholder='26305 | أ | 61')
            submitted = st.form_submit_button('Enregistrer la transcription', type='primary',
                                              use_container_width=True)
            unreadable_click = st.form_submit_button('Marquer illisible', use_container_width=True)
        if submitted:
            if not PLATE.fullmatch(reference):
                st.error('Format attendu, par exemple 26305 | أ | 61.')
            else:
                rows[index]['reference'] = reference.strip()
                rows[index]['status'] = 'verified'
                save_rows(rows)
                st.session_state.annotation_index = next((i for i, item in enumerate(rows)
                                                          if item['status'] == 'pending'), 0)
                st.rerun()
        if unreadable_click:
            rows[index]['reference'] = ''
            rows[index]['status'] = 'unreadable'
            save_rows(rows)
            st.session_state.annotation_index = next((i for i, item in enumerate(rows)
                                                      if item['status'] == 'pending'), 0)
            st.rerun()
        st.caption('Vérifie la lettre arabe et les chiffres sur l’image avant de valider.')
