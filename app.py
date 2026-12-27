"""Interface Morocco ALPR : détection et lecture des plaques marocaines."""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import re
import time
from pathlib import Path
from importlib.util import find_spec

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

from src.detection import DEFAULT_MODEL
from src.pipeline import analyze_vehicle
from src.preprocessing import preprocess_plate
from src.recognition import get_reader
from src.recognition_yolo_chars import (
    DEFAULT_MODEL as CHAR_MODEL_PATH,
    SECONDARY_MODEL as SECONDARY_CHAR_MODEL_PATH,
    get_character_model,
)
from src.segmentation import segment_characters
from src.territorial_reference import (
    DEFAULT_REFERENCE_PATH,
    TerritorialEntry,
    load_territorial_reference,
    lookup_territory,
    extract_plate_fields,
)


ROOT = Path(__file__).resolve().parent


@st.cache_resource(show_spinner="Chargement des modèles…")
def load_models():
    if not DEFAULT_MODEL.is_file():
        raise FileNotFoundError(f"Poids YOLO introuvables : {DEFAULT_MODEL}")
    detector = YOLO(str(DEFAULT_MODEL))
    import torch

    gpu = torch.cuda.is_available()
    reader = get_reader(("ar", "en"), gpu=gpu)
    return detector, reader, gpu


def image_to_bgr(upload) -> np.ndarray:
    with Image.open(upload) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def plate_number_markup(text: str) -> str:
    """Render the Latin and Arabic plate fields in stable physical order."""
    parts = re.fullmatch(r"([0-9]{1,5})\s*\|\s*([ء-ي])\s*\|\s*([0-9]{1,2})", text)
    if parts is None:
        return f"<span dir='ltr'>{html.escape(text or '—')}</span>"
    number, letter, region = (html.escape(value) for value in parts.groups())
    return (f"<span dir='ltr'>{number}</span><span class='separator'>|</span>"
            f"<span class='plate-letter' dir='rtl'>{letter}</span>"
            f"<span class='separator'>|</span><span dir='ltr'>{region}</span>")


def save_verified_transcription(plate, reference: str) -> str:
    if not re.fullmatch(r"\s*[0-9]{1,5}\s*\|\s*[ء-ي]\s*\|\s*[0-9]{1,2}\s*", reference):
        raise ValueError("Format attendu : 26305 | أ | 61")
    folder = ROOT / "data" / "recognition"
    crops = folder / "annotation_crops"
    crops.mkdir(parents=True, exist_ok=True)
    encoded_ok, encoded = cv2.imencode(".jpg", plate.crop, [cv2.IMWRITE_JPEG_QUALITY, 96])
    if not encoded_ok:
        raise OSError("Impossible d'encoder le recadrage de la plaque")
    name = hashlib.sha256(encoded.tobytes()).hexdigest()[:20] + ".jpg"
    crop_path = crops / name
    if not crop_path.exists() and not cv2.imwrite(str(crop_path), plate.crop):
        raise OSError(f"Impossible d'enregistrer {crop_path.name}")
    manifest = folder / "annotation_queue.csv"
    rows = []
    if manifest.exists():
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    relative = str(Path("data/recognition/annotation_crops") / name)
    matching = next((row for row in rows if row["crop"] == name), None)
    if matching:
        matching.update(reference=reference.strip(), status="verified")
    else:
        rows.append(dict(crop=name, source="correction Streamlit", reference=reference.strip(),
                         status="verified"))
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["crop", "source", "reference", "status"])
        writer.writeheader()
        writer.writerows(rows)
    return relative


def annotate_vehicle(source: np.ndarray, plates) -> np.ndarray:
    annotated = source.copy()
    for index, plate in enumerate(plates, 1):
        color = (74, 222, 128)
        cv2.rectangle(annotated, (plate.x1, plate.y1), (plate.x2, plate.y2), color, 3)
        cv2.putText(annotated, f"PLATE {index}  {plate.confidence:.1%}",
                    (plate.x1, max(25, plate.y1 - 9)), cv2.FONT_HERSHEY_SIMPLEX,
                    .65, color, 2, cv2.LINE_AA)
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)


def engine_name(variant: str) -> str:
    if variant == "paddle_fields":
        return "PP-OCRv5"
    if variant.startswith("yolo_characters"):
        return "YOLO caractères"
    if variant == "none":
        return "Aucun lecteur"
    return "EasyOCR"


def render_pipeline_summary(source_name: str, source_shape, plates, readings) -> None:
    """Show the existing inference stages as a compact, live pipeline diagram."""
    height, width = source_shape[:2]
    if plates:
        detection_detail = " · ".join(
            f"Plaque {index:02d} · confiance {plate.confidence:.1%}"
            for index, plate in enumerate(plates, 1)
        )
        crop_detail = " · ".join(
            f"Plaque {index:02d} · {plate.crop.shape[1]} × {plate.crop.shape[0]} px"
            for index, plate in enumerate(plates, 1)
        )
        ocr_detail = " · ".join(
            f"{engine_name(result.variant)} · {result.confidence:.1%}"
            for result in readings
        )
        final_markup = "<br>".join(
            f"<span class='pipeline-index'>Plaque {index:02d}</span> "
            f"{plate_number_markup(result.formatted_text)}"
            for index, result in enumerate(readings, 1)
        )
    else:
        detection_detail = "Aucune plaque détectée"
        crop_detail = "Étape ignorée"
        ocr_detail = "Étape ignorée"
        final_markup = "Lecture indisponible"

    st.markdown(
        "<div class='pipeline-card'><div class='mini-label'>PIPELINE DE TRAITEMENT</div>"
        "<div class='pipeline-flow'>"
        f"<div class='pipeline-step pipeline-input'><strong>Image du véhicule</strong>"
        f"<small>{html.escape(source_name)} · {width} × {height} px</small></div>"
        "<div class='pipeline-arrow' aria-hidden='true'>↓</div>"
        f"<div class='pipeline-step pipeline-detect'><strong>YOLO — Détection</strong>"
        f"<small>{html.escape(detection_detail)}</small></div>"
        "<div class='pipeline-arrow' aria-hidden='true'>↓</div>"
        f"<div class='pipeline-step pipeline-crop'><strong>Crop — Extraction de la plaque</strong>"
        f"<small>{html.escape(crop_detail)}</small></div>"
        "<div class='pipeline-arrow' aria-hidden='true'>↓</div>"
        f"<div class='pipeline-step pipeline-ocr'><strong>OCR — Lecture des caractères</strong>"
        f"<small>{html.escape(ocr_detail)}</small></div>"
        "<div class='pipeline-arrow' aria-hidden='true'>↓</div>"
        f"<div class='pipeline-step pipeline-final'><strong>Numéro reconnu</strong>"
        f"<div class='pipeline-reading'>{final_markup}</div></div>"
        "</div></div>",
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def get_territorial_reference() -> dict[str, TerritorialEntry]:
    return load_territorial_reference(DEFAULT_REFERENCE_PATH)


def render_plate_result(index: int, plate, result, territorial_reference=None,
                        reference_error: str | None = None) -> None:
    engine = engine_name(result.variant)
    st.markdown(
        f"<div class='plate-card'><div class='mini-label'>PLAQUE {index:02d}</div>"
        f"<div class='plate-number'>{plate_number_markup(result.formatted_text)}</div></div>",
        unsafe_allow_html=True,
    )
    fields = extract_plate_fields(result.formatted_text)
    if fields is None:
        st.caption("Code territorial indisponible · transcription OCR incomplète")
    elif reference_error:
        st.caption(f"Code territorial {fields[2]} · référentiel indisponible")
    else:
        entry = territorial_reference.get(fields[2]) if territorial_reference else None
        if entry is None:
            st.caption(f"Code territorial {fields[2]} · lieu inconnu dans le référentiel")
        else:
            historical_tag = " · Code historique" if entry.historical else ""
            st.markdown(
                f"<div class='territory-card'><div><span class='territory-label'>SÉRIE</span>"
                f"<strong>{html.escape(fields[0])}</strong></div>"
                f"<div><span class='territory-label'>LETTRE</span>"
                f"<strong dir='rtl'>{html.escape(fields[1])}</strong></div>"
                f"<div><span class='territory-label'>CODE TERRITORIAL</span>"
                f"<strong>{html.escape(fields[2])}</strong></div>"
                f"<div class='territory-place'><span class='territory-label'>LIEU DE RATTACHEMENT</span>"
                f"<strong>{html.escape(entry.place)}</strong>{html.escape(historical_tag)}</div></div>",
                unsafe_allow_html=True,
            )
    metric_a, metric_b = st.columns(2)
    metric_a.metric("Confiance YOLO", f"{plate.confidence:.1%}")
    metric_b.metric("Confiance OCR", f"{result.confidence:.1%}")

    st.markdown("**Copier le numéro**")
    st.code(result.formatted_text or "Lecture indisponible", language=None)

    with st.form(f"validation_{index}"):
        confirmed_text = st.text_input(
            "Confirmer ou corriger la transcription",
            value=result.formatted_text,
            placeholder="26305 | أ | 61",
            help="Enregistrer une transcription relue l’ajoute au corpus de travail.",
        )
        if st.form_submit_button("Enregistrer la transcription vérifiée"):
            try:
                save_verified_transcription(plate, confirmed_text)
                st.success("Transcription enregistrée.")
            except (ValueError, OSError) as exc:
                st.error(str(exc))

    with st.expander("Images intermédiaires et reconnaissance"):
        stages = preprocess_plate(plate.crop)
        labels = ["Recadrage", "Niveaux de gris", "Contraste", "Binarisation", "Segmentation"]
        segmentation = cv2.cvtColor(stages.binary, cv2.COLOR_GRAY2RGB)
        if stages.binary.shape[0] >= 24 and stages.binary.shape[1] >= 40:
            candidates = segment_characters(stages.binary).candidates
            for candidate in candidates:
                cv2.rectangle(segmentation, (candidate.x1, candidate.y1),
                              (candidate.x2, candidate.y2), (22, 163, 74), 2)
            segmentation_caption = f"Segmentation géométrique · {len(candidates)} candidats"
        else:
            segmentation_caption = "Plaque trop petite pour la segmentation géométrique"
        images = [
            cv2.cvtColor(plate.crop, cv2.COLOR_BGR2RGB),
            stages.gray,
            stages.enhanced,
            stages.binary,
            segmentation,
        ]
        tabs = st.tabs(labels)
        for tab, image, label in zip(tabs, images, labels):
            with tab:
                st.image(image, caption=(segmentation_caption if label == "Segmentation" else label),
                         width="stretch")
        st.markdown(f"**Lecture produite par {engine}**")
        st.code(result.formatted_text or "Lecture indisponible", language=None)


def result_exports(analysis: dict, territorial_reference=None, reference_error: str | None = None) -> None:
    rows = []
    for index, (plate, result) in enumerate(zip(analysis["plates"], analysis["results"]), 1):
        code, entry = lookup_territory(result.formatted_text, territorial_reference or {})
        rows.append({
            "plaque": index,
            "transcription": result.formatted_text,
            "confiance_yolo": plate.confidence,
            "confiance_ocr": result.confidence,
            "moteur": engine_name(result.variant),
            "a_verifier": result.needs_review,
            "format_complet": result.format_complete,
            "code_territorial": code or "",
            "lieu_rattachement": entry.place if entry else "",
            "code_historique": entry.historical if entry else False,
            "referentiel_disponible": reference_error is None,
        })
    payload = {
        "temps_traitement_ms": analysis["elapsed_ms"],
        "nombre_plaques": len(rows),
        "resultats": rows,
    }
    json_bytes = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    csv_buffer = io.StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=list(rows[0]) if rows else [
        "plaque", "transcription", "confiance_yolo", "confiance_ocr", "moteur",
        "a_verifier", "format_complet",
    ])
    writer.writeheader()
    writer.writerows(rows)
    export_json, export_csv = st.columns(2)
    export_json.download_button("Exporter JSON", json_bytes, "atlas_vision_resultats.json",
                                 "application/json", width="stretch")
    export_csv.download_button("Exporter CSV", csv_buffer.getvalue().encode("utf-8-sig"),
                                "atlas_vision_resultats.csv", "text/csv",
                                width="stretch")


st.set_page_config(page_title="Atlas Vision", page_icon="🚘", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root { color-scheme: dark; --bg:#0B1220; --card:#111D2E; --card-2:#152238; --line:#24334a;
        --ink:#e7edf7; --muted:#91a0b7; --green:#16A34A; --green-bright:#22c55e; }
html, body, [class*="css"], button, input { font-family:'Inter',ui-sans-serif,system-ui,sans-serif !important; }
.stApp { background:var(--bg); color:var(--ink); }
[data-testid="stSidebar"], [data-testid="collapsedControl"] { display:none !important; }
[data-testid="stHeader"] { background:rgba(11,18,32,.86); }
.block-container { max-width:1440px; padding:1.35rem clamp(1rem,3vw,3rem) 3rem; }
.topbar { display:flex; align-items:center; justify-content:space-between; gap:1rem; padding:.35rem 0 1rem;
          border-bottom:1px solid var(--line); margin-bottom:1.5rem; }
.brand { display:flex; align-items:center; gap:.7rem; color:var(--ink); font-weight:800; font-size:1.12rem; letter-spacing:-.03em; }
.brand-mark { display:grid; place-items:center; width:36px; height:36px; border-radius:11px;
              background:rgba(22,163,74,.16); color:#4ade80; border:1px solid rgba(34,197,94,.28); }
.nav-hint { color:var(--muted); font-size:.85rem; }
.hero { padding:1.2rem 0 .5rem; }
.eyebrow,.section-kicker { color:#4ade80; text-transform:uppercase; letter-spacing:.14em; font-weight:700; font-size:.69rem; }
.hero h1 { color:var(--ink); font-size:clamp(1.75rem,3vw,2.5rem); letter-spacing:-.045em; margin:.45rem 0 .3rem; }
.hero p { color:var(--muted); margin:0; font-size:.94rem; }
.section-kicker { color:#a6b4c9; margin:.3rem 0 .8rem; }
.upload-card,.result-panel,.plate-card { background:var(--card); border:1px solid var(--line); border-radius:18px; }
.upload-card { padding:1.15rem; }
.result-panel { padding:1.2rem; min-height:220px; }
.plate-card { padding:1rem; margin:.8rem 0; }
.mini-label { color:var(--muted); font-size:.68rem; letter-spacing:.12em; font-weight:700; margin-bottom:.7rem; }
.plate-number { display:inline-flex; align-items:center; gap:.6rem; max-width:100%; padding:.72rem .95rem;
                color:#151a21; background:#f1f5f9; border:2px solid #bec9d5; border-radius:8px;
                box-shadow:inset 0 0 0 2px #fff; font:700 clamp(1.08rem,2vw,1.45rem) 'Inter',sans-serif;
                letter-spacing:.04em; direction:ltr; unicode-bidi:isolate; }
.plate-number > span { display:inline-block; unicode-bidi:isolate; }
.plate-number .plate-letter { min-width:1.15em; text-align:center; direction:rtl; }
.plate-number .separator { color:#64748b; font-weight:500; }
.territory-card { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:.9rem; margin:.75rem 0 1rem;
                  padding:1rem; background:#152238; border:1px solid #2c3d56; border-radius:13px; }
.territory-card > div { display:flex; flex-direction:column; gap:.22rem; }
.territory-card strong { color:#e7edf7; font-size:.96rem; }
.territory-label { color:#91a0b7; font-size:.63rem; letter-spacing:.1em; font-weight:700; }
.territory-place { grid-column:1/-1; border-top:1px solid #2c3d56; padding-top:.7rem; }
.pipeline-card { background:var(--card); border:1px solid var(--line); border-radius:16px;
                padding:.85rem; margin:.45rem 0 1rem; }
.pipeline-flow { display:grid; justify-items:center; gap:.12rem; }
.pipeline-step { width:min(100%, 320px); display:grid; gap:.15rem; text-align:center;
                 padding:.55rem .75rem; border:1px solid transparent; border-radius:10px; }
.pipeline-step strong { font-size:.84rem; font-weight:600; }
.pipeline-step small { color:var(--muted); font-size:.7rem; line-height:1.35; overflow-wrap:anywhere; }
.pipeline-input { background:#151e2e; border-color:#27374e; }
.pipeline-detect { background:#172b49; border-color:#29466f; }
.pipeline-crop { background:#342d19; border-color:#574621; }
.pipeline-ocr { background:#143729; border-color:#205b3b; }
.pipeline-arrow { color:#4ade80; font-size:1rem; line-height:1rem; }
.pipeline-final { background:#f1f5f9; border-color:#bec9d5; color:#151a21; }
.pipeline-final small { color:#475569; }
.pipeline-reading { display:grid; gap:.2rem; font-weight:700; font-size:.95rem; }
.pipeline-index { margin-right:.2rem; font-size:.68rem; font-weight:600; color:#64748b; }
.drop-note { color:var(--muted); font-size:.8rem; margin-top:-.4rem; }
div[data-testid="stFileUploader"] { border:1px dashed #38516f; border-radius:14px; background:#0e1929; padding:.55rem; }
div[data-testid="stFileUploader"] section { border:0; }
div[data-testid="stButton"] button[kind="primary"], button[kind="primary"] {
  background:var(--green); border:1px solid var(--green); color:white; border-radius:11px;
  min-height:46px; font-weight:700; box-shadow:0 7px 20px rgba(22,163,74,.18); }
div[data-testid="stButton"] button[kind="primary"]:hover { background:var(--green-bright); border-color:var(--green-bright); }
div[data-testid="stMetric"] { background:var(--card-2); border:1px solid var(--line); border-radius:12px; padding:.8rem; }
div[data-testid="stMetricLabel"] { color:var(--muted); }
div[data-testid="stMetricValue"] { color:var(--ink); font-size:1.3rem; }
div[data-testid="stExpander"] { background:var(--card); border:1px solid var(--line); border-radius:12px; }
div[data-testid="stAlert"] { border-radius:12px; }
[data-testid="stImage"] img { border-radius:12px; }
[data-testid="stDownloadButton"] button { border-color:#34455d; border-radius:10px; background:#152238; color:var(--ink); }
div[data-testid="stForm"] { border:1px solid var(--line); border-radius:12px; padding:1rem; }
.empty-state { min-height:175px; display:grid; align-content:center; justify-items:center; text-align:center;
               border:1px dashed #30425b; border-radius:14px; padding:1.2rem; color:var(--muted); }
.empty-icon { color:#4ade80; font-size:1.8rem; margin-bottom:.4rem; }
.footer { border-top:1px solid var(--line); color:#718096; margin-top:2.5rem; padding:1rem 0 0; font-size:.76rem; }
@media (max-width: 800px) {
  .block-container { padding:1rem .85rem 2rem; }
  .topbar { align-items:flex-start; flex-direction:column; }
  .hero h1 { font-size:1.8rem; }
  .result-panel { min-height:unset; }
  .plate-number { gap:.42rem; padding:.62rem .72rem; }
  .territory-card { grid-template-columns:repeat(2,minmax(0,1fr)); }
}
</style>
""", unsafe_allow_html=True)

# Horizontal navigation keeps both existing Streamlit pages reachable.
nav_brand, nav_main, nav_annotation, nav_reference = st.columns([2, 1, 1.15, 1.25], vertical_alignment="center")
with nav_brand:
    st.markdown("<div class='brand'><span class='brand-mark'>✦</span>Atlas Vision</div>",
                unsafe_allow_html=True)
with nav_main:
    st.page_link("app.py", label="Analyse", icon="🚘")
with nav_annotation:
    st.page_link("pages/1_Transcrire_plaques.py", label="Transcriptions", icon="📝")
with nav_reference:
    st.page_link("pages/2_Referentiel_territorial.py", label="Référentiel", icon="🗺️")

st.markdown("""
<div class="hero"><div class="eyebrow">VISION ARTIFICIELLE · EMSI</div>
<h1>Détection et lecture des plaques</h1>
<p>Importez une photo de véhicule pour localiser et lire les plaques marocaines.</p></div>
""", unsafe_allow_html=True)

available_backends = ["easyocr"]
if find_spec("paddleocr") is not None:
    available_backends.append("paddle")
if CHAR_MODEL_PATH.is_file():
    # The character detector can run without PaddleOCR. On macOS Intel this
    # keeps the trained YOLO character reader active, with EasyOCR as fallback.
    available_backends.append("hybrid")
threshold = .25
ocr_backend = available_backends[-1]

st.markdown("<div class='section-kicker'>IMAGE SOURCE</div>", unsafe_allow_html=True)
upload_col = st.container()
with upload_col:
    st.markdown("<div class='upload-card'>", unsafe_allow_html=True)
    uploaded = st.file_uploader("Importer une image", type=["jpg", "jpeg", "png", "webp"],
                                help="Formats JPG, PNG ou WebP.")
    st.markdown("<div class='drop-note'>Glissez une photo ici ou parcourez vos fichiers · JPG, PNG, WebP</div>",
                unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

source = None
source_name = ""
if uploaded is not None:
    try:
        source = image_to_bgr(uploaded)
        source_name = uploaded.name
    except (OSError, ValueError) as exc:
        st.error(f"Impossible de lire cette image : {exc}")

if source is not None:
    signature = hashlib.sha256(source.tobytes()).hexdigest()
    signature += f":{threshold:.2f}:{ocr_backend}"
    analyze = st.button("Analyser l’image", type="primary", width="stretch")
    if analyze:
        try:
            with st.spinner("Détection et reconnaissance en cours…"):
                started = time.perf_counter()
                detector, reader, gpu = load_models()
                character_models = None
                if ocr_backend == "hybrid":
                    character_models = get_character_model(CHAR_MODEL_PATH)
                    if SECONDARY_CHAR_MODEL_PATH.is_file():
                        try:
                            character_models = (
                                character_models, get_character_model(SECONDARY_CHAR_MODEL_PATH)
                            )
                        except (OSError, ValueError, RuntimeError) as exc:
                            st.warning(f"Lecteur secondaire indisponible : {exc}")
                plates, readings = analyze_vehicle(
                    source, detector, reader, gpu, threshold,
                    ocr_backend=ocr_backend, character_models=character_models,
                )
                elapsed_ms = (time.perf_counter() - started) * 1000
            st.session_state["analysis"] = {
                "signature": signature,
                "plates": plates,
                "results": readings,
                "elapsed_ms": elapsed_ms,
                "device": "GPU CUDA" if gpu else "CPU",
                "annotated": annotate_vehicle(source, plates),
            }
        except Exception as exc:
            st.session_state.pop("analysis", None)
            st.error(f"L’analyse a échoué : {exc}")

    analysis = st.session_state.get("analysis")
    if analysis and analysis["signature"] != signature:
        analysis = None
    left_col, right_col = st.columns([1.15, .95], gap="large", vertical_alignment="top")
    with left_col:
        st.markdown("<div class='section-kicker'>VÉHICULE</div>", unsafe_allow_html=True)
        st.caption(f"{source_name} · {source.shape[1]} × {source.shape[0]} px")
        if analysis and analysis["plates"]:
            image_tabs = st.tabs(["Détection", "Originale"])
            with image_tabs[0]:
                st.image(analysis["annotated"], caption="Image avec les détections YOLO",
                         width="stretch")
            with image_tabs[1]:
                st.image(cv2.cvtColor(source, cv2.COLOR_BGR2RGB), caption="Image originale",
                         width="stretch")
        else:
            st.image(cv2.cvtColor(source, cv2.COLOR_BGR2RGB), caption="Image originale", width="stretch")

    with right_col:
        st.markdown("<div class='section-kicker'>RÉSULTATS</div>", unsafe_allow_html=True)
        if analysis:
            render_pipeline_summary(source_name, source.shape,
                                    analysis["plates"], analysis["results"])
            if not analysis["plates"]:
                st.warning("Aucune plaque détectée. Essayez une image plus nette ou ajustez le seuil dans les paramètres avancés.")
            else:
                st.caption(f"{len(analysis['plates'])} plaque(s) · {analysis['elapsed_ms']:.0f} ms · {analysis['device']}")
                territorial_reference = None
                reference_error = None
                try:
                    territorial_reference = get_territorial_reference()
                except FileNotFoundError:
                    reference_error = "codes_immatriculation_maroc.json absent de data/ et de la racine"
                except ValueError as exc:
                    reference_error = f"Référentiel invalide : {exc}"
                if reference_error:
                    st.info(f"Identification territoriale indisponible · {reference_error}.")
                for index, (plate, result) in enumerate(zip(analysis["plates"], analysis["results"]), 1):
                    render_plate_result(index, plate, result, territorial_reference, reference_error)
                result_exports(analysis, territorial_reference, reference_error)
        else:
            st.markdown("<div class='empty-state'><div><div class='empty-icon'>⌁</div>"
                        "<strong>Prêt pour l’analyse</strong><br>Les résultats s’afficheront ici.</div></div>",
                        unsafe_allow_html=True)
else:
    st.markdown("<div class='empty-state'><div><div class='empty-icon'>＋</div>"
                "<strong>Ajoutez une image pour commencer</strong><br>Importez une photo de véhicule.</div></div>",
                unsafe_allow_html=True)

st.markdown("<div class='footer'>Atlas Vision · Projet de Vision Artificielle · EMSI</div>",
            unsafe_allow_html=True)
