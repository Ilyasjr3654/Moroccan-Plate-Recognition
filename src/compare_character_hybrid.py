"""Compare a fixed Paddle / character YOLO / EasyOCR priority on saved crops."""

import json
from pathlib import Path

from .evaluate_ocr_corpus import score
from .recognition import format_plate_number, normalize_text

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "results/phase5/reviewed_corpus_engines.json"
CHARACTERS = ROOT / "results/phase5/siinlab_yolo_chars_dev.json"
OUTPUT = ROOT / "results/phase5/siinlab_hybrid_dev.json"


def main() -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    characters = json.loads(CHARACTERS.read_text(encoding="utf-8"))
    by_crop = {Path(row["image"]).name: row for row in characters["rows"]}
    rows = []
    for row in baseline["results"]:
        char = by_crop[row["crop"]]
        current = format_plate_number(normalize_text(row["application_prediction"]))
        # A valid PP-OCRv5 field reading has high observed precision in this
        # development set. YOLO handles crops for which that branch fails;
        # incomplete YOLO sequences fall back to the existing EasyOCR path.
        use_yolo = row["application_backend"] != "pp_ocrv5_fields" and char["format_complete"]
        rows.append({
            "crop": row["crop"],
            "reference": row["reference"],
            "baseline_prediction": current,
            "yolo_prediction": char["prediction"],
            "hybrid_prediction": char["prediction"] if use_yolo else current,
            "selected_backend": "yolo_characters" if use_yolo else row["application_backend"],
        })
    report = {
        "baseline": score(rows, "baseline_prediction"),
        "yolo_characters": score(rows, "yolo_prediction"),
        "hybrid": score(rows, "hybrid_prediction"),
        "yolo_selected": sum(row["selected_backend"] == "yolo_characters" for row in rows),
        "gains": sum(normalize_text(row["hybrid_prediction"]) == normalize_text(row["reference"])
                     and normalize_text(row["baseline_prediction"]) != normalize_text(row["reference"])
                     for row in rows),
        "losses": sum(normalize_text(row["hybrid_prediction"]) != normalize_text(row["reference"])
                      and normalize_text(row["baseline_prediction"]) == normalize_text(row["reference"])
                      for row in rows),
        "note": "Développement seulement; sorties OCR sauvegardées avant normalisation de l'alif, recalculées ici.",
        "rows": rows,
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
