"""Rescore saved OCR predictions after the project's alif convention change."""

import argparse
import json
from pathlib import Path

from .evaluate_ocr_corpus import edit_distance
from .recognition import canonicalize_series_alif, normalize_text

ROOT = Path(__file__).resolve().parents[1]
DEVELOPMENT = ROOT / "results" / "phase5" / "reviewed_corpus_engines.json"
VALIDATION = ROOT / "results" / "phase6" / "grouped_v2_evaluation.json"
DEFAULT_OUTPUT = ROOT / "results" / "phase5" / "letter_normalization.json"


def compare(rows: list[dict], prediction_key: str, identifier_key: str) -> dict:
    before_correct = after_correct = before_errors = after_errors = characters = 0
    gained = lost = 0
    changed_rows = []
    for row in rows:
        reference = normalize_text(row["reference"])
        before = normalize_text(row[prediction_key])
        after = canonicalize_series_alif(before)
        exact_before, exact_after = before == reference, after == reference
        before_correct += exact_before
        after_correct += exact_after
        before_errors += edit_distance(reference, before)
        after_errors += edit_distance(reference, after)
        characters += len(reference)
        gained += not exact_before and exact_after
        lost += exact_before and not exact_after
        if before != after:
            changed_rows.append({
                "id": row[identifier_key],
                "reference": row["reference"],
                "before": row[prediction_key],
                "after": after,
                "exact_before": exact_before,
                "exact_after": exact_after,
            })
    return {
        "plates": len(rows),
        "exact_before": before_correct,
        "exact_after": after_correct,
        "cer_before": before_errors / characters if characters else None,
        "cer_after": after_errors / characters if characters else None,
        "new_exact": gained,
        "lost_exact": lost,
        "changed_predictions": len(changed_rows),
        "changed_rows": changed_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=DEVELOPMENT)
    parser.add_argument("--validation", type=Path, default=VALIDATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    development_path = (args.development if args.development.is_absolute()
                        else ROOT / args.development)
    validation_path = args.validation if args.validation.is_absolute() else ROOT / args.validation
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    development = json.loads(development_path.read_text(encoding="utf-8"))["results"]
    validation = json.loads(validation_path.read_text(encoding="utf-8"))["ocr_pipeline"]["rows"]
    report = {
        "rule": "Map central ا, آ or إ to أ only for a one-letter simple plate.",
        "development_source": development_path.relative_to(ROOT).as_posix(),
        "validation_source": validation_path.relative_to(ROOT).as_posix(),
        "development": compare(development, "application_prediction", "crop"),
        "validation": compare(validation, "pipeline", "image"),
        "note": ("Rescores saved predictions without running OCR again. The 213 development labels "
                 "and 13 validation labels were reviewed by one person. This is the project's "
                 "display transcription convention, not an independently trained OCR improvement."),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    summary = {key: {name: value for name, value in report[key].items()
                     if name != "changed_rows"} for key in ("development", "validation")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
