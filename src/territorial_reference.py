"""Load Moroccan registration territory codes without altering OCR output."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE_PATH = ROOT / "data" / "codes_immatriculation_maroc.json"
ROOT_REFERENCE_PATH = ROOT / "codes_immatriculation_maroc.json"
CODE_PATTERN = re.compile(r"^[0-9]{1,2}$")
PLATE_PATTERN = re.compile(r"^\s*([0-9]{1,5})\s*(?:\|\s*|)([ء-ي])\s*(?:\|\s*|)([0-9]{1,2})\s*$")


@dataclass(frozen=True)
class TerritorialEntry:
    code: str
    place: str
    historical: bool = False


def extract_plate_fields(transcription: str) -> tuple[str, str, str] | None:
    """Read the serial, Arabic series letter, and territory code."""
    match = PLATE_PATTERN.fullmatch(transcription or "")
    return match.groups() if match else None


def extract_territorial_code(transcription: str) -> str | None:
    fields = extract_plate_fields(transcription)
    return fields[2] if fields else None


def _key(row: dict[str, Any], names: tuple[str, ...]) -> Any:
    normalized = {
        unicodedata.normalize("NFKC", str(key)).casefold().replace(" ", "_").replace("-", "_"): value
        for key, value in row.items()
    }
    for name in names:
        if name in normalized:
            return normalized[name]
    return None


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().casefold()
    return text in {"1", "true", "oui", "yes", "historique", "ancien"} or "histor" in text or "ancien" in text


def _records(payload: Any) -> list[dict[str, Any]]:
    """Accept a JSON list or a mapping keyed by code, with optional wrappers."""
    if isinstance(payload, list):
        if not all(isinstance(item, dict) for item in payload):
            raise ValueError("Le tableau JSON doit contenir des objets.")
        return payload
    if not isinstance(payload, dict):
        raise ValueError("La racine JSON doit être un objet ou un tableau.")
    for key in ("codes", "correspondances", "data", "referentiel", "référentiel"):
        value = payload.get(key)
        if isinstance(value, (list, dict)):
            return _records(value)
    rows: list[dict[str, Any]] = []
    for code, value in payload.items():
        if isinstance(value, str):
            rows.append({"code": code, "lieu": value})
        elif isinstance(value, dict):
            rows.append({"code": code, **value})
        else:
            raise ValueError(f"Valeur invalide pour le code {code}.")
    return rows


def load_territorial_reference(path: Path = DEFAULT_REFERENCE_PATH) -> dict[str, TerritorialEntry]:
    """Normalize the supplied reference file and reject incomplete records."""
    # Support both the documented data/ location and the project-root location
    # used by some existing checkouts, without moving or duplicating the file.
    if not path.is_file() and path == DEFAULT_REFERENCE_PATH and ROOT_REFERENCE_PATH.is_file():
        path = ROOT_REFERENCE_PATH
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON invalide à la ligne {exc.lineno}, colonne {exc.colno}.") from exc
    entries: dict[str, TerritorialEntry] = {}
    for index, row in enumerate(_records(payload), 1):
        code = _key(row, ("code", "code_territorial", "code_immatriculation", "numero", "numéro"))
        place = _key(row, ("lieu", "lieu_rattachement", "prefecture", "préfecture", "province",
                           "province_prefecture", "prefecture_province", "prefecture_ou_province",
                           "nom", "nom_prefecture", "nom_province", "nom_prefecture_province",
                           "territoire", "territory_name", "ville", "localite", "localité"))
        historical = _key(row, ("historique", "historical", "ancien", "is_historical", "is_historique",
                                "is_historic", "statut", "status", "type"))
        code = str(code).strip() if code is not None else ""
        place = str(place).strip() if place is not None else ""
        if not code.isdecimal() or not place:
            raise ValueError(f"Entrée {index} : code territorial ou lieu manquant/invalide.")
        code = str(int(code))
        if not CODE_PATTERN.fullmatch(code):
            raise ValueError(f"Entrée {index} : le code territorial doit contenir un ou deux chiffres.")
        if code in entries:
            raise ValueError(f"Code territorial dupliqué : {code}.")
        entries[code] = TerritorialEntry(code, place, _as_bool(historical))
    if not entries:
        raise ValueError("Le référentiel ne contient aucun code.")
    return entries


def lookup_territory(transcription: str, entries: dict[str, TerritorialEntry]) -> tuple[str | None, TerritorialEntry | None]:
    code = extract_territorial_code(transcription)
    return code, entries.get(code) if code is not None else None
