"""Cargador y validador del corpus JSONL en castellano de AGsGPT + LoRA.

Autoría: Lázaro López Paz, innovador, El Prat de Llobregat, Barcelona, España
(con asistencia de IA). ORCID: 0000-0001-8601-1963. Sin afiliación institucional.
Licencia del código: MIT (ver LICENSE).
Licencia del corpus validado (data/corpus/): CC BY 4.0.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any

REQUIRED_FIELDS = (
    "id",
    "task",
    "instruction",
    "input",
    "output",
    "language",
    "license",
    "author",
    "orcid",
)
EXPECTED_LICENSE = "CC-BY-4.0"
EXPECTED_ORCID = "0000-0001-8601-1963"
EXPECTED_AUTHOR_SUBSTR = "Lázaro López Paz"
DEFAULT_CORPUS_PATH = Path(__file__).resolve().parents[1] / "data" / "corpus" / "llp_corpus_es_v1.jsonl"


def load_corpus(path: str | Path = DEFAULT_CORPUS_PATH) -> list[dict[str, Any]]:
    """Lee un corpus JSONL UTF-8 y devuelve la lista de registros."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Línea {line_no}: JSON inválido ({exc})") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Línea {line_no}: se esperaba un objeto JSON")
            records.append(obj)
    return records


def validate_corpus(
    path: str | Path = DEFAULT_CORPUS_PATH,
    min_per_task: int = 60,
    min_tasks: int = 3,
) -> dict[str, Any]:
    """Valida integridad, esquema, unicidad, atribución y equilibrio por tarea del corpus."""
    errors: list[str] = []
    try:
        records = load_corpus(path)
    except (OSError, ValueError) as exc:
        return {"ok": False, "total": 0, "tasks": {}, "errors": [str(exc)]}

    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    task_counts: collections.Counter[str] = collections.Counter()

    for idx, rec in enumerate(records, start=1):
        missing = [k for k in REQUIRED_FIELDS if k not in rec]
        if missing:
            errors.append(f"Registro {idx}: faltan campos {missing}")
            continue
        for field in REQUIRED_FIELDS:
            val = rec[field]
            if not isinstance(val, str) or not val.strip():
                errors.append(f"Registro {idx} ({rec.get('id')}): campo '{field}' vacío o no textual")
        rec_id = str(rec["id"]).strip()
        if rec_id in seen_ids:
            errors.append(f"Registro {idx}: id duplicado '{rec_id}'")
        seen_ids.add(rec_id)

        pair = (str(rec["instruction"]).strip().lower(), str(rec["input"]).strip().lower())
        if pair in seen_pairs:
            errors.append(f"Registro {idx} ({rec_id}): par instruction+input duplicado")
        seen_pairs.add(pair)

        if rec["language"] != "es":
            errors.append(f"Registro {idx} ({rec_id}): idioma esperado 'es', encontrado {rec['language']!r}")
        if rec["license"] != EXPECTED_LICENSE:
            errors.append(f"Registro {idx} ({rec_id}): licencia esperada {EXPECTED_LICENSE!r}")
        if rec["orcid"] != EXPECTED_ORCID:
            errors.append(f"Registro {idx} ({rec_id}): ORCID esperado {EXPECTED_ORCID!r}")
        if EXPECTED_AUTHOR_SUBSTR not in str(rec["author"]):
            errors.append(f"Registro {idx} ({rec_id}): falta atribución de {EXPECTED_AUTHOR_SUBSTR}")

        task_counts[str(rec["task"]).strip()] += 1

    if len(task_counts) < min_tasks:
        errors.append(f"Se requieren al menos {min_tasks} tareas distintas; encontradas {len(task_counts)}")
    for task, count in sorted(task_counts.items()):
        if count < min_per_task:
            errors.append(f"Tarea '{task}' tiene {count} ejemplos; mínimo exigido: {min_per_task}")

    return {
        "ok": len(errors) == 0,
        "total": len(records),
        "tasks": dict(sorted(task_counts.items())),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Valida el corpus JSONL en castellano de AGsGPT + LoRA.")
    parser.add_argument("--path", type=Path, default=DEFAULT_CORPUS_PATH, help="Ruta al archivo JSONL")
    parser.add_argument("--min-per-task", type=int, default=60, help="Mínimo de ejemplos por tarea")
    parser.add_argument("--check", action="store_true", help="Ejecutar validación y devolver código 0/1")
    args = parser.parse_args(argv)

    report = validate_corpus(args.path, min_per_task=args.min_per_task)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
