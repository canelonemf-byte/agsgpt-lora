"""Pruebas unitarias de integridad y licencia del corpus JSONL en castellano.

Autoría: Lázaro López Paz, innovador, El Prat de Llobregat, Barcelona, España
(con asistencia de IA). ORCID: 0000-0001-8601-1963. Sin afiliación institucional.
Licencia del código: MIT (ver LICENSE).
"""

from __future__ import annotations

import json
from pathlib import Path

from agsgpt.corpus import DEFAULT_CORPUS_PATH, load_corpus, main, validate_corpus


def test_shipped_corpus_is_valid_and_balanced():
    report = validate_corpus(DEFAULT_CORPUS_PATH, min_per_task=60, min_tasks=3)
    assert report["ok"], report["errors"]
    assert report["total"] == 180
    assert report["tasks"] == {
        "auditoria_licencias_y_etica": 60,
        "clasificacion_evidencia": 60,
        "ingenieria_cpu_y_agentes": 60,
    }


def test_shipped_corpus_has_exact_attribution_and_no_duplicates():
    records = load_corpus(DEFAULT_CORPUS_PATH)
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids))
    for rec in records:
        assert rec["language"] == "es"
        assert rec["license"] == "CC-BY-4.0"
        assert rec["orcid"] == "0000-0001-8601-1963"
        assert "Lázaro López Paz, innovador" in rec["author"]


def test_validate_corpus_rejects_duplicates_and_wrong_license(tmp_path: Path):
    bad = tmp_path / "bad.jsonl"
    rec = {
        "id": "dup-1",
        "task": "t1",
        "instruction": "inst",
        "input": "inp",
        "output": "out",
        "language": "es",
        "license": "PROPRIETARY",
        "author": "Sin autor",
        "orcid": "0000-0000-0000-0000",
    }
    bad.write_text(json.dumps(rec) + "\n" + json.dumps(rec) + "\n", encoding="utf-8")
    report = validate_corpus(bad, min_per_task=2, min_tasks=2)
    assert not report["ok"]
    joined = "\n".join(report["errors"])
    assert "id duplicado" in joined
    assert "licencia esperada" in joined
    assert "ORCID esperado" in joined


def test_corpus_cli_returns_zero():
    assert main(["--check"]) == 0
