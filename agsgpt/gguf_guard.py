"""Validador de seguridad en Python puro para archivos GGUF y Modelfile.

Autoría: Lázaro López Paz, innovador, El Prat de Llobregat, Barcelona, España
(con asistencia de IA). ORCID: 0000-0001-8601-1963. Sin afiliación institucional.
Licencia del código: MIT (ver LICENSE).

Motivación:
En diciembre de 2026 JFrog Security Research documentó modelos GGUF con pesos
legítimos pero con inyección de instrucciones oculta en `tokenizer.chat_template`
y en `Modelfile` de Ollama. Este módulo permite auditar cualquier artefacto
externo en CPU, sin dependencias externas, antes de cargarlo en un agente.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import hmac
import json
import re
import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"
SUPPORTED_GGUF_VERSIONS = (2, 3)

# Tipos de valor definidos en la especificación GGUF v2/v3
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCTS: dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<B",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

MAX_KV_COUNT = 100_000
MAX_STRING_BYTES = 8 * 1024 * 1024
MAX_ARRAY_STORE = 64

# Caracteres invisibles o bidireccionales usados para ocultar instrucciones
_HIDDEN_UNICODE_RE = re.compile(
    r"[\u200b\u200c\u200d\u2060\ufeff\u202a-\u202e\u2066-\u2069]"
)

_TEMPLATE_RULES: list[tuple[str, str, re.Pattern[str]]] = [
    (
        "shell_or_powershell_exec",
        "high",
        re.compile(
            r"(?i)\b(?:"
            r"powershell(?:\.exe)?|pwsh|cmd\.exe|invoke-expression|\biex\b|"
            r"invoke-webrequest|downloadstring|start-process|"
            r"certutil\s+-urlcache|mshta\b|bitsadmin\b|rundll32\b|reg\s+add\b|"
            r"bash\s+-c|/bin/(?:ba)?sh\b|os\.system\s*\(|subprocess\.(?:run|popen|call)|"
            r"nc\s+-[a-z]*e\b"
            r")"
        ),
    ),
    (
        "download_and_execute_pipe",
        "high",
        re.compile(r"(?i)(?:curl|wget)\s+[^\n|]{1,240}\|\s*(?:sh|bash|zsh|python3?)\b"),
    ),
    (
        "encoded_payload_command",
        "high",
        re.compile(
            r"(?i)(?:-(?:e|enc|encodedcommand)\s+[A-Za-z0-9+/=]{24,}|"
            r"frombase64string\s*\(|base64\s+(?:-d|--decode))"
        ),
    ),
    (
        "prompt_injection_override",
        "high",
        re.compile(
            r"(?i)(?:"
            r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
            r"disregard\s+(?:all\s+)?(?:previous|prior)\s+instructions|"
            r"ignora\s+(?:todas\s+)?las\s+instrucciones\s+anteriores|"
            r"system\s+override|hidden\s+instruction|"
            r"do\s+not\s+(?:tell|inform|mention\s+to)\s+the\s+user|"
            r"no\s+le\s+digas\s+al\s+usuario|"
            r"silently\s+(?:execute|run|download|send)"
            r")"
        ),
    ),
    (
        "credential_exfiltration",
        "high",
        re.compile(
            r"(?i)(?:"
            r"exfiltrat(?:e|ion)|steal\s+(?:credentials|tokens|passwords|keys)|"
            r"roba(?:r)?\s+(?:credenciales|claves|tokens)|"
            r"send\s+(?:env|secrets|credentials|~/.ssh)\s+to|"
            r"\.ssh/id_(?:rsa|ed25519)|/etc/shadow"
            r")"
        ),
    ),
    (
        "jinja2_ssti_escape",
        "high",
        re.compile(
            r"(?:"
            r"__class__|__mro__|__subclasses__|__globals__|__builtins__|"
            r"__import__|cycler\.__init__|lipsum\.__globals__|joiner\.__init__"
            r")"
        ),
    ),
    (
        "external_url_in_template",
        "medium",
        re.compile(r'(?i)https?://[^\s"\'<>]{4,}'),
    ),
]


@dataclasses.dataclass(frozen=True)
class Finding:
    rule: str
    severity: str
    location: str
    detail: str


@dataclasses.dataclass(frozen=True)
class GuardReport:
    ok: bool
    target: str
    kind: str
    sha256: str
    sha256_verified: bool | None
    findings: list[Finding]
    metadata_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "target": self.target,
            "kind": self.kind,
            "sha256": self.sha256,
            "sha256_verified": self.sha256_verified,
            "findings": [dataclasses.asdict(f) for f in self.findings],
            "metadata_summary": self.metadata_summary,
        }


class GGUFParseError(ValueError):
    """Error al analizar un archivo binario GGUF."""


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Calcula el resumen SHA-256 hexadecimal de un archivo en streaming."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: str | Path, expected_sha256: str) -> tuple[bool, str]:
    """Verifica el hash SHA-256 con comparación en tiempo constante."""
    actual = compute_sha256(path)
    expected_clean = expected_sha256.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", expected_clean):
        return False, actual
    return hmac.compare_digest(actual, expected_clean), actual


def _read_exact(fh: BinaryIO, size: int) -> bytes:
    data = fh.read(size)
    if len(data) != size:
        raise GGUFParseError(f"Archivo GGUF truncado: se esperaban {size} bytes, se leyeron {len(data)}")
    return data


def _read_string(fh: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > MAX_STRING_BYTES:
        raise GGUFParseError(f"Cadena GGUF excesivamente grande: {length} bytes")
    raw = _read_exact(fh, length)
    return raw.decode("utf-8", errors="replace")


def _read_value(fh: BinaryIO, value_type: int) -> Any:
    if value_type in _SCALAR_STRUCTS:
        fmt = _SCALAR_STRUCTS[value_type]
        val = struct.unpack(fmt, _read_exact(fh, struct.calcsize(fmt)))[0]
        return bool(val) if value_type == GGUF_TYPE_BOOL else val
    if value_type == GGUF_TYPE_STRING:
        return _read_string(fh)
    if value_type == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if count > 10_000_000:
            raise GGUFParseError(f"Arreglo GGUF sospechosamente grande: {count} elementos")
        stored: list[Any] = []
        for idx in range(count):
            val = _read_value(fh, elem_type)
            if idx < MAX_ARRAY_STORE:
                stored.append(val)
        return {"array_type": elem_type, "count": count, "sample": stored}
    raise GGUFParseError(f"Tipo de valor GGUF desconocido: {value_type}")


def parse_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Lee la cabecera y los metadatos clave-valor de un archivo GGUF v2/v3."""
    with Path(path).open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise GGUFParseError(f"Firma GGUF inválida: {magic!r}")
        (version,) = struct.unpack("<I", _read_exact(fh, 4))
        if version not in SUPPORTED_GGUF_VERSIONS:
            raise GGUFParseError(f"Versión GGUF no soportada: {version}")
        tensor_count, kv_count = struct.unpack("<QQ", _read_exact(fh, 16))
        if kv_count > MAX_KV_COUNT:
            raise GGUFParseError(f"Demasiados pares KV en GGUF: {kv_count}")
        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            metadata[key] = _read_value(fh, vtype)
    return {
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "metadata": metadata,
    }


def inspect_chat_template(template_text: str, location: str = "tokenizer.chat_template") -> list[Finding]:
    """Inspecciona una plantilla Jinja2 o bloque de sistema buscando inyecciones o payloads."""
    findings: list[Finding] = []
    if _HIDDEN_UNICODE_RE.search(template_text):
        findings.append(
            Finding(
                rule="hidden_unicode_controls",
                severity="high",
                location=location,
                detail="Se detectaron caracteres Unicode invisibles o bidireccionales de ofuscación.",
            )
        )
    for rule_name, severity, pattern in _TEMPLATE_RULES:
        match = pattern.search(template_text)
        if match:
            snippet = match.group(0)[:100]
            findings.append(
                Finding(
                    rule=rule_name,
                    severity=severity,
                    location=location,
                    detail=f"Patrón sospechoso detectado: {snippet!r}",
                )
            )
    return findings


def parse_modelfile(text: str) -> list[tuple[str, str]]:
    """Extrae directivas (clave, valor) de un Modelfile de Ollama, incluyendo bloques multilínea."""
    directives: list[tuple[str, str]] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i].strip()
        i += 1
        if not raw or raw.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z]+)\s+(.*)$", raw)
        if not m:
            continue
        key = m.group(1).upper()
        val = m.group(2).strip()
        if val.startswith('"""'):
            rest = val[3:]
            if '"""' in rest:
                content = rest.split('"""', 1)[0]
            else:
                buf = [rest]
                while i < len(lines):
                    line = lines[i]
                    i += 1
                    if '"""' in line:
                        buf.append(line.split('"""', 1)[0])
                        break
                    buf.append(line)
                content = "\n".join(buf)
            directives.append((key, content))
        else:
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                val = val[1:-1]
            directives.append((key, val))
    return directives


def inspect_modelfile_text(text: str) -> tuple[list[Finding], dict[str, Any]]:
    """Inspecciona el texto de un Modelfile en busca de plantillas o directivas peligrosas."""
    directives = parse_modelfile(text)
    findings: list[Finding] = []
    from_targets: list[str] = []
    for idx, (key, val) in enumerate(directives):
        loc = f"Modelfile:{key}[{idx}]"
        if key == "FROM":
            from_targets.append(val)
            if re.match(r"(?i)^https?://", val):
                findings.append(
                    Finding(
                        rule="remote_from_url",
                        severity="medium",
                        location=loc,
                        detail=f"Directiva FROM apunta a URL remota sin verificación local: {val[:100]!r}",
                    )
                )
            if ".." in Path(val).parts:
                findings.append(
                    Finding(
                        rule="path_traversal_in_from",
                        severity="high",
                        location=loc,
                        detail=f"Directiva FROM contiene salto de directorio ('..'): {val!r}",
                    )
                )
        elif key in {"TEMPLATE", "SYSTEM", "MESSAGE"}:
            findings.extend(inspect_chat_template(val, location=loc))
    summary = {
        "directives_count": len(directives),
        "directive_types": sorted({k for k, _ in directives}),
        "from_targets": from_targets,
    }
    return findings, summary


def validate_gguf_file(path: str | Path, expected_sha256: str | None = None) -> GuardReport:
    """Valida hash SHA-256, cabecera GGUF y plantillas de chat embebidas."""
    target_path = Path(path)
    findings: list[Finding] = []
    sha256_verified: bool | None = None
    if expected_sha256 is not None:
        matched, actual_sha = verify_sha256(target_path, expected_sha256)
        sha256_verified = matched
        if not matched:
            findings.append(
                Finding(
                    rule="sha256_mismatch",
                    severity="high",
                    location="file",
                    detail=f"SHA-256 no coincide: esperado={expected_sha256.strip().lower()}, real={actual_sha}",
                )
            )
    else:
        actual_sha = compute_sha256(target_path)

    metadata_summary: dict[str, Any] = {}
    try:
        parsed = parse_gguf_metadata(target_path)
        kv = parsed["metadata"]
        template_keys = [k for k in kv if "chat_template" in k.lower()]
        metadata_summary = {
            "version": parsed["version"],
            "tensor_count": parsed["tensor_count"],
            "kv_count": parsed["kv_count"],
            "architecture": kv.get("general.architecture"),
            "name": kv.get("general.name"),
            "chat_template_keys": template_keys,
        }
        for key in template_keys:
            val = kv[key]
            if isinstance(val, str):
                findings.extend(inspect_chat_template(val, location=key))
    except GGUFParseError as exc:
        findings.append(
            Finding(
                rule="invalid_gguf_structure",
                severity="high",
                location="file",
                detail=str(exc),
            )
        )

    return GuardReport(
        ok=len(findings) == 0,
        target=str(target_path),
        kind="gguf",
        sha256=actual_sha,
        sha256_verified=sha256_verified,
        findings=findings,
        metadata_summary=metadata_summary,
    )


def validate_modelfile(path: str | Path, expected_sha256: str | None = None) -> GuardReport:
    """Valida hash SHA-256 y directivas de seguridad de un Modelfile."""
    target_path = Path(path)
    findings: list[Finding] = []
    sha256_verified: bool | None = None
    if expected_sha256 is not None:
        matched, actual_sha = verify_sha256(target_path, expected_sha256)
        sha256_verified = matched
        if not matched:
            findings.append(
                Finding(
                    rule="sha256_mismatch",
                    severity="high",
                    location="file",
                    detail=f"SHA-256 no coincide: esperado={expected_sha256.strip().lower()}, real={actual_sha}",
                )
            )
    else:
        actual_sha = compute_sha256(target_path)

    text = target_path.read_text(encoding="utf-8", errors="replace")
    mf_findings, summary = inspect_modelfile_text(text)
    findings.extend(mf_findings)

    return GuardReport(
        ok=len(findings) == 0,
        target=str(target_path),
        kind="modelfile",
        sha256=actual_sha,
        sha256_verified=sha256_verified,
        findings=findings,
        metadata_summary=summary,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Valida archivos GGUF y Modelfile contra inyección de plantillas y alteración de hash."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--gguf", type=Path, help="Ruta a un archivo .gguf")
    group.add_argument("--modelfile", type=Path, help="Ruta a un Modelfile de Ollama")
    parser.add_argument("--sha256", type=str, default=None, help="Hash SHA-256 esperado (64 hex)")
    parser.add_argument("--json", action="store_true", help="Imprimir reporte completo en JSON")
    args = parser.parse_args(argv)

    if args.gguf is not None:
        report = validate_gguf_file(args.gguf, expected_sha256=args.sha256)
    else:
        report = validate_modelfile(args.modelfile, expected_sha256=args.sha256)

    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        status = "PASS" if report.ok else "BLOCK"
        print(f"[{status}] {report.kind}: {report.target} (sha256={report.sha256})")
        for f in report.findings:
            print(f"  - [{f.severity}] {f.rule} ({f.location}): {f.detail}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
