# AGsGPT + LoRA

Capa de red neuronal con adaptadores LoRA, corpus original en castellano y guardián de seguridad para GGUF/Modelfile sobre AGs-Core.

**Autoría:** Lázaro López Paz, innovador, El Prat de Llobregat, Barcelona, España (con asistencia de IA).  
**ORCID:** `0000-0001-8601-1963` · Sin afiliación institucional.

## Licencias

- **Código fuente** (`agsgpt/`, `src/`, `tests/`, `web/`): **MIT** (ver [LICENSE](LICENSE)).
- **Documentación y corpus original en castellano** (`docs/`, `data/corpus/`): **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/).
- **Atribuciones de terceros:** ver [NOTICE](NOTICE) y [REFERENCIAS.md](REFERENCIAS.md).

## Componentes principales

- `agsgpt/model.py`: Transformer de caracteres de ~0,8 M parámetros (`AGsGPT`) + adaptadores `LoRALinear` en PyTorch puro para CPU. El modelo base no está preentrenado y sirve como referencia ligera y verificable.
- `agsgpt/gguf_guard.py`: validador en Python puro (sin dependencias externas) para auditar archivos `.gguf` (cabecera binaria v2/v3 y `tokenizer.chat_template`), `Modelfile` de Ollama y hashes SHA-256 antes de cargar modelos externos.
- `data/corpus/llp_corpus_es_v1.jsonl` + `agsgpt/corpus.py`: corpus inicial 100 % original en castellano (180 ejemplos: 3 tareas × 60 ejemplos, CC BY 4.0) orientado al ecosistema científico-técnico LLP, con validador automático.
- `docs/MODELOS_BASE_CPU.md`: tabla de modelos base candidatos verificados para LoRA en CPU (~15,6 GB RAM, sin GPU), incluyendo `SmolLM2-135M`, `Olmicro-275M` y `Olmicro-450M` (todos **Apache-2.0**).

## Uso y verificación en CPU

```bash
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.0"
pip install pytest
python -m agsgpt.corpus --check
python -m pytest -v -rs
```

Validación de seguridad de un artefacto GGUF o Modelfile antes de cargarlo:

```bash
python -m agsgpt.gguf_guard --gguf modelo.gguf --sha256 <hash_sha256_esperado>
python -m agsgpt.gguf_guard --modelfile Modelfile
```
