# Corpus inicial en castellano — AGsGPT + LoRA (`llp_corpus_es_v1.jsonl`)

**Autoría:** Lázaro López Paz, innovador, El Prat de Llobregat, Barcelona, España (con asistencia de IA).  
**ORCID:** `0000-0001-8601-1963` · Sin afiliación institucional.  
**Licencia del corpus:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).

## Descripción

Corpus 100 % original en castellano (sin texto copiado de terceros) en formato JSONL UTF-8 diseñado para entrenar y evaluar adaptadores LoRA en CPU dentro del ecosistema científico-técnico LLP.

- **Total de registros:** 180 ejemplos únicos (3 tareas × 60 ejemplos).
- **Tareas incluidas:**
  1. `clasificacion_evidencia` (60 ejemplos): clasificación rigurosa en `HECHO`, `MODELO`, `HIPOTESIS` y `NO_CONFIRMADO`.
  2. `auditoria_licencias_y_etica` (60 ejemplos): compatibilidad de licencias (MIT, Apache-2.0, BSD-3-Clause, CC BY 4.0, GPL-3.0, CC BY-NC-ND 4.0, patentes), atribución y cero plagio.
  3. `ingenieria_cpu_y_agentes` (60 ejemplos): diseño y verificación de LoRA en CPU (~15,6 GB RAM), seguridad GGUF/Modelfile y orquestación multiagente.

## Validación automática

```bash
python -m agsgpt.corpus --check
```
