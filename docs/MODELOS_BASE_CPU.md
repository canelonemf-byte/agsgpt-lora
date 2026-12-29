# Modelos base candidatos para LoRA en CPU

**Autoría:** Lázaro López Paz, innovador, El Prat de Llobregat, Barcelona, España (con asistencia de IA).  
**ORCID:** `0000-0001-8601-1963` · Sin afiliación institucional.  
**Licencia de este documento:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Objetivo y restricciones de hardware

Este catálogo recoge modelos base de pesos abiertos verificados para entrenar o evaluar adaptadores LoRA en un entorno **sin GPU y con ~15,6 GB de RAM** (ejecución 100 % en CPU). Todas las licencias fueron comprobadas directamente contra la API pública de Hugging Face el **29 de diciembre de 2026**.

## Tabla comparativa de modelos candidatos (verificados)

| Modelo (Hugging Face / local) | Parámetros exactos | Arquitectura (`model_type`) | Capas / `hidden_size` | Contexto máx. | Vocabulario | Licencia verificada | Compatibilidad con MIT / CC BY 4.0 | RAM est. pesos (BF16 / Q8 / Q4) | Uso recomendado en CPU (~15,6 GB RAM) |
| --- | ---: | --- | --- | ---: | ---: | --- | --- | --- | --- |
| `AGsGPT` local (`agsgpt/model.py`) | ~0,8 M | Transformer de caracteres | 6 / 256 | 256 | Variable | **MIT** | Propio | < 5 MB | Pruebas unitarias, depuración y enseñanza desde cero |
| [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) (y `-Instruct`) | 134 515 008 | `LlamaForCausalLM` (`llama`) | 30 / 576 | 8 192 | 49 152 | **Apache-2.0** | Sí (conservar aviso y NOTICE) | ~270 MB / ~145 MB / ~90 MB | Iteración rápida de LoRA en CPU y pruebas de integración |
| [`allenai/olmicro-275m-base`](https://huggingface.co/allenai/olmicro-275m-base) | 275 493 760 | `OlmicroForCausalLM` (`olmicro`, híbrida) | 10 / 640 | 65 536 | 100 352 | **Apache-2.0** | Sí (conservar aviso y NOTICE) | ~550 MB / ~300 MB / ~180 MB | Equilibrio entre capacidad, contexto largo y margen de RAM en CPU |
| [`allenai/olmicro-450m-base`](https://huggingface.co/allenai/olmicro-450m-base) | 454 166 976 | `OlmicroForCausalLM` (`olmicro`, híbrida) | 15 / 768 | 65 536 | 100 352 | **Apache-2.0** | Sí (conservar aviso y NOTICE) | ~910 MB / ~490 MB / ~290 MB | Mayor capacidad semántica manteniendo holgura en 15,6 GB RAM |

## Notas de licencia y cumplimiento jurídico

1. **Apache-2.0** (aplicable a `SmolLM2-135M`, `olmicro-275m-base` y `olmicro-450m-base`) permite uso comercial, modificación, entrenamiento de adaptadores LoRA y redistribución, siempre que se conserve el texto de la licencia Apache-2.0 y cualquier archivo `NOTICE` del autor original cuando se redistribuyan los pesos o derivados.
2. Los **adaptadores LoRA** entrenados sobre el corpus original de este repositorio (`data/corpus/llp_corpus_es_v1.jsonl`, CC BY 4.0) pueden distribuirse por separado respetando las atribuciones tanto del modelo base (Apache-2.0) como del corpus (CC BY 4.0) y del código (MIT).
3. **Modelos descartados por hardware o licencia:** cualquier modelo de decenas de miles de millones de parámetros que supere ~12 GB en memoria residente (dejando margen para el sistema operativo y activaciones) o cuya licencia restrinja uso comercial / obras derivadas queda fuera de esta tabla.

## Protocolo obligatorio de seguridad antes de cargar GGUF / Modelfile

Antes de cargar cualquier archivo `.gguf` o `Modelfile` descargado de un repositorio externo, ejecutar siempre el validador incluido en este repositorio:

```bash
python -m agsgpt.gguf_guard --gguf ruta/al/modelo.gguf --sha256 <hash_esperado>
python -m agsgpt.gguf_guard --modelfile ruta/al/Modelfile
```

El validador verifica el hash SHA-256 en streaming e inspecciona `tokenizer.chat_template` y las directivas `TEMPLATE`/`SYSTEM`/`MESSAGE` en busca de inyecciones de instrucciones, llamadas a shell/PowerShell, escapes Jinja2 (SSTI) o caracteres Unicode invisibles.

## Fuentes verificadas

- Hugging Face Hub API (`https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M`, consultado 2026-12-29): licencia `apache-2.0`. Paper: arXiv:2502.02737.
- Hugging Face Hub API (`https://huggingface.co/api/models/allenai/olmicro-275m-base`, consultado 2026-12-29): licencia `apache-2.0`. Blog técnico: `https://huggingface.co/blog/allenai/olmicro`.
- Hugging Face Hub API (`https://huggingface.co/api/models/allenai/olmicro-450m-base`, consultado 2026-12-29): licencia `apache-2.0`.
