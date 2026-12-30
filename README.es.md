# pi-history-forge

Convierte tu **historial de sesiones de Pi** en un dataset SFT (train/val JSONL) para
fine-tuning local. Dos scripts pequeños en Python, solo biblioteca estándar, totalmente
offline: sin llamadas a modelos, sin GPU, tus datos no salen de tu máquina.

La idea: tus logs de sesión ya contienen la señal de supervisión. Los fallos y las
correcciones que vinieron después son el material más valioso — esta herramienta los
empareja para que entrenes con la respuesta *corregida*, nunca con la equivocada.

## Qué extrae

De `~/.pi/agent/sessions/**/*.jsonl` (ficheros de sesión de Pi, solo lectura):

| Tipo | Señal | ¿Entra al dataset? |
|---|---|---|
| `verified_by_tool` | respuesta del asistente seguida de un tool result correcto (tests OK, edit aplicado) | sí |
| `correction` | respuesta seguida de una corrección del usuario, emparejada con la siguiente respuesta (corregida) | sí |
| `accepted_explicit` | el usuario responde "perfecto", "ok", "gracias"... justo después | sí (se apaga con `--no-accepted`) |
| `accepted_implicit` | el usuario pasa a otra cosa sin corregir | no (ruido; solo inventario) |
| `end_of_session` | respuesta al final de la sesión | no (solo inventario) |

`history_forge.py` construye el inventario completo y las estadísticas. `dataset_build.py`
convierte el núcleo fuerte en `train.jsonl` / `val.jsonl`.

## Requisitos

Python **3.10+**, sin paquetes de terceros. No es una extensión ni un paquete de Pi (nada de `pi install`): es una herramienta independiente que post-procesa los JSONL de sesión de Pi.

## Uso

```bash
# 1. Inventario de todo lo útil (escribe history_inventory.jsonl + .json)
python history_forge.py --out forge-out

# 2. Construir el dataset SFT (train.jsonl, val.jsonl, manifest.json, report.md)
python dataset_build.py --out forge-out
```

Excluir un proyecto privado (cualquier subcadena del nombre de proyecto o ruta de sesión,
repetible):

```bash
python history_forge.py --out forge-out --exclude mi-cliente
python dataset_build.py --out forge-out --exclude mi-cliente
```

Evitar contaminar conjuntos de evaluación: pasa un fichero con una cadena sensible por línea
(consultas, prompts, nombres distintivos de tu benchmark) y se descarta cualquier fila que la
contenga:

```bash
python dataset_build.py --out forge-out --exclude-fingerprints eval.txt
```

## Formato de salida

`train.jsonl` / `val.jsonl`, un objeto por línea:

```json
{
  "messages": [
    {"role": "user", "content": "Arregla la generación de PDFs en informe.py..."},
    {"role": "assistant", "content": "El problema es..."}
  ],
  "meta": {"id": "a1b2c3d4e5f60718", "kind": "correction", "project": "workspace/demo-project", "date": "2026-11-29"}
}
```

Las filas de corrección llevan `[USER CORRECTION]` añadido al texto de la instrucción, más
`correction` y `wrong_output_preview` en `meta`. `manifest.json` registra recuentos, descartes,
desglose por tipo, estimación de tokens y prefijos SHA-256 de los splits. `report.md` es un
resumen legible.

## Opciones

### `history_forge.py`

| Flag | Por defecto | Significado |
|---|---|---|
| `--sessions DIR` | `~/.pi/agent/sessions` | Directorio de sesiones de Pi |
| `--out DIR` | `forge-out` | Directorio de salida |
| `--exclude TEXTO` | — | Salta proyectos cuyo nombre o ruta contenga TEXTO (repetible) |
| `--min-chars N` | `120` | Longitud mínima de la respuesta del asistente |
| `--max-chars N` | `20000` | Recorta respuestas gigantes |
| `--stats-only` | off | Muestra estadísticas sin escribir `history_inventory.jsonl` |

### `dataset_build.py`

| Flag | Por defecto | Significado |
|---|---|---|
| `--sessions DIR` | `~/.pi/agent/sessions` | Directorio de sesiones de Pi |
| `--out DIR` | `forge-out` | Directorio de salida |
| `--exclude TEXTO` | — | Salta proyectos cuyo nombre o ruta contenga TEXTO (repetible) |
| `--exclude-fingerprints FILE` | — | Una cadena sensible de evaluación por línea (repetible) |
| `--min-instr N` / `--min-out N` / `--min-fixed N` | `15` / `120` / `60` | Longitudes mínimas de instrucción, respuesta y respuesta corregida |
| `--no-accepted` | off | No incluir aceptaciones explícitas |
| `--max-out N` | `16000` | Recorta respuestas gigantes |
| `--val-frac F` | `0.10` | Fracción reservada para validación |
| `--seed N` | `7` | Semilla del split train/val |

## Notas y limitaciones

- Los marcadores de corrección/aceptación son primero en español (hay algunos en inglés como "ok"
  o "error"); amplía las listas en `history_forge.py` para otros idiomas.
- Lee el JSONL de sesiones de Pi tal como lo escriben las versiones recientes. Los transcripts
  de Claude Code no se parsean aquí.
- El parser recorre cada fichero de sesión en orden lineal; no sigue el árbol `parentId` para
  podar ramas abandonadas.
- Todo es solo lectura sobre los ficheros de sesión. Los ficheros de salida contienen tus
  conversaciones: el `.gitignore` evita subirlos a git y deberías tratarlos como datos privados.

## Tests

```bash
python -m unittest discover -s tests -v
```

La suite construye sesiones sintéticas de Pi y ejecuta ambos scripts; no hace falta ningún dato
real. La CI lo ejecuta en cada push.

## Licencia

MIT
