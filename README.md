# CEIA - Algoritmos Evolutivos

[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

Repositorio para el curso de Algoritmos Evolutivos de la Carrera de Especialización en Inteligencia Artificial (CEIA) - FIUBA.

## Informe

**Optimización de estrategias de *pit stop* en Fórmula 1 con algoritmos evolutivos: comparación entre GA y CEM**

Informe final en [informe.pdf](informe.pdf) ([fuente LaTeX en `informe/main.tex`](informe/main.tex)).

*Pipeline* reproducible sobre datos FastF1, simulador vuelta a vuelta y comparación GA vs CEM en 7 circuitos × 30 semillas (standard 1800 vs 18000 y budget-fair 18050 evaluaciones, reevaluación 200 escenarios, *common random numbers*).

## Cómo ejecutar

Requiere Python ≥3.13 y [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Entorno y submódulo
uv sync
git submodule update --init --recursive

# 2. Perfiles por circuito (degradación, clima, pit_loss)
uv run python -m src.extract_data        # FastF1 → data/raw
uv run python -m src.circuit_profile     # → data/profiles/*.json

# 3. Comparación GA vs CEM (7 circuitos, 30 semillas, 200 esc. CRN + baselines)
uv run python -m src.run_comparison \
  --circuits Spain Monza Japan Belgium Brazil Britain Netherlands \
  --runs 30 --reeval-scenarios 200 --baselines \
  --output outputs/experiment_standard.json --plot-dir outputs/figures

# Variante budget-fair (GA 18050 vs CEM 18000)
uv run python -m src.run_comparison --budget-fair \
  --output outputs/experiment_budgetfair.json --plot-dir outputs/figures_budgetfair

# 4. Informe LaTeX
cd informe && latexmk -pdf main.tex  # → informe/main.pdf (symlink informe.pdf en raíz)

# 5. Tests
uv run pytest -q -m "not slow"
```

Para ejecuciones largas se usaron *shards* (`--runs` particionado) y `merge_shards` para unir resultados.

## Submódulo

```
ae1/
└─ https://github.com/aear-uba/ae1
```

```bash
git submodule update --init --recursive
```

## Licencia

Este proyecto está licenciado bajo Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License.

[![CC BY-NC-SA 4.0](https://licensebuttons.net/l/by-nc-sa/4.0/88x31.png)](https://creativecommons.org/licenses/by-nc-sa/4.0/)