# Anomalías de datos y consideraciones metodológicas

Estas notas acompañan los artefactos versionados (`data/profiles/*.json`,
`outputs/experiment_{standard,budgetfair}.json`) y deben declararse en el informe
para que las decisiones de modelado no sorprendan al lector.

## Factores de ritmo climático: monotonía impuesta

`weather_pace_factors` cumple `dry <= intermediate <= wet` (llover = más lento).
La estimación por estado es ruidosa en muestras chicas de mojado, así que
`estimate_weather_pace_factors` (`extract_data.py:95`) clipea `[1.0, 1.5]` por
estado y **luego impone monotonía** (`wet = max(wet, intermediate)`). La
validación de `CircuitProfile` (`circuit_profile.py:150`) rechaza perfiles no
monótonos, y la simulación (con `auto_weather_pits=False`) verifica por test que
una carrera 100% wet/intermediate nunca es más rápida que 100% dry.

Un efecto colateral honesto: tras imponer monotonía, Spain/Belgium/Britain
(estimaciones wet crudas 1.000/1.026/1.016) quedan en `wet = 1.03`, es decir, el
respaldo captura la incertidumbre de una muestra pequeña.

## Perfiles con baja calidad de ajuste (degradación)

El fit pooled solo usa vueltas **secas** sobre compuestos SOFT/MEDIUM/HARD.
En circuitos con lluvia o datos FastF1 ausentes el R² es bajo. Cada perfil
versionado expone además el **R² out-of-sample** (`r_squared_oos`), calculado por
5-fold CV estratificado en driver (los dummies de piloto de la validación nunca
se ven en entrenamiento):

| Perfil | r_squared (SOFT) | r_squared_oos | Causa |
|---|---|---|---|
| Brazil | 0.033 | 0.10 | FastF1 casi no provee clima 2023 (1 fila de lluvia) y 2024 corrió wet/intermediate; HARD jamás usado (`max_laps=0`) → solo 2 compuestos secos |
| Japan | 0.188 | 0.16 | Base times casi idénticos entre compuestos (fit plano) |
| Netherlands | 0.149 | 0.17 | WET con `max_laps=2, n_samples=3` (dato casi nulo) |

No son bugs de extracción: son artefactos del dato real. `extract_data.py` aplica
clip (`alpha=max(0,·)`), isotónico PAV en base_times y fallback a todos los laps
si quedan <10 secos. El informe debe presentarlos como limitaciones del dato,
no como inconsistencia del pipeline.

## Nota: heurística del clima y neutralizaciones

`classify_weather` (`weather_model.py`) reduce el clima a **dos estados**:
`"wet"` si `Rainfall` es `true`, si no `"dry"`. No existe el estado
"intermediate" en los datos FastF1 de clima: la columna `TrackStatus` no existe
en `weather_data` (sus códigos son "1"=clear, "2"=yellow, "4"=Safety Car,
"5"=red flag, "6"=VSC, ninguno describe lluvia). La rama histórica que mapeaba
`TrackStatus=="4"` a "wet" era un error de semántica y fue eliminada; el factor
de pace "intermediate: 1.03" permanece como respaldo en
`WEATHER_PACE_DEFAULTS` pero ya no se produce desde datos.

Por su lado, `pit_loss._is_green_lap` (`pit_loss.py:51-54`) trata cualquier
`TrackStatus != "1"` como no-green sobre el dataset de **vueltas** (donde sí hay
`TrackStatus`, con la semántica real "4"=Safety Car). Operan sobre datasets
distintos y son heurísticas documentadas; mantener la distinción en el informe.

## Pit loss: corrección de dos bugs de extracción

La versión anterior del perfil subestimaba el costo de detención en varios
circuitos (p. ej. Bélgica 6.5 s frente a ~19 s reales en Spa). Se corrigieron
dos bugs independientes en `pit_loss.py`:

1. **Cruzar años**: al concatenar temporadas (2023+2024), la búsqueda de la
   vuelta siguiente (`LapNumber + 1`) se hacía sobre las vueltas de todos los
   años del conductor, pudiendo tomar la out-lap de otra temporada y corromper
   la penalidad (y los chequeos de SC/red flag). Fix: filtrar las vueltas del
   conductor por el `year` de la parada.
2. **Umbral de red flag**: `_is_red_flag_pit` comparaba el salto del `Time`
   (inicio de vuelta) contra el presupuesto de ~120 s de una parada. En
   circuitos lentos (Spa, Silverstone, Interlagos...) el delta de inicio de
   vuelta con entrada a pits supera 120 s, por lo que se descartaban paradas
   válidas (70/73 en Spa 2023-24). Fix: ese chequeo pasa a umbral de minutos
   (`MAX_PIT_PENALTY * 3`) y queda cubierto por tests de regresión
   (`tests/test_pit_loss.py`).

Efecto sobre los perfiles versionados: ver `data/profiles/*_profile.json`.
Además, la carrera de Spa 2023 fue atípica (red flag suspendida y reanudada):
casi todas sus paradas caen en `_is_red_flag_pit` y se descartan; el valor de
Bélgica queda dominado por la edición 2024 (limpia), consistente con la
referencia real de ~18.8 s bajo bandera verde.

## Bug crítico: checkpoint antes de summarize (run_comparison.py)

**Error**: en la versión original, `summarize()` se llamaba **antes** de
`dump_payload()` dentro del loop por circuito (`run_comparison.py:330-334`).
`summarize` importa `scipy.stats` (Mann-Whitney U, Wilcoxon) y **si falla la
importación, no se escribe el checkpoint**.

**Consecuencia real**: en la corrida del 2026-08-20, los 4 shards completaron
el primer circuito (Spain/Brazil, 30 runs GA+CEM c/u ≈ 1 h de cómputo c/u) y
luego crashearon en `summarize` con `ModuleNotFoundError: No module named
'scipy'`. Como el checkpoint se escribía *después* de summarize, **todo el
trabajo se perdió** — no quedaron archivos `.json`.

**Fix aplicado** (`fixes/review-hardening-v4`, commit `d676d5c`):
- Escribir el checkpoint con `results + baselines` **antes** de llamar a
  `summarize()`.
- Envolver `summarize` en `try/except` para que un fallo no impida que el
  checkpoint quede guardado.
- `summarize` se vuelve a ejecutar al final del script para el summary final.

**Verificación**: tras el fix, interrumpir y relanzar reanuda desde el
checkpoint del último circuito completado (comportamiento documentado en
`README.md` y probado en la corrida 2026-08-20 post-fix).

## Brasil sin baseline naive

Brazil no tiene HARD en las ediciones elegidas (2023-24) → `dry_compounds`
excluye compuestos con `max_laps<=0` y `_baselines_for` omite estrategias
inviables. El JSON de resultado no lista `baselines["Brazil"]` a propósito.

## Reproducción del experimento

### 1. Perfiles (7 circuitos)

```bash
uv run python scripts/re-extract_profiles.py
```

Re-extrae Spain/Monza (2022-24) y Japan/Belgium/Brazil/Britain/Netherlands
(2023-24) usando la caché local FastF1 y escribe `data/profiles/<circuit>_profile.json`.

Nota: `.tmp/` está gitignored; si se borra el script puede reconstruirse con:

```python
from src.extract_data import extract_circuit_profile
extract_circuit_profile("Spain", [2022, 2023, 2024]).save("data/profiles/spain_profile.json")
```

### 2. Experimentos (standard y budget-fair, 2 shards c/u)

```bash
# Standard — shard 1 (Spain, Monza, Japan, Belgium)
uv run python -m src.run_comparison \
  --circuits Spain Monza Japan Belgium \
  --runs 30 --seed 42 --reeval-scenarios 200 --baselines \
  --output outputs/experiment_standard_shard1.json \
  > outputs/experiment_standard_shard1.log 2>&1 &

# Standard — shard 2 (Brazil, Britain, Netherlands)
uv run python -m src.run_comparison \
  --circuits Brazil Britain Netherlands \
  --runs 30 --seed 42 --reeval-scenarios 200 --baselines \
  --output outputs/experiment_standard_shard2.json \
  > outputs/experiment_standard_shard2.log 2>&1 &

# Merge (dedupe por circuit/algo/seed)
uv run python -m src.run_comparison \
  --merge-shards outputs/experiment_standard_shard1.json outputs/experiment_standard_shard2.json \
  --output outputs/experiment_standard.json --plot-dir outputs/figures_standard

# budget-fair: idéntico pero añadiendo --budget-fair a los dos shards,
# y mergeando a outputs/experiment_budgetfair.json
```

Cada shard es un checkpoint JSON rolling con resume automático por circuito/seed:
interrumpir y relanzar no pierde trabajo. Los payloads con los 420 runs ya están
versionados en `outputs/experiment_{standard,budgetfair}.json`.

### 3. Tests

```bash
uv run pytest                    # 184 fast
uv run pytest -m slow            # 9 slow (requieren caché FastF1)
```

## Payloads de resultado

Ambos JSON tienen 420 runs (7 circuitos x 30 seeds x GA+CEM) con:
- `reeval_fitness`: re-evaluación del best con 200 escenarios (misma seed de reeval)
- `n_evals_total`: cómputo acumulado (evaluaciones + cache hits del lazily-cached build)
- `n_simulations`: 0 = deprecated; ver `n_simulations_real` abajo
- `n_simulations_real = n_evals * n_scenarios`: **presupuesto real de carreras
  simuladas**, y `cache_hits = n_evals_total - n_evals` para transparentar cuánto
  del contador era caché: GA y CEM comparten árbol de build de estrategias, así
  que `n_evals_total` NO iguala el presupuesto real por algoritmo
- `baselines`: naive even-split para 7 circuitos (Brazil omite por no-HARD), C.R.N.
- summary con **Mann-Whitney U, Wilcoxon signed-rank pareado por seed** y tamaño
  de efecto (`wilcoxon.statistic/p_value/significant/winner` +
  `effect_size.mean_rel_diff/median_rel_diff/n_pairs`)
- Sin literales `Infinity`/`NaN` (`_json_safe` en `run_comparison.py`)

Historial de resultados: ver `.opencode/notes/2026-08-01-experimento-final.md`
(nota local, no versionada) y el historial de commits del repositorio.