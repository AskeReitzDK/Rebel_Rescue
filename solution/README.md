# Rebel Decode

An installable Python package for reading Rebel Rescue logs and scoring answer files. The original examples and data remain under `../RR/`; package code lives in `src/`.

## Install

From the workspace root with the project venv active:

```powershell
python -m pip install -e solution
```

For notebook plotting and Plotly rendering support, install the optional extra:

```powershell
python -m pip install -e "solution[plotting]"
```

## Quick Start

```python
from pathlib import Path

import rebel_decode as rd

data_dir = Path("RR/out")
public = rd.parse_public_data(data_dir / "assignment_public.txt")
print(public.get_loc().head())
```

The package keeps the familiar `import rebel_decode as rd` API. Input paths are explicit so behavior does not depend on the current working directory.

The verified 100-unit movement cap is available as `rd.step_toward_destination(current, destination)`. It requires a known destination; it does not infer a ship's destination from public messages.

## Project Layout

- `src/rebel_decode/`: public API, data models, line parsers, file readers, scoring, and notebook diagnostics.
- `tests/`: focused package tests using Python's built-in `unittest`.
- `notebooks/`: human-readable data audit, pattern analysis, and whole-world validation notebooks, plus supplied exploratory notebook copies under `reference/`.

## Validation

`notebooks/whole_world_validation.ipynb` compares four public-only baselines: individual LOC carry-forward/interpolation and COT-connected-group LOC pooling with carry-forward/interpolation. Group interpolation is the initial offline LOC-only smoother: it pools same-time reports from confirmed COT components and uses the complete public timeline. The default validation call evaluates only development worlds 0001-0007; held-out evaluation is opt-in and must wait until model choices are frozen. Do not inspect held-out data or use its results for model development.

The development-only run selected uncertainty 0.5 for COT-group interpolation, with mean score 131.96 per world and mean coverage 89.0%. Mean 3D position error was 65.0 units and RMSE was 136.2 units. Only 0.05% and 0.16% of predictions fell inside the nominal 68% and 95% isotropic-Gaussian 3D radii, respectively. Thus the score-selected uncertainty is very poorly calibrated for position errors; coverage gains do not imply accurate trajectories. The notebook reports these metrics per world. Worlds 0008-0010 were subsequently used for the frozen evaluation below; they are not evaluated by the default development workflow.

### Frozen Evaluation

The selected model is COT carry-forward with nearby NEA anchors, a 25% NEA blend, maximum NEA/LOC anchor gap 3, and fixed uncertainty 0.5. Its ID-gap proximity prior was fitted on the star catalogs of worlds 0001-0007 only. All predictions for 0008-0010 were constructed from each world's complete public messages before any of their truth files were read for this run. The settings were fixed before scoring; do not retune on these results.

| World | Assignment score | Prediction coverage | Mean 3D error | Median 3D error | 68% radial coverage |
|---|---:|---:|---:|---:|---:|
| 0008 | 221.95 | 69.9% | 68.72 | 25.26 | 0.155% |
| 0009 | 31.92 | 97.2% | 161.11 | 33.54 | 0.000% |
| 0010 | 221.44 | 99.3% | 93.19 | 28.91 | 0.117% |
| Mean across worlds | 158.43 | 88.8% | 107.67 | 29.24 | 0.091% |

The mean is equally weighted by world, and radial coverage is measured among predicted rows. The uncertainty of 0.5 is severely overconfident: nominal 68% regions contain only 0.091% of predictions on average. Scores and errors vary substantially by world; the three worlds are too few to establish robust performance. Although reserved for this frozen run, these worlds had previously been explored, so this is not a pristine blind estimate. A fresh dataset is needed for an unbiased final claim.

The reproducible evaluation entry point is `python -m rebel_decode.diagnostics.frozen_evaluation`. Re-running it will read the same evaluation truth again; do not use the outcomes for further tuning.

`python -m rebel_decode.diagnostics.nea_smoother` assembles public-only COT-group LOC trajectories with NEA labels for worlds 0001-0007. `predict_nea_regions` uses same-time LOC/NEA anchors from other COT components, with base weights decreasing with star-ID gap and adjusted for anchor counts per component, to propose a mixture of ship-location regions. These are not star coordinates or calibrated probabilities: NEA identifies the nearest star, not the ship's location. No training-world star coordinates enter prediction.

Use `python -m rebel_decode.diagnostics.nea_smoother --evaluate-development` to compare mixture centers with truth and LOC interpolation at covered NEA events on worlds 0001-0007 only. The first fixed-parameter experiment covered 198 of 3,089 NEA events; in world 0005, mean region error on 42 paired events was 185.1 units versus 59.7 for LOC interpolation. The ID gap cutoff and weights are provisional, and the region model has not been validated as an assignment answer.

`python -m rebel_decode.diagnostics.nea_smoother --compare-nearby` compares three models on development worlds 0001-0007. The new `CotLocNearbyNea` model pairs NEA observations with same-group LOC reports within three time steps, permits other events from the same COT group, and weights regions using a star-ID proximity table fitted on the other six worlds' truth catalogs. No coordinates from those catalogs enter the target world's predictions. It excludes the target NEA event and same-group LOC at the target time as direct anchors, but other same-group anchors remain correlated with the LOC baseline. NEA-derived weights and the 25% blend are heuristic, not calibrated posterior probabilities, and the model does not enforce nearest-star or movement geometry.

At fixed uncertainty 0.5, the seven-world mean assignment scores were 131.96 for LOC/COT interpolation, about 131.96 for the original NEA model, and 160.64 for nearby NEA. The latter gain is concentrated in worlds 0004 and 0005. Mean per-world position error on identical baseline-covered rows was 65.00 for LOC/COT versus 64.88 for nearby NEA; errors on newly covered rows can be much larger. These are exploratory comparisons: uncertainty 0.5 was selected using the same development worlds, the model's other settings are fixed rather than independently tuned, and its uncertainty is badly calibrated.

In world 0001, the new model changed or added predictions at 366 of 537 NEA events, compared with four events for the original NEA model. Across the seven development worlds the corresponding totals were 2,301 and 198 of 3,089 events. These counts measure usage, not whether an adjustment was accurate.

`python -m rebel_decode.diagnostics.score_analysis --world 0004 --world 0005` attributes score changes to truth ship-times, including source NEA/LOC provenance. At uncertainty 0.5, the largest single event contributes 88.69 of the 95.81-point gain in 0004; in 0005, the largest gain is 143.61 but a separate event loses 67.69, leaving a 104.84-point net gain. These scores sum passenger contributions, while ship-time grouping avoids presenting passengers as independent events.

`python -m rebel_decode.diagnostics.score_analysis --smoothers` compares carry-forward, interpolation, nearest LOC, and nearby NEA with uncertainty selected on the other six development worlds. With score-tuned uncertainty, their mean scores are 130.58, 124.65, 122.26, and 147.03 respectively; mean 3D errors on predicted rows are 83.57, 65.00, 68.87, and 67.02 units. Coverage differs, particularly for carry-forward. For interpolation, an alternative empirical 68%-radial fit achieves 67.8% mean coverage at that level but only 80.1% at the nominal 95% level, with mean score 3.87. These are exploratory results, not proof of optimality or full uncertainty calibration. The nearby model uses uncertainty fitted from other-world LOC interpolation errors.

## Assignment Answer Candidate

Generate `solution/assignment_answer.txt` from `RR/out/assignment_public.txt` with:

```powershell
python .\solution\generate_assignment_answer.py
```

The generator fits the star-ID proximity prior from training catalogs 0001-0007 only, then applies COT-group LOC carry-forward with nearby NEA anchors (maximum time gap 3, 25% blend). It writes only supported rebel-time estimates, with six whitespace-separated columns and no header. The current file contains 24,682 rows for all 28 observed rebels (88.15% of their 28,000 possible rows). It does not read assignment truth. If the default output exists, choose another `--output` or explicitly pass `--overwrite`.

This is a candidate, not an officially scored or well-calibrated answer. Its fixed uncertainty is 0.5; on the previously explored worlds 0008-0010, only about 0.09% of predictions landed within the nominal 68% radial region. Those worlds were not a pristine blind test, and no truth file for the graded assignment is available here to calculate its official score. The full model and limitations are summarized in `solution/assignment_submission_notes.md`.

## 3D Model Comparison

Run `python -m rebel_decode.plotting --stars-only` to create `solution/plots/world_0001_stars.html`, an interactive 3D view of every star in world 0001's truth catalog. These coordinates are available for labeled-world analysis only, not for the assignment universe.

With the optional plotting dependencies installed, run `python -m rebel_decode.plotting` from the workspace root to create `solution/plots/world_0001.html`. Select one ship at a time using the dropdown to compare its truth path, public-only LOC/COT interpolation, and experimental NEA-adjusted variant. The time slider shows 100 steps at a time by default; select `All` for the full path. Toggle traces in the legend; truth star locations are hidden by default. Truth data is used only for display and labels after the predictions are generated. Disconnected COT components remain separate even when truth shows they share a ship.

`NEA anchors (LOC-derived)` marks the anchor locations used by the experimental model for the selected ship. The slider filters them by the target NEA event time, not the source observations' times. Each anchor is a median of source-ship LOC estimates associated with an NEA star label, not a known star coordinate; hover to inspect the target star, anchor star, ID gap, and heuristic weight.

Predictors in `rebel_decode.predictors` implement a common `predict(public_info, max_time)` interface. The original NEA region variant blends a provisional 25% estimate only at supported NEA event times; for a group without LOC it produces estimates only at those times. This choice is not calibrated and does not enforce nearest-star geometry. It remains an experiment; the separate nearby-NEA candidate configuration and its caveats are documented above. On world 0001, the original NEA variant changed or added 32 rebel-time estimates; at a fixed illustrative uncertainty of 0.5, both models scored 30.3251.

Run `python -m rebel_decode.plotting --compare-nearby` to create `solution/plots/world_0001_nearby_nea.html` with the nearby-anchor variant added. Its ID prior is fitted only on worlds 0002-0007, and world 0001 truth is used only for the displayed reference path. Original-model anchors are labeled separately; enable `Nearby NEA anchors (optional)` in the legend to see the new model's LOC-derived anchors and their source times.

Run the tests from the workspace root:

```powershell
python -m unittest discover -s solution/tests -v

Start-Process .\solution\plots\world_0001.html

Start-Process .\solution\plots\world_0001_nearby_nea.html
Start-Process .\solution\plots\world_0001_NearbyNEA_COTcarry.html


Start-Process .\solution\plots\world_0001_stars.html

```

The `make_dummy_answer` helper reads truth coordinates and is only for demonstrating the answer format. Do not use it to create predictions for the hidden assignment.