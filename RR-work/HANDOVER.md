# Rebel Rescue: handover for the next AI agent

Snapshot: 14 December 2026. This is a working-state summary, not a claim that
the assignment has been solved. Read the linked sources before making changes:
the repository and notebooks may have changed since this handover was written.

## User's immediate context

The user is preparing for a Data Science interview at FE. The invitation asks
them to present insights and discuss their reasoning and approach to the
provided case; a complete solution is not expected. No electronic devices are
allowed at the interview, so anything used there must be physically printed.
Code may be printed and brought along.

The user asked for an **editable PowerPoint in Danish**, structured as a
step-by-step account of their reflections: what question was considered, what
was learned, and how that affected the next step. They specifically wanted
separate slides about the 100-unit movement finding and the fact that a rebel
stays on the same ship. Distinguish rules given by the assignment from
discoveries supported by experiments and from untested hypotheses.

### Presentations already created

- **Current step-by-step version:**
  [Rebel_Rescue_refleksioner_trin_for_trin.pptx](solution/Rebel_Rescue_refleksioner_trin_for_trin.pptx)
  — 15 Danish slides with speaker notes, intended to be print-friendly.
- **Earlier draft:**
  [Rebel_Rescue_praesentation_udkast.pptx](solution/Rebel_Rescue_praesentation_udkast.pptx)
  — 12 Danish slides with speaker notes.
- Both were opened and rendered successfully in PowerPoint when created.
  The newer version was checked for text overflow and visually reviewed.
- The decks reflect the project state when they were created, **11 December**.
  Later NEA experiments and score analyses are not fully represented. Do not
  describe the deck as a complete account of subsequent work without updating it.
- The generator scripts are in the session workspace, not the repository:
  `C:\Users\jamie\.copilot\session-state\ead82188-7685-4757-873a-db9a6eaee9f7\files\build_reflections.js`
  and `build_presentation.js`. Their session-local `node_modules` contained
  PptxGenJS when the decks were generated. Check availability before relying
  on these paths; session files may not be permanent. The `.pptx` files are
  editable even if the scripts are unavailable. Do not overwrite an existing
  presentation without preserving the user's changes.

## Case and working boundaries

Read [the assignment](../RR/README.md) first. The objective is to estimate
each rebel's `(x, y, z, uncertainty)` for times 1–1000 using only the public
messages in the assignment world. Omitted rows are allowed. There are ten
previous worlds with public messages and truth logs for development and
evaluation.

Three message types:

- **LOC:** a noisy position.
- **COT:** the name of a co-traveller on the same ship.
- **NEA:** the name of the nearest star, not that star's coordinates.

The assignment explicitly states that a rebel does not leave or change ships.
Shipmates share a position at each time. This is a **given**, not a discovered
movement rule. The complete public message history is available, so using a
later public message to reconstruct an earlier position is valid **offline
reconstruction**, not a real-time forecast.

Follow the existing workspace boundary described in
[RR-work/solution/README.md](solution/README.md) and
[the reflections](reflection/reflections.txt):

- Treat `RR/out/` as read-only source data and `RR/python/` as supplied
  reference material; do not modify or execute the supplied reference files.
- Original implementation and notebooks are in [`solution/`](../solution/).
- Reasoning and experiment notes belong in [`RR-work/reflection/`](reflection/).
- Do not use truth coordinates, truth ship assignments, or a target world's
  truth star catalog when predicting that world's hidden positions. Truth is
  available for analysis, model development, and scoring where appropriate.
- The worktree contains many pre-existing modified and untracked files. Inspect
  `git status --short` and preserve user work; do not reset or clean it.

## Current files and implementation

Start with [solution/README.md](../solution/README.md) and the detailed
[reflections](reflection/reflections.txt); they are more current than the
presentations.

- [`solution/src/rebel_decode/`](../solution/src/rebel_decode/): parsers,
  readers, data models, scoring, and `movement.py`.
- [`diagnostics/validation.py`](../solution/src/rebel_decode/diagnostics/validation.py):
  whole-world LOC and COT baseline evaluation.
- [`diagnostics/nea_smoother.py`](../solution/src/rebel_decode/diagnostics/nea_smoother.py):
  experimental public-data NEA region construction and development comparisons.
- [`predictors.py`](../solution/src/rebel_decode/predictors.py): common
  prediction interface and experimental interpolation/NEA predictors.
- [`diagnostics/score_analysis.py`](../solution/src/rebel_decode/diagnostics/score_analysis.py):
  score attribution and smoother/uncertainty comparisons.
- [`plotting.py`](../solution/src/rebel_decode/plotting.py): interactive 3D
  views; see the README for trace and slider interpretation.
- [`whole_world_validation.ipynb`](../solution/notebooks/whole_world_validation.ipynb),
  [`data_audit.ipynb`](../solution/notebooks/data_audit.ipynb), and
  [`pattern_analysis.ipynb`](../solution/notebooks/pattern_analysis.ipynb):
  analysis and saved results.
- [`solution/plots/`](../solution/plots/) currently contains interactive
  `world_0001.html`, `world_0001_stars.html`, and
  `world_0001_nearby_nea.html`. The user shared these browser pages. Truth
  data in these figures is for labeled-world visualization and evaluation,
  not hidden-world prediction.
- [`solution/tests/test_package.py`](../solution/tests/test_package.py):
  existing automated tests.

The two notebook attachments shared with the last user request were read-only
snapshots: one contained only the whole-world-validation title and brief
description; the other contained `[]`. They are not complete notebook results.
Use the actual workspace notebook instead; do not edit the attachment snapshots.

## Findings and caveats to carry forward

1. **Fixed membership and COT:** Because membership is fixed, COT edges are
   persistent same-ship constraints; connected components can share LOC
   evidence. In the assignment stream, 28 observed names form connected
   groups of 6, 6, 5 and 5, plus six unlinked names. Separate components may
   still share a ship; 28 observed names need not be all passengers. In the
   labeled data, 44 of 48 complete ship passenger lists were recovered as
   COT components; that is not a guarantee for the unknown world.
2. **LOC noise:** Across 5,840 labeled LOC messages, coordinate residual
   standard deviations were approximately 5 units per axis; median 3D error
   was approximately 7.4–7.8 units per world. These are exploratory
   measurements from all ten labeled worlds.
3. **Movement:** In the labeled worlds, 47,942 transitions with a known
   subsequent arrival matched a step toward that arrival of length
   `min(100, remaining distance)`. The destination was identified from
   future truth; the unknown world does not provide it. Ships may turn at
   destinations and sometimes pause, so a gap between LOC observations need
   not be a straight line. See
   [movement_rule.txt](solution/movement_rule.txt).
4. **NEA and star IDs:** Star IDs do not map to the same coordinates across
   worlds. Within a world, nearby numerical IDs were often physically close in
   labeled catalogs, but not invariably. NEA is regional evidence, not an
   exact position. New nearby-anchor models are heuristic experiments, not
   validated assignment solutions or calibrated posterior distributions.
5. **Leak rates:** Exploratory four-bin profiles indicate COT rates decrease
   with x, LOC with y, and NEA with z. A candidate is a rebel-specific
   baseline times `1 - coordinate/1000`; this is **not** an established
   analytical law. No consistent monotone time-bin trend was observed, but
   that does not prove independence from time. Test time and position
   jointly on appropriate exposures and independent worlds.
6. **Baseline:** For development worlds 0001–0007, the original same-data
   uncertainty selection gave COT-group interpolation mean coverage 89.0%
   and mean score 131.96 per world, versus 37.4% and 32.28 for individual
   interpolation. These are development results; coverage and score alone
   do not establish trajectory accuracy.
7. **Score versus uncertainty:** The score sums nonnegative 3D Gaussian
   densities, multiplied by 1000 and divided by the number of truth rebels;
   omitted rows contribute zero. A few nearly exact hits can dominate.
   Score-selected uncertainty 0.5 for group interpolation is very poorly
   calibrated: approximately 0.05% of predicted rows fell inside the nominal
   68% 3D radius in development. Mean 3D error was about 65 and RMSE 136.2.
   The scoring distribution does not prove that actual errors are Gaussian.

### More recent exploratory NEA work

The newer `CotLocNearbyNea` approach combines group LOC and nearby-time
LOC/NEA anchors, uses a star-ID proximity prior fitted on the other six
development worlds, and blends NEA into LOC estimates with a heuristic 25%
weight. It does not enforce movement or nearest-star geometry and does not
provide calibrated uncertainty. At fixed uncertainty 0.5, the seven-world
development mean score was about 160.64 versus 131.96 for LOC/COT interpolation,
but much of the gain came from a few ship-time events in worlds 0004 and 0005.
On the same baseline-covered rows, mean per-world position errors were 64.88
versus 65.00 units. Do not present the score difference as a robust, general
improvement; anchors are correlated and settings were explored on the
development data. Read the current README and reflections for details.

## Validation protocol: important discrepancy

The notebook and parts of `solution/README.md` say worlds 0008–0010 are
reserved and refer to them as blind. However,
[reflections.txt](reflection/reflections.txt) explicitly records prior
exploration of **all ten worlds** and reports earlier 0008–0010 baseline
scores. Consequently, those worlds are **not a fresh, untouched blind
holdout**, even if later experiments deliberately avoid them. A whole-world
split still avoids row-level trajectory leakage, but does not undo prior
exposure. Do not make blind-test or unbiased final-performance claims from
those worlds. Avoid further use of 0008–0010 for development, and seek
independent worlds for a genuinely fresh evaluation if available. Resolve
documentation wording only as part of a relevant requested task.

## Useful commands

Run from the repository root in PowerShell, with the appropriate project
environment active and dependencies already installed. These commands are
documented in the project; they were **not rerun for this handover**.

```powershell
python -m unittest discover -s solution/tests -v
python -m rebel_decode.diagnostics.nea_smoother --compare-nearby
python -m rebel_decode.diagnostics.score_analysis --world 0004 --world 0005
python -m rebel_decode.diagnostics.score_analysis --smoothers
python -m rebel_decode.plotting --stars-only
python -m rebel_decode.plotting --compare-nearby
```

Plotting uses optional dependencies and generates or updates files under
`solution/plots/`; check existing files and user changes before regenerating.
Use `make_dummy_answer` only as a format example: it reads truth and must not
be used to produce predictions for the hidden assignment.

## Suggested continuation

Wait for the user's next concrete objective. If they want to improve the
presentation, first decide with them which newer analyses are worth including;
keep the Danish step-by-step story, individual discovery slides, print
readability, speaker notes, and honest qualifiers. If they want more modeling,
compare one change at a time against the established public-only baselines,
report score, prediction coverage, paired position errors, and calibration,
and keep experimental NEA findings separate from validated claims.
