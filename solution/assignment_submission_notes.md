# Assignment Submission Notes

`assignment_answer.txt` is generated from `RR/out/assignment_public.txt` using the public-message parser and `CotLocNearbyNea` predictor.

- The star-ID proximity prior uses training star catalogs from worlds 0001-0007 only.
- The predictor uses COT-group LOC carry-forward, nearby NEA anchors within 3 time units, and a 25% NEA blend.
- The file contains rows where the public-only model has an estimate; unsupported rebel-times are omitted as permitted by the assignment.
- Uncertainty is fixed at 0.5, matching the frozen evaluation configuration. It is severely overconfident: only about 0.09% of predictions landed within the nominal 68% radial region on the previously explored worlds 0008-0010.
- No truth data for the graded assignment is available here, so its official score cannot be calculated locally. Do not treat the exploratory evaluation worlds as a pristine blind test.

Regenerate the file from the workspace root with:

```powershell
python .\solution\generate_assignment_answer.py
```