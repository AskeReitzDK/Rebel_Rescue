# Solution Workspace

This folder is the workspace for our own implementation and generated deliverables.

- Treat `../python/` as supplied sample/reference material. Do not execute or modify those files.
- Treat `../out/` as read-only input data.
- Put original parsing, analysis, and solution code here.
- Keep reasoning, experiment notes, and interpretation in `../reflection/`.
- Write the final answer in the format described in the project README and keep it here.

## Presentation

The editable slide source is `Rebel_Rescue_presentation.odp`. Build a separate updated ODP from the workspace root with:

```powershell
python .\RR-work\solution\build_updated_deck.py
```

The builder uses LibreOffice's bundled Python and UNO API to preserve native ODP slides, shapes, and speaker notes. It writes `Rebel_Rescue_presentation_updated.odp` without changing the source. If that output already exists, it writes the next available numbered version, such as `Rebel_Rescue_presentation_updated_2.odp`, rather than overwriting either deck.