# Solution Workspace

This folder is the workspace for our own implementation and generated deliverables.

- Treat `../python/` as supplied sample/reference material. Do not execute or modify those files.
- Treat `../out/` as read-only input data.
- Put original parsing, analysis, and solution code here.
- Keep reasoning, experiment notes, and interpretation in `../reflection/`.
- Write the final answer in the format described in the project README and keep it here.

## Presentation

The current editable slide source is the saved `Rebel_Rescue_presentation_updated_7.odp`. Build a separate next version from the workspace root with:

```powershell
python .\RR-work\solution\build_updated_deck.py
```

The builder uses LibreOffice's bundled Python and UNO API to preserve native ODP slides, shapes, and speaker notes. It reads version 7 read-only, preserves its edits and deletions, adds the score-sum table slide, and writes the next unused numbered ODP without overwriting existing decks. Regenerate the score-summary slide assets with `python .\solution\build_slide_visuals.py` if needed.