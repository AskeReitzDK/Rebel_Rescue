# Rebel Decode

An installable Python package for reading Rebel Rescue logs and scoring answer files. The original examples and data remain under `../RR/`; package code lives in `src/`.

## Install

From the workspace root with the project venv active:

```powershell
python -m pip install -e solution
```

For the reference plotting notebooks, install the optional extra:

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

## Project Layout

- `src/rebel_decode/`: public API, data models, line parsers, file readers, scoring, and notebook diagnostics.
- `tests/`: focused package tests using Python's built-in `unittest`.
- `notebooks/`: human-readable audit and analysis notebooks, plus the supplied exploratory notebook copies under `reference/`.

Run the tests from the workspace root:

```powershell
python -m unittest discover -s solution/tests -v
```

The `make_dummy_answer` helper reads truth coordinates and is only for demonstrating the answer format. Do not use it to create predictions for the hidden assignment.