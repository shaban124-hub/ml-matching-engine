# ML Matching Engine

Candidate to job matching project. Week 1: a reproducible synthetic data generator
(300 candidates, 60 jobs, 1,200 application outcomes over 6 months, with messy casing, skill aliases and sparse fresh-grad profiles) with a test that proves determinism.
Runs on a normal laptop CPU. No paid API keys. No secrets.

## Setup (3 steps, using uv)

1. Create the virtual environment and install packages:
   ```
   uv venv
   .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
   uv pip install -r requirements.txt
   ```
2. Generate the data (seed 42):
   ```
   python src/matching_engine/data_gen.py
   ```
3. Run the tests:
   ```
   pytest
   ```

(pip works too: `pip install -r requirements.txt`.)

## Layout

- `src/matching_engine/data_gen.py` seeded synthetic data (Week 1)
- `src/matching_engine/taxonomy/` skill normalizer (Week 2)
- `src/matching_engine/ranking/` hybrid matcher (Week 3)
- `src/matching_engine/api/` FastAPI routes (Week 3)
- `src/matching_engine/safety/` fairness and prompt guardrails (Week 4)
- `tests/test_data_gen.py` proves two runs with seed=42 are equal
- `data/synthetic/` generated JSONL files

## Reproducibility

`generate_dataset(seed=42)` uses a local `random.Random(seed)` and a fixed base date,
so two runs, on any machine, produce byte-identical files.
