"""Seeded synthetic data generator (Week 1).

Produces 300 candidates, 60 job postings and 1,200 application outcomes,
with timestamps spread over 6 months and realistic messiness:
  - mixed casing and stray whitespace ("Python", "python ")
  - aliases ("Node.js" vs "NodeJS")
  - sparse / fresh-grad profiles (few skills, short or empty resume text)

Same seed => byte-identical output on every run and every machine.
Uses only the standard library and a local random.Random instance
(no global state, no wall-clock time, no network, no API keys).
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

N_CANDIDATES = 300
N_JOBS = 60
N_OUTCOMES = 1200

# Fixed start date so timestamps never depend on "now". Window = 6 months.
BASE_TIME = datetime(2026, 1, 1, 0, 0, 0)
WINDOW_DAYS = 182

CITIES = ["Lahore", "Karachi", "Islamabad", "Rawalpindi", "Peshawar",
          "Abbottabad", "Faisalabad", "Multan", "Sialkot", "Quetta"]

# canonical skill -> messy aliases seen in real resumes
SKILL_ALIASES = {
    "python": ["Python", "python", "python ", "PYTHON", "Python3", "py"],
    "sql": ["SQL", "sql", "MySQL", "PostgreSQL", "Postgres", " sql"],
    "javascript": ["JavaScript", "javascript", "JS", "js ", "Javascript"],
    "node.js": ["Node.js", "NodeJS", "node js", "nodejs", "Node"],
    "react": ["React", "ReactJS", "React.js", "react "],
    "machine learning": ["Machine Learning", "machine learning", "ML", "ml ", "machine-learning"],
    "deep learning": ["Deep Learning", "deep learning", "DL", "neural nets"],
    "pandas": ["pandas", "Pandas", "pd", "dataframes"],
    "numpy": ["NumPy", "numpy", "np"],
    "scikit-learn": ["scikit-learn", "sklearn", "Scikit Learn", "SkLearn"],
    "pytorch": ["PyTorch", "pytorch", "torch"],
    "tensorflow": ["TensorFlow", "tensorflow", "TF", "keras"],
    "fastapi": ["FastAPI", "fastapi", "Fast API"],
    "docker": ["Docker", "docker", "containers"],
    "git": ["Git", "git", "GitHub", "github "],
    "nlp": ["NLP", "nlp", "natural language processing", "text mining"],
    "data visualization": ["Data Visualization", "matplotlib", "seaborn", "Power BI", "dataviz"],
    "statistics": ["Statistics", "statistics", "stats", "statistical analysis"],
    "excel": ["Excel", "excel", "MS Excel", "Microsoft Excel"],
}
SKILLS = sorted(SKILL_ALIASES)

TITLES = ["Data Analyst", "ML Engineer", "Junior Data Scientist", "AI Engineer",
          "Python Developer", "NLP Engineer", "BI Analyst", "Backend Engineer",
          "Full Stack Developer", "Data Engineer"]


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _random_time(rng: random.Random, start_day: int = 0, end_day: int = WINDOW_DAYS) -> datetime:
    seconds = rng.randint(start_day * 86400, end_day * 86400 - 1)
    return BASE_TIME + timedelta(seconds=seconds)


def _make_candidates(rng: random.Random) -> tuple[list[dict], dict[str, set[str]]]:
    rows: list[dict] = []
    canonical: dict[str, set[str]] = {}  # hidden ground truth, not written to disk
    for i in range(N_CANDIDATES):
        cid = f"C{i + 1:04d}"
        profile = rng.choices(["fresh_grad", "junior", "experienced"], weights=[30, 40, 30])[0]
        if profile == "fresh_grad":
            years, k = 0, rng.randint(0, 3)          # sparse
        elif profile == "junior":
            years, k = rng.randint(1, 3), rng.randint(2, 5)
        else:
            years, k = rng.randint(4, 12), rng.randint(4, 9)
        skills = rng.sample(SKILLS, k=k)
        raw = [rng.choice(SKILL_ALIASES[s]) for s in skills]
        raw_skills = rng.choice([", ", "; ", " | ", ","]).join(raw)
        city = rng.choice(CITIES)

        if profile == "fresh_grad":
            resume_text = rng.choice([
                "",
                "Recent graduate seeking first role.",
                f"Fresh graduate from {city}. Eager to learn.",
            ])
        else:
            resume_text = (
                f"{years} years of experience based in {city}. "
                f"Worked with {', '.join(raw[:3])}. Interested in applied AI and data roles."
            )
        rows.append({
            "candidate_id": cid,
            "city": city,
            "years_exp": years,
            "raw_skills": raw_skills,
            "resume_text": resume_text,
        })
        canonical[cid] = set(skills)
    return rows, canonical


def _make_jobs(rng: random.Random) -> tuple[list[dict], dict[str, set[str]]]:
    rows: list[dict] = []
    required_map: dict[str, set[str]] = {}
    for i in range(N_JOBS):
        jid = f"J{i + 1:03d}"
        picked = rng.sample(SKILLS, k=rng.randint(4, 8))
        n_req = rng.randint(2, 4)
        required, preferred = picked[:n_req], picked[n_req:]
        rows.append({
            "job_id": jid,
            "title": rng.choice(TITLES),
            # job posts also use messy aliases
            "required_skills": ", ".join(rng.choice(SKILL_ALIASES[s]) for s in required),
            "preferred_skills": ", ".join(rng.choice(SKILL_ALIASES[s]) for s in preferred),
            "created_at": _iso(_random_time(rng, 0, WINDOW_DAYS - 14)),
        })
        required_map[jid] = set(required)
    return rows, required_map


def _make_outcomes(rng: random.Random, candidates: list[dict], jobs: list[dict],
                   cand_skills: dict[str, set[str]], job_required: dict[str, set[str]]) -> list[dict]:
    job_created = {j["job_id"]: j["created_at"] for j in jobs}
    rows = []
    for _ in range(N_OUTCOMES):
        c = rng.choice(candidates)
        j = rng.choice(jobs)
        created = datetime.strptime(job_created[j["job_id"]], "%Y-%m-%dT%H:%M:%SZ")
        applied = created + timedelta(seconds=rng.randint(0, 14 * 86400))
        # shortlist chance rises with required-skill overlap (a learnable signal)
        req = job_required[j["job_id"]]
        overlap = len(cand_skills[c["candidate_id"]] & req) / max(len(req), 1)
        p = 0.05 + 0.6 * overlap
        rows.append({
            "candidate_id": c["candidate_id"],
            "job_id": j["job_id"],
            "applied_at": _iso(applied),
            "shortlisted": 1 if rng.random() < p else 0,
        })
    rows.sort(key=lambda r: (r["applied_at"], r["candidate_id"], r["job_id"]))
    return rows


def generate_dataset(seed: int = 42) -> dict:
    """Return {'candidates': [...], 'jobs': [...], 'outcomes': [...]}.

    Pure function of `seed`: calling it twice with the same seed returns equal data.
    """
    rng = random.Random(seed)
    candidates, cand_skills = _make_candidates(rng)
    jobs, job_required = _make_jobs(rng)
    outcomes = _make_outcomes(rng, candidates, jobs, cand_skills, job_required)
    return {"candidates": candidates, "jobs": jobs, "outcomes": outcomes}


def write_jsonl(dataset: dict, out_dir: str | Path) -> list[Path]:
    """Write one JSONL file per table with stable key order and newlines."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, rows in dataset.items():
        p = out / f"{name}.jsonl"
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        paths.append(p)
    return paths


def main(seed: int = 42, out_dir: str = "data/synthetic") -> None:
    for p in write_jsonl(generate_dataset(seed), out_dir):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
