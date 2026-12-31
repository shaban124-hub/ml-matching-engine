import hashlib
from datetime import datetime

from matching_engine.data_gen import (
    BASE_TIME, N_CANDIDATES, N_JOBS, N_OUTCOMES, generate_dataset, write_jsonl,
)


def _ts(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ")


def test_same_seed_gives_identical_data():
    run1 = generate_dataset(seed=42)
    run2 = generate_dataset(seed=42)
    assert run1 == run2


def test_different_seed_gives_different_data():
    assert generate_dataset(seed=42) != generate_dataset(seed=7)


def test_sizes_match_spec():
    data = generate_dataset(seed=42)
    assert len(data["candidates"]) == N_CANDIDATES == 300
    assert len(data["jobs"]) == N_JOBS == 60
    assert len(data["outcomes"]) == N_OUTCOMES == 1200


def test_schemas_match_spec_exactly():
    data = generate_dataset(seed=42)
    assert set(data["candidates"][0]) == {
        "candidate_id", "city", "years_exp", "raw_skills", "resume_text"}
    assert set(data["jobs"][0]) == {
        "job_id", "title", "required_skills", "preferred_skills", "created_at"}
    assert set(data["outcomes"][0]) == {
        "candidate_id", "job_id", "applied_at", "shortlisted"}


def test_shortlisted_is_0_or_1():
    outcomes = generate_dataset(seed=42)["outcomes"]
    assert {o["shortlisted"] for o in outcomes} <= {0, 1}
    assert 0 < sum(o["shortlisted"] for o in outcomes) < len(outcomes)


def test_outcomes_reference_real_ids():
    data = generate_dataset(seed=42)
    cids = {c["candidate_id"] for c in data["candidates"]}
    jids = {j["job_id"] for j in data["jobs"]}
    assert all(o["candidate_id"] in cids and o["job_id"] in jids for o in data["outcomes"])


def test_timestamps_span_about_six_months():
    outcomes = generate_dataset(seed=42)["outcomes"]
    times = [_ts(o["applied_at"]) for o in outcomes]
    assert min(times) >= BASE_TIME
    span_days = (max(times) - min(times)).days
    assert 150 <= span_days <= 200


def test_messiness_present():
    cands = generate_dataset(seed=42)["candidates"]
    jobs = generate_dataset(seed=42)["jobs"]
    all_skill_text = " ".join(c["raw_skills"] for c in cands)
    assert "Python" in all_skill_text and "python" in all_skill_text      # mixed casing
    assert "python " in all_skill_text                                    # trailing space
    assert "Node.js" in all_skill_text and "NodeJS" in all_skill_text     # aliases
    sparse = [c for c in cands if c["years_exp"] == 0]
    assert len(sparse) > 30                                               # fresh grads
    assert any(c["resume_text"] == "" for c in sparse)                    # empty resume
    assert any(c["raw_skills"] == "" for c in sparse)                     # no skills
    assert all(j["required_skills"] for j in jobs)


def test_written_files_are_byte_identical(tmp_path):
    def digest(folder):
        write_jsonl(generate_dataset(seed=42), folder)
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(folder.glob("*.jsonl"))}

    a, b = tmp_path / "a", tmp_path / "b"
    assert digest(a) == digest(b)
