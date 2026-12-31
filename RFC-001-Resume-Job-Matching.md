# RFC-001: Explainable Resume-to-Job Matching Assistant

**Author:** Shaban Mazhar  |  **Status:** Draft  |  **Date:** 2026-12-31  |  **Scope:** 50,000 candidates, 5,000 active jobs

**Problem.** Employers and fresh graduates distrust black-box scores such as "64% Match" with no reason. This RFC specifies a matcher that is fast, explainable (every score shows matched and missing skills) and fair (no proxy features). Targets: p95 end-to-end latency under 150 ms per candidate, and every score reproducible from the data plus a `model_version`.

---

## 1. Two-Stage Architecture Flow

```
candidate profile -> normalize skills -> STAGE 1 recall (top-100 jobs, <25 ms)
                                      -> STAGE 2 re-rank + explain (<125 ms)
                                      -> JSON response (score, matched/missing, tip)
```

**Stage 1: fast recall (budget under 25 ms).** Build an in-memory inverted index `skill -> [job_id]` over the 5,000 jobs, with each posting weighted by IDF (rare skills such as `pytorch` count more than common ones such as `excel`). For a candidate we look up each normalized skill, add up the weights per job, and keep the top 100 jobs. The index is a sparse matrix, so one lookup is a single sparse dot product and takes a few milliseconds. For sparse fresh-grad profiles with only 0 to 2 skills we add a vector-search path: a small sentence-embedding model over `resume_text` and job text, with job vectors precomputed and searched by cosine similarity (flat index, 5,000 vectors takes about 2 ms). The two candidate lists are merged and capped at 100.

**Stage 2: explainable re-ranker (budget under 125 ms).** For only those 100 jobs we compute a 0 to 100 score as the sum of four capped components:

| Component | Max points | How it is computed |
|---|---|---|
| required_skills | 55 | 55 x (matched required / total required) |
| preferred_skills | 15 | 15 x (matched preferred / total preferred) |
| experience_fit | 15 | full points if `years_exp` >= job minimum, linearly less below it |
| semantic_fit | 15 | 15 x cosine similarity of resume text and job text |

`score = round(sum of the four components)`, then a **mandatory-skill cap** is applied: if a candidate is missing 50% or more of a job's required skills (`matched required / total required < 0.5`), the final score is capped at 40, and the response sets `score_cap_applied` to `"missing_50pct_required"`. Without this cap, strong resume-text similarity (semantic_fit, up to 15 points) plus preferred skills and experience could lift a weak candidate to a high score and mislead recruiters. The cap is applied last, so no combination of the other components can override it. The same pass produces `matched_required`, `missing_required` and an `upskilling_tip` for the top missing skill. Weights start hand-set; later they are tuned on `shortlisted` labels (logistic regression) so they stay inspectable, and the score is calibrated on the validation month (Platt or isotonic scaling) so that, for example, scores near 80 really do correspond to about an 80% historical shortlist rate. All features are precomputed or O(skills), so 100 jobs fit well inside 125 ms.

---

## 2. Canonical Skill Taxonomy Design

Every skill string is normalized to one canonical id before it touches the index. Steps: lowercase and trim spaces, normalize punctuation (keep `c++`, `c#`, `.net` as special cases), strip version suffixes (`vue3` -> `vue`), look up the alias table, then fuzzy-match (edit distance 1, only for words longer than 4 characters). Anything unmatched goes to an `unknown_skills` log for weekly review instead of being silently dropped.

| Raw text seen in resumes | Canonical id |
|---|---|
| Vue3, Vue.js, vuejs | `vue` |
| scikit-learn, sklearn, Scikit Learn | `scikit-learn` |
| Postgres, PostgreSQL, postgres sql | `postgresql` |
| Node.js, NodeJS, node js | `nodejs` |
| JS, Javascript, ECMAScript | `javascript` |
| ML, machine-learning, Machine Learning | `machine-learning` |
| TF, TensorFlow, keras | `tensorflow` |
| Py, Python3, python 3.x | `python` |
| MS Excel, Microsoft Excel, spreadsheets | `excel` |
| React, ReactJS, React.js | `react` |
| GitHub, git hub | `git` |
| NLP, natural language processing | `nlp` |

**Mandatory vs nice-to-have.** Each job stores two lists, `required_skills` and `preferred_skills`, parsed from the posting (a skill under "must have" or "requirements" is required; "plus", "bonus" or "nice to have" is preferred). If a posting does not separate them, the first 3 skills are treated as required and the rest as preferred, and the job is flagged `low_confidence`. Required skills carry 55 points and preferred 15, so a missing required skill hurts the score far more than a missing bonus skill.

---

## 3. Explainable API JSON Contract (Week 3 FastAPI)

`GET /v1/candidates/{candidate_id}/matches?top_k=10`

```json
{
  "candidate_id": "C0042",
  "model_version": "matcher-v0.1.0+taxonomy-2026-01",
  "fallback_used": null,
  "latency_ms": 96,
  "matches": [
    {
      "job_id": "J017",
      "title": "Python Developer",
      "score": 74,
      "score_cap_applied": null,
      "matched_required": ["python", "sql", "git"],
      "missing_required": ["docker"],
      "matched_preferred": ["fastapi"],
      "missing_preferred": ["pytorch"],
      "score_breakdown": {
        "required_skills": 41.3,
        "preferred_skills": 7.5,
        "experience_fit": 15.0,
        "semantic_fit": 10.5
      },
      "upskilling_tip": "Learn Docker basics (build and run one container). It is the only required skill you are missing for this job."
    }
  ]
}
```

Rules: `score` equals the rounded sum of `score_breakdown`, except when `score_cap_applied` is set (a candidate missing 50% or more of the required skills), in which case `score` is the capped value (40) and the uncapped breakdown is still shown so the reason is visible; lists contain canonical ids only; `fallback_used` is `null` normally or a string such as `"tfidf"` (see section 4); the same input and `model_version` always return the same output.

---

## 4. Anti-Leakage Split, Fairness, SLO and Fallback Policy

**Latency SLO.** p95 end-to-end under 150 ms per candidate (Stage 1 under 25 ms plus Stage 2 under 125 ms), measured per request and reported as `latency_ms`. If a request exceeds 150 ms we log it and alert when more than 5% of requests breach the target over 10 minutes.

**Chronological split, not random.** Applications span 2026-01-01 to 2026-06-30. We train on Jan to Apr, validate on May, and test on Jun. A random split would put an application from June in training and one from February in testing, so the model would "see the future": it learns each job's later popularity and the same candidate's later behaviour, and the test score looks better than real deployment, where we only ever predict forward in time. Features such as job popularity are computed from the training window only, and the final test month is touched once.

**Protected attributes and proxies excluded from scoring.** Gender, age, name, photo, marital status, university name, and city or area (city is allowed only as an explicit location filter a candidate opts into, never as a score input), plus proxies such as email domain, school name or phone prefix. Fresh graduates are not penalized: experience carries only 15 points, and junior jobs set a low `min_years_exp`. In Week 4 we check shortlist rate and average score across slices (city, fresh grad vs experienced) and flag gaps larger than an agreed threshold.

**Fallback if the embedding model fails to load.** The model loads at startup with a timeout. On failure the service stays up, never returns HTTP 500, and switches to a TF-IDF cosine similarity (scikit-learn, CPU only) for `semantic_fit` and for Stage 1 vector search. The response then sets `"fallback_used": "tfidf"` and the model version gets a `+tfidf` suffix, so the behaviour is visible and logged. If even TF-IDF is unavailable, `semantic_fit` is set to 0 and its 15 points are redistributed proportionally across the other components, so scores stay on a 0 to 100 scale. A `/health` endpoint reports which mode is active.

**Deterministic rule fallback when ML weights or LLMs fail.** The system degrades in fixed steps, never to an error page: (1) if the tuned weights file fails to load, use the hand-set weights from section 1 (55/15/15/15); (2) if the embedding model fails, use TF-IDF as above; (3) if everything learned is unavailable, run the pure rule-based scorer: `score = 100 x (0.75 x required coverage + 0.25 x preferred coverage)`, with the same 50% mandatory-skill cap. This rule path uses no model, no randomness and no network, so it is fully deterministic and its output is still explainable. No LLM is ever in the scoring path; an LLM (if used at all) only rewrites `upskilling_tip` text, and if it fails the tip falls back to a fixed template such as "Learn {skill} to cover this required skill."
