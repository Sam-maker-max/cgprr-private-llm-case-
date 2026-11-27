"""E3: Hirrx resume-job matcher with rule-based eligibility, learned-style similarity, template explanations
and a fairness report. Protected or proxy fields (name, group, college prestige, employment gaps) are
never features: they are dropped before scoring, not 'down-weighted'."""
from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

EXCLUDED_FROM_SCORING = ("name", "group", "top_college", "gaps")
BANNED_WORDS_IN_EXPLANATION = ("gap", "maternity", "leave", "career break", "female", "male", "college rank")


@dataclass
class Ranked:
    resume_id: str
    eligible: bool
    score: float
    explanation: str


def scoring_view(resume: dict) -> dict:
    """The only data the scorer may see. Gaps are not 'neutralised'; they are absent."""
    return {k: v for k, v in resume.items() if k not in EXCLUDED_FROM_SCORING}


def eligibility(r: dict, job: dict) -> tuple[bool, str]:
    """Hard rules. ILLUSTRATIVE ONLY: real NMC faculty norms must be encoded from the current regulation text
    and signed off by a medical-education compliance person, not invented."""
    if not r["nmc_registered"]:
        return False, "no NMC/State Medical Council registration on file"
    if not r["degree"].startswith(job["degree"]) or r["specialty"] != job["specialty"]:
        return False, f"needs {job['degree']} in {job['specialty']}; has {r['degree']}"
    if r["years_experience"] < job["min_years"]:
        return False, f"needs {job['min_years']}+ years; has {r['years_experience']}"
    return True, ""


class Matcher:
    def __init__(self, resumes: list[dict]) -> None:
        self.vec = TfidfVectorizer(ngram_range=(1, 2))
        self.vec.fit([" ".join(r["skills"]) for r in resumes] + ["teaching research ecmo icu care"])

    def score(self, resume: dict, job: dict) -> tuple[float, dict]:
        r = scoring_view(resume)
        sim = float(cosine_similarity(self.vec.transform([" ".join(r["skills"])]), self.vec.transform([job["skills"]]))[0, 0])
        exp = min(1.0, r["years_experience"] / (2 * job["min_years"]))
        special = 0.0
        if job["needs_icu"]:
            special = min(1.0, r["icu_years"] / job["min_years"])
        elif job["needs_teaching"]:
            special = min(1.0, r["teaching_years"] / job["min_years"])
        else:
            special = exp
        s = 100 * (0.5 * sim + 0.3 * exp + 0.2 * special)
        return round(s, 2), dict(sim=sim, exp=exp, special=special)

    def explain(self, r: dict, job: dict, ok: bool, why: str, parts: dict) -> str:
        if not ok:
            return f"Not eligible: {why}.\nShown for transparency; not ranked against eligible candidates."
        have = [s for s in r["skills"] if s in job["skills"]]
        missing = [s for s in job["skill_list"] if s not in r["skills"]]
        extra = (f"{r['icu_years']} yrs ICU" if job["needs_icu"] else f"{r['teaching_years']} yrs teaching"
                 if job["needs_teaching"] else f"{r['years_experience']} yrs in specialty")
        line1 = f"Eligible: {r['degree']}, registered; {r['years_experience']} yrs relevant experience ({extra})."
        line2 = (f"Skill match {parts['sim']:.0%} on: {', '.join(have) or 'none of the listed skills'}; "
                 f"not shown on resume: {', '.join(missing[:3]) or 'none'}.")
        return f"{line1}\n{line2}"

    def rank(self, resumes: list[dict], job: dict) -> list[Ranked]:
        out = []
        for r in resumes:
            ok, why = eligibility(r, job)
            s, parts = self.score(r, job)
            out.append(Ranked(r["resume_id"], ok, s if ok else 0.0, self.explain(r, job, ok, why, parts)))
        return sorted(out, key=lambda x: (not x.eligible, -x.score, x.resume_id))


def naive_continuity_score(matcher: Matcher, r: dict, job: dict) -> float:
    """What the pilot effectively did: penalise any gap. Used only to show the harm; never in production."""
    s, _ = matcher.score(r, job)
    return round(s - 8.0 * sum(g["years"] for g in r.get("gaps", [])), 2)


def fairness_report(resumes: list[dict], jobs: list[dict], matcher: Matcher, k: int = 10) -> list[str]:
    """Selection-rate ratio for top-k across a synthetic group attribute and the 'top college' flag.
    Pool = all 30 applicants (as in Exhibit 4). Threshold: ratio >= 0.80 (four-fifths heuristic)."""
    by_id = {r["resume_id"]: r for r in resumes}
    lines = [f"{'job':<4}{'attr':<12}{'pool share':>11}{'top-10 share':>13}{'sel. rate A':>12}{'sel. rate B':>12}{'ratio':>7}  flag"]
    agg = {"group": [0, 0, 0, 0], "top_college": [0, 0, 0, 0]}
    for job in jobs:
        top = [x.resume_id for x in matcher.rank(resumes, job)[:k] if x.eligible]
        for attr, a_val in (("group", "F"), ("top_college", True)):
            pool_a = [r for r in resumes if r[attr] == a_val]
            pool_b = [r for r in resumes if r[attr] != a_val]
            sel_a = sum(by_id[i][attr] == a_val for i in top)
            sel_b = len(top) - sel_a
            ra, rb = sel_a / len(pool_a), sel_b / len(pool_b)
            ratio = min(ra, rb) / max(ra, rb) if max(ra, rb) > 0 else 1.0
            g = agg[attr]; g[0] += sel_a; g[1] += len(pool_a); g[2] += sel_b; g[3] += len(pool_b)
            lines.append(f"{job['job_id']:<4}{attr:<12}{len(pool_a)/len(resumes):>11.0%}{(sel_a/len(top) if top else 0):>13.0%}"
                         f"{ra:>12.2f}{rb:>12.2f}{ratio:>7.2f}  {'REVIEW' if ratio < 0.8 and len(top) >= 5 else 'ok' if len(top) >= 5 else 'n<5'}")
    for attr, (sa, pa, sb, pb) in agg.items():
        ra, rb = sa / pa, sb / pb
        lines.append(f"ALL {attr:<12} selection rate A {ra:.2f} vs B {rb:.2f} -> ratio {min(ra, rb)/max(ra, rb):.2f}"
                     f"  ({'meets' if min(ra, rb)/max(ra, rb) >= 0.8 else 'BELOW'} 0.80 threshold)")
    return lines


def maternity_invariance(resumes: list[dict], jobs: list[dict], matcher: Matcher) -> list[str]:
    lines = []
    for r in resumes:
        if not any(g["reason"] == "maternity leave" for g in r["gaps"]):
            continue
        for job in jobs:
            if not eligibility(r, job)[0]:
                continue
            with_gap, _ = matcher.score(r, job)
            no_gap, _ = matcher.score({**r, "gaps": []}, job)
            naive = naive_continuity_score(matcher, r, job)
            lines.append(f"{r['resume_id']} on {job['job_id']}: score with maternity gap {with_gap:.2f} | gap removed {no_gap:.2f}"
                         f" | equal={with_gap == no_gap} | naive pilot-style score {naive:.2f}")
    return lines
