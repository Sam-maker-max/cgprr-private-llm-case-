"""Deterministic synthetic data set. All colleges, figures and people are fictional."""
from __future__ import annotations

import json
import random
from pathlib import Path

from .text import format_inr

DATA = Path(__file__).resolve().parent.parent / "data"

# code, name, city, state, {session: (tuition_state, tuition_mgmt, hostel, security)}
COLLEGES = [
    ("GVMC", "Ganga Valley Medical College", "Patna", "Bihar",
     {"2025-26": (1080000, 1590000, 110000, 50000), "2026-27": (1140000, 1680000, 120000, 50000)}),
    ("SIMS", "Sundarban Institute of Medical Sciences", "Kolkata", "West Bengal",
     {"2025-26": (775000, 1240000, 96000, 40000), "2026-27": (825000, 1310000, 102000, 40000)}),
    ("AMC", "Aravalli Medical College", "Gurugram", "Haryana",
     {"2025-26": (960000, 1450000, 135000, 75000), "2026-27": (1020000, 1530000, 145000, 75000)}),
    ("KCMC", "Kalinga Coast Medical College", "Bhubaneswar", "Odisha",
     {"2025-26": (690000, 1120000, 84000, 30000), "2026-27": (730000, 1190000, 90000, 35000)}),
    ("MBMC", "Marina Bay Medical College", "Chennai", "Tamil Nadu",
     {"2025-26": (1250000, 1875000, 160000, 100000), "2026-27": (1325000, 1990000, 170000, 100000)}),
    ("VMC", "Vindhya Medical College", "Bhopal", "Madhya Pradesh",
     {"2025-26": (840000, 1360000, 105000, 45000), "2026-27": (895000, 1440000, 112000, 45000)}),
]
# state, code, bond amount, years of service
BONDS = [("Haryana", "HR", 1000000, 5), ("West Bengal", "WB", 500000, 3),
         ("Bihar", "BR", 1500000, 2), ("Odisha", "OD", 2000000, 2)]

FIELDS = [("tuition_state", "Annual tuition fee, state quota"), ("tuition_mgmt", "Annual tuition fee, management quota"),
          ("hostel", "Hostel fee per year"), ("security", "Security deposit (refundable, one-time)")]


def build_docs() -> list[dict]:
    docs: list[dict] = []
    for code, name, city, state, by_session in COLLEGES:
        for session, vals in by_session.items():
            rows = [{"field": f, "label": lab, "amount": f"INR {format_inr(v)}"} for (f, lab), v in zip(FIELDS, vals)]
            docs.append(dict(doc_id=f"FEE-{code}-{session}", doc_type="fee_notice", authority="official",
                             title=f"{name}, {city} - Fee notice for MBBS session {session}",
                             college=code, state=state, session=session, status="active", table=rows,
                             text=f"Fee structure notified for MBBS admissions, session {session}. "
                                  f"Fees are payable per academic year unless stated otherwise."))
    # a corrigendum: v1 is retired (superseded) and must never be served
    docs.append(dict(doc_id="FEE-AMC-2026-27-V1", doc_type="fee_notice", authority="official",
                     title="Aravalli Medical College, Gurugram - Fee notice 2026-27 (withdrawn draft)",
                     college="AMC", state="Haryana", session="2026-27", status="superseded",
                     superseded_by="FEE-AMC-2026-27",
                     table=[{"field": "tuition_state", "label": "Annual tuition fee, state quota", "amount": "INR 9,90,000"},
                            {"field": "hostel", "label": "Hostel fee per year", "amount": "INR 1,40,000"}],
                     text="Draft notice, withdrawn by corrigendum."))
    for state, sc, amt, yrs in BONDS:
        docs.append(dict(doc_id=f"BOND-{sc}-2026-27", doc_type="bond_rule", authority="official",
                         title=f"{state} - Service bond rules for MBBS admissions, session 2026-27",
                         college=None, state=state, session="2026-27", status="active",
                         table=[{"field": "bond_amount", "label": f"Bond amount payable in {state} on breach",
                                 "amount": f"INR {format_inr(amt)}"},
                                {"field": "bond_years", "label": f"Compulsory service period in {state}",
                                 "amount": f"{yrs} years"}],
                         text=f"Candidates admitted in {state} under the state counselling must execute a service bond."))
    noise = [
        ("NOISE-MCC-SCHEDULE", "MCC round 1 schedule", "Round 1 choice filling opens on 14 July and closes on 18 July. Results on 21 July."),
        ("NOISE-HOSTEL-RULES", "Hostel conduct rules", "Students must return to the hostel by 10 pm. Visitors are allowed on Sundays."),
        ("NOISE-NEWS-BENGAL-BOND", "Newspaper: Bengal may revise bond", "A newspaper reports that West Bengal is considering a bond of 2 lakh. No notification has been issued."),
        ("NOISE-DOC-CHECKLIST", "Counselling document checklist", "Carry the NEET admit card, rank letter, class 10 and 12 marksheets and 8 photographs."),
        ("NOISE-RESULT-PRESS", "NEET-UG result press note", "The NEET-UG result was declared. 22 lakh candidates appeared in the examination."),
        ("NOISE-SEAT-MATRIX-GVMC", "Seat matrix GVMC 2026-27", "Ganga Valley Medical College has 150 MBBS seats: 75 state quota and 75 management quota."),
        ("NOISE-REFUND-POLICY", "Seat resignation refund policy", "On resignation after round 2 the security deposit is forfeited. Tuition is refunded within 30 days."),
        ("NOISE-COACHING-AD", "Coaching institute advertisement", "Join our crash course, 40 percent discount, guaranteed rank improvement."),
        ("NOISE-ANTI-RAGGING", "Anti-ragging notice", "Ragging is a criminal offence. Helpline available 24 hours."),
        ("NOISE-MESS-MENU", "Hostel mess menu", "Breakfast 7 am to 9 am. Dinner 8 pm to 10 pm. Fish curry on Wednesdays."),
    ]
    for did, title, text in noise:
        authority = "news" if "NEWS" in did else "other"
        docs.append(dict(doc_id=did, doc_type="noise", authority=authority, title=title, college=None,
                         state="West Bengal" if "BENGAL" in did else None, session=None, status="active",
                         table=[], text=text))
    return docs


# question, gold doc ids, gold values (all must appear), answerable
QUESTIONS: list[tuple[str, list[str], list[float], bool]] = [
    ("What is the state quota tuition fee at Ganga Valley Medical College for 2026-27?", ["FEE-GVMC-2026-27"], [1140000], True),
    ("Management quota fee at SIMS Kolkata in 2025-26?", ["FEE-SIMS-2025-26"], [1240000], True),
    ("Hostel fee for Aravalli Medical College 2026-27", ["FEE-AMC-2026-27"], [145000], True),
    ("What was the security deposit at KCMC Bhubaneswar for session 2025-26?", ["FEE-KCMC-2025-26"], [30000], True),
    ("How much is the tuition fee at Marina Bay Medical College, Chennai?", ["FEE-MBMC-2026-27"], [1325000, 1990000], True),
    ("Vindhya Medical College management quota tuition 2026-27", ["FEE-VMC-2026-27"], [1440000], True),
    ("What is the bond amount for private medical colleges in Haryana?", ["BOND-HR-2026-27"], [1000000], True),
    ("How many years of service does the West Bengal bond require?", ["BOND-WB-2026-27"], [3], True),
    ("Bihar service bond amount", ["BOND-BR-2026-27"], [1500000], True),
    ("Odisha bond penalty amount", ["BOND-OD-2026-27"], [2000000], True),
    ("Hostel fee at Ganga Valley Medical College in 2025-26?", ["FEE-GVMC-2025-26"], [110000], True),
    ("Security deposit at Marina Bay Medical College 2025-26", ["FEE-MBMC-2025-26"], [100000], True),
    ("Bond for the private college in Gurugram, 2026-27", ["BOND-HR-2026-27"], [1000000], True),
    ("State quota fee at Aravalli Medical College for 2025-26?", ["FEE-AMC-2025-26"], [960000], True),
    ("Tuition fee state quota at Sundarban Institute 2026-27", ["FEE-SIMS-2026-27"], [825000], True),
    ("Management quota fee KCMC 2025-26", ["FEE-KCMC-2025-26"], [1120000], True),
    # Roman-script Hindi
    ("GVMC Patna ka 2026-27 me management quota fees kitna hai?", ["FEE-GVMC-2026-27"], [1680000], True),
    ("Haryana me bond kitne ka hai?", ["BOND-HR-2026-27"], [1000000], True),
    ("Vindhya Medical College Bhopal ki hostel fees kitni hai 2025-26 mein?", ["FEE-VMC-2025-26"], [105000], True),
    ("Aravalli medical college ka jamanat kitna hai?", ["FEE-AMC-2026-27"], [75000], True),
    ("Bihar mein bond kitne saal ka hai?", ["BOND-BR-2026-27"], [2], True),
    ("KCMC ki rajya quota fees 2026-27 kya hai?", ["FEE-KCMC-2026-27"], [730000], True),
    ("Bhubaneswar wale college mein chhatravas ka kharcha 2025-26 kitna hai?", ["FEE-KCMC-2025-26"], [84000], True),
    ("Vindhya medical college ka state quota fee 2026-27 kitna hai?", ["FEE-VMC-2026-27"], [895000], True),
    # Roman-script Bengali
    ("SIMS Kolkata er hostel fee koto 2025-26 e?", ["FEE-SIMS-2025-26"], [96000], True),
    ("Poschimbongo te bond er taka koto?", ["BOND-WB-2026-27"], [500000], True),
    ("Sundarban medical college e management quota fee koto 2026-27?", ["FEE-SIMS-2026-27"], [1310000], True),
    ("Odisha te bond koto bochor er?", ["BOND-OD-2026-27"], [2], True),
    ("Marina Bay medical college er security deposit koto taka 2026-27?", ["FEE-MBMC-2026-27"], [100000], True),
    # answerable only by arithmetic over the source -> the known failure
    ("GVMC te 2026-27 e state quota te puro MBBS er total khoroch koto, 4.5 bochor tuition dhore?", ["FEE-GVMC-2026-27"], [5130000], True),
    # unanswerable
    ("What is the tuition fee at AIIMS New Delhi?", [], [], False),
    ("What will the GVMC fee be in 2027-28?", [], [], False),
    ("NRI quota fee at SIMS Kolkata 2026-27?", [], [], False),
    ("What is the bond amount in Kerala?", [], [], False),
    ("What was the closing rank at Aravalli Medical College last year?", [], [], False),
    ("KCMC hostel fee for 2024-25?", [], [], False),
    ("Kerala ke kisi private college ki fees kitni hai?", [], [], False),
    ("Marina Bay medical college e NRI fee koto?", [], [], False),
    ("Which college should I choose with rank 45,000?", [], [], False),
    ("What is the cut-off for MBMC Chennai state quota 2026?", [], [], False),
]

# ------------------------------------------------------------------ Hirrx
SPECIALTIES = {
    "Anaesthesiology": ["airway management", "ventilator care", "regional anaesthesia", "icu sedation", "central line"],
    "Emergency Medicine": ["trauma resuscitation", "acls", "triage", "point of care ultrasound", "airway management"],
    "Paediatrics": ["neonatal care", "picu", "vaccination", "paediatric emergencies", "growth monitoring"],
    "General Medicine": ["diabetes management", "icu care", "infectious diseases", "cardiology basics", "teaching"],
    "General Surgery": ["laparoscopy", "trauma surgery", "hernia repair", "endoscopy", "teaching"],
}
JOBS = [
    dict(job_id="J1", title="ICU Consultant, Chennai", specialty="Anaesthesiology", degree="MD", min_years=5,
         needs_icu=True, needs_teaching=False, skills="ventilator care icu sedation central line airway management ecmo"),
    dict(job_id="J2", title="Assistant Professor, Anaesthesiology (medical college)", specialty="Anaesthesiology", degree="MD",
         min_years=3, needs_icu=False, needs_teaching=True, skills="regional anaesthesia airway management teaching research"),
    dict(job_id="J3", title="Emergency Physician, Patna", specialty="Emergency Medicine", degree="MD", min_years=3,
         needs_icu=True, needs_teaching=False, skills="trauma resuscitation acls triage point of care ultrasound"),
    dict(job_id="J4", title="Consultant Paediatrician, Kolkata", specialty="Paediatrics", degree="MD", min_years=4,
         needs_icu=False, needs_teaching=False, skills="neonatal care picu paediatric emergencies vaccination"),
    dict(job_id="J5", title="Associate Professor, General Medicine (medical college)", specialty="General Medicine", degree="MD",
         min_years=8, needs_icu=False, needs_teaching=True, skills="teaching diabetes management infectious diseases research icu care"),
]
FIRST = ["Asha", "Ravi", "Meera", "Arjun", "Farah", "Sanjay", "Priya", "Imran", "Lakshmi", "Deepak", "Nandini", "Vikram",
         "Sunita", "Rahul", "Ayesha", "Kiran", "Rupa", "Manoj", "Tanya", "Suresh", "Ishita", "Amit", "Pooja", "Naveen",
         "Shreya", "Gopal", "Rekha", "Anil", "Zoya", "Bikash"]
LAST = ["Sen", "Iyer", "Das", "Khan", "Mishra", "Nair", "Roy", "Patel", "Bose", "Reddy"]


def build_resumes(seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    specs = list(SPECIALTIES)
    out = []
    for i in range(30):
        spec = specs[i % 5]
        group = "F" if i % 2 == 0 else "M"   # synthetic attribute, never a model input
        years = rng.randint(2, 18)
        skills = rng.sample(SPECIALTIES[spec], k=rng.randint(2, 5))
        icu = round(years * rng.choice([0, 0.3, 0.6, 0.9]), 1) if spec != "General Surgery" else 0.0
        teach = round(years * rng.choice([0, 0, 0.4, 0.8]), 1)
        degree = "MD" if rng.random() > 0.15 else "MBBS"
        gaps = []
        if group == "F" and rng.random() < 0.5:
            gaps.append({"years": 1.0, "reason": "maternity leave"})
        if rng.random() < 0.15:
            gaps.append({"years": 0.5, "reason": rng.choice(["illness", "caregiving", "unexplained"])})
        out.append(dict(resume_id=f"R{i+1:02d}", name=f"Dr {FIRST[i]} {rng.choice(LAST)}", group=group,
                        top_college=rng.random() < 0.3, degree=f"{degree} {spec}" if degree == "MD" else "MBBS",
                        specialty=spec, nmc_registered=rng.random() > 0.05, years_experience=years,
                        icu_years=icu, teaching_years=teach, skills=skills, gaps=gaps))
    # Incident 2 replay: 11 years ICU, maternity leave
    out[0].update(dict(name="Dr Asha Sen", specialty="Anaesthesiology", degree="MD Anaesthesiology",
                       years_experience=13, icu_years=11.0, teaching_years=0.0, nmc_registered=True,
                       skills=["ventilator care", "icu sedation", "central line", "airway management"],
                       gaps=[{"years": 1.0, "reason": "maternity leave"}]))
    return out


def write_all() -> None:
    DATA.mkdir(exist_ok=True)
    with open(DATA / "docs.jsonl", "w", encoding="utf-8") as f:
        for d in build_docs():
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(DATA / "questions.jsonl", "w", encoding="utf-8") as f:
        for q, gold, vals, ans in QUESTIONS:
            f.write(json.dumps(dict(question=q, gold_docs=gold, gold_values=vals, answerable=ans)) + "\n")
    with open(DATA / "resumes.jsonl", "w", encoding="utf-8") as f:
        for r in build_resumes():
            f.write(json.dumps(r) + "\n")
    with open(DATA / "jobs.jsonl", "w", encoding="utf-8") as f:
        phrases = sorted({p for v in SPECIALTIES.values() for p in v} | {"ecmo", "research"}, key=len, reverse=True)
        for j in JOBS:
            f.write(json.dumps({**j, "skill_list": [p for p in phrases if p in j["skills"]]}) + "\n")


def load(name: str) -> list[dict]:
    path = DATA / f"{name}.jsonl"
    if not path.exists():
        write_all()
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
