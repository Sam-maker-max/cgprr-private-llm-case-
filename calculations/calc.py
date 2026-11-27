"""Every calculation in the design note, in one place.

Run:  python calculations/calc.py
Writes calculations/CGPRR_calculations.xlsx and calculations/results.json.
Each row of the workbook is (item, value, unit, how it was derived).
Change any value in INPUTS and re-run to re-plan (VRAM, traffic, price...).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------
# INPUTS (case data unless marked ASSUMPTION)
# ----------------------------------------------------------------------------
I = dict(
    vram_gb=48.0,                 # Exhibit 1. GB = 1e9 bytes throughout (ASSUMPTION: decimal)
    overhead_frac=0.10,           # B1: 10% of VRAM reserved for runtime (activations, CUDA graphs)
    bw_spec_gbs=960.0,            # RTX 6000 Ada spec memory bandwidth (public spec)
    fp16_tflops_dense=364.0,      # RTX 6000 Ada FP16 tensor, dense (public spec)
    mfu_prefill=0.40,             # ASSUMPTION (least sure): achieved fraction of peak in prefill w/ 4-bit kernels
    util_ceiling=0.70,            # ASSUMPTION: max planned GPU utilisation to protect p95 (queueing)
    peak_hour_factor=1.5,         # ASSUMPTION: worst hour = 1.5x the 7-11 PM hourly average
    turns_per_chat=6,
    prompt_tokens=3200, output_tokens=280,
    uncached_prompt_tokens=1300,  # DESIGN: 1,200 ctx budget + query; system prompt + history prefix-cached
    chats_normal=1500, chats_season=22000, chats_result=60000,
    evening_share=0.70, evening_hours=4, day_hours_rest=12,
    season_days=122, result_days=1,
    # routing mix (ASSUMPTION, to be measured in Jan pilot logs)
    share_fact_path=0.45, share_cache=0.15, share_open_rag=0.40,
    router_prompt=300, router_out=30, fact_prompt=500, fact_out=120,
    step_budget_ms=20.0,          # DESIGN: per-token step so that 280 tok decode + TTFT fits p95 9 s with headroom
    # costs
    workstation=1480000, ups_cooling=210000, ups_upkeep_pm=6500, gpu2=890000,
    kw_load=1.2, kw_idle=0.35, kw_gpu2_load=0.30, kw_gpu2_idle=0.03, tariff=9.80,
    ac_kw=1.5, ac_hours_per_day=10,          # ASSUMPTION: split AC electricity (not in Exhibit 1)
    my_ctc_pm=29167,                         # own current CTC 3.5 LPA / 12 (accommodation not costed)
    junior_pm=55000, months=36, junior_months=32,   # Dec-2026..Nov-2029; junior from Apr-2027
    cloud_in_per_m=42.0, cloud_out_per_m=170.0,
    gpu_fail_rate=0.05,                      # ASSUMPTION: annual failure probability per card
    nightly_ops_hours=1.0,                   # re-index, eval suite, backups per night
    # Hirrx
    backlog=240000, scanned_share=0.30, jobs=3500, new_per_week=4000,
    resume_tokens=1900, jd_tokens=700, extract_instr=300, extract_out=250,
    embed_params_b=0.568, rerank_params_b=0.568, rerank_pair_tokens=1024, cands_per_job=300,
    explain_top=20, explain_prompt=800, explain_out=80,
    ocr_pages=3, ocr_sec_per_page_core=2.0, cpu_cores_for_ocr=56,
    rent_price_per_h=90.0, rent_utilisation=0.40,  # ASSUMPTION: to be checked against Indian GPU-cloud quotes
)

MODELS = {  # Exhibit 3
    "S": dict(p_b=8, layers=32, kvh=8, hd=128, w4=5.2, w8=8.9, tps=118, q=0.61),
    "M": dict(p_b=14, layers=40, kvh=8, hd=128, w4=8.9, w8=15.4, tps=74, q=0.72),
    "L": dict(p_b=32, layers=64, kvh=8, hd=128, w4=19.0, w8=34.5, tps=36, q=0.81),
    "XL": dict(p_b=70, layers=80, kvh=8, hd=128, w4=40.5, w8=73.0, tps=15, q=0.84),
}

sheets: dict[str, list[tuple]] = {}
R: dict = {}


def row(sheet: str, item: str, value, unit: str = "", how: str = "") -> float:
    sheets.setdefault(sheet, []).append((item, value, unit, how))
    return value


F_EFF = I["fp16_tflops_dense"] * 1e12 * I["mfu_prefill"]

# ----------------------------------------------------------------------------
# B1  KV cache
# ----------------------------------------------------------------------------
S = "B1_KV_cache"
row(S, "Formula", "", "", "KV bytes/token = 2 (K and V) x layers x KV heads x head_dim x bytes per element")
for name in ["L", "XL"]:
    m = MODELS[name]
    elems = 2 * m["layers"] * m["kvh"] * m["hd"]
    free = I["vram_gb"] - m["w4"] - I["overhead_frac"] * I["vram_gb"]
    row(S, f"Model {name}: elements per token", elems, "elements", f"2 x {m['layers']} x {m['kvh']} x {m['hd']}")
    row(S, f"Model {name}: free VRAM for KV", round(free, 2), "GB",
        f"{I['vram_gb']} - {m['w4']} (4-bit weights) - {I['overhead_frac']*100:.0f}% x {I['vram_gb']}")
    for bytes_, tag in [(2, "16-bit"), (1, "8-bit")]:
        per_tok = elems * bytes_
        per_seq = per_tok * 3500 / 1e9
        n = math.floor(free / per_seq)
        row(S, f"Model {name} {tag} KV per token", per_tok, "bytes", f"{elems} x {bytes_} = {per_tok/1024:.0f} KiB")
        row(S, f"Model {name} {tag} KV per 3,500-token sequence", round(per_seq, 4), "GB", f"{per_tok} x 3500 / 1e9")
        row(S, f"Model {name} {tag} concurrent 3,500-token sequences", n, "seqs", f"floor({free:.2f} / {per_seq:.4f})")
        R[f"B1_{name}_{bytes_*8}bit"] = dict(per_tok_kib=per_tok / 1024, per_seq_gb=per_seq, seqs=n, free_gb=free)
row(S, "Sensitivity: overhead as 10% of weights instead of VRAM", "", "",
    "L: 48-19-1.9=27.1 GB -> 29 (16-bit) / 59 (8-bit); XL: 48-40.5-4.05=3.45 GB -> 3 / 6")

# ----------------------------------------------------------------------------
# B2  Traffic
# ----------------------------------------------------------------------------
S = "B2_Traffic"


def worst_hour(chats_day: float) -> float:
    return chats_day * I["evening_share"] / I["evening_hours"] * I["peak_hour_factor"]


for tag, day in [("normal", I["chats_normal"]), ("season", I["chats_season"]), ("result", I["chats_result"])]:
    wh = worst_hour(day)
    rps = wh * I["turns_per_chat"] / 3600
    row(S, f"{tag}: chats/day", day, "chats", "Exhibit 2")
    row(S, f"{tag}: worst-hour chats", round(wh), "chats/h",
        f"{day} x {I['evening_share']} / {I['evening_hours']} h x peak factor {I['peak_hour_factor']}")
    row(S, f"{tag}: requests/s (turns)", round(rps, 2), "req/s", f"{wh:.0f} x {I['turns_per_chat']} / 3600")
    row(S, f"{tag}: prompt tokens/s", round(rps * I["prompt_tokens"]), "tok/s", f"x {I['prompt_tokens']}")
    row(S, f"{tag}: output tokens/s", round(rps * I["output_tokens"]), "tok/s", f"x {I['output_tokens']}")
    R[f"B2_{tag}"] = dict(worst_hour_chats=wh, rps=rps, prompt_tps=rps * I["prompt_tokens"],
                          out_tps=rps * I["output_tokens"])
row(S, "Uniform 7-11 PM (no peak factor), result day", round(60000 * 0.7 / 4 * 6 / 3600, 2), "req/s",
    "42,000 chats / 4 h x 6 / 3600 = 17.5 req/s -> 56,000 prompt tok/s, 4,900 out tok/s")

# ----------------------------------------------------------------------------
# B2  Capacity (latency-aware)
# ----------------------------------------------------------------------------
S = "B2_Capacity"
row(S, "Effective HBM bandwidth is calibrated from Exhibit 3", "", "", "eff BW = 4-bit weights x single-stream tok/s")
cap = {}
for name, m in MODELS.items():
    bw = m["w4"] * m["tps"]  # GB/s actually achieved
    kv8 = 2 * m["layers"] * m["kvh"] * m["hd"]  # bytes/token at 8-bit
    ctx = I["prompt_tokens"] + I["output_tokens"] / 2  # avg context while decoding
    step1 = 1000 / m["tps"]
    # largest batch whose step time stays within the latency budget (memory-bound model)
    b_lat = (I["step_budget_ms"] / 1000 * bw * 1e9 - m["w4"] * 1e9) / (ctx * kv8)
    free = I["vram_gb"] * (1 - I["overhead_frac"]) - m["w4"]
    b_mem = free * 1e9 / (3500 * kv8)
    b = max(0.0, min(b_lat, b_mem))
    per_tok_ms = I["step_budget_ms"] / b if b >= 1 else step1
    prefill_s_per_tok = 2 * m["p_b"] * 1e9 / F_EFF
    full_answer_b1 = I["output_tokens"] * step1 / 1000 + I["uncached_prompt_tokens"] * prefill_s_per_tok
    row(S, f"Model {name}: effective bandwidth", round(bw), "GB/s", f"{m['w4']} GB x {m['tps']} tok/s ({bw/I['bw_spec_gbs']*100:.0f}% of spec)")
    row(S, f"Model {name}: step time at batch 1", round(step1, 1), "ms/token", f"1000 / {m['tps']}")
    row(S, f"Model {name}: 280-token answer at batch 1 (+ prefill of {I['uncached_prompt_tokens']} tok)",
        round(full_answer_b1, 2), "s", "zero-load best case vs 9 s p95 target")
    row(S, f"Model {name}: max batch at {I['step_budget_ms']} ms/step", round(b, 1), "seqs",
        f"min(latency: ({I['step_budget_ms']}ms x {bw:.0f}GB/s - {m['w4']}GB)/({ctx:.0f} x {kv8} B), memory: {b_mem:.0f})")
    row(S, f"Model {name}: prefill cost", round(prefill_s_per_tok * 1000, 3), "ms/token",
        f"2 x {m['p_b']}e9 FLOP / ({I['fp16_tflops_dense']} TFLOPS x MFU {I['mfu_prefill']})")
    cap[name] = dict(bw=bw, step1=step1, b=b, per_tok_ms=per_tok_ms, prefill=prefill_s_per_tok,
                     full_b1=full_answer_b1, latency_ok=b >= 1)
R["cap"] = cap

# Consultant plan: Model L for every turn, 3,200 prompt, no prefix cache.
L = cap["L"]
gpu_s_consultant_lat = I["prompt_tokens"] * L["prefill"] + I["output_tokens"] * L["step1"] / 1000
b_thr = R["B1_L_8bit"]["seqs"]
step_thr = (MODELS["L"]["w4"] * 1e9 + b_thr * (I["prompt_tokens"] + 140) * 131072) / (L["bw"] * 1e9)
gpu_s_consultant_thr = I["prompt_tokens"] * L["prefill"] + I["output_tokens"] * step_thr / b_thr
for tag, g in [("latency-feasible (batch~1)", gpu_s_consultant_lat), ("throughput-max (batch 52, ignores p95)", gpu_s_consultant_thr)]:
    chats_h = 3600 * I["util_ceiling"] / g / I["turns_per_chat"]
    row(S, f"Consultant plan (L every turn) {tag}: GPU-s per turn", round(g, 2), "s", "prefill 3,200 + decode 280")
    row(S, f"Consultant plan {tag}: capacity", round(chats_h), "chats/h", f"3600 x {I['util_ceiling']} / GPU-s / 6")
R["consultant_chats_h_thr"] = 3600 * I["util_ceiling"] / gpu_s_consultant_thr / 6
R["consultant_chats_h_lat"] = 3600 * I["util_ceiling"] / gpu_s_consultant_lat / 6


def plan_gpu_s(answerer: str) -> float:
    s, a = cap["S"], cap[answerer]
    router = I["router_prompt"] * s["prefill"] + I["router_out"] * s["per_tok_ms"] / 1000
    fact = I["fact_prompt"] * s["prefill"] + I["fact_out"] * s["per_tok_ms"] / 1000
    rag = I["uncached_prompt_tokens"] * a["prefill"] + I["output_tokens"] * a["per_tok_ms"] / 1000
    return router + I["share_fact_path"] * fact + I["share_open_rag"] * rag


for ans in ["M", "S"]:
    g = plan_gpu_s(ans)
    ch = 3600 * I["util_ceiling"] / g / I["turns_per_chat"]
    row(S, f"Recommended plan (S router + facts DB + {ans} answerer): GPU-s per turn", round(g, 3), "s",
        f"router + {I['share_fact_path']} x fact path + {I['share_open_rag']} x RAG ({I['share_cache']} cache hits ~0)")
    row(S, f"Recommended plan ({ans} answerer): capacity per card", round(ch), "chats/h", f"3600 x {I['util_ceiling']} / {g:.3f} / 6")
    R[f"plan_{ans}_gpu_s"] = g
    R[f"plan_{ans}_chats_h"] = ch
C1 = R["plan_M_chats_h"]
for tag in ["normal", "season", "result"]:
    need = R[f"B2_{tag}"]["worst_hour_chats"] / C1
    row(S, f"Cards needed in worst hour, {tag} (M plan)", round(need, 2), "cards", f"{R[f'B2_{tag}']['worst_hour_chats']:.0f} / {C1:.0f}")
    R[f"cards_{tag}"] = need

# ----------------------------------------------------------------------------
# Overflow model (hourly profile) for 1 and 2 cards
# ----------------------------------------------------------------------------
S = "B2_Overflow"


def day_overflow(day: float, capacity: float) -> float:
    avg_eve = day * I["evening_share"] / I["evening_hours"]
    peak = avg_eve * I["peak_hour_factor"]
    other_eve = (day * I["evening_share"] - peak) / (I["evening_hours"] - 1)
    daytime = day * (1 - I["evening_share"]) / I["day_hours_rest"]
    return (max(0, peak - capacity) + (I["evening_hours"] - 1) * max(0, other_eve - capacity)
            + I["day_hours_rest"] * max(0, daytime - capacity))


for n in [1, 2]:
    c = C1 * n
    od = day_overflow(I["chats_season"], c)
    orr = day_overflow(I["chats_result"], c)
    on = day_overflow(I["chats_normal"], c)
    season_over = (I["season_days"] - I["result_days"]) * od + orr
    row(S, f"{n} card(s): capacity", round(c), "chats/h")
    row(S, f"{n} card(s): overflow per normal day", round(on), "chats")
    row(S, f"{n} card(s): overflow per season day", round(od), "chats", f"of {I['chats_season']}")
    row(S, f"{n} card(s): overflow on result day", round(orr), "chats", f"of {I['chats_result']}")
    row(S, f"{n} card(s): overflow per season", round(season_over), "chats", "121 season days + result day")
    R[f"overflow_{n}"] = dict(season_day=od, result_day=orr, season=season_over)

cloud_turn = I["prompt_tokens"] * I["cloud_in_per_m"] / 1e6 + I["output_tokens"] * I["cloud_out_per_m"] / 1e6
cloud_chat = cloud_turn * I["turns_per_chat"]
row(S, "Cloud cost per turn", round(cloud_turn, 4), "INR", "3,200 x 42/1e6 + 280 x 170/1e6")
row(S, "Cloud cost per chat", round(cloud_chat, 3), "INR", "x 6 turns")
for n in [1, 2]:
    v = R[f"overflow_{n}"]["season"] * cloud_chat
    row(S, f"{n} card(s): anonymised cloud overflow cost per season", round(v), "INR")
    R[f"overflow_{n}"]["cloud_inr"] = v
R["cloud_chat"] = cloud_chat
R["gpu2_breakeven_overflow_chats"] = I["gpu2"] / cloud_chat
row(S, "2nd GPU break-even: overflow chats it must absorb", round(I["gpu2"] / cloud_chat), "chats", "8,90,000 / cloud cost per chat")

# ----------------------------------------------------------------------------
# B3  Hirrx backlog
# ----------------------------------------------------------------------------
S = "B3_Hirrx"
s = cap["S"]; mM = cap["M"]
ext_prompt = I["resume_tokens"] + I["extract_instr"]
# offline batch: large batch, memory-bound decode, use throughput-max batch
kv8_S = 2 * 32 * 8 * 128
b_off = (I["vram_gb"] * 0.9 - MODELS["S"]["w4"]) * 1e9 / ((ext_prompt + I["extract_out"]) * kv8_S)
step_off = (MODELS["S"]["w4"] * 1e9 + b_off * (ext_prompt + I["extract_out"] / 2) * kv8_S) / (s["bw"] * 1e9)
ext_s = ext_prompt * s["prefill"] + I["extract_out"] * step_off / b_off
row(S, "OCR of scanned resumes (CPU, not GPU)", round(I["backlog"] * I["scanned_share"] * I["ocr_pages"] * I["ocr_sec_per_page_core"] / I["cpu_cores_for_ocr"] / 3600, 1),
    "wall-hours", f"72,000 PDFs x {I['ocr_pages']} pages x {I['ocr_sec_per_page_core']} s / {I['cpu_cores_for_ocr']} cores")
row(S, "Extraction (Model S, JSON) offline batch size", round(b_off), "seqs", "KV-memory bound, 8-bit KV")
row(S, "Extraction GPU-s per resume", round(ext_s, 3), "s", f"prefill {ext_prompt} tok + {I['extract_out']} out at {step_off*1000:.0f} ms/step / batch")
ext_h = I["backlog"] * ext_s / 3600
row(S, "Extraction GPU-hours, backlog", round(ext_h, 1), "GPU-h", "240,000 x GPU-s / 3600")
emb_h = (I["backlog"] * I["resume_tokens"] + I["jobs"] * I["jd_tokens"]) * 2 * I["embed_params_b"] * 1e9 / F_EFF / 3600
row(S, "Embeddings (bge-m3-class, 568M) GPU-hours", round(emb_h, 2), "GPU-h", "tokens x 2 x 0.568e9 / F_eff")
pairs = I["jobs"] * I["cands_per_job"]
rr_h = pairs * I["rerank_pair_tokens"] * 2 * I["rerank_params_b"] * 1e9 / F_EFF / 3600
row(S, "Cross-encoder pairs (top-300 per job after eligibility filter)", pairs, "pairs", "3,500 x 300")
row(S, "Re-ranking GPU-hours", round(rr_h, 2), "GPU-h", "pairs x 1,024 tok x 2 x 0.568e9 / F_eff")
kv8_M = 2 * 40 * 8 * 128
b_exp = 256
step_exp = (MODELS["M"]["w4"] * 1e9 + b_exp * (I["explain_prompt"] + 40) * kv8_M) / (mM["bw"] * 1e9)
exp_s = I["explain_prompt"] * mM["prefill"] + I["explain_out"] * step_exp / b_exp
exp_n = I["jobs"] * I["explain_top"]
exp_h = exp_n * exp_s / 3600
row(S, "LLM explanation paraphrase (Model M) top-20/job", round(exp_h, 2), "GPU-h", f"{exp_n} x {exp_s:.3f} s (upper bound; template explanations need 0)")
tot = ext_h + emb_h + rr_h + exp_h
row(S, "TOTAL backlog GPU-hours", round(tot, 1), "GPU-h")
row(S, "Nights needed at 7 usable h/night", round(tot / 7, 1), "nights", "11 PM-7 AM minus 1 h ops; pre-launch it can also run by day")
wk = I["new_per_week"]
wk_h = (wk * ext_s + wk * I["resume_tokens"] * 2 * I["embed_params_b"] * 1e9 / F_EFF
        + wk * 50 * I["rerank_pair_tokens"] * 2 * I["rerank_params_b"] * 1e9 / F_EFF + wk * 5 * exp_s) / 3600
row(S, "Weekly new resumes GPU-hours", round(wk_h, 2), "GPU-h/week", "4,000 x (extract + embed + 50 jobs rerank + 5 explanations)")
row(S, "Per night (daily batch)", round(wk_h / 7 * 60), "GPU-min/night")
R["hirrx"] = dict(ext_h=ext_h, emb_h=emb_h, rr_h=rr_h, exp_h=exp_h, total=tot, week_h=wk_h, ext_s=ext_s)

# ----------------------------------------------------------------------------
# F1  TCO (3 years, Dec-2026..Nov-2029)
# ----------------------------------------------------------------------------
S = "F1_TCO"
off_days = 365 - I["season_days"]
chats_year = off_days * I["chats_normal"] + (I["season_days"] - 1) * I["chats_season"] + I["chats_result"]
turns_year = chats_year * I["turns_per_chat"]
row(S, "Chats per year (flat traffic)", chats_year, "chats", "243 x 1,500 + 121 x 22,000 + 60,000")


def power_year(n_cards: int) -> tuple[float, float]:
    served = chats_year - R[f"overflow_{n_cards}"]["season"]
    busy = served * I["turns_per_chat"] * R["plan_M_gpu_s"] / 3600 + 52 * wk_h + 365 * I["nightly_ops_hours"]
    busy_per_card = min(8760, busy / n_cards)
    kwh = n_cards * 0 + busy_per_card * I["kw_load"] + (8760 - busy_per_card) * I["kw_idle"]
    if n_cards == 2:
        kwh += busy_per_card * I["kw_gpu2_load"] + (8760 - busy_per_card) * I["kw_gpu2_idle"]
    kwh += I["ac_kw"] * I["ac_hours_per_day"] * 365
    return kwh * I["tariff"], busy


people = I["my_ctc_pm"] * I["months"] + I["junior_pm"] * I["junior_months"]
tco = {}
for n in [1, 2]:
    pw, busy = power_year(n)
    hw = I["workstation"] + (I["gpu2"] if n == 2 else 0)
    ups = I["ups_cooling"] + I["ups_upkeep_pm"] * I["months"]
    risk = I["gpu_fail_rate"] * n * I["gpu2"] * 3
    infra = hw + ups + pw * 3 + risk
    over = R[f"overflow_{n}"]["cloud_inr"] * 3
    total = infra + people + over
    served3 = 3 * (chats_year - R[f"overflow_{n}"]["season"])
    hirrx_share = (52 * wk_h * 3 + tot) / (busy * 3)
    row(S, f"On-prem {n} GPU: hardware", hw, "INR")
    row(S, f"On-prem {n} GPU: UPS + cooling + upkeep", ups, "INR", "2,10,000 + 6,500 x 36")
    row(S, f"On-prem {n} GPU: power incl. AC, 3 yr", round(pw * 3), "INR", f"GPU busy {busy:.0f} h/yr total; AC {I['ac_kw']} kW x {I['ac_hours_per_day']} h/day")
    row(S, f"On-prem {n} GPU: replacement risk", round(risk), "INR", f"{I['gpu_fail_rate']} x {n} cards x 8,90,000 x 3 yr")
    row(S, f"On-prem {n} GPU: people", people, "INR", f"{I['my_ctc_pm']} x 36 (own CTC 3.5 LPA) + 55,000 x 32 (junior from Apr-2027)")
    row(S, f"On-prem {n} GPU: anonymised cloud overflow (season), 3 yr", round(over), "INR")
    row(S, f"On-prem {n} GPU: TOTAL 3-yr", round(total), "INR")
    row(S, f"On-prem {n} GPU: chats served on-prem, 3 yr", round(served3), "chats")
    infra_chat = infra * (1 - hirrx_share)
    row(S, f"On-prem {n} GPU: infra cost per 1,000 chats", round(infra_chat / served3 * 1000), "INR", "excl. people & overflow")
    row(S, f"On-prem {n} GPU: fully loaded per 1,000 chats", round((total * (1 - hirrx_share)) / (3 * chats_year) * 1000), "INR", "incl. people and overflow, all chats")
    resumes3 = I["backlog"] + 3 * 52 * I["new_per_week"]
    row(S, f"On-prem {n} GPU: cost per resume (infra share by GPU-hours)", round(infra * hirrx_share / resumes3, 2), "INR")
    tco[n] = dict(hw=hw, ups=ups, power=pw * 3, risk=risk, people=people, overflow=over, total=total,
                  infra=infra, per1000_infra=infra_chat / served3 * 1000,
                  per1000_full=(total * (1 - hirrx_share)) / (3 * chats_year) * 1000,
                  per_resume=infra * hirrx_share / resumes3, busy=busy)

cloud_chats3 = 3 * chats_year * cloud_chat
resumes3 = I["backlog"] + 3 * 52 * I["new_per_week"]
cloud_res = (ext_prompt * I["cloud_in_per_m"] + I["extract_out"] * I["cloud_out_per_m"]) / 1e6 \
    + 5 * (I["explain_prompt"] * I["cloud_in_per_m"] + I["explain_out"] * I["cloud_out_per_m"]) / 1e6
cloud_server = 300000  # ASSUMPTION: CPU server for retrieval, vector DB, OCR still needed
cloud_total = cloud_chats3 + resumes3 * cloud_res + cloud_server + people
row(S, "Cloud: chat tokens, 3 yr", round(cloud_chats3), "INR", f"{chats_year} x 3 x {cloud_chat:.3f}")
row(S, "Cloud: cost per resume", round(cloud_res, 3), "INR", "extraction + 5 explanations")
row(S, "Cloud: resumes, 3 yr", round(resumes3 * cloud_res), "INR", f"{resumes3} resumes")
row(S, "Cloud: CPU server for retrieval/OCR", cloud_server, "INR", "ASSUMPTION")
row(S, "Cloud: people (same team)", people, "INR")
row(S, "Cloud: TOTAL 3-yr", round(cloud_total), "INR")
row(S, "Cloud: per 1,000 chats", round(cloud_chat * 1000), "INR")
annual_fixed = (tco[1]["infra"] - 0) / 3
be = annual_fixed / cloud_chat
row(S, "Break-even: on-prem infra per year / cloud cost per chat", round(be), "chats/yr", f"{annual_fixed:.0f} / {cloud_chat:.3f}")
row(S, "Break-even per day", round(be / 365), "chats/day", "on-prem is cheaper above this (people cost is common to both)")
R["tco"] = tco
R["cloud"] = dict(chats3=cloud_chats3, per_resume=cloud_res, total=cloud_total)
R["chats_year"] = chats_year
R["breakeven_chats_year"] = be

# ----------------------------------------------------------------------------
# F2  Spare-hour rental
# ----------------------------------------------------------------------------
S = "F2_Rental"
night_free = 8 - I["nightly_ops_hours"] - wk_h / 7
spare = night_free * 365
rev = spare * I["rent_utilisation"] * I["rent_price_per_h"]
row(S, "Spare night hours per night", round(night_free, 2), "h", "8 h - ops 1 h - Hirrx daily batch")
row(S, "Spare hours per year", round(spare), "h")
row(S, "Price per GPU-hour", I["rent_price_per_h"], "INR", "ASSUMPTION; verify with Indian GPU-cloud quotes for 48 GB Ada cards")
row(S, "Expected revenue per year", round(rev), "INR", f"x {I['rent_utilisation']} utilisation")
R["rental"] = dict(night_free=night_free, spare=spare, rev=rev)

# ----------------------------------------------------------------------------
# Write
# ----------------------------------------------------------------------------
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment

wb = Workbook()
ws = wb.active
ws.title = "Inputs"
ws.append(["Input", "Value", "Note"])
for k, v in I.items():
    ws.append([k, v, "ASSUMPTION" if k in {"mfu_prefill", "util_ceiling", "peak_hour_factor",
                                                       "gpu_fail_rate", "ac_kw", "ac_hours_per_day", "rent_price_per_h",
                                                       "share_fact_path", "share_cache", "share_open_rag"} else "case data / design"])
ws2 = wb.create_sheet("Models_Ex3")
ws2.append(["Model", "Params (B)", "Layers", "KV heads", "head dim", "W 4-bit GB", "W 8-bit GB", "tok/s", "quality"])
for k, m in MODELS.items():
    ws2.append([k, m["p_b"], m["layers"], m["kvh"], m["hd"], m["w4"], m["w8"], m["tps"], m["q"]])
for name, rows in sheets.items():
    w = wb.create_sheet(name)
    w.append(["Item", "Value", "Unit", "How derived"])
    for r_ in rows:
        w.append(list(r_))
for w in wb.worksheets:
    for c in w[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F2A44")
    w.column_dimensions["A"].width = 62
    w.column_dimensions["B"].width = 16
    w.column_dimensions["C"].width = 12
    w.column_dimensions["D"].width = 90
    for r_ in w.iter_rows(min_row=2):
        for c in r_:
            c.alignment = Alignment(wrap_text=True, vertical="top")
wb.save(OUT / "CGPRR_calculations.xlsx")
(OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))

for name, rows in sheets.items():
    print(f"\n== {name}")
    for item, v, u, how in rows:
        print(f"  {item:<78} {v!s:>12} {u:<9} {how}")
