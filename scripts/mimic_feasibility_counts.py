"""Feasibility counts for an external check of the mortality model in MIMIC-IV.

Prints ONLY aggregate counts (patients and deaths per variable combination).
No row-level data is printed or written, so the output can be shared under the
PhysioNet credentialed data use agreement. Run it on Amarel where MIMIC lives.

Usage (on Amarel, ideally inside a SLURM job; labevents/chartevents are large):
    python mimic_feasibility_counts.py /path/to/mimic-iv/ [iss_by_admission.csv]
    # first argument: folder holding hosp/ and icu/; optional second: derived ISS per hadm_id

Cohort: adult hospital admissions with a trauma ICD diagnosis
(ICD-10 S00-T14, ICD-9 800-959), first value of each variable within 24 h of
hospital admission. Outcome: in-hospital death (admissions.hospital_expire_flag).
ISS is not in MIMIC; it would have to be derived from ICD codes (e.g. ICDPIC-R),
so it is counted here as "derivable for every trauma admission".
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
HOSP, ICU = ROOT / "hosp", ROOT / "icu"
ISS_FILE = sys.argv[2] if len(sys.argv) > 2 else None
CHUNK = 5_000_000
WINDOW_H = 24

LAB_ITEMS = {  # MIMIC-IV d_labitems
    51275: "aptt",        # PTT
    51214: "fibrinogen",  # Fibrinogen, Functional
    50915: "ddimer",      # D-Dimer
    51196: "ddimer",      # D-Dimer
}
GCS_ITEMS = {220739: "eye", 223900: "verbal", 223901: "motor"}


def f(folder, name):
    for ext in (".csv.gz", ".csv"):
        p = folder / f"{name}{ext}"
        if p.exists():
            return p
    sys.exit(f"Cannot find {name}.csv(.gz) in {folder}")


def is_trauma(code, version):
    code = str(code).strip().upper()
    if version == 10:
        return code[:1] == "S" or (code[:1] == "T" and code[1:3].isdigit() and int(code[1:3]) <= 14)
    return code[:3].isdigit() and 800 <= int(code[:3]) <= 959


# 1. Trauma admissions -------------------------------------------------------
dx = pd.read_csv(f(HOSP, "diagnoses_icd"), usecols=["hadm_id", "icd_code", "icd_version"])
dx = dx[[is_trauma(c, v) for c, v in zip(dx.icd_code, dx.icd_version)]]
trauma_hadm = set(dx.hadm_id)

adm = pd.read_csv(f(HOSP, "admissions"), usecols=["subject_id", "hadm_id", "admittime", "hospital_expire_flag"],
                  parse_dates=["admittime"])
pat = pd.read_csv(f(HOSP, "patients"), usecols=["subject_id", "anchor_age"])
adm = adm[adm.hadm_id.isin(trauma_hadm)].merge(pat, on="subject_id")
adm = adm[adm.anchor_age >= 18].set_index("hadm_id")
admit = adm.admittime

# 2. First labs within window ------------------------------------------------
found = {v: set() for v in set(LAB_ITEMS.values())}
for ch in pd.read_csv(f(HOSP, "labevents"), usecols=["hadm_id", "itemid", "charttime", "valuenum"],
                      parse_dates=["charttime"], chunksize=CHUNK):
    ch = ch[ch.itemid.isin(LAB_ITEMS) & ch.hadm_id.isin(adm.index) & ch.valuenum.notna()]
    if ch.empty:
        continue
    dt = (ch.charttime - ch.hadm_id.map(admit)).dt.total_seconds() / 3600
    ch = ch[(dt >= -6) & (dt <= WINDOW_H)]  # allow ED draws shortly before admittime
    for item, var in LAB_ITEMS.items():
        found[var].update(ch.loc[ch.itemid == item, "hadm_id"].astype(int))

# 3. GCS (all three components) within window -------------------------------
gcs_parts = {k: set() for k in GCS_ITEMS.values()}
for ch in pd.read_csv(f(ICU, "chartevents"), usecols=["hadm_id", "itemid", "charttime", "valuenum"],
                      parse_dates=["charttime"], chunksize=CHUNK):
    ch = ch[ch.itemid.isin(GCS_ITEMS) & ch.hadm_id.isin(adm.index) & ch.valuenum.notna()]
    if ch.empty:
        continue
    dt = (ch.charttime - ch.hadm_id.map(admit)).dt.total_seconds() / 3600
    ch = ch[(dt >= -6) & (dt <= WINDOW_H)]
    for item, part in GCS_ITEMS.items():
        gcs_parts[part].update(ch.loc[ch.itemid == item, "hadm_id"].astype(int))
found["gcs"] = set.intersection(*gcs_parts.values())

# Optional: ISS derived from ICD codes (CSV with hadm_id, iss columns)
if ISS_FILE:
    iss = pd.read_csv(ISS_FILE, usecols=["hadm_id", "iss"])
    found["iss"] = set(iss.loc[iss.iss.notna() & iss.hadm_id.isin(adm.index), "hadm_id"].astype(int))
else:
    found["iss"] = set(adm.index)

# 4. Aggregate counts only ---------------------------------------------------
died = set(adm.index[adm.hospital_expire_flag == 1])
combos = {
    "Adult trauma admissions": set(adm.index),
    "ISS": found["iss"],
    "GCS": found["gcs"],
    "aPTT": found["aptt"],
    "Fibrinogen": found["fibrinogen"],
    "D-dimer": found["ddimer"],
    "GCS + ISS": found["gcs"] & found["iss"],
    "GCS + ISS + aPTT": found["gcs"] & found["iss"] & found["aptt"],
    "GCS + ISS + aPTT + fibrinogen": found["gcs"] & found["iss"] & found["aptt"] & found["fibrinogen"],
    "GCS + ISS + aPTT + D-dimer": found["gcs"] & found["iss"] & found["aptt"] & found["ddimer"],
    "All 5 routine (GCS, ISS, aPTT, fib, D-dimer)":
        found["gcs"] & found["iss"] & found["aptt"] & found["fibrinogen"] & found["ddimer"],
}
print(f"\nFirst values within {WINDOW_H} h of hospital admission\n")
print(f"{'Variables available':48s} {'Patients':>9s} {'Deaths':>7s} {'Mortality':>9s}")
for label, ids in combos.items():
    n, d = len(ids), len(ids & died)
    print(f"{label:48s} {n:9d} {d:7d} {(d / n if n else 0):9.1%}")
