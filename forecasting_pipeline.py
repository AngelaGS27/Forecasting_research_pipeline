# =======================================================================================
# Requirements
#
# 1. Install Python
#    - Python 3.9 or later is recommended.
#    - Windows/Mac: https://www.python.org/downloads/
#    - Linux: most distributions already include Python.
#
# 2. Install dependencies
#    Open a terminal and run:
#
#       pip install pandas numpy
#
#    No other external packages are required.
#
# ---------------------------------------------------------------------------------------
# Input files needed from the HFC Dataverse (RCT-A year):
#   - rct-a-prediction-sets.csv
#   - rct-a-daily-forecasts.csv
#   - rct-a-questions-answers.csv
#
# All scripts and CSVs should be placed in the same working directory (a single folder).
# Each step both reads its inputs and writes its outputs in that same folder.
# Later steps depend on the outputs of earlier ones, so please do not move or delete them.
#
# Once all dependencies are installed and the input files are in place, run in the terminal:
#
#       python forecasting_pipeline.py
#
# ---------------------------------------------------------------------------------------
# Step 2 — Aggregate Individual Forecasts
#
# Inputs:
#   - rct-a-questions-answers.csv
#   - rct-a-daily-forecasts.csv
#   - rct-a-prediction-sets.csv
#
# Process:
#   - Groups forecasts into scoring days (cutoff 14:01 US/Eastern).
#   - Keeps each forecaster’s last update per day.
#   - Builds full probability vectors for all answer options.
#   - Corrects binary questions by adding complements (No = 1 – Yes).
#   - Clips and renormalizes probabilities to avoid instability (e.g., log(0)).
#   - Aggregates forecasts using five methods:
#       1. Raw Mean
#       2. Median
#       3. Geometric Mean
#       4. Trimmed Mean (10%)
#       5. Geometric Mean of Odds
#
# Output:
#   - step2_individual_aggregates_long.csv
#
# ---------------------------------------------------------------------------------------
# Step 3 — Evaluate Aggregation Methods
#
# Inputs:
#   - step2_individual_aggregates_long.csv (output from Step 2)
#   - rct-a-questions-answers.csv (for resolved outcomes)
#
# Process:
#   - For each question, selects the final aggregated forecast vector before resolution.
#   - Compares against the actual resolved outcome.
#   - Calculates:
#       * Brier score (probability squared error)
#       * Log-loss (penalizes extreme wrong probabilities)
#       * Ordered Brier score (for ordinal questions)
#   - Summarizes average scores and win counts per method.
#
# Output:
#   - step3_method_summary.csv
#
# ---------------------------------------------------------------------------------------
# Step 4 — Improved Aggregation Method
#
# Inputs:
#   - rct-a-prediction-sets.csv
#   - rct-a-questions-answers.csv
#   - step3_method_summary.csv (output from Step 3)
#
# Process:
#   - Uses the best pooling type per question (mean for categorical, geometric for ordinal).
#   - Adds modest tilts:
#       * Skill tilt (bonus for historically accurate forecasters)
#       * Participation tilt (bonus for steady contributors)
#       * Freshness tilt (preference for recent updates)
#   - Adds safety cushion (≤1%) for thin or highly split days.
#   - Applies extremization (γ = 1.10 categorical, γ = 1.05 ordinal).
#
# Outputs:
#   - step4_method_summary.csv (overall averages)
#   - step4_per_question.csv (detailed per-question results)
#
# ---------------------------------------------------------------------------------------
# Notes:
#   - Outputs are written to the same working directory where the script is run.
#   - Do not delete or move outputs, as later steps rely on them.
# =======================================================================================


# =======================================================================================
# STEP 2 — Aggregate Individual Forecasts into Daily Distributions
# =======================================================================================
# Goal of this script:
#   - Read the raw, individual forecasts file (prediction_sets).
#   - For each question and each calendar scoring day, keep only the LAST forecast
#     that each person made before 14:01 US/Eastern (the daily cutoff defined by HFC).
#   - Combine those "last forecasts of the day" across people using 5 ways:
#       1) RawMean
#       2) Median
#       3) GeometricMean
#       4) TrimmedMean10pct   (drops top 10% and bottom 10% before averaging)
#       5) GeometricMeanOfOdds
#   - Write one row per (question, day, method) with a single text field listing
#     all answers and their probabilities as a JSON string (e.g., {"Yes":0.700,"No":0.300}).
#   - Include how many people contributed that day (forecaster count).
#
# How to run:
#   1) Place this script in the SAME folder as the HFC RCTA CSVs (or change DATA_DIR below).
#   2) Install dependencies once:  pip install pandas numpy
#   3) Run:  python step2_forecaster_aggregates.py
#
# Files used:
#   - rct-a-prediction-sets.csv   (individual forecasts; used here)
#   - rct-a-questions-answers.csv (question text, answer labels/order, flags; used here)
#   - rct-a-daily-forecasts.csv   (system-level snapshot; NOT used for Step 2)
# =======================================================================================

# ------------------------- Imports -------------------------
from pathlib import Path                 # lets us refer to files/folders safely across OSes
import numpy as np                       # provides fast math (means, logs, arrays)
import pandas as pd                      # reads/writes CSVs and handles tables of data
import warnings                          # allows us to hide harmless runtime warnings
import json                              # used to emit "answer distribution" as compact JSON

warnings.filterwarnings("ignore", category=RuntimeWarning)  # hide harmless "empty slice" warnings

# ------------------------- Configuration (edit here if needed) -------------------------
DATA_DIR = Path(".")                     # "." means: look for files in the current folder
# If your CSVs live elsewhere, change "." to that folder, e.g.: Path("D:/HFC/RCTA")

PREDICTION_SETS_CSV   = DATA_DIR / "rct-a-prediction-sets.csv"   # individual forecasts CSV
QUESTIONS_ANSWERS_CSV = DATA_DIR / "rct-a-questions-answers.csv" # question + answers metadata

OUT_CSV = DATA_DIR / "step2_individual_aggregates_long.csv"      # our final output CSV file. This file automatically saves in the current working directory. Please enrure you don't change it's location unless you change your working directory ("."). If you change your working directory, make sure all the original dataverse files along with this output csv and scripts are moved together.

CUTOFF_HOUR = 14                         # daily cutoff hour in Eastern time (14 = 2 PM)
CUTOFF_MIN  = 1                          # daily cutoff minute in Eastern time (:01)
CHUNKSIZE   = 1_000_000                  # process the big CSV in chunks (saves memory)

# ------------------------- Helper functions (small, focused tasks) -------------------------
def trimmed_mean(a, trim=0.10):
    a = np.asarray(a, float)             # turn the input list into a numeric array
    a = a[~np.isnan(a)]                  # drop any missing values (NaN)
    if a.size == 0:                      # if nothing left, return NaN
        return np.nan
    a.sort()                             # sort the numbers from low to high
    k = int(np.floor(trim * a.size))     # how many values to remove at each end (10%)
    kept = a[k:a.size - k]               # keep the middle part after trimming
    return kept.mean() if kept.size else np.nan  # average the kept part, or NaN if empty

def geometric_mean(prob_list):
    p = np.asarray(prob_list, float)     # convert to numeric array
    p = p[(~np.isnan(p)) & (p > 0)]      # keep only positive, non-missing numbers
    return float(np.exp(np.log(p).mean())) if p.size else np.nan  # log/exp trick to multiply safely

def renormalize_vector(vec):
    vals = [v for v in vec.values() if v is not None and np.isfinite(v)]  # keep valid numbers
    s = sum(vals)                                                         # sum the valid numbers
    if s <= 0:                                                            # if nothing usable
        return {k: np.nan for k in vec}                                   # return NaNs
    return {k: (float(vec[k]) / s if (vec[k] is not None and np.isfinite(vec[k])) else np.nan)
            for k in vec}                                                 # divide all by the sum so they add to 1

def round_vector_sum1(vec, order, decimals=3):
    if not vec:                                                            # if empty, just return it
        return {}
    keys = [k for k in order if k in vec] or list(vec.keys())              # enforce a stable label order
    vals = [vec[k] for k in keys]                                          # get the numbers in that order
    safe = [0 if (v is None or not np.isfinite(v)) else float(v) for v in vals]  # replace bad values with 0
    total = sum(safe)                                                      # sum after cleaning
    if total <= 0:                                                         # if sum is zero, cannot scale
        return {k: np.nan for k in keys}                                   # return NaNs
    safe = [v / total for v in safe]                                       # scale so they add to 1
    rounded = [round(v, decimals) for v in safe[:-1]]                      # round all but the last
    last = round(1.0 - sum(rounded), decimals)                             # make last one "fill the gap" to 1.000
    last = max(0.0, min(1.0, last))                                        # keep it inside [0, 1]
    out = dict(zip(keys[:-1], rounded))                                    # rebuild into a dictionary
    out[keys[-1]] = last                                                   # add the last value
    return out                                                             # return rounded values

def utc_to_scoring_day_str(utc_series):
    ts_utc = pd.to_datetime(utc_series, utc=True, errors="coerce")         # parse text into UTC timestamps
    ts_et  = ts_utc.dt.tz_convert("US/Eastern")                            # convert times into US/Eastern zone
    after_cutoff = ((ts_et.dt.hour > CUTOFF_HOUR) |                        # True if after the cutoff hour
                    ((ts_et.dt.hour == CUTOFF_HOUR) & (ts_et.dt.minute >= CUTOFF_MIN)))  # or at 14:01 or later
    date_et = ts_et.dt.date                                                # take only the calendar date (Eastern)
    scoring = pd.to_datetime(date_et) + pd.to_timedelta(after_cutoff.astype(int), unit="D")  # next day if after cutoff
    return scoring.dt.strftime("%Y-%m-%d")                                 # return "YYYY-MM-DD" strings

def to_distribution_string(vec, order):
    """
    Build a compact JSON string mapping answer label -> probability, using the
    provided 'order' for stable key ordering.
    Step 3 can simply parse this with json.loads(row["answer distribution"]).
    """
    out = {}
    for lbl in order:                                                      # follow the chosen label order
        v = vec.get(lbl, np.nan)                                           # get probability for this answer
        num = 0.0 if (v is None or not np.isfinite(v)) else float(v)       # replace bad values with 0.0 for display
        out[str(lbl)] = num                                                # ensure string keys
    # Compact JSON, ASCII (a system that assigns numeric codes to characters like letters, digits, and symbols so computers can represent and process text) 
    # preserved when possible; separators remove spaces for smaller files
    return json.dumps(out, ensure_ascii=False, separators=(',', ':'))

# ------------------------- Load question/answer metadata once -------------------------
_qna = pd.read_csv(QUESTIONS_ANSWERS_CSV, low_memory=False).drop_duplicates()    # read the metadata table

answers_by_q = (                                                              
    _qna.sort_values(["discover question id", "answer sort order"])             # use official answer order per question
        .groupby("discover question id")["answer name"]                         # group rows by question id
        .apply(lambda s: [str(x) for x in s.tolist()])                          # collect ordered answer names as a list
        .to_dict()                                                              # convert to dictionary: qid -> [answers...]
)

q_label_lookup = {                                                             # quick lookup for name and ordinal flag
    str(q): (qn, uo)
    for q, qn, uo in _qna[["discover question id", "question name", "use ordinal scoring"]]
        .itertuples(index=False, name=None)
}

# ------------------------- PASS 1: find the LAST update for each person per question-day -------------------------
# This step scans through all the forecasts and keeps only the most recent prediction that each forecaster made for each question on each day. 
# If someone updated their forecast multiple times during the same day for the same question, only their latest update is carried forward. 
# This ensures that when aggregating, we are using the final opinion each person expressed on that day rather than counting earlier drafts or intermediate guesses.
ps_cols_pass1 = [                  # only read needed columns for speed
    "prediction set id",           # id that ties together the full vector submitted at one time
    "membership guid",             # unique forecaster (person) id
    "discover question id",        # question id
    "updated at",                  # when the forecast was saved (UTC)
    "prediction id",               # individual row id (used to break exact timestamp ties)
    "answer id",                   # not used in pass1 logic, safe to have
    "forecasted probability",      # used to filter to valid [0,1]
]

last_update = {}                                                                # (qid, scoring_day, person) -> (timestamp, pred_id, set_id)

for chunk in pd.read_csv(PREDICTION_SETS_CSV, usecols=ps_cols_pass1, chunksize=CHUNKSIZE, low_memory=False):
    p = pd.to_numeric(chunk["forecasted probability"], errors="coerce")         # convert to numbers (NaN if bad)
    sub = chunk.loc[p.between(0, 1, inclusive="both"), ps_cols_pass1].copy()    # keep only 0..1 forecasts
    if sub.empty:                                                               # if this chunk has nothing valid
        continue                                                                # skip to next chunk
    sub["scoring_day"] = utc_to_scoring_day_str(sub["updated at"])              # map each row to its scoring day
    for _, row in sub.iterrows():                                               # go row by row to track the "last" per key
        qid  = str(row["discover question id"])                                 # question id as string
        sd   = str(row["scoring_day"])                                          # scoring day string
        m    = str(row["membership guid"])                                      # person id as string
        upd  = pd.to_datetime(row["updated at"], utc=True, errors="coerce")     # exact timestamp for ordering
        pid  = row["prediction id"]                                             # tie-breaker within same timestamp
        psid = row["prediction set id"]                                         # the set id (full answer vector) to keep
        key  = (qid, sd, m)                                                     # our grouping key
        best = last_update.get(key)                                             # what we currently think is the last
        if (best is None) or (upd > best[0]) or (upd == best[0] and pid > best[1]):  # keep the most recent (tie → higher pid)
            last_update[key] = (upd, pid, psid)                                  # remember the winner

# ------------------------- PASS 2: rebuild each chosen person's final probability vector -------------------------
# This step takes the last forecast kept from Pass 1 and reconstructs it into a complete probability vector across all possible answers for that question. 
# That means for each person on each question-day, we now have their final distribution of probabilities (e.g., “Yes = 0.7, No = 0.3”). 
# This makes sure every forecaster’s final update is represented in a consistent format that can be directly compared and aggregated with others.
from collections import defaultdict                                             # gives us easy "set default" dicts

chosen_psid = {k: v[2] for k, v in last_update.items()}                         # extract only the chosen set ids
person_vectors = {}                                                             # (qid, day, person) -> {answer_label: probability}
people_by_qday = defaultdict(set)                                               # (qid, day) -> set of unique persons who contributed

ps_cols_pass2 = [                                                               # columns needed to rebuild full vectors
    "prediction set id", "membership guid", "discover question id",
    "answer id", "answer name", "forecasted probability", "updated at"
]

for chunk in pd.read_csv(PREDICTION_SETS_CSV, usecols=ps_cols_pass2, chunksize=CHUNKSIZE, low_memory=False):
    p = pd.to_numeric(chunk["forecasted probability"], errors="coerce")         # convert to numeric
    sub = chunk.loc[p.between(0, 1, inclusive="both"), ps_cols_pass2].copy()    # keep only valid probabilities
    if sub.empty:                                                               # if nothing valid, skip
        continue
    sub["scoring_day"] = utc_to_scoring_day_str(sub["updated at"])              # compute scoring day again
    for _, row in sub.iterrows():                                               # build vectors only for chosen set ids
        qid  = str(row["discover question id"])                                 # question id (string)
        sd   = str(row["scoring_day"])                                          # scoring day (string)
        m    = str(row["membership guid"])                                      # person id (string)
        psid = row["prediction set id"]                                         # this row's set id
        if chosen_psid.get((qid, sd, m)) != psid:                               # if this set is not the chosen "last" one
            continue                                                            # skip it
        # Build a clean label for the answer option (always a string, never NaN)
        name_raw = row.get("answer name")                                       # try the human-friendly answer name
        if pd.notna(name_raw) and str(name_raw).strip() != "":                  # if it exists and is not blank
            label = str(name_raw).strip()                                       # use the clean name
        else:
            label = str(row.get("answer id")).strip()                           # otherwise fall back to the answer id
        # Store this answer's probability in the person's final vector for that question-day
        person_vectors.setdefault((qid, sd, m), {})[label] = float(row["forecasted probability"])
        # Record that this person contributed to (question, day) so we can count unique forecasters
        people_by_qday[(qid, sd)].add(m)

# After vectors are built, handle Yes/No edge cases and clip to avoid exact 0 or 1 (for geometric methods)
CLIP_MIN, CLIP_MAX = 1e-6, 1 - 1e-6                                            # tiny margins away from 0 and 1

for key, vec in list(person_vectors.items()):                                   # go through each person's vector
    labels_lower = {str(k).strip().lower() for k in vec.keys()}                 # lowercased set of labels (safe str())
    if labels_lower & {"yes", "no"}:                                            # if this looks like a Yes/No question
        if "yes" in labels_lower and "no" not in labels_lower:                  # only "Yes" present → add "No" = 1 - Yes
            yes_key = [k for k in vec if str(k).strip().lower() == "yes"][0]    # find the exact "Yes" key
            vec["No"] = 1.0 - float(vec[yes_key])                               # compute the complement for "No"
        elif "no" in labels_lower and "yes" not in labels_lower:                # only "No" present → add "Yes" = 1 - No
            no_key = [k for k in vec if str(k).strip().lower() == "no"][0]      # find the exact "No" key
            vec["Yes"] = 1.0 - float(vec[no_key])                               # compute the complement for "Yes"
    # Clip away from exact 0 and 1 (stability for geometric operations), then renormalize to sum to 1
    clipped = {ans: (min(CLIP_MAX, max(CLIP_MIN, float(p))) if np.isfinite(p) else np.nan)
               for ans, p in vec.items()}                                       # apply clipping or NaN
    person_vectors[key] = renormalize_vector(clipped)                            # scale so values add up to 1

# Group all person vectors by (question, day) so we can aggregate across people
vectors_by_qday = defaultdict(list)                                             # maps (qid, day) -> list of person vectors
for (qid, sd, m), vec in person_vectors.items():                                # go through each person's vector
    vectors_by_qday[(qid, sd)].append(vec)                                      # add it to that question-day’s pile

# ------------------------- Geometric Mean of Odds (vector version) -------------------------
def vector_geometric_mean_of_odds(person_vecs, ordered_labels):
    all_labels = set().union(*[v.keys() for v in person_vecs]) if person_vecs else set()  # collect all labels present
    if not all_labels:                                                         # if nothing there, return empty
        return {}
    out_order = ordered_labels or sorted(all_labels)                           # use official order if provided
    gm_p = {lbl: geometric_mean([vec.get(lbl, np.nan) for vec in person_vecs]) # geometric mean per answer label
            for lbl in out_order}
    ref = out_order[-1]                                                        # choose the last label as the reference
    gm_ref = gm_p.get(ref, np.nan)                                             # geometric mean for the reference label
    if not (gm_ref is not None and np.isfinite(gm_ref) and gm_ref > 0):        # if bad ref, just renormalize gm_p
        return renormalize_vector(gm_p)
    odds = {lbl: ((val / gm_ref) if (val is not None and np.isfinite(val) and val > 0) else np.nan)
            for lbl, val in gm_p.items()}                                      # convert all labels into odds vs reference
    odds[ref] = 1.0                                                            # reference has odds of exactly 1
    tot = sum(v for v in odds.values() if v is not None and np.isfinite(v))    # total odds mass
    return {k: v / tot for k, v in odds.items()} if tot > 0 else {k: np.nan for k in odds}  # normalize to probabilities

# ------------------------- Build final output rows -------------------------
rows_out = []                                                                  # we collect rows here, then make a DataFrame

for (qid, sd), vecs in vectors_by_qday.items():                                # for each question-day
    n_people = len(people_by_qday[(qid, sd)])                                  # how many unique forecasters contributed
    qname, uo = q_label_lookup.get(qid, (np.nan, np.nan))                      # get question text and ordinal flag
    all_ans = answers_by_q.get(qid,                                            # preferred answer label order for printing
                               sorted(set().union(*[v.keys() for v in vecs]) if vecs else []))

    per_answer_values = {lbl: [v.get(lbl, np.nan) for v in vecs] for lbl in all_ans}  # collect all people’s numbers per answer

    raw_mean = renormalize_vector({lbl: float(np.nanmean(vals))  for lbl, vals in per_answer_values.items()})  # simple average
    median   = renormalize_vector({lbl: float(np.nanmedian(vals)) for lbl, vals in per_answer_values.items()}) # middle value
    geo      = renormalize_vector({lbl: geometric_mean(vals)      for lbl, vals in per_answer_values.items()}) # geometric mean
    trimmed  = renormalize_vector({lbl: trimmed_mean(vals, 0.10)  for lbl, vals in per_answer_values.items()}) # outlier-resistant mean
    gmoo     = renormalize_vector(vector_geometric_mean_of_odds(vecs, all_ans))                                # geometric mean of odds

    def ensure_yes_no(vec):                                                    # helper: if only Yes or only No appears, add the other side
        if len(vec) == 1:                                                      # if there is only one label in the dict
            only_key = next(iter(vec))                                         # get that one label
            only_label_lower = str(only_key).strip().lower()                   # lowercased label text
            only_val = vec[only_key]                                           # the probability value
            if np.isfinite(only_val) and only_label_lower in ("yes", "no"):    # only if it's a Yes/No style
                if only_label_lower == "yes":                                  # if only "Yes" provided
                    return {"Yes": float(only_val), "No": 1.0 - float(only_val)}  # add "No" as complement
                else:                                                          # if only "No" provided
                    return {"Yes": 1.0 - float(only_val), "No": float(only_val)}  # add "Yes" as complement
        return vec                                                             # otherwise, return unchanged

    raw_mean = ensure_yes_no(raw_mean)                                         # apply Yes/No helper if needed
    median   = ensure_yes_no(median)
    geo      = ensure_yes_no(geo)
    trimmed  = ensure_yes_no(trimmed)
    gmoo     = ensure_yes_no(gmoo)

    if any(set(map(lambda k: str(k).lower(), v.keys())) == {"yes", "no"}       # if any method is clean Yes/No
           for v in [raw_mean, median, geo, trimmed, gmoo]):
        out_order = ["Yes", "No"]                                              # enforce a consistent Yes/No order
        for vec in (raw_mean, median, geo, trimmed, gmoo):                     # and ensure both keys exist
            for lbl in out_order:
                vec.setdefault(lbl, np.nan)                                    # add missing key with NaN if absent
    else:
        out_order = all_ans                                                    # otherwise use the question’s official order

    raw_mean_r = round_vector_sum1(raw_mean, out_order, 3)                     # round to 3 decimals, keep sum = 1.000
    median_r   = round_vector_sum1(median,   out_order, 3)
    geo_r      = round_vector_sum1(geo,      out_order, 3)
    trimmed_r  = round_vector_sum1(trimmed,  out_order, 3)
    gmoo_r     = round_vector_sum1(gmoo,     out_order, 3)

    for method_name, vec in [                                                  # write one row per aggregation method
        ("RawMean",             raw_mean_r),
        ("Median",              median_r),
        ("GeometricMean",       geo_r),
        ("TrimmedMean10pct",    trimmed_r),
        ("GeometricMeanOfOdds", gmoo_r),
    ]:
        dist_str = to_distribution_string(vec, out_order)                       # JSON string for "answer distribution"
        rows_out.append({                                                       # collect the final row fields
            "scoring_day": sd,                         # calendar day (Eastern) used for scoring
            "discover question id": qid,              # question id (string)
            "question name": qname,                   # the human-readable question text
            "use ordinal scoring": uo,                # True/False or 0/1 flag from metadata
            "aggregation method": method_name,        # which of the five methods we used here
            "answer distribution": dist_str,          # JSON, e.g., {"Yes":0.700,"No":0.300}
            "forecaster count": n_people,             # number of unique people included this day
        })

# ------------------------- Save CSV -------------------------
out_df = pd.DataFrame(rows_out).sort_values(                                   # turn the rows into a table and sort them
    ["scoring_day", "discover question id", "aggregation method"]              # stable, readable ordering
)

out_df = out_df[                                                               # keep ONLY these columns and in this order
    ["scoring_day",
     "discover question id",
     "question name",
     "use ordinal scoring",
     "aggregation method",
     "answer distribution",
     "forecaster count"]
]

out_df.to_csv(OUT_CSV, index=False)                                            # write the CSV without the extra index column
print(f"[DONE] Wrote {len(out_df):,} rows × {out_df.shape[1]} columns to {OUT_CSV}")  # friendly message so you know it worked



# ======================================================================================= 
# STEP 3 — Evaluate Step-2 Daily Aggregates (single summary CSV)  # High-level task: score Step-2 aggregates and summarize by method
#   • Brier score is now the *multi-class* Brier: sum_k (p_k - o_k)^2 / K  # Uses multi-class (averaged across K classes)
#   • Probabilities from Step-2 are clipped to [EPS, 1] and renormalized before scoring  # Stabilizes scoring; avoids log(0)
#   • Writes one output file: step3_method_summary.csv - keep the location of the new created file unchanged unless you change your working directory ("."). 
# If you change your working directory, make sure all the original dataverse files along with this output csv and scripts are moved together.
# ======================================================================================= 

from pathlib import Path  # Filesystem path handling that is OS-safe
import pandas as pd       # Dataframes for CSV I/O and analysis
import numpy as np        # Numerical arrays and math utilities
import json               # Parse JSON-formatted probability vectors from Step-2
import math               # Scalar math (e.g., log for log-loss)
import warnings           # Control or silence non-critical warnings

warnings.filterwarnings("ignore", category=FutureWarning)  # Silence pandas/numpy future warnings for clean output

# ------------------------- Config -------------------------  # File locations and constants
DATA_DIR = Path(".")  # Base directory. "." means current working directory where CSVs are located
STEP2_CSV              = DATA_DIR / "step2_individual_aggregates_long.csv"   # Input: Step-2 per-day aggregate forecasts
QUESTIONS_ANSWERS_CSV  = DATA_DIR / "rct-a-questions-answers.csv"            # Input: question text, answers, resolution info
PREDICTION_SETS_CSV    = DATA_DIR / "rct-a-prediction-sets.csv"   # fallback for winners/times  # Optional fallback source
OUT_SUMMARY            = DATA_DIR / "step3_method_summary.csv"    # final output CSV file. This file automatically saves in the current working directory. Please enrure you don't change it's location unless you change your working directory ("."). If you change your working directory, make sure all the original dataverse files along with this output csv and scripts are moved together.

# smoothing to keep logloss finite and numerically stable  # Tiny epsilon to avoid zero probabilities
EPS = 1e-12  # Small positive constant used when clipping probabilities

# ------------------------- Helpers -------------------------  # Utility functions for normalization and scoring
def norm_label(x: str) -> str:  # Normalize label strings so minor formatting differences don't break matches
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""  # Treat None/NaN as empty label
    s = str(x).strip().lower()  # Lowercase and trim surrounding whitespace
    # collapse multiple spaces, remove some punctuation that varies across files
    s = s.replace("$", "").replace(",", "")  # Remove $ and commas that may appear sporadically
    s = " ".join(s.split())  # Collapse repeated spaces into single spaces
    return s  # Return the canonicalized label

def parse_answer_dist(cell):  # Convert a Step-2 "answer distribution" cell into dict[label->prob]
    """
    Parse Step-2 'answer distribution' which is now JSON like:
        {"Yes":0.113,"No":0.887}
    but also support the pipe format:
        "Yes" 0.113 | "No" 0.887
    Returns dict[str,float]
    """  # Docstring describes supported formats
    if isinstance(cell, dict):
        d = cell  # Already a dict: accept as-is
    else:
        txt = str(cell).strip()  # Convert to string and trim
        d = {}  # Prepare output mapping
        # Try JSON first
        try:
            d = json.loads(txt)  # Attempt JSON parse
            if isinstance(d, list): 
                d = dict(d)  # Convert list pairs to dict if encountered
        except Exception:
            # fallback: "A" 0.1 | "B" 0.9
            parts = [p.strip() for p in txt.split("|") if p.strip()]  # Split by pipe into segments
            for p in parts:
                try:
                    # expect: "Label" number
                    if p.startswith('"'):
                        lab, num = p.split('" ')[0] + '"', p.split('" ')[1]  # Separate label and numeric part
                        lab = lab.strip('"')  # Remove surrounding quotes from label
                    else:
                        # no quotes variant
                        lab, num = p.rsplit(" ", 1)  # Split on last space into label and number
                    d[lab] = float(num)  # Store parsed probability
                except Exception:
                    continue  # Skip malformed segments silently

    # numeric clean-up + smoothing + renormalization  # Ensure numeric, finite, clipped, renormalized
    dd = {}  # Cleaned mapping label->float
    for k, v in d.items():
        try:
            fv = float(v)  # Convert each value to float
        except Exception:
            fv = np.nan  # Mark unparsable entries as NaN
        dd[str(k)] = fv  # Store under stringified key

    # replace non-finite with NaN, then clip to [EPS, 1], renormalize  # Build array for vectorized operations
    vals = []  # Collect numeric values preserving order of keys
    for k, v in dd.items():
        if v is None or not np.isfinite(v):
            vals.append(np.nan)  # Non-finite becomes NaN
        else:
            vals.append(v)  # Keep finite value
    arr = np.array(vals, float)  # Convert to NumPy array

    # if everything is bad, return empty  # Guard against vectors with no usable values
    if np.all(~np.isfinite(arr)):
        return {}  # Empty dict signals missing distribution

    # clip and renormalize  # Enforce minimum EPS and normalize to sum to 1
    arr = np.where(np.isfinite(arr), np.maximum(arr, EPS), np.nan)  # Clip finite entries; keep NaN otherwise
    s = np.nansum(arr)  # Sum ignoring NaN
    if s <= 0 or not np.isfinite(s):
        return {}  # Invalid total → empty result
    arr = arr / s  # Normalize vector to unit sum
    return dict(zip(dd.keys(), arr))  # Reconstruct dict with same key order

def winner_from_qna(qna):  # Determine winners from the Q&A file
    """
    Get per-question resolution winner label and resolution time from the Q&A CSV.
    Returns DataFrame with columns:
      discover question id, winner_label, resolved_at (UTC string)
    """  # Docstring preserved
    # Any answer with resolved probability > 0 is considered resolved; pick max if multiple.
    qna = qna.copy()  # Avoid mutating the original DataFrame
    qna["answer resolved probability"] = pd.to_numeric(
        qna.get("answer resolved probability"), errors="coerce"
    )  # Ensure numeric probabilities, non-numeric → NaN
    qna["answer resolved at"] = pd.to_datetime(
        qna.get("answer resolved at"), errors="coerce", utc=True
    )  # Parse timestamps to UTC-aware datetimes

    # For each question, pick answer with max resolved probability
    def pick_winner(g):  # Helper: choose the label with highest resolved probability
        g2 = g.dropna(subset=["answer resolved probability"])  # Keep rows with valid probability
        if g2.empty:
            return pd.Series({"winner_label": np.nan, "resolved_at": pd.NaT})  # No info → missing
        # pick the highest resolved prob (ties → first)
        idx = g2["answer resolved probability"].astype(float).idxmax()  # Index of maximum value
        row = g2.loc[idx]  # Retrieve that row
        return pd.Series({
            "winner_label": row.get("answer name"),  # Store winning answer label
            "resolved_at": row.get("answer resolved at")  # Store its resolution time
        })

    w = (qna
         .groupby("discover question id", as_index=False)
         .apply(pick_winner))  # Apply per-question selection
    # pandas >= 2.1 adds grouping cols; ensure proper columns
    if "discover question id" not in w.columns:
        w = w.reset_index().rename(columns={"level_0":"discover question id"})  # Normalize column names
    return w[["discover question id", "winner_label", "resolved_at"]]  # Return compact table

def winner_from_prediction_sets(ps):  # Fallback winner extraction from prediction-sets file
    """
    Fallback: infer winners and resolution times from prediction sets file.
    We look for answer-level resolved probability/time columns mirrored there.
    """  # Docstring preserved
    ps = ps.copy()  # Work on a copy to avoid side effects
    ps["answer resolved probability"] = pd.to_numeric(
        ps.get("answer resolved probability"), errors="coerce"
    )  # Coerce to numeric
    ps["answer resolved at"] = pd.to_datetime(
        ps.get("answer resolved at"), errors="coerce", utc=True
    )  # Parse times to UTC

    def pick_winner(g):  # Same selection logic as in Q&A-based function
        g2 = g.dropna(subset=["answer resolved probability"])  # Filter valid rows
        if g2.empty:
            return pd.Series({"winner_label": np.nan, "resolved_at": pd.NaT})  # Missing info
        idx = g2["answer resolved probability"].astype(float).idxmax()  # Index of max
        row = g2.loc[idx]  # Corresponding row
        return pd.Series({
            "winner_label": row.get("answer name"),  # Label for winner
            "resolved_at": row.get("answer resolved at")  # Resolution timestamp
        })

    w = (ps
         .groupby("discover question id", as_index=False)
         .apply(pick_winner))  # Apply per-question
    if "discover question id" not in w.columns:
        w = w.reset_index().rename(columns={"level_0":"discover question id"})  # Ensure id column exists
    return w[["discover question id", "winner_label", "resolved_at"]]  # Compact output

def multiclass_brier(prob_dict, winner_label):  # Compute multi-class Brier score scaled by K
    """
    Multi-class Brier with scaling by K:
        BS = (1/K) * sum_k (p_k - o_k)^2
    where o_k is 1 for the winner, else 0.
    """  # Docstring preserved
    if not prob_dict or winner_label == "" or winner_label is None:
        return np.nan  # Missing inputs yield NaN
    # normalize keys
    keys = list(prob_dict.keys())  # Labels present in the distribution
    K = len(keys)  # Number of classes
    winner_norm = norm_label(winner_label)  # Canonicalized winner label
    # construct o_k
    sse = 0.0  # Sum of squared errors accumulator
    for k in keys:  # Iterate each class
        ok = 1.0 if norm_label(k) == winner_norm else 0.0  # Indicator for true class
        pk = float(prob_dict.get(k, 0.0))  # Predicted probability for this class
        sse += (pk - ok) ** 2  # Add squared deviation
    return sse / max(K, 1)  # Average over K classes

def ordered_brier(prob_dict, winner_label, ordered_labels):  # Compute ordered Brier (CRPS-like) when labels have order
    """
    Ordered Brier Score (CRPS-like) normalized by K-1.
    If ordered_labels is missing or K < 2, falls back to multiclass_brier.
    """  # Docstring preserved
    if not ordered_labels or len(ordered_labels) < 2:
        return multiclass_brier(prob_dict, winner_label)  # Fallback when order not defined

    # ensure full vector in the given order with smoothing/renorm already applied
    p = np.array([float(prob_dict.get(lbl, 0.0)) for lbl in ordered_labels], float)  # Vector aligned to official order
    p = np.where(np.isfinite(p), p, 0.0)  # Replace non-finite with zeros
    s = p.sum()  # Sum of probabilities
    if s <= 0:
        return np.nan  # Invalid distribution
    p = p / s  # Normalize to unit sum

    # cumulative distributions
    F = np.cumsum(p)  # Cumulative predicted distribution
    winner_norm = norm_label(winner_label)  # Canonicalized winner label
    # one-hot for true outcome in order
    try:
        j = [norm_label(x) for x in ordered_labels].index(winner_norm)  # Index of true class in order
    except ValueError:
        # if the label isn't found, fall back
        return multiclass_brier(prob_dict, winner_label)  # Fallback if winner not in label list

    O = np.zeros_like(F)  # Cumulative truth vector
    O[j:] = 1.0  # Step function from true class onward
    # normalize by (K-1)
    K = len(ordered_labels)  # Number of ordered classes
    return np.sum((F - O) ** 2) / (K - 1)  # Average squared difference of cumulative distributions

def neg_log_loss(prob_dict, winner_label):  # Compute natural-log loss from predicted distribution
    """
    Log loss using natural log. We clip to [EPS, 1] and renormalize in parse_answer_dist,
    so here we just read the winner probability and do -log(p).
    """  # Docstring preserved
    if not prob_dict or winner_label == "" or winner_label is None:
        return np.nan  # Missing inputs yield NaN
    winner_norm = norm_label(winner_label)  # Canonicalized true label
    p = None  # Placeholder for winner probability
    for k, v in prob_dict.items():  # Scan entries to find winner
        if norm_label(k) == winner_norm:
            p = float(v)  # Extract predicted probability for winner
            break
    if p is None or not np.isfinite(p) or p <= 0.0:
        p = EPS  # Guardrail to avoid log(0)
    return -math.log(p)  # Negative log-likelihood

def tie_awards(values):  # Split one "win" evenly across tied best methods for one question
    """
    Given a dict method -> score for a single question,
    return dict method -> fractional wins (ties split evenly).
    We award 1.0 total point across tied best methods.
    """  # Docstring preserved
    finite = {m: v for m, v in values.items() if np.isfinite(v)}  # Filter to finite scores only
    if not finite:
        return {m: 0.0 for m in values}  # No finite scores → zero awards
    best = min(finite.values())  # Lower is better for error metrics
    winners = [m for m, v in finite.items() if abs(v - best) < 1e-12]  # Methods tied at best score
    share = 1.0 / len(winners)  # Fractional award per winner
    out = {m: (share if m in winners else 0.0) for m in values}  # Map each method to its fractional win
    return out  # Return awards for this question

# ------------------------- Load data -------------------------  # Read required CSVs and normalize keys
step2 = pd.read_csv(STEP2_CSV, low_memory=False)  # Load Step-2 aggregate forecasts
qna   = pd.read_csv(QUESTIONS_ANSWERS_CSV, low_memory=False)  # Load Q&A metadata and outcomes
try:
    ps    = pd.read_csv(PREDICTION_SETS_CSV, low_memory=False, usecols=[
        "discover question id","answer name","answer resolved probability","answer resolved at"
    ])  # Load minimal columns as fallback winner source
except Exception:
    ps = pd.DataFrame(columns=["discover question id","answer name","answer resolved probability","answer resolved at"])  # Empty fallback if file absent

# Normalize key columns  # Ensure consistent string keys for joins/grouping
step2["discover question id"] = step2["discover question id"].astype(str)  # Cast to string
qna["discover question id"]   = qna["discover question id"].astype(str)    # Cast to string
if not ps.empty:
    ps["discover question id"] = ps["discover question id"].astype(str)  # Cast to string if fallback is present

# Get winners & resolution times (Q&A first, fallback to Prediction Sets)  # Prefer Q&A; use PS only when needed
w_qna = winner_from_qna(qna)  # Winner table derived from Q&A
w_ps  = winner_from_prediction_sets(ps) if not ps.empty else pd.DataFrame(columns=w_qna.columns)  # Fallback winners

w_all = (w_qna
         .merge(w_ps, on="discover question id", how="outer", suffixes=("_qna","_ps")))  # Outer join to combine sources

def choose_winner(row):  # Row-wise resolver: prefer Q&A; else fallback to PS
    lbl = row.get("winner_label_qna")  # Candidate label from Q&A
    t   = row.get("resolved_at_qna")   # Candidate time from Q&A
    if pd.isna(lbl) or (isinstance(lbl, float) and pd.isna(lbl)):
        lbl = row.get("winner_label_ps")  # Fallback label from PS
        t   = row.get("resolved_at_ps")   # Fallback time from PS
    return pd.Series({"winner_label": lbl, "resolved_at": t})  # Unified winner info

winners = w_all.assign(dummy=1).apply(choose_winner, axis=1)  # Apply chooser across rows
winners["discover question id"] = w_all["discover question id"]  # Restore id column after apply
winners["resolved_at"] = pd.to_datetime(winners["resolved_at"], errors="coerce", utc=True)  # Parse timestamps to UTC

# Keep only questions with a winner + resolution time  # Filter incomplete records
winners = winners.dropna(subset=["winner_label", "resolved_at"])  # Require both fields present

# Attach ordered labels (for ordered Brier) from Q&A official order  # Build mapping qid → ordered answer labels
answers_by_q = (qna
    .sort_values(["discover question id", "answer sort order"])  # Sort answers in official order
    .groupby("discover question id")["answer name"]
    .apply(lambda s: [str(x) for x in s.tolist()])  # Convert to list of strings
    .to_dict())  # Dictionary of ordered labels by question id

use_ord = dict(qna.groupby("discover question id")["use ordinal scoring"].max())  # Map qid → ordinal flag (any True → True)

# Merge Step-2 with winners, and keep only the last scoring_day <= resolution date (US/Eastern cutoff already applied in Step-2)  # Align forecasts with outcomes
step2["scoring_day"] = pd.to_datetime(step2["scoring_day"], errors="coerce").dt.date  # Day from Step-2
winners["resolved_date_et"] = winners["resolved_at"].dt.tz_convert("US/Eastern").dt.date  # Resolution day in ET

df = (step2.merge(winners[["discover question id","winner_label","resolved_date_et"]],
                  on="discover question id", how="inner"))  # Join forecasts to winners

# filter to days <= resolution  # Keep only forecasts on/before resolution day
df = df[df["scoring_day"] <= df["resolved_date_et"]]  # Enforce pre-resolution condition

# last pre-resolution day per question & method  # Rank days within each (qid, method)
df["day_rank"] = (df
    .groupby(["discover question id","aggregation method"])["scoring_day"]
    .rank(method="first", ascending=True))  # Rank 1..N by date

# keep max rank (last day)  # Identify final pre-resolution day indices
last_day_idx = (df
    .groupby(["discover question id","aggregation method"])["scoring_day"]
    .idxmax())  # Index of the latest scoring_day for each (qid, method)


df_last = df.loc[last_day_idx].copy()  # Subset to final day rows

# Parse distributions and score  # Row-wise scoring of Brier, LogLoss, and Ordered Brier when applicable
def score_row(row):  # Compute metrics for one (qid, method) on its final pre-resolution day
    ad = parse_answer_dist(row["answer distribution"])  # Convert stored distribution into dict[label→prob]
    if not ad:
        return pd.Series({"brier": np.nan, "logloss": np.nan, "ord_brier": np.nan})  # Missing distribution → NaNs

    qid = str(row["discover question id"])  # Question id as string key
    winner = row["winner_label"]  # True outcome label

    # unordered (multi-class) Brier scaled by K
    b = multiclass_brier(ad, winner)  # Multi-class Brier score

    # logloss
    ll = neg_log_loss(ad, winner)  # Log-loss for the true class

    # ordered brier if flagged as ordinal, else NaN (we still report mean over available)
    ordered_labels = answers_by_q.get(qid, [])  # Official ordered labels (if any)
    if bool(use_ord.get(qid, False)) and ordered_labels:
        ob = ordered_brier(ad, winner, ordered_labels)  # Ordered Brier when applicable
    else:
        ob = np.nan  # Otherwise leave as NaN

    return pd.Series({"brier": b, "logloss": ll, "ord_brier": ob})  # Return metrics for this row

scored = df_last.assign(**df_last.apply(score_row, axis=1))  # Attach metric columns alongside original fields

# Aggregate to per-question records to compute wins  # Reduce to one record per (qid, method)
per_q = (scored
         .groupby(["discover question id","aggregation method"], as_index=False)
         .agg({
             "brier":"mean",  # Average across any duplicates (should be one)
             "logloss":"mean",
             "ord_brier":"mean"
         }))

# Win counts (ties split evenly)  # For each question, identify the method(s) with best (lowest) error

def win_counts(g, col):  # Compute fractional win awards for a group on a chosen metric
    vals = {m: v for m, v in zip(g["aggregation method"], g[col])}  # Map method→score
    awards = tie_awards(vals)  # Split one point across tied best methods
    return pd.Series(awards)  # Return fractional wins per method

wins_brier  = (per_q.groupby("discover question id", group_keys=False)
                   .apply(lambda g: win_counts(g, "brier"))
                   .sum()
               ).rename("brier_wins")  # Total Brier wins per method across questions

wins_log    = (per_q.groupby("discover question id", group_keys=False)
                   .apply(lambda g: win_counts(g, "logloss"))
                   .sum()
               ).rename("logloss_wins")  # Total LogLoss wins per method across questions

# Method-level means  # Average errors across questions for each aggregation method
means = (per_q
         .groupby("aggregation method", as_index=False)
         .agg(mean_brier=("brier","mean"),
              mean_logloss=("logloss","mean"),
              mean_ordered_brier=("ord_brier","mean")))

# Attach wins  # Join mean errors with win totals and finalize column names
summary = (means
           .set_index("aggregation method")
           .join(wins_brier, how="left")
           .join(wins_log,   how="left")
           .reset_index()
           .rename(columns={"aggregation method":"method"}))

# ----- pretty rounding before saving -----  # Format numeric values for readability

def round_nicely(x, nd=3):  # Round to nd decimals; render near-integers as ints
    if pd.isna(x):
        return x  # Preserve NaN
    xr = round(float(x))  # Integer-rounded value
    # keep clean integers as ints (e.g., 56 instead of 56.000)
    if abs(float(x) - xr) < 1e-9:
        return int(xr)  # Exact (within tolerance) integer → int
    return round(float(x), nd)  # Otherwise round to nd decimals

numeric_cols = ["mean_brier", "mean_logloss", "mean_ordered_brier",
                "brier_wins", "logloss_wins"]  # Columns to round
summary[numeric_cols] = summary[numeric_cols].applymap(lambda v: round_nicely(v, 3))  # Apply rounding elementwise

summary.to_csv(OUT_SUMMARY, index=False)  # Write summary CSV (first write)
print(f"[DONE] Wrote method summary ({len(summary)} rows) to {OUT_SUMMARY}")  # Console confirmation of first write

# Order + formatting  # Enforce final column order exactly as required
summary = summary[["method","mean_brier","mean_logloss","mean_ordered_brier","brier_wins","logloss_wins"]]  # Reorder columns
summary.to_csv(OUT_SUMMARY, index=False)  # Write summary CSV again after column reordering
print(f"[DONE] Wrote method summary ({len(summary)} rows) to {OUT_SUMMARY}")  # Console confirmation of final write




# =============================================================================  
# STEP 4 — Improved aggregation on the last pre-resolution day (NO future peeking)  
# ============================================================================= 
# What this script does:  # Overview of inputs/outputs and workflow
#   • Inputs (exact original column names preserved; see constants below):  # We load two CSVs with the original HFC column names
#       - rct-a-questions-answers.csv   → official question text, options, resolved outcome/timestamps  # Metadata plus outcomes
#       - rct-a-prediction-sets.csv     → INDIVIDUAL-LEVEL prediction rows  # Each row is a forecaster’s probabilities for answers
#   • For each question:  # We repeat the following steps question-by-question
#       1) Determine a conservative "resolution DATE" (earliest of correctness-known/resolved).  # Pick when the question effectively resolved
#          The resolution DATE is computed in US/Eastern (ET), to match Step 3’s day cutoffs.  # We align time zones with Step 3 rules
#       2) Find the LAST calendar day STRICTLY BEFORE that date that has any forecasts → that’s the evaluation day.  # Choose the day we will evaluate on
#          Step 3 uses an inclusive rule (≤). We match Step 3 and use ≤ (in ET).  # We follow exactly Step 3’s inclusive cutoff
#       3) On that day, for each forecaster, take their FINAL probability vector aligned to the official answer order.  # Get each forecaster’s latest probability vector that day
#          Vectors are aligned by **answer name** (not ids) to match Q&A’s official order.  # Ensure answer order matches the official listing
#       4) Combine those vectors with WEIGHTS that use only information available by end-of-day:  # Compute weights without peeking into the future
#            - prior skill (shrunk EMA of past log-loss on earlier resolved questions),  # Better past accuracy → higher weight
#            - same-day recency (later updates that day get a bit more weight),  # More recent updates on that day count more
#            - activity (small, capped boost for forecasters with more prior active days).  # Frequent contributors get a modest bonus
#          Pooling rule by question type:  # We switch pooling method depending on whether answers are ordered
#            - Non-ordinal (unordered) → weighted arithmetic mean + mild extremization (γ≈1.10).  # Typical categories: average then gently sharpen
#            - Ordinal (answers ordered) → weighted geometric (log-opinion pool) + tiny extremization (γ≈1.05).  # Ordered categories: multiply in log-space
#          Add ≤1% regularization toward uniform ONLY when the crowd is “thin” or very split (guardrail).  # Small safety blend if few voices or big disagreement
#       5) Score against the resolved outcome (Brier, LogLoss; and Ordered Brier for ordinal).  # Evaluate how good the aggregate was
#          Write per-question rows to CSV with a very clear “aggregation notes” string that  # Add human-readable notes explaining weights and pushes
#          explains group weight shares and “push” vs an equal-weight baseline.  # Show how much weight moved vs a neutral baseline
#
#   • Outputs TWO CSVs:  # We produce a detailed file and a summary file
#       1) Per-question detail  →  step4_per_question.csv  # Row per question including predictions and scores
#            - One row per question with predicted distribution, scores (3dp), and notes.  # Rounded to 3 decimals for readability
#       2) Step-3-shaped summary → step4_method_summary.csv  # Summary table matching Step 3’s shape
#            - EXACT column set/order as Step-3: 
#              method | mean_brier | mean_logloss | mean_ordered_brier | brier_wins | logloss_wins  # Columns in the summary
#            - Rows: [ NEW method, RawMean, GeometricMean ] when available.  # Include baselines if Step 3 summary exists
#            - RawMean & GeometricMean are IMPORTED from Step-3’s summary (no recomputation) if the file is present.  # Avoid recomputing the baselines
#            - If Step-3 files aren’t present, we still write the NEW method row so the script never crashes.  # Always produce a valid output
#
# Important guardrails:  # Safety rules to prevent data leakage or brittle behavior
#   • NO future peeking (skill is built only from earlier resolved questions; questions processed in time order).  # Use only info available at the time
#   • Uses exact original column names the imput files (no renaming).  # Keeps compatibility with original datasets
#   • Robust timestamp parsing that avoids the .dt accessor error on mixed timezones.  # Handles timezone issues safely
#   • All public-facing numbers in CSVs are rounded to THREE decimals (scores), wins are integers when applicable.  # Clean, consistent output formatting
# ============================================================================= 

from __future__ import annotations                   # allow modern type hints on older Python
from pathlib import Path                             # robust file paths
from functools import lru_cache                      # cache pure function results for speed
import json, math                                    # JSON for neat dict output; math for logs, etc.
import numpy as np                                   # fast arrays
import pandas as pd                                  # CSVs and tables

# ------------------------- FILE LOCATIONS -------------------------  # Section: where we read/write files
DATA_DIR = Path(".")                                 # folder where the CSVs live ("." means current folder)

QNA_CSV    = DATA_DIR / "rct-a-questions-answers.csv"   # questions + answers + resolution info
PSETS_CSV  = DATA_DIR / "rct-a-prediction-sets.csv"     # per-prediction rows (same grain as Step 2/3)
# ======================================================================================================  

# Outputs (per-question details + Step-3-style summary)  # Define where results will be saved
OUT_DETAIL_CSV  = DATA_DIR / "step4_per_question.csv"  # Detailed results per question
OUT_SUMMARY_CSV = DATA_DIR / "step4_method_summary.csv"  # Summary table comparable to Step 3

# ------------------------- METHOD NAME (shows in outputs) -------------------------  
METHOD_NAME = "SkillTimeDecayHybridPool"             # descriptive, short, appears as "method" in the summary

# ------------------------- GENERAL SETTINGS -------------------------  # Tunables that affect performance/runtime
CHUNKSIZE = 1_000_000                                # stream large file (read CSV in big chunks to save memory)
EPS = 1e-12                                          # tiny number to avoid divide-by-zero / log(0)
ROUND3 = 3                                           # all numbers written rounded to 3 decimals

# ------------------------- WEIGHTING / PUSH / REGULARIZATION -------------------------  # Core modeling choices
# Skill estimation: exponential moving average (EMA) of past logloss with shrinkage  # Smooth past accuracy into one number
EMA_ALPHA        = 0.4                               # smoother: 0.4 → recent past matters more
SKILL_BETA       = math.log(1.25)                    # β controls how much better skill increases weight (larger → stronger emphasis)
SKILL_SHRINK_K   = 5                                 # shrink to global mean when few past cases (stabilizes early estimates)

# Same-day recency: each HALF_LIFE_HOURS later ≈ doubles pre-normalization weight  # Later-in-day updates count more
HALF_LIFE_HOURS  = 6.0

# Activity boost: small, capped bonus to frequent forecasters (by prior active days)  # Modest bonus that cannot dominate
ACTIVITY_SLOPE   = 0.20                              # slope for 0..1 percentile → up to +20% before cap
ACTIVITY_CAP     = 0.25                              # cap overall activity boost at +25%

# Push (“extremize”) the pooled vector a bit and renormalize: q^gamma / sum(q^gamma)  # Make the consensus slightly sharper
GAMMA_CATEGORICAL = 1.10                             # mild push for unordered (helps Brier/LogLoss)
GAMMA_ORDINAL     = 1.05                             # tiny push for ordered (protect calibration)

# Tiny regularization toward uniform if the crowd is thin/split (max 1%)  # Safety blend to avoid overfitting
THIN_EFF_N_TARGET   = 25.0                           # if Equivalent # voices < 25, add a touch of blend
DISP_STD_THRESHOLD  = 0.20                           # if within-day disagreement > 0.20, add a touch
BLEND_PER_EFF_N_GAP = 0.005                          # 0.5% per unit below target
BLEND_PER_STD_GAP   = 0.02                           # 2% per 0.1 above threshold
BLEND_CAP           = 0.01                           # never blend more than 1%

# Definitions for “late updates” in the notes (last 6 hours of the day)  # Used only for reporting in notes
FRESH_HOUR_CUTOFF = 18.0                             # 0..24 ET scale: 18h → 6 hours before midnight 

# ------------------------- COLUMN NAMES -------------------------  # Map to exact CSV column headers
# Questions/answers file:
QID     = "discover question id"  # Unique question identifier in the dataset
QNAME   = "question name"          # Human-readable question title
ORD     = "use ordinal scoring"    # Flag indicating ordered vs unordered answers
AID     = "discover answer id"     # Unique answer option identifier
ANAME   = "answer name"            # Human-readable answer text
ASORT   = "answer sort order"      # Official order index for answers
ARES    = "answer resolved probability"  # Final resolved probability per answer
AKNWN   = "answer correctness known at"  # Timestamp when correctness per answer became known
QKNWN   = "question correctness known at"  # Timestamp when question correctness became known
ARES_AT = "answer resolved at"      # Timestamp when answer resolution happened
QRES_AT = "question resolved at"    # Timestamp when the question resolved

# ======== Prediction Sets file (individual-level), with exact headers ========  # Columns in the per-forecast file
PS_QID          = "discover question id"     # question key (matches Q&A)
PS_FID          = "membership guid"          # forecaster identifier (consistent with Step 2/3)
PS_A_NAME       = "answer name"              # answer text; used to align to Q&A official order
PS_CREATED_AT   = "created at"               # per-prediction timestamp (used for day/recency)
PS_FILLED_AT    = "filled at"                # (exists too; we stick to "created at" for consistency)
PS_PROB_FINAL   = "final probability"        # primary probability column to use
PS_PROB_FORE    = "forecasted probability"   # fallback if final probability is missing
PS_SET_ID       = "prediction set id"        # use set id to take the *last set* of the day
# ========================================================================================= 

# =============================================================================  
#                               HELPER FUNCTIONS  # Small reusable functions
# =============================================================================  

def parse_utc(series: pd.Series) -> pd.Series:
    """Parse *any* timestamp-like column safely into UTC (tz-aware)."""  # Convert timestamps to a common timezone (UTC)
    # utc=True: naive strings become UTC; tz-aware are converted to UTC uniformly  # Ensures consistent time comparison
    return pd.to_datetime(series, utc=True, errors="coerce")  # Parse; invalid values become NaT rather than crashing

def day_only(series: pd.Series) -> pd.Series:
    """Reduce a UTC timestamp series to calendar dates (YYYY-MM-DD)."""  # Keep only the date part
    return parse_utc(series).dt.date  # Convert to dates (drops time of day)

# ET (US/Eastern) calendar date helper to match Step 3’s day boundary
def day_only_et(series: pd.Series) -> pd.Series:
    """Convert a timestamp-like series to calendar DATE in US/Eastern (YYYY-MM-DD)."""  # Align day boundaries with ET
    ts = pd.to_datetime(series, utc=True, errors="coerce")  # Parse as UTC to avoid tz issues
    return ts.dt.tz_convert("US/Eastern").dt.date  # ET boundary

def normalize(v: np.ndarray) -> np.ndarray:
    """Scale a vector so it sums to 1 (if positive sum)."""  # Make probabilities add up to 1
    s = float(np.sum(v))  # Compute sum of the vector
    return (v / s) if s > 0 else v  # Divide by sum if positive; otherwise return as-is (avoids divide-by-zero)

def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Brier score between probability vector p and one-hot/soft truth y."""  # Squared-error between prediction and truth
    return float(np.mean((p - y) ** 2))  # Average of squared differences across answers

def logloss(p: np.ndarray, y: np.ndarray) -> float:
    """Log loss (negative log-likelihood)."""  # Penalizes overconfident wrong predictions more strongly
    p = np.clip(p, EPS, 1.0)  # Keep probabilities away from 0 to avoid log(0)
    return float(-np.sum(y * np.log(p)))  # Compute -sum(y * log(p)) over answers

def ordered_brier(p: np.ndarray, y: np.ndarray) -> float:
    """Ordered Brier (cumulative) for ordered categories."""  # Better metric when answer options have a natural order
    K = len(p)  # Number of categories
    if K <= 1: return np.nan  # Not defined for a single category
    cp = np.cumsum(p)[:-1]; cy = np.cumsum(y)[:-1]  # Cumulative probabilities (drop last to compare boundaries)
    return float(np.mean((cp - cy) ** 2))  # Average squared difference of cumulative sums

def to_bool_ordinal(x) -> bool:
    """Interpret various truthy strings as True; otherwise False."""  # Normalize flags like "yes", "true" into a boolean
    if isinstance(x, str): return x.strip().lower() in ("yes","true","1","y","t")  # Common truthy strings
    return bool(x)  # Fallback: Python truthiness

def weighted_mean_pool(P: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted arithmetic mean pooling of probability vectors."""  # Average predictions with weights
    w = w / (w.sum() + EPS)  # Normalize weights to sum to 1
    out = (w[:, None] * P).sum(axis=0)  # Weighted sum across forecasters
    return normalize(out)  # Ensure the result sums to 1

def weighted_geomean_pool(P: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted geometric (log-opinion-pool) pooling of probability vectors."""  # Multiply in log space for sharper consensus
    w = w / (w.sum() + EPS)  # Normalize weights
    logp = np.log(np.clip(P, EPS, 1.0))  # Safe log by clipping away from 0
    out = np.exp((w[:, None] * logp).sum(axis=0))  # Exponentiate weighted log-sum to get pooled probs
    return normalize(out)  # Normalize to sum to 1

def effective_voices(w: np.ndarray) -> float:
    """Equivalent # of voices = 1 / sum(w_i^2). Higher = more diversified."""  # Diversity measure of weights
    w = w / (w.sum() + EPS)  # Normalize weights
    return float(1.0 / (np.sum(w**2) + EPS))  # Inverse Herfindahl index; larger means less concentration

def ensure_yes_no(labels: list[str], probs: list[float]) -> tuple[list[str], list[float]]:
    """If a binary vector has only one side, add its complement."""  # Ensure both Yes and No exist for binary items
    if len(labels) == 1:
        t = labels[0].strip().lower(); p0 = float(probs[0])  # Identify which side and its probability
        if t == "yes": return ["Yes","No"], [p0, max(0.0, 1.0 - p0)]  # Add the missing No as 1 - p
        if t == "no":  return ["Yes","No"], [max(0.0, 1.0 - p0), p0]  # Add the missing Yes as 1 - p
    return labels, probs  # If already complete, return unchanged

def round_json_vector(labels: list[str], vec: np.ndarray, nd=3) -> str:
    """Round a probability vector to `nd` decimals (sum preserved) and dump as JSON."""  # Human-friendly JSON output
    v = np.array(vec, float)  # Copy as float array
    v = np.round(v, nd)  # Round each probability
    drift = float(1.0 - v.sum())  # Compute rounding drift from 1.0
    if abs(drift) >= 10**(-nd):  # If drift is at or above the rounding precision
        i = int(np.argmax(v))  # Find the largest entry
        v[i] = float(np.round(v[i] + drift, nd))  # Adjust the largest to fix the sum
    return json.dumps({a: float(p) for a, p in zip(labels, v)}, ensure_ascii=False)  # Return JSON mapping label→prob

# ============================================================================= 
#                         1) LOAD Q&A AND BUILD TRUTH  # Read metadata and construct the resolved outcome vector
# ============================================================================= 

# Read headers once to decide which columns to parse as dates  # Peek at columns so we only parse existing date fields
qna_hdr = pd.read_csv(QNA_CSV, nrows=0)  # Load just the header row
maybe_dates = [  # Candidate columns that might be datetimes
    "answer correctness known at","question correctness known at",
    "question resolved at","answer resolved at",
    "question starts at","question ends at","question published at",
    "question created at","answer created at",
]
parse_dates = [c for c in maybe_dates if c in qna_hdr.columns]  # Keep only those that actually exist

# Load the full questions/answers table  # Read all rows with smart date parsing
qna = pd.read_csv(QNA_CSV, low_memory=False, parse_dates=parse_dates)  # low_memory=False improves type inference

# Sort answers within each question by the official "answer sort order"  # Ensure consistent answer ordering
qna_sorted = qna.sort_values([QID, ASORT], kind="mergesort")  # Stable sort preserves original order among equals

# Dictionaries we'll need later  # Prepare lookups by question id
labels_by_qid: dict[str, list[str]] = {}  # Map qid → list of answer labels in official order
aids_by_qid:   dict[str, list[str]] = {}  # Map qid → list of answer ids aligned to labels
truth_by_qid:  dict[str, np.ndarray] = {}  # Map qid → one-hot vector of resolved outcome
qname_by_qid:  dict[str, str] = {}  # Map qid → question name
ord_by_qid:    dict[str, object] = {}  # Map qid → ordinal flag value (may be string/boolean)

# Build (labels, answer-ids, resolved outcome distribution) per question  # Loop over questions to assemble metadata and truth
for qid, g in qna_sorted.groupby(QID, sort=False):  # Group rows by question id
    qid_s = str(qid)  # Normalize key to string for consistent dict keys
    labels, aids, probs = [], [], []  # Prepare per-question containers
    for _, row in g.iterrows():  # Iterate each answer row for this question
        # Use human label if present, otherwise fall back to answer id  # Prefer human-readable names
        label = row.get(ANAME)
        labels.append(str(label) if pd.notna(label) else str(row.get(AID)))  # Append label text
        aids.append(str(row.get(AID)))  # Append the answer id (as string)
        p = float(row.get(ARES, 0.0)) if pd.notna(row.get(ARES)) else 0.0  # Resolved probability (or 0)
        probs.append(p)  # Collect resolved probability for this answer

    # If someone entered only “Yes”, add the complementary “No”  # Complete binary vectors if needed
    labels, probs = ensure_yes_no(labels, probs)  # Ensure two sides exist for binary questions

    # build ONE-HOT truth at the answer with max resolved probability, like Step 3  # Choose the answer that actually resolved true
    vec = np.zeros(len(labels), dtype=float)  # Start with zeros
    if len(probs) > 0 and np.isfinite(np.nanmax(probs)):  # If we have valid probabilities
        j = int(np.nanargmax(np.array(probs, float)))  # Index of the largest resolved probability
        vec[j] = 1.0  # Set that position to 1 to make a one-hot vector
    truth_by_qid[qid_s] = vec  # Save the truth vector for this question

    labels_by_qid[qid_s] = labels  # Save ordered labels
    aids_by_qid[qid_s]   = aids[:len(labels)]  # Save aligned answer ids (trim if Yes/No was added)
    qname_by_qid[qid_s]  = g[QNAME].iloc[0] if QNAME in g else None  # Save question name
    ord_by_qid[qid_s]    = g[ORD].iloc[0] if ORD in g else None  # Save ordinal flag

# Choose a resolution *date* for each question (ET), matching Step 3: use resolved_at fields only # Determine evaluation cutoff date
resolved_date_by_qid: dict[str, object] = {}  # Map qid → ET calendar date of resolution

def _stash_et_date_from_series(series: pd.Series):  # Helper to convert a series of timestamps into ET dates
    for k, v in series.dropna().items():  # Iterate over non-missing entries
        try:
            resolved_date_by_qid[str(k)] = day_only_et(pd.Series([v]))[0]  # ET date
        except Exception:
            pass  # If conversion fails, skip silently to stay robust

grp = qna_sorted.groupby(QID)  # Group Q&A by question id
series_res_ans = grp[ARES_AT].min() if ARES_AT in qna_sorted.columns else pd.Series(dtype="datetime64[ns, UTC]")  # Earliest answer-resolved timestamp per question
series_res_q   = grp[QRES_AT].min() if QRES_AT in qna_sorted.columns else pd.Series(dtype="datetime64[ns, UTC]")  # Earliest question-resolved timestamp per question

# Take the min across the two resolved timestamps (when both exist)  # Choose the earliest resolution signal
if not series_res_ans.empty or not series_res_q.empty:
    both = pd.concat([series_res_ans, series_res_q], axis=1)  # Combine columns side by side
    both_min = both.min(axis=1, skipna=True)  # Row-wise minimum, ignoring NaNs
    _stash_et_date_from_series(both_min)  # Store ET dates into the dict
# (We intentionally do NOT use correctness-known timestamps here to match Step 3 exactly.)  # Aligns behavior with Step 3

# ============================================================================= 
#  2) PASS 1 over PREDICTION SETS — Find the evaluation day (last day before resolution)  # First pass: identify which day to evaluate per question
#       and collect prior forecaster activity (distinct days posted)  # Also track how often each forecaster participated before
# ============================================================================= 

# Read headers of prediction-sets to pick columns  # Inspect CSV columns once
ps_hdr = pd.read_csv(PSETS_CSV, nrows=0)  # Load just the header row
usecols_ps = [c for c in [  # Only keep columns we actually use (speeds up reading)
    PS_CREATED_AT, PS_QID, PS_A_NAME, PS_FID, PS_PROB_FINAL, PS_PROB_FORE, PS_SET_ID  # include set id
] if c in ps_hdr.columns]  # Filter to existing columns

last_preres_date: dict[str, object] = {}            # question → last pre-resolution date (ET)  # Evaluation day per question
active_days_by_fid: dict[str, set] = {}             # forecaster → set of days they posted (for activity ranks)  # Track prior activity days

for chunk in pd.read_csv(PSETS_CSV, usecols=usecols_ps, chunksize=CHUNKSIZE, low_memory=False):  # Stream the large file in chunks
    # compute ET day boundary to match Step 3  # Convert timestamps for consistent day grouping
    created_utc = parse_utc(chunk[PS_CREATED_AT])                # exact time of the update (UTC)
    day        = day_only_et(created_utc)                        # ET calendar date
    qid        = chunk[PS_QID].astype(str)                       # question id
    aname      = chunk[PS_A_NAME].astype(str)                    # answer name (used for alignment)
    fid        = chunk[PS_FID].astype(str)                       # forecaster id
    # prefer final probability; fallback to forecasted probability if needed  # Use the most finalized probability available
    if PS_PROB_FINAL in chunk.columns:
        p = pd.to_numeric(chunk[PS_PROB_FINAL], errors="coerce")  # Convert to numeric; invalid → NaN
    else:
        p = pd.to_numeric(chunk[PS_PROB_FORE], errors="coerce")  # Fallback column

    # Keep only valid probabilities and known dates  # Filter out bad rows
    mask = p.between(0, 1, inclusive="both") & pd.notna(day)  # Valid probs 0..1 and valid day
    if not mask.any():
        continue  # Skip this chunk if nothing valid

    sub = pd.DataFrame({  # Build a cleaned mini-table for this chunk
        "date_only": day[mask].values,    # ET calendar date (YYYY-MM-DD)
        "qid": qid[mask].values,
        "answer_name": aname[mask].values,
        "fid": fid[mask].values,
        "created_utc": created_utc[mask].values,  # keep UTC for safe storage
        "p": p[mask].values,
    })

    # Track “activity”: how many distinct ET calendar days each forecaster posted anything  # Count participation days per person
    for f, days in sub.groupby("fid")["date_only"]:  # For each forecaster, collect dates they posted
        bag = active_days_by_fid.get(f, set())  # Get existing set of dates (or empty)
        bag.update(d for d in days.dropna().tolist())  # Add today’s dates
        active_days_by_fid[f] = bag  # Save back

    # Identify the LAST day with forecasts on/before the question’s resolution date (inclusive, like Step 3)  # Determine eval day
    for this_qid, g in sub.groupby("qid"):
        rdate = resolved_date_by_qid.get(this_qid)  # ET date
        if rdate is None:
            continue  # Skip if we don’t know the resolution date
        # inclusive ≤ rdate, not strict <  # Match Step 3’s inclusive rule
        dmax = g.loc[g["date_only"] <= rdate, "date_only"].max() 
        if pd.isna(dmax):
            continue  # No valid day for this question in this chunk
        prev = last_preres_date.get(this_qid)  # Previously stored eval day
        if (prev is None) or (dmax > prev):  # Keep the latest eligible day
            last_preres_date[this_qid] = dmax  # Store evaluation day

qids_with_eval = {qid for qid, d in last_preres_date.items() if d is not None}  # Set of questions we can evaluate

# =============================================================================  
#  3) PASS 2 over PREDICTION SETS — Build each forecaster’s final vector on that day  # Second pass: gather final daily vectors
#       (Vectors are aligned by ANSWER NAME to match the official order from Q&A.)  # Ensure everyone’s vector matches official label order
# =============================================================================  

snapshot = {}  # qid → {'date', 'fids', 'P' (n×K), 'hours' (last update hour 0..24, ET), 'labels'}  # Cache of per-question daily snapshots

for chunk in pd.read_csv(PSETS_CSV, usecols=usecols_ps, chunksize=CHUNKSIZE, low_memory=False):  # Stream again
    # Parse just like in pass 1  # Repeat conversions with ET times
    created_utc = parse_utc(chunk[PS_CREATED_AT])               # UTC timestamps
    created_et  = pd.to_datetime(created_utc, utc=True, errors="coerce").dt.tz_convert("US/Eastern")  # Convert to Eastern Time
    day         = created_et.dt.date                             # ET calendar date
    qid         = chunk[PS_QID].astype(str)  # Question id
    aname       = chunk[PS_A_NAME].astype(str)  # Answer text
    fid         = chunk[PS_FID].astype(str)  # Forecaster id
    set_id      = chunk[PS_SET_ID] if PS_SET_ID in chunk.columns else pd.Series([np.nan]*len(chunk))  # Prediction set id if present
    if PS_PROB_FINAL in chunk.columns:
        p = pd.to_numeric(chunk[PS_PROB_FINAL], errors="coerce")  # Prefer final probabilities
    else:
        p = pd.to_numeric(chunk[PS_PROB_FORE], errors="coerce")  # Fallback

    sub = pd.DataFrame({  # Build normalized chunk table
        "date_only": day.values,                                 # ET day
        "qid": qid.values,
        "answer_name": aname.values,
        "fid": fid.values,
        "set_id": set_id.values,                                  # carry prediction set id
        "created_et": created_et.values,                          # keep ET timestamp for recency
        "p": p.values,
    }).dropna(subset=["date_only"])  # Remove rows with missing day

    # Only keep rows for questions that have an evaluation day and on that exact day  # Filter to evaluation day
    sub = sub[sub["qid"].isin(qids_with_eval)]  # Questions we can evaluate
    if sub.empty:
        continue  # Skip if nothing relevant in this chunk
    sub["eval_date"] = sub["qid"].map(last_preres_date)  # Map question → its eval day
    sub = sub[sub["date_only"] == sub["eval_date"]]  # Keep only rows from the eval day
    if sub.empty:
        continue  # Continue if no rows left on eval day

    # For each (question, eval_date), gather each forecaster's *last* vector of that day  # Build end-of-day vectors
    for (qid_s, _), gq in sub.groupby(["qid","eval_date"], sort=False):  # Group by question & day
        labels = labels_by_qid.get(qid_s, [])  # Official labels for this question
        if not labels:
            continue  # Skip if metadata missing
        K = len(labels)  # Number of answer options

        fids, rowsP, hours = [], [], []  # Collectors for ids, vectors, and last-update times
        for f, gf in gq.groupby("fid", sort=False):  # For each forecaster
            gf = gf.sort_values("created_et")                    # ascending by ET time

            # ======== Prefer the *last prediction set of the ET day* if set_id exists ========  # Use the final submission set
            if "set_id" in gf.columns and not gf["set_id"].isna().all():
                # take the set_id of the last row by time, then keep all rows from that set  # Identify most recent set
                last_idx = gf["created_et"].idxmax()  # Index of the latest row
                last_set = gf.loc[last_idx, "set_id"]  # The set id of that row
                gf_set = gf[gf["set_id"] == last_set]  # Keep only rows from that final set
                amap = {str(r["answer_name"]): float(r["p"]) if pd.notna(r["p"]) else 0.0
                        for _, r in gf_set.iterrows()}  # Build answer→prob map from that set
            else:
                # fallback: last row per answer name # If no set id, take the latest per answer
                gf_last_per_name = gf.groupby("answer_name", as_index=False).tail(1)  # Last row for each answer
                amap = {str(r["answer_name"]): float(r["p"]) if pd.notna(r["p"]) else 0.0
                        for _, r in gf_last_per_name.iterrows()}  # Build answer→prob map
            # =========================================================================================  

            # Map to official label order  # Create the vector in the correct answer order
            vec = np.array([amap.get(lbl, 0.0) for lbl in labels], dtype=float)  # Missing answers default to 0

            s = vec.sum()  # Sum of provided probabilities
            p_vec = (vec / s) if s > 0 else np.full(K, 1.0 / K)   # normalize or fall back to uniform  # Ensure valid probability vector

            # Last update hour (0..24) in ET for same-day recency weighting  # Track recency within the day
            hh = gf["created_et"].dt.hour.fillna(12) + gf["created_et"].dt.minute.fillna(0)/60.0  # Convert time-of-day to hour decimal
            last_hour = float(hh.max()) if not hh.isna().all() else 12.0  # Use the latest hour (default midday)

            fids.append(f)  # Save forecaster id
            rowsP.append(p_vec)  # Save that forecaster’s final vector
            hours.append(last_hour)  # Save the last-hour timestamp

        if rowsP:
            snapshot[qid_s] = {
                "date": gq["eval_date"].iloc[0],                 # ET date  # Store the evaluation date
                "fids": fids,  # List of forecasters who contributed that day
                "P": np.vstack(rowsP),                            # matrix n_forecasters × n_answers  # Stack vectors into a matrix
                "hours": np.array(hours, dtype=float),            # last update hour in ET  # Keep recency info
                "labels": labels  # Official labels to interpret columns of P
            }

# =============================================================================  
#     4) SKILL HISTORY & WEIGHTED POOLING (process questions in time order)  # Compute weights and aggregate without peeking
# ============================================================================= 

# Forecaster skill history: list of (resolved_date, individual_logloss) per forecaster  # Store past performance per person
hist: dict[str, list[tuple[object, float]]] = {}  # Empty at start; will fill as we progress through time
GLOBAL_LL = float(np.log(2.0))  # ≈0.693 baseline for a 50/50 binary forecast  # Reference level for uninformative predictions

def _shrunk_skill(fid: str, cutoff_date) -> tuple[float, int]:
    """
    Compute a shrunk EMA of past logloss strictly before `cutoff_date`.
    Returns (shrunk_logloss, n_past_cases).
    """  # Estimate skill using only information available before today
    series = hist.get(fid, [])  # Retrieve past performance for this forecaster
    if not series:
        return GLOBAL_LL, 0  # If no history, assume baseline performance
    past = [ll for (rd, ll) in series if (rd is not None and rd < cutoff_date)]  # Only consider resolved cases before cutoff
    if not past:
        return GLOBAL_LL, 0  # If nothing before cutoff, use baseline
    ema = None; n = 0  # Initialize EMA accumulator and count
    for ll in past:
        ema = ll if ema is None else (EMA_ALPHA * ll + (1 - EMA_ALPHA) * ema)  # Exponential smoothing
        n += 1  # Count how many cases contributed
    k = SKILL_SHRINK_K  # Shrinkage strength
    shrunk = (ema * n + GLOBAL_LL * k) / (n + k)      # shrink toward global baseline  # Stabilizes when n is small
    return float(shrunk), int(n)  # Return the skill estimate and the number of past cases

@lru_cache(maxsize=500000)
def skill_weight(fid: str, cutoff_date) -> float:
    """
    Transform skill (lower logloss is better) into a positive weight:
        w_skill ∝ exp(-β · (shrunk_logloss - GLOBAL_LL))
    """  # Convert skill into a weight where better (lower) logloss increases weight
    shrunk, _ = _shrunk_skill(fid, cutoff_date)  # Get skill estimate up to cutoff date
    return float(np.exp(-SKILL_BETA * (shrunk - GLOBAL_LL)))  # Exponential mapping; baseline yields weight≈1

def staleness_weight(last_hour: float) -> float:
    """Same-day recency: each 6 hours later ≈ ×2 weight, relative to earlier updates."""  # Newer updates within the day carry more weight
    return float(2.0 ** (last_hour / HALF_LIFE_HOURS))  # Doubling every half-life hours

def activity_boost(rank01: float) -> float:
    """Small, capped boost from a 0..1 activity percentile within today’s contributors."""  # Modest reward for frequent past contributors
    return float(min(1.0 + ACTIVITY_SLOPE * float(rank01), 1.0 + ACTIVITY_CAP))  # Linear boost with a hard cap

# We’ll iterate questions in order of their resolution date so the skill history never looks ahead  # Prevents future data leakage
qids_sorted = sorted(
    [qid for qid in snapshot.keys() if qid in resolved_date_by_qid],  # Only questions we have resolution dates for
    key=lambda q: resolved_date_by_qid[q]  # Sort by when they resolved
)

# Output collectors  # Prepare to store detailed results
rows_out = []      # per-question detailed rows (for OUT_DETAIL_CSV)

for qid in qids_sorted:  # Process each question chronologically
    snap = snapshot[qid]  # Retrieve the daily snapshot for this question
    labels = snap["labels"]; K = len(labels)  # Answer labels and their count
    eval_date = snap["date"]  # The evaluation day (ET date)
    fids = snap["fids"]; P = snap["P"]; H = snap["hours"]  # Contributors, their vectors, and their last update hours

    # Build a 0..1 activity percentile within today’s group based on PRIOR active days  # Rank contributors by prior participation
    prior_counts = []  # List of (forecaster id, count of prior active days)
    for f in fids:
        days = active_days_by_fid.get(f, set()) or set()  # Set of days they were active
        cnt = sum(1 for d in days if (d is not None and d < eval_date))  # Count only days before today
        prior_counts.append((f, cnt))  # Store the count
    counts = np.array([c for _, c in prior_counts], dtype=float)  # Extract counts as an array
    if len(counts) > 0:
        order = counts.argsort()  # Indices that would sort the counts ascending
        ranks = np.empty_like(order, dtype=float)  # Prepare an array for 0..1 ranks
        ranks[order] = np.linspace(0.0, 1.0, num=len(counts), endpoint=True)  # Assign percentiles
        rank_map = {fids[i]: float(ranks[i]) for i in range(len(fids))}  # Map forecaster → rank
    else:
        rank_map = {f: 0.0 for f in fids}  # If no counts, give everyone rank 0

    # Raw multiplicative weights: skill × recency × activity  # Combine the three signals multiplicatively
    w_skill = np.array([skill_weight(f, eval_date) for f in fids], dtype=float)  # Weight from past accuracy
    w_time  = np.array([staleness_weight(h) for h in H], dtype=float)  # Weight from same-day recency
    w_act   = np.array([activity_boost(rank_map.get(f, 0.0)) for f in fids], dtype=float)  # Weight from activity

    w_raw = w_skill * w_time * w_act  # Element-wise product to combine influences
    if np.all(w_raw <= 0):               # just in case  # Safety: ensure positive weights
        w_raw = np.ones_like(w_raw)  # If something goes wrong, fall back to equal weights
    w = w_raw / (w_raw.sum() + EPS)      # final normalized weights  # Normalize to sum to 1

    # Base pooling depends on question type  # Choose pooling method based on ordered/unordered answers
    is_ordinal = to_bool_ordinal(ord_by_qid.get(qid, False))  # True if ordered categories
    if is_ordinal:
        pooled = weighted_geomean_pool(P, w)         # geometric for ordered  # Log-opinion pool for ordinal
        gamma  = GAMMA_ORDINAL                       # tiny push  # Gentle extremization for calibration
    else:
        pooled = weighted_mean_pool(P, w)            # arithmetic for unordered  # Standard weighted average
        gamma  = GAMMA_CATEGORICAL                   # mild push  # Slightly sharpen to reduce underconfidence

    # Push (extremize) a little and renormalize  # Apply q^gamma and re-normalize
    if gamma and gamma > 1.0:
        pooled = normalize(pooled ** gamma)  # Raise to gamma and re-scale to sum 1

    # Tiny regularization toward uniform if thin/split  # Safety blend if too few voices or too much disagreement
    en = effective_voices(w)                          # “Equivalent # of voices”  # Diversity measure of weights
    avg_std = float(P.std(axis=0).mean())             # within-day disagreement  # Average standard deviation across answers
    blend = 0.0  # Initialize blend amount
    if en < THIN_EFF_N_TARGET:  # If too few effective voices
        blend += BLEND_PER_EFF_N_GAP * (THIN_EFF_N_TARGET - en)  # Add blend proportional to shortfall
    if avg_std > DISP_STD_THRESHOLD:  # If disagreement high
        blend += BLEND_PER_STD_GAP * (avg_std - DISP_STD_THRESHOLD)  # Add blend proportional to excess disagreement
    blend = float(min(max(blend, 0.0), BLEND_CAP))  # Clamp blend into [0, cap]
    if blend > 0:
        pooled = (1 - blend) * pooled + blend * (1.0 / K)  # Mix in a little uniform probability
    pooled = normalize(pooled)  # Ensure the final vector sums to 1

    # Truth vector and scores  # Evaluate the pooled prediction
    y = truth_by_qid.get(qid)                          # Retrieve resolved one-hot vector
    br = brier(pooled, y) if y is not None else np.nan  # Brier score or NaN if unknown
    ll = logloss(pooled, y) if y is not None else np.nan  # Log loss or NaN
    ob = ordered_brier(pooled, y) if (is_ordinal and y is not None) else np.nan  # Ordered Brier for ordinal

    # ------- Aggregation notes (clear “push” explanation with equal-share baseline) -------  # Build a human-readable summary string
    # Top-skill group: best 25% by track record (lower shrunk logloss = better)  # Identify top performers based on past skill
    skill_scores = []  # (forecaster id, score) with higher being better
    for f in fids:
        shrunk_ll, _ = _shrunk_skill(f, eval_date)  # Get skill up to today
        skill_scores.append((f, -shrunk_ll))         # larger = better  # Negate logloss so higher score is better
    topN = max(1, int(round(0.25 * len(fids))))      # top quartile count  # Number of top-skill forecasters
    top_skill = set([f for f, _ in sorted(skill_scores, key=lambda t: t[1], reverse=True)[:topN]])  # Set of top ids
    top_skill_share = float(w[[i for i, f in enumerate(fids) if f in top_skill]].sum())  # Weight share held by top skill
    top_skill_equal = 0.25                           # equal-weight baseline (25% of weight)  # Baseline share if everyone equal
    top_skill_push  = 100.0 * (top_skill_share - top_skill_equal)  # percentage points vs equal  # How much above/below baseline

    # Late-updates group: last 6 hours of the ET day  # Identify contributors who updated late
    late_idx = [i for i, h in enumerate(H) if h >= FRESH_HOUR_CUTOFF]   # ET hours used above
    late_share = float(w[late_idx].sum()) if late_idx else 0.0  # Total weight assigned to late updaters
    late_equal = (len(late_idx) / len(fids)) if fids else 0.0       # baseline: same as headcount share
    late_push  = 100.0 * (late_share - late_equal)  # Difference in percentage points vs baseline

    # Frequent forecasters: top 1/3 by prior active days  # People who showed up more often historically
    act_pairs = sorted(prior_counts, key=lambda t: t[1], reverse=True)  # Sort by prior activity
    terc = max(1, int(round(len(act_pairs) / 3.0))) if act_pairs else 0  # Size of top third
    top_act = set([f for f, _ in act_pairs[:terc]]) if terc > 0 else set()  # Top-activity set
    act_share = float(w[[i for i, f in enumerate(fids) if f in top_act]].sum()) if terc > 0 else 0.0  # Weight share for frequent
    act_equal = (terc / len(fids)) if fids else 0.0  # Baseline by simple headcount
    act_push  = 100.0 * (act_share - act_equal)  # Difference vs baseline in percentage points

    # Write notes in human language. “push” is in percentage points (pp) *above equal*.  # Build final notes string
    note = (
        f"Top-skill share {100.0*top_skill_share:.3f}% (equal {100.0*top_skill_equal:.3f}%, "
        f"push {top_skill_push:+.3f} pp) | "
        f"Late-updates share {100.0*late_share:.3f}% (equal {100.0*late_equal:.3f}%, "
        f"push {late_push:+.3f} pp) | "
        f"Frequent-forecasters share {100.0*act_share:.3f}% (equal {100.0*act_equal:.3f}%, "
        f"push {act_push:+.3f} pp) | "
        f"Equivalent # voices {en:.3f} | "
        f"Regularization {100.0*blend:.3f}% | "
        f"Pooling={'Geometric' if is_ordinal else 'Arithmetic'}, gamma={gamma:.3f}"
    )  # Human-friendly summary of how weights were distributed
    # --------------------------------------------------------------------------------------  

    # Per-question output row  # Collect data for the detailed CSV
    rows_out.append({
        "discover question id": qid,  # Question id
        "question name": qname_by_qid.get(qid),  # Human-readable question name
        "use ordinal scoring": ord_by_qid.get(qid),  # Whether ordinal scoring applies
        "n_answers": K,  # Number of answer options
        "answers_order": " | ".join(labels),  # Answers in official order
        "resolved outcome distribution": round_json_vector(labels, (y if y is not None else np.zeros(K)), ROUND3),  # One-hot truth as JSON
        "eval_date": eval_date,  # Evaluation day (ET date)
        "aggregation method": METHOD_NAME,  # Name of this method
        "forecasters_count": len(fids),  # How many people contributed that day
        "pred_distribution": round_json_vector(labels, pooled, ROUND3),  # Aggregated prediction as JSON
        "brier": round(br, ROUND3) if pd.notna(br) else np.nan,  # Brier score (rounded)
        "logloss": round(ll, ROUND3) if pd.notna(ll) else np.nan,  # Log loss (rounded)
        "ordered_brier": round(ob, ROUND3) if pd.notna(ob) else np.nan,  # Ordered Brier (rounded) or NaN
        "aggregation notes": note,  # Human-readable explanation of weights and pushes
    })

    # After scoring this question, update each forecaster’s skill history  # Append today’s individual performance to history
    rd = resolved_date_by_qid.get(qid)                # ET date, already computed above
    if y is not None and rd is not None:
        for i, f in enumerate(fids):  # For each contributor
            pi = normalize(np.clip(P[i], EPS, 1.0))   # that forecaster’s own vector on the eval day  # Safe normalized vector
            indiv_ll = logloss(pi, y)  # Compute their log loss against the truth
            hist.setdefault(f, []).append((rd, indiv_ll))  # Record (resolution date, loss) for future skill estimates

# =============================================================================  
#     5) WRITE PER-QUESTION DETAILS  # Save the detailed results to CSV
# =============================================================================  

out = pd.DataFrame(rows_out)  # Turn collected rows into a DataFrame
if not out.empty:  # If we have any results
    out["discover question id"] = out["discover question id"].astype(str)  # Ensure qid is string for safe sorting
    out = out.sort_values(["use ordinal scoring","discover question id"], kind="mergesort")  # Stable sort by type then id

out.to_csv(OUT_DETAIL_CSV, index=False)  # Write the per-question CSV to disk
print(f"[DONE] Wrote per-question details: {OUT_DETAIL_CSV.name} ({len(out)} rows).")  # Console confirmation

# ============================================================================= 
# 6) STEP-3-SHAPED SUMMARY (match Step-3 baselines EXACTLY when available)  # Build a summary table compatible with Step 3
#     • If Step-3 summary exists, import RawMean & GeometricMean rows and show them.  # Include baseline rows if found
#     • If not, still write a one-row CSV for the new method (so we never crash).  # Always produce output
# =============================================================================  

def _round_nicely(x, nd=3):  # Helper to present integers without .0 while rounding floats to nd decimals
    try:
        if pd.isna(x): return x  # Preserve NaN
        xr = round(float(x))  # Rounded to nearest int
        return int(xr) if abs(float(x) - xr) < 1e-9 else round(float(x), nd)  # If nearly integer, return int; else rounded float
    except Exception:
        return x  # If conversion fails, return original value

# Compute the NEW method means from our per-question output  # Aggregate the detailed scores to means
if out.empty:
    mean_brier_val = np.nan  # No data → NaN
    mean_logloss_val = np.nan  # No data → NaN
    mean_ord_brier_val = np.nan  # No data → NaN
else:
    mean_brier_val = float(pd.to_numeric(out["brier"], errors="coerce").mean())  # Average Brier across questions
    mean_logloss_val = float(pd.to_numeric(out["logloss"], errors="coerce").mean())  # Average LogLoss across questions
    ord_mask = out["use ordinal scoring"].apply(to_bool_ordinal)  # Select only ordinal questions
    mean_ord_brier_val = float(pd.to_numeric(out.loc[ord_mask, "ordered_brier"], errors="coerce").mean()) if ord_mask.any() else np.nan  # Mean Ordered Brier

new_row = pd.DataFrame([{  # Construct the new method’s summary row
    "method": METHOD_NAME,  # Method name
    "mean_brier": mean_brier_val,  # Mean Brier
    "mean_logloss": mean_logloss_val,  # Mean LogLoss
    "mean_ordered_brier": mean_ord_brier_val,  # Mean Ordered Brier (ordinal only)
    "brier_wins": np.nan,        # left blank unless we have Step-3 per-question file (not required here)
    "logloss_wins": np.nan,  # left blank unless we have Step-3 per-question file
}])

# Try to import Step-3 summary (to show RawMean / GeometricMean rows). If missing, we still proceed.  # Read baselines if present
step3_candidates = [  # Possible filenames used in Step 3
    DATA_DIR / "step3_method_summary.csv",
    DATA_DIR / "method_summary_table.csv",
]
step3_sum = None  # Placeholder for loaded summary
for cand in step3_candidates:
    if cand.exists():  # If the file is found
        try:
            step3_sum = pd.read_csv(cand, low_memory=False)  # Load it
            break  # Stop at the first successful load
        except Exception:
            pass  # Ignore errors and try the next candidate

if step3_sum is not None:  # If we have baselines
    needed = ["method","mean_brier","mean_logloss","mean_ordered_brier","brier_wins","logloss_wins"]  # Required columns
    for c in needed:
        if c not in step3_sum.columns:
            step3_sum[c] = np.nan  # Add missing columns filled with NaN to ensure consistency
    baselines = step3_sum[step3_sum["method"].isin(["RawMean","GeometricMean"])][needed].copy()  # Keep only the two baselines
    summary = pd.concat([new_row, baselines], ignore_index=True)  # Stack our method above the baselines
else:
    print("[INFO] Step-3 summary not found; writing new-method-only summary (no baselines).")  # Inform user if no baselines available
    summary = new_row.copy()  # Only our method is written

for c in ["mean_brier","mean_logloss","mean_ordered_brier","brier_wins","logloss_wins"]:  # For numeric presentation
    if c in summary.columns:
        summary[c] = summary[c].apply(lambda v: _round_nicely(v, 3))  # Apply neat rounding

summary = summary[["method","mean_brier","mean_logloss","mean_ordered_brier","brier_wins","logloss_wins"]]  # Enforce column order
summary.to_csv(OUT_SUMMARY_CSV, index=False)  # Save the summary CSV
print(f"[DONE] Wrote method summary ({len(summary)} rows): {OUT_SUMMARY_CSV.name}")  # Console confirmation


