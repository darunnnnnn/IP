# -*- coding: utf-8 -*-
"""
Unstructured Customer Data Activation & Progressive Enrichment System
20 Use-Case Iterative Learning Pipeline
"""

import pandas as pd
import numpy as np
from datetime import datetime

np.random.seed(42)

SEP  = "=" * 65
SEP2 = "-" * 65

def safe_rate(n, d):
    return round(n / d * 100, 2) if d > 0 else 0.0

def print_section(title):
    print(f"\n{SEP}\n  {title}\n{SEP}")

def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ------------------------------------------------------------------
# PHASE 1: DATA LOADING & VALIDATION
# ------------------------------------------------------------------
print_section("PHASE 1: DATA LOADING & VALIDATION")
print(f"  Started at : {ts()}")

df_raw = pd.read_csv("customerdataset.csv", skip_blank_lines=True, dtype={"phone": str})
df_raw.columns = df_raw.columns.str.strip().str.lower()
df_raw = df_raw.dropna(how="all").reset_index(drop=True)
df_raw.insert(0, "user_id", range(1, len(df_raw) + 1))

total_records = len(df_raw)
missing_dob   = int(df_raw["dob"].isna().sum())
missing_phone = int(df_raw["phone"].isna().sum())

def is_valid_phone(p):
    if pd.isna(p) or str(p).strip() in ("", "nan"):
        return False
    d = str(p).strip().replace("+", "").replace("-", "").replace(" ", "")
    return d.isdigit() and 10 <= len(d) <= 13

df_raw["is_valid_number"] = df_raw["phone"].apply(is_valid_phone)

df_invalid = df_raw[~df_raw["is_valid_number"]].copy()
df_valid   = (df_raw[df_raw["is_valid_number"]]
              .drop_duplicates(subset=["phone"], keep="first")
              .copy()
              .reset_index(drop=True))

dup_removed   = int(df_raw["is_valid_number"].sum()) - len(df_valid)
invalid_count = len(df_invalid)
valid_count   = len(df_valid)

# Derive age from dob for UC1 age-group targeting
df_valid["dob"] = pd.to_datetime(df_valid["dob"], errors="coerce")
current_year    = datetime.now().year
df_valid["age"] = current_year - df_valid["dob"].dt.year

def age_group(age):
    if pd.isna(age):  return "unknown"
    if age < 25:      return "youth"
    if age < 35:      return "young_adult"
    if age < 50:      return "adult"
    return "senior"

df_valid["age_group"] = df_valid["age"].apply(age_group)

# Initialise enrichment + contact tracking columns
df_valid["interest"]          = pd.NA
df_valid["engagement_score"]  = pd.array([pd.NA] * valid_count, dtype="object")
df_valid["times_contacted"]   = 0
df_valid["last_campaign_type"]= ""

print(f"  Total records loaded     : {total_records:,}")
print(f"  % missing DOB            : {safe_rate(missing_dob, total_records)}%")
print(f"  % missing phone          : {safe_rate(missing_phone, total_records)}%")
print(f"  Invalid phone records    : {invalid_count:,}")
print(f"  Duplicate phones removed : {dup_removed:,}")
print(f"  Valid unique users       : {valid_count:,}")

# ------------------------------------------------------------------
# PHASE 2: CAMPAIGN & INTEREST CONFIGURATION
# ------------------------------------------------------------------
print_section("PHASE 2: CAMPAIGN & INTEREST CONFIGURATION")

INTERESTS = ["sports", "forex", "health", "lifestyle"]

# Age-group to campaign type mapping (UC1 initial targeting)
AGE_CAMPAIGN_MAP = {
    "youth":       "sports",
    "young_adult": "forex",
    "adult":       "health",
    "senior":      "lifestyle",
    "unknown":     "lifestyle",
}

# Interest to campaign type (UC2+ matched targeting)
INTEREST_CAMPAIGN_MAP = {
    "sports":    "sports",
    "forex":     "forex",
    "health":    "health",
    "lifestyle": "lifestyle",
}

# Delivery boost per interest (enriched users get better delivery)
INTEREST_DELIVERY_BOOST = {
    "sports": 0.05, "forex": 0.06, "health": 0.04, "lifestyle": 0.03,
}

# Base response rates per campaign type
CAMPAIGN_RESPONSE_RATE = {
    "sports":    0.14,
    "forex":     0.13,
    "health":    0.12,
    "lifestyle": 0.11,
    "exploratory": 0.07,
}

print("  Interest categories : sports | forex | health | lifestyle")
print("  UC1 targeting       : age group + city")
print("  UC2-20 targeting    : 70% enriched (matched) + 30% unexplored")
print("  Enrichment          : turnout users only, partial fill")

# ------------------------------------------------------------------
# PHASE 3: SIMULATION ENGINE
# ------------------------------------------------------------------

def simulate_cycle(df, use_case_num, base_turnout=0.28):
    """
    Simulates one full campaign cycle.
    UC1: city + age-group targeting, no prior knowledge.
    UC2+: mixed 70/30 enriched/unexplored targeting.
    Returns updated df with simulation columns.
    """
    df = df.copy()
    n  = len(df)

    # --- DELIVERY ---
    base_delivery = np.full(n, 0.80)

    # Enriched users get a delivery boost from their interest
    if "interest" in df.columns:
        boosts = df["interest"].map(INTEREST_DELIVERY_BOOST).fillna(0).values
        base_delivery = np.clip(base_delivery + boosts, 0, 0.97)

    # Matched campaign users get extra delivery boost
    if "campaign_matched" in df.columns:
        base_delivery = np.where(df["campaign_matched"].values, base_delivery + 0.04, base_delivery)

    df["message_sent"]      = True
    df["message_delivered"] = np.random.random(n) < base_delivery
    delivered_idx = df.index[df["message_delivered"]]
    n_delivered   = len(delivered_idx)

    # --- RESPONSE ---
    # Base response from campaign type
    camp_types     = df.loc[delivered_idx, "campaign_type"].values
    response_probs = np.array([CAMPAIGN_RESPONSE_RATE.get(ct, 0.07) for ct in camp_types])

    # Matched interest users respond more
    if "campaign_matched" in df.columns:
        matched = df.loc[delivered_idx, "campaign_matched"].values
        response_probs = np.where(matched, response_probs + 0.08, response_probs)

    # Engagement score boost
    scores = pd.to_numeric(
        df.loc[delivered_idx, "engagement_score"], errors="coerce"
    ).fillna(0).values
    response_probs = np.clip(response_probs + scores * 0.001, 0, 0.65)

    # Contact fatigue penalty
    contacts = df.loc[delivered_idx, "times_contacted"].fillna(0).values.astype(float)
    fatigue  = np.clip(contacts * 0.015, 0, 0.08)
    response_probs = np.clip(response_probs - fatigue, 0.02, 0.65)

    df["user_responded"] = False
    df.loc[delivered_idx, "user_responded"] = np.random.random(n_delivered) < response_probs

    # --- TURNOUT ---
    responded_idx = df.index[df["user_responded"]]
    n_responded   = len(responded_idx)
    turnout_probs = np.full(n_responded, base_turnout)

    score_resp = pd.to_numeric(
        df.loc[responded_idx, "engagement_score"], errors="coerce"
    ).fillna(0).values
    # Matched users turn up more
    if "campaign_matched" in df.columns:
        matched_resp = df.loc[responded_idx, "campaign_matched"].values
        turnout_probs = np.where(matched_resp, turnout_probs + 0.08, turnout_probs)

    turnout_probs = np.clip(turnout_probs + score_resp * 0.002, 0, 0.85)
    df["turned_up"] = False
    df.loc[responded_idx, "turned_up"] = np.random.random(n_responded) < turnout_probs

    # Update contact count and last campaign type
    df["times_contacted"]    = df["times_contacted"].fillna(0).astype(int) + 1
    df["last_campaign_type"] = df["campaign_type"]

    return df


def enrich_turnout_users(df):
    """
    Enriches only users who turned up.
    Partial fill: 90% interest, 85% score.
    Progressive: only fills NaN slots.
    Interest linked to campaign type.
    """
    df = df.copy()
    turnout_idx = df.index[df["turned_up"]]
    n = len(turnout_idx)
    if n == 0:
        return df

    camp_types = df.loc[turnout_idx, "campaign_type"].values

    # Interest linked to campaign type (not random)
    new_interests = np.array([
        ct if (ct in INTERESTS and np.random.random() < 0.90) else
        (np.random.choice(INTERESTS) if np.random.random() < 0.90 else np.nan)
        for ct in camp_types
    ], dtype=object)

    score_fill = np.random.random(n) < 0.85
    new_scores = np.where(score_fill, np.random.randint(1, 101, size=n).astype(float), np.nan)

    # Progressive: only fill NaN slots
    existing_interest = df.loc[turnout_idx, "interest"].isna().values
    existing_score    = pd.to_numeric(
        df.loc[turnout_idx, "engagement_score"], errors="coerce"
    ).isna().values

    final_interests = np.where(existing_interest, new_interests,
                               df.loc[turnout_idx, "interest"].values)
    final_scores    = np.where(existing_score, new_scores,
                               df.loc[turnout_idx, "engagement_score"].values)

    df.loc[turnout_idx, "interest"] = final_interests
    df["engagement_score"] = df["engagement_score"].astype(object)
    df.loc[turnout_idx, "engagement_score"] = final_scores

    return df


def build_uc1_target(df):
    """UC1: assign campaign by age group + city (no prior knowledge)."""
    df = df.copy()
    df["campaign_type"]    = df["age_group"].map(AGE_CAMPAIGN_MAP).fillna("lifestyle")
    df["campaign_matched"] = False   # no match possible in UC1
    return df


def build_ucN_target(master_df, uc_num):
    """
    UC2-20: mixed 70/30 targeting.
    70% from enriched users (matched campaign).
    30% from unexplored users (exploratory campaign).
    """
    enriched   = master_df[master_df["interest"].notna()].copy()
    unexplored = master_df[master_df["interest"].isna()].copy()

    n_enriched_sample   = int(len(enriched) * 0.70)
    n_unexplored_sample = int(len(enriched) * 0.30)
    n_unexplored_sample = min(n_unexplored_sample, len(unexplored))

    sample_enriched   = enriched.sample(n=n_enriched_sample,   random_state=uc_num).copy()
    sample_unexplored = unexplored.sample(n=n_unexplored_sample, random_state=uc_num).copy()

    # Enriched users get matched campaign
    sample_enriched["campaign_type"]    = sample_enriched["interest"].map(INTEREST_CAMPAIGN_MAP)
    sample_enriched["campaign_matched"] = True

    # Unexplored users get exploratory campaign
    sample_unexplored["campaign_type"]    = "exploratory"
    sample_unexplored["campaign_matched"] = False

    combined = pd.concat([sample_enriched, sample_unexplored], ignore_index=True)
    return combined, len(sample_enriched), len(sample_unexplored)


# ------------------------------------------------------------------
# PHASE 4: MASTER DATASET — initialise working copy
# ------------------------------------------------------------------
df_master = df_valid.copy()

# Metrics tracker across all use cases
metrics = []

# ------------------------------------------------------------------
# PHASE 5: 20 USE-CASE ITERATIVE LEARNING LOOP
# ------------------------------------------------------------------
print_section("PHASE 5: 20 USE-CASE ITERATIVE LEARNING LOOP")
print(f"  Starting loop at : {ts()}\n")

for uc in range(1, 21):

    print(f"\n  {SEP2}")
    print(f"  USE CASE {uc:02d}  |  {ts()}")
    print(f"  {SEP2}")

    if uc == 1:
        # UC1: age-group + city targeting, full valid set
        df_cycle = build_uc1_target(df_master.copy())
        n_enriched_used   = 0
        n_unexplored_used = len(df_cycle)
        print(f"  Strategy   : Age-group + city targeting (no prior knowledge)")
        print(f"  Users      : {len(df_cycle):,}  (all valid users)")
    else:
        # UC2-20: mixed 70/30 targeting
        df_cycle, n_enriched_used, n_unexplored_used = build_ucN_target(df_master, uc)
        enriched_total = int(df_master["interest"].notna().sum())
        print(f"  Strategy   : 70% enriched ({n_enriched_used:,}) + 30% unexplored ({n_unexplored_used:,})")
        print(f"  Enriched pool available : {enriched_total:,}")
        print(f"  Total users this cycle  : {len(df_cycle):,}")

    # Turnout rate increases slightly each cycle as targeting improves
    cycle_turnout = min(0.28 + (uc - 1) * 0.012, 0.55)

    # Simulate
    df_cycle = simulate_cycle(df_cycle, use_case_num=uc, base_turnout=cycle_turnout)

    # Enrich turnout users
    df_cycle = enrich_turnout_users(df_cycle)

    # Safe update of master dataset via user_id index
    df_master = df_master.set_index("user_id")
    upd = df_cycle.set_index("user_id")[
        ["interest", "engagement_score", "times_contacted", "last_campaign_type"]
    ]
    df_master.update(upd)
    df_master = df_master.reset_index()

    # Collect metrics
    n_sent      = int(df_cycle["message_sent"].sum())
    n_delivered = int(df_cycle["message_delivered"].sum())
    n_responded = int(df_cycle["user_responded"].sum())
    n_turnout   = int(df_cycle["turned_up"].sum())
    n_enriched  = int(df_master["interest"].notna().sum())
    resp_rate   = safe_rate(n_responded, n_delivered)
    turn_rate   = safe_rate(n_turnout, n_responded)
    enrich_pct  = safe_rate(n_enriched, valid_count)

    metrics.append({
        "use_case":        uc,
        "sent":            n_sent,
        "delivered":       n_delivered,
        "responded":       n_responded,
        "turnout":         n_turnout,
        "response_rate":   resp_rate,
        "turnout_rate":    turn_rate,
        "total_enriched":  n_enriched,
        "enriched_pct":    enrich_pct,
    })

    print(f"  Messages sent        : {n_sent:,}")
    print(f"  Messages delivered   : {n_delivered:,}  ({safe_rate(n_delivered, n_sent)}%)")
    print(f"  Users responded      : {n_responded:,}  ({resp_rate}% of delivered)")
    print(f"  Physically turned up : {n_turnout:,}  ({turn_rate}% of responders)")
    print(f"  Total enriched so far: {n_enriched:,}  ({enrich_pct}% of valid users)")

# ------------------------------------------------------------------
# PHASE 6: MASTER DATASET SAVE
# ------------------------------------------------------------------
print_section("PHASE 6: MASTER DATASET UPDATE & SAVE")

total_enriched  = int(df_master["interest"].notna().sum())
total_contacted = int((df_master["times_contacted"] > 0).sum())

print(f"  Total valid users        : {valid_count:,}")
print(f"  Total enriched users     : {total_enriched:,}  ({safe_rate(total_enriched, valid_count)}%)")
print(f"  Total users contacted    : {total_contacted:,}  ({safe_rate(total_contacted, valid_count)}%)")

print("\n  Interest distribution (master):")
print(df_master["interest"].value_counts().to_string())

df_master.to_csv("master_dataset_enriched.csv", index=False)
print("\n  Master dataset saved to: master_dataset_enriched.csv")

# ------------------------------------------------------------------
# PHASE 7: INSIGHTS & PROGRESSIVE IMPROVEMENT
# ------------------------------------------------------------------
print_section("PHASE 7: INSIGHTS & PROGRESSIVE IMPROVEMENT")

df_metrics = pd.DataFrame(metrics)

print(f"\n  {'UC':<5} {'Sent':>10} {'Delivered':>10} {'Responded':>10} "
      f"{'Resp%':>7} {'Turnout%':>9} {'Enriched':>10} {'Enrich%':>8}")
print(f"  {SEP2}")
for _, row in df_metrics.iterrows():
    print(f"  {int(row['use_case']):<5} {int(row['sent']):>10,} {int(row['delivered']):>10,} "
          f"{int(row['responded']):>10,} {row['response_rate']:>6}% "
          f"{row['turnout_rate']:>8}% {int(row['total_enriched']):>10,} "
          f"{row['enriched_pct']:>7}%")

# Improvement summary
uc1_resp  = df_metrics.loc[df_metrics["use_case"] == 1,  "response_rate"].values[0]
uc10_resp = df_metrics.loc[df_metrics["use_case"] == 10, "response_rate"].values[0]
uc20_resp = df_metrics.loc[df_metrics["use_case"] == 20, "response_rate"].values[0]
uc1_enr   = df_metrics.loc[df_metrics["use_case"] == 1,  "enriched_pct"].values[0]
uc20_enr  = df_metrics.loc[df_metrics["use_case"] == 20, "enriched_pct"].values[0]

print(f"\n  Response rate  UC1  : {uc1_resp}%")
print(f"  Response rate  UC10 : {uc10_resp}%")
print(f"  Response rate  UC20 : {uc20_resp}%")
print(f"  Enriched users UC1  : {uc1_enr}%")
print(f"  Enriched users UC20 : {uc20_enr}%")
print(f"  Total improvement   : +{round(uc20_resp - uc1_resp, 2)}% response rate")
print(f"  Enrichment growth   : +{round(uc20_enr - uc1_enr, 2)}% of valid users enriched")

# Top city from UC1 cycle
uc1_cycle_data = df_master[df_master["times_contacted"] > 0]
city_counts = df_master["city"].value_counts()
if not city_counts.empty:
    print(f"\n  Largest city in dataset : {city_counts.idxmax()} ({city_counts.max():,} users)")

print("\n  Interest distribution after 20 cycles:")
print(df_master["interest"].value_counts().to_string())

# ------------------------------------------------------------------
# FINAL SUMMARY
# ------------------------------------------------------------------
print_section("FINAL SUMMARY")

print(f"  Initial dataset size     : {total_records:,}")
print(f"  Valid unique users       : {valid_count:,}")
print(f"  Invalid/removed users    : {invalid_count + dup_removed:,}")
print(f"  Total enriched (final)   : {total_enriched:,}  ({safe_rate(total_enriched, valid_count)}%)")
print(f"  Total campaign cycles    : 20")
print(f"  Response rate UC1        : {uc1_resp}%")
print(f"  Response rate UC20       : {uc20_resp}%")
print(f"  Overall improvement      : +{round(uc20_resp - uc1_resp, 2)}%")

print("\n  Sample of enriched master dataset:")
cols = ["user_id", "name", "city", "age_group", "interest", "engagement_score", "times_contacted"]
print(df_master[df_master["interest"].notna()].head(10)[cols].to_string(index=False))

print(f"\n{SEP}")
print("  KEY ASSUMPTIONS")
print(SEP)
print("  - All behavior (response, turnout, enrichment) is simulated")
print("  - UC1 uses age group + city as targeting signals")
print("  - UC2-20 use 70% enriched + 30% unexplored (mixed targeting)")
print("  - Interest is linked to campaign type, not randomly assigned")
print("  - Enrichment is partial: 90% interest fill, 85% score fill")
print("  - Only physically turned-up users are enriched")
print("  - Contact fatigue reduces response probability over time")
print("  - Turnout rate improves slightly each cycle (+1.2% per cycle)")
print("  - Progressive enrichment: existing values are never overwritten")
print(f"\n{SEP}")
print("  CORE IDEA")
print(SEP)
print("  'Start with limited knowledge, learn from interaction,")
print("   use learning to improve targeting,")
print("   repeat until data is enriched.'")
print(SEP)
