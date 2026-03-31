# -*- coding: utf-8 -*-
"""
Unstructured Customer Data Activation & Progressive Enrichment System
Multi-Use-Case Iterative Learning Pipeline
"""

import pandas as pd
import numpy as np
from datetime import datetime

np.random.seed(42)

SEP = "=" * 65

# ------------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------------

def safe_rate(numerator, denominator):
    return round(numerator / denominator * 100, 2) if denominator > 0 else 0.0

def print_section(title):
    print(f"\n{SEP}\n  {title}\n{SEP}")

def timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# ------------------------------------------------------------------
# PHASE 1: LOAD & VALIDATE
# ------------------------------------------------------------------
print_section("PHASE 1: DATA LOADING & VALIDATION")
print(f"  Started at : {timestamp()}")

df_raw = pd.read_csv("customerdataset.csv", skip_blank_lines=True, dtype={"phone": str})
df_raw.columns = df_raw.columns.str.strip().str.lower()
df_raw = df_raw.dropna(how="all").reset_index(drop=True)
df_raw.insert(0, "user_id", range(1, len(df_raw) + 1))

total_records = len(df_raw)
missing_dob   = int(df_raw["dob"].isna().sum())
missing_phone = int(df_raw["phone"].isna().sum())

def is_valid_phone(phone):
    if pd.isna(phone) or str(phone).strip() in ("", "nan"):
        return False
    digits = str(phone).strip().replace("+", "").replace("-", "").replace(" ", "")
    return digits.isdigit() and 10 <= len(digits) <= 13

df_raw["is_valid_number"] = df_raw["phone"].apply(is_valid_phone)

# Separate valid and invalid clearly — no mixing
df_invalid = df_raw[~df_raw["is_valid_number"]].copy()
df_valid   = df_raw[df_raw["is_valid_number"]].drop_duplicates(subset=["phone"], keep="first").copy().reset_index(drop=True)

dup_removed     = df_raw["is_valid_number"].sum() - len(df_valid)
invalid_count   = len(df_invalid)
valid_count     = len(df_valid)

print(f"  Total records loaded     : {total_records:,}")
print(f"  % missing DOB            : {safe_rate(missing_dob, total_records)}%")
print(f"  % missing phone          : {safe_rate(missing_phone, total_records)}%")
print(f"  Invalid phone records    : {invalid_count:,}")
print(f"  Duplicate phones removed : {dup_removed:,}")
print(f"  Valid unique users       : {valid_count:,}")

# ------------------------------------------------------------------
# PHASE 2: CAMPAIGN METADATA REGISTRY
# ------------------------------------------------------------------
print_section("PHASE 2: CAMPAIGN METADATA REGISTRY")

CAMPAIGNS = {
    "C01": {"name": "Mumbai Local",    "type": "city",     "city": "Mumbai",    "objective": "awareness"},
    "C02": {"name": "Delhi Local",     "type": "city",     "city": "Delhi",     "objective": "awareness"},
    "C03": {"name": "Bengaluru Local", "type": "city",     "city": "Bengaluru", "objective": "awareness"},
    "C04": {"name": "Chennai Local",   "type": "city",     "city": "Chennai",   "objective": "awareness"},
    "C05": {"name": "Hyderabad Local", "type": "city",     "city": "Hyderabad", "objective": "awareness"},
    "C06": {"name": "Kolkata Local",   "type": "city",     "city": "Kolkata",   "objective": "awareness"},
    "C07": {"name": "Pune Local",      "type": "city",     "city": "Pune",      "objective": "awareness"},
    "C08": {"name": "Jaipur Local",    "type": "city",     "city": "Jaipur",    "objective": "awareness"},
    "C09": {"name": "Lucknow Local",   "type": "city",     "city": "Lucknow",   "objective": "awareness"},
    "C10": {"name": "Ahmedabad Local", "type": "city",     "city": "Ahmedabad", "objective": "awareness"},
    "C11": {"name": "Generic Reach",   "type": "generic",  "city": None,        "objective": "awareness"},
    "C12": {"name": "Targeted Pref",   "type": "targeted", "city": None,        "objective": "conversion"},
    "C13": {"name": "High Engagement", "type": "priority", "city": None,        "objective": "retention"},
}

CITY_TO_CAMPAIGN = {v["city"]: k for k, v in CAMPAIGNS.items() if v["city"]}

CATEGORIES = ["Food & Beverage", "Personal Care", "Electronics", "Fashion", "Home & Living", "Health & Wellness"]

# Preference-based delivery boost (targeted campaigns perform better)
PREF_DELIVERY_BOOST = {
    "Food & Beverage": 0.05, "Personal Care": 0.04, "Electronics": 0.06,
    "Fashion": 0.05, "Home & Living": 0.03, "Health & Wellness": 0.04,
}

for cid, meta in CAMPAIGNS.items():
    print(f"  {cid} | {meta['name']:<20} | type={meta['type']:<10} | objective={meta['objective']}")

# ------------------------------------------------------------------
# PHASE 3: CAMPAIGN ASSIGNMENT FUNCTION
# ------------------------------------------------------------------

def assign_campaign(df, mode="city"):
    """
    mode='city'     -> Use Case 1: assign by city
    mode='targeted' -> Use Case 2: use preference if known
    mode='priority' -> Use Case 3: use preference + engagement score
    """
    df = df.copy()
    if mode == "city":
        df["campaign_id"] = df["city"].map(CITY_TO_CAMPAIGN).fillna("C11")
    elif mode == "targeted":
        df["campaign_id"] = np.where(df["preference"].notna(), "C12", "C11")
    elif mode == "priority":
        df["campaign_id"] = np.where(
            (df["preference"].notna()) & (df["engagement_score"] >= 50),
            "C13",
            np.where(df["preference"].notna(), "C12", "C11")
        )
    df["campaign_name"] = df["campaign_id"].map(lambda x: CAMPAIGNS[x]["name"])
    df["campaign_type"] = df["campaign_id"].map(lambda x: CAMPAIGNS[x]["type"])
    return df

# ------------------------------------------------------------------
# PHASE 4: SIMULATION ENGINE
# ------------------------------------------------------------------

def simulate_campaign(df, base_delivery=0.80, base_response=0.12,
                      base_turnout=0.30, sample_frac=1.0, label=""):
    """
    Simulates one full campaign cycle on df.
    Returns df with simulation columns added.
    Applies sampling (budget constraint), variable delivery/response
    based on campaign type and user enrichment.
    """
    df = df.copy()

    # Budget constraint: sample a fraction of eligible users
    if sample_frac < 1.0:
        target_idx = df.sample(frac=sample_frac, random_state=42).index
        df["message_sent"] = df.index.isin(target_idx)
    else:
        df["message_sent"] = True

    n_sent = int(df["message_sent"].sum())
    sent_idx = df.index[df["message_sent"]]

    # Variable delivery: targeted/priority campaigns get a boost
    delivery_probs = np.full(n_sent, base_delivery)
    if "campaign_type" in df.columns:
        types = df.loc[sent_idx, "campaign_type"].values
        delivery_probs = np.where(types == "targeted", base_delivery + 0.05,
                         np.where(types == "priority", base_delivery + 0.08,
                                  delivery_probs))

    df["message_delivered"] = False
    df.loc[sent_idx, "message_delivered"] = np.random.random(n_sent) < delivery_probs

    delivered_idx = df.index[df["message_delivered"]]
    n_delivered = len(delivered_idx)

    # Variable response: enriched users respond more
    response_probs = np.full(n_delivered, base_response)
    if "engagement_score" in df.columns:
        scores = df.loc[delivered_idx, "engagement_score"].fillna(0).values
        # Each 10 points of engagement adds ~1% response probability
        response_probs = np.clip(response_probs + scores * 0.001, 0, 0.60)

    if "campaign_type" in df.columns:
        types = df.loc[delivered_idx, "campaign_type"].values
        response_probs = np.where(types == "targeted", response_probs + 0.05,
                         np.where(types == "priority", response_probs + 0.10,
                                  response_probs))

    df["user_responded"] = False
    df.loc[delivered_idx, "user_responded"] = np.random.random(n_delivered) < response_probs

    # Turnout: subset of responders who physically show up
    responded_idx = df.index[df["user_responded"]]
    n_responded = len(responded_idx)

    turnout_probs = np.full(n_responded, base_turnout)
    if "engagement_score" in df.columns:
        scores = df.loc[responded_idx, "engagement_score"].fillna(0).values
        turnout_probs = np.clip(turnout_probs + scores * 0.002, 0, 0.80)

    df["turned_up"] = False
    df.loc[responded_idx, "turned_up"] = np.random.random(n_responded) < turnout_probs

    n_turnout = int(df["turned_up"].sum())

    # Print stats for this cycle
    n_responded_total = int(df["user_responded"].sum())
    print(f"\n  [{label}]")
    print(f"    Messages sent      : {n_sent:,}")
    print(f"    Messages delivered : {n_delivered:,}  ({safe_rate(n_delivered, n_sent)}%)")
    print(f"    Users responded    : {n_responded_total:,}  ({safe_rate(n_responded_total, n_delivered)}% of delivered)")
    print(f"    Physically turned up: {n_turnout:,}  ({safe_rate(n_turnout, n_responded_total)}% of responders)")

    return df

# ------------------------------------------------------------------
# PHASE 5: ENRICHMENT ENGINE (only turnout users)
# ------------------------------------------------------------------

def enrich_turnout_users(df):
    """
    Enriches only users who turned up.
    Applies partial enrichment (not all fields guaranteed).
    Links preference to campaign type for realism.
    """
    df = df.copy()
    turnout_idx = df.index[df["turned_up"]]
    n = len(turnout_idx)

    if n == 0:
        print("    No turnout users to enrich.")
        return df

    # Assign preference (90% fill rate — partial enrichment)
    pref_fill = np.random.random(n) < 0.90
    prefs = np.where(pref_fill, np.random.choice(CATEGORIES, size=n), np.nan)

    # Engagement score (85% fill rate)
    score_fill = np.random.random(n) < 0.85
    scores = np.where(score_fill, np.random.randint(1, 101, size=n).astype(float), np.nan)

    # Only update if column doesn't exist yet (first enrichment)
    # or update only NaN slots (progressive enrichment)
    if "preference" not in df.columns:
        df["preference"] = pd.Series(dtype="object")
    if "engagement_score" not in df.columns:
        df["engagement_score"] = pd.Series(dtype="float64")

    # Progressive: only fill where currently NaN
    existing_pref  = df.loc[turnout_idx, "preference"].isna().values
    existing_score = df.loc[turnout_idx, "engagement_score"].isna().values

    new_prefs  = np.where(existing_pref,  prefs,  df.loc[turnout_idx, "preference"].values)
    new_scores = np.where(existing_score, scores, df.loc[turnout_idx, "engagement_score"].values)

    df.loc[turnout_idx, "preference"]       = new_prefs
    df["engagement_score"] = df["engagement_score"].astype(object); df.loc[turnout_idx, "engagement_score"] = new_scores

    enriched = int(df["preference"].notna().sum())
    print(f"    Turnout users enriched : {n:,}")
    print(f"    Total with preference  : {enriched:,}  ({safe_rate(enriched, len(df))}% of valid users)")
    return df

# ------------------------------------------------------------------
# USE CASE 1: INITIAL CAMPAIGN (city-based, full reach)
# ------------------------------------------------------------------
print_section("USE CASE 1: INITIAL CAMPAIGN (City-Based Targeting)")
print(f"  Strategy : Assign campaigns by city, target all valid users")
print(f"  Timestamp: {timestamp()}")

df_uc1 = assign_campaign(df_valid.copy(), mode="city")
df_uc1 = simulate_campaign(df_uc1, base_delivery=0.80, base_response=0.12,
                            base_turnout=0.28, sample_frac=1.0, label="UC1")

print_section("  ENRICHMENT — Use Case 1 (Turnout Users Only)")
df_uc1 = enrich_turnout_users(df_uc1)

uc1_sent      = int(df_uc1["message_sent"].sum())
uc1_delivered = int(df_uc1["message_delivered"].sum())
uc1_responded = int(df_uc1["user_responded"].sum())
uc1_turnout   = int(df_uc1["turned_up"].sum())
uc1_enriched  = int(df_uc1["preference"].notna().sum())
uc1_resp_rate = safe_rate(uc1_responded, uc1_delivered)
uc1_turn_rate = safe_rate(uc1_turnout, uc1_responded)

# ------------------------------------------------------------------
# USE CASE 2: IMPROVED TARGETING (preference-based)
# ------------------------------------------------------------------
print_section("USE CASE 2: IMPROVED TARGETING (Preference-Based)")
print(f"  Strategy : Use enriched preference data for targeted campaigns")
print(f"  Timestamp: {timestamp()}")

# Carry forward enrichment from UC1 into the master valid set
df_master = df_valid.copy()
df_master["preference"]      = df_uc1["preference"].values
df_master["engagement_score"] = df_uc1["engagement_score"].values

df_uc2 = assign_campaign(df_master.copy(), mode="targeted")

# Only target users who were enriched OR were not reached in UC1
# (budget constraint: 70% sample to simulate realistic targeting)
df_uc2 = simulate_campaign(df_uc2, base_delivery=0.83, base_response=0.15,
                            base_turnout=0.32, sample_frac=0.70, label="UC2")

print_section("  ENRICHMENT — Use Case 2 (Turnout Users Only)")
df_uc2 = enrich_turnout_users(df_uc2)

uc2_sent      = int(df_uc2["message_sent"].sum())
uc2_delivered = int(df_uc2["message_delivered"].sum())
uc2_responded = int(df_uc2["user_responded"].sum())
uc2_turnout   = int(df_uc2["turned_up"].sum())
uc2_enriched  = int(df_uc2["preference"].notna().sum())
uc2_resp_rate = safe_rate(uc2_responded, uc2_delivered)
uc2_turn_rate = safe_rate(uc2_turnout, uc2_responded)

# ------------------------------------------------------------------
# USE CASE 3: PRIORITY TARGETING (preference + engagement score)
# ------------------------------------------------------------------
print_section("USE CASE 3: PRIORITY TARGETING (Preference + Engagement Score)")
print(f"  Strategy : Prioritize high-engagement enriched users")
print(f"  Timestamp: {timestamp()}")

# Merge UC2 enrichment back
df_master["preference"]       = np.where(df_uc2["preference"].notna(),
                                          df_uc2["preference"].values,
                                          df_master["preference"].values)
df_master["engagement_score"] = np.where(df_uc2["engagement_score"].notna(),
                                          df_uc2["engagement_score"].values,
                                          df_master["engagement_score"].values)

df_uc3 = assign_campaign(df_master.copy(), mode="priority")

# Only target enriched users with engagement >= 40 (priority list)
priority_mask = (
    df_uc3["preference"].notna() &
    df_uc3["engagement_score"].notna() &
    (df_uc3["engagement_score"].astype(float) >= 40)
)
df_uc3_target = df_uc3[priority_mask].copy().reset_index(drop=True)

print(f"\n  Priority-eligible users : {len(df_uc3_target):,}")

df_uc3_target = simulate_campaign(df_uc3_target, base_delivery=0.88, base_response=0.22,
                                   base_turnout=0.40, sample_frac=1.0, label="UC3")

print_section("  ENRICHMENT — Use Case 3 (Turnout Users Only)")
df_uc3_target = enrich_turnout_users(df_uc3_target)

uc3_sent      = int(df_uc3_target["message_sent"].sum())
uc3_delivered = int(df_uc3_target["message_delivered"].sum())
uc3_responded = int(df_uc3_target["user_responded"].sum())
uc3_turnout   = int(df_uc3_target["turned_up"].sum())
uc3_enriched  = int(df_uc3_target["preference"].notna().sum())
uc3_resp_rate = safe_rate(uc3_responded, uc3_delivered)
uc3_turn_rate = safe_rate(uc3_turnout, uc3_responded)

# ------------------------------------------------------------------
# PHASE 6: MASTER DATASET UPDATE
# ------------------------------------------------------------------
print_section("PHASE 6: MASTER DATASET UPDATE")

# Merge all enrichment back into master
for src_df in [df_uc1, df_uc2]:
    mask = src_df["preference"].notna()
    df_master.loc[mask[mask].index, "preference"]       = src_df.loc[mask, "preference"].values
    df_master.loc[mask[mask].index, "engagement_score"] = src_df.loc[mask, "engagement_score"].values

# UC3 has a different index (filtered subset), merge by user_id
uc3_enriched_df = df_uc3_target[df_uc3_target["preference"].notna()][["user_id", "preference", "engagement_score"]]
df_master = df_master.merge(uc3_enriched_df.rename(columns={
    "preference": "pref_uc3", "engagement_score": "score_uc3"
}), on="user_id", how="left")

df_master["preference"] = np.where(
    df_master["pref_uc3"].notna(), df_master["pref_uc3"], df_master["preference"]
)
df_master["engagement_score"] = np.where(
    df_master["score_uc3"].notna(), df_master["score_uc3"], df_master["engagement_score"]
)
df_master.drop(columns=["pref_uc3", "score_uc3"], inplace=True)

total_enriched = int(df_master["preference"].notna().sum())
print(f"  Total valid users in master  : {valid_count:,}")
print(f"  Total enriched users         : {total_enriched:,}  ({safe_rate(total_enriched, valid_count)}%)")

print("\n  Preference distribution (master):")
print(df_master["preference"].value_counts().to_string())

df_master.to_csv("master_dataset_enriched.csv", index=False)
print("\n  Master dataset saved to: master_dataset_enriched.csv")

# ------------------------------------------------------------------
# PHASE 7: INSIGHTS
# ------------------------------------------------------------------
print_section("PHASE 7: INSIGHTS")

# Top responding city (from UC1 which has all cities)
city_resp = df_uc1[df_uc1["user_responded"]]["city"].value_counts()
if not city_resp.empty:
    print(f"  Top responding city (UC1) : {city_resp.idxmax()} ({city_resp.max():,} responses)")

# Campaign type performance (UC2)
if "campaign_type" in df_uc2.columns:
    print("\n  UC2 Response rate by campaign type:")
    ct = df_uc2[df_uc2["message_delivered"]].groupby("campaign_type").agg(
        delivered=("message_delivered", "sum"),
        responded=("user_responded", "sum")
    )
    ct["response_rate_%"] = (ct["responded"] / ct["delivered"] * 100).round(2)
    print(ct.to_string())

most_common = df_master["preference"].value_counts()
if not most_common.empty:
    print(f"\n  Most common preference : {most_common.idxmax()} ({most_common.max():,} users)")

# ------------------------------------------------------------------
# FINAL SUMMARY
# ------------------------------------------------------------------
print_section("FINAL SUMMARY")

print(f"  Initial dataset size         : {total_records:,}")
print(f"  Valid unique users           : {valid_count:,}")
print(f"  Invalid/removed users        : {invalid_count + dup_removed:,}")
print(f"  Total enriched users         : {total_enriched:,}  ({safe_rate(total_enriched, valid_count)}%)")

print(f"""
  {'Metric':<30} {'UC1':>12} {'UC2':>12} {'UC3':>12}
  {'-'*66}
  {'Messages Sent':<30} {uc1_sent:>12,} {uc2_sent:>12,} {uc3_sent:>12,}
  {'Messages Delivered':<30} {uc1_delivered:>12,} {uc2_delivered:>12,} {uc3_delivered:>12,}
  {'Users Responded':<30} {uc1_responded:>12,} {uc2_responded:>12,} {uc3_responded:>12,}
  {'Physically Turned Up':<30} {uc1_turnout:>12,} {uc2_turnout:>12,} {uc3_turnout:>12,}
  {'Response Rate (% delivered)':<30} {uc1_resp_rate:>11}% {uc2_resp_rate:>11}% {uc3_resp_rate:>11}%
  {'Turnout Rate (% responded)':<30} {uc1_turn_rate:>11}% {uc2_turn_rate:>11}% {uc3_turn_rate:>11}%
  {'Enriched After Cycle':<30} {uc1_enriched:>12,} {uc2_enriched:>12,} {uc3_enriched:>12,}
""")

resp_improvement_1_2 = round(uc2_resp_rate - uc1_resp_rate, 2)
resp_improvement_2_3 = round(uc3_resp_rate - uc2_resp_rate, 2)
print(f"  Response rate improvement UC1->UC2 : +{resp_improvement_1_2}%")
print(f"  Response rate improvement UC2->UC3 : +{resp_improvement_2_3}%")

print("\n  Sample of enriched master dataset:")
sample_cols = ["user_id", "name", "city", "preference", "engagement_score"]
print(df_master[df_master["preference"].notna()].head(8)[sample_cols].to_string(index=False))

print(f"\n{SEP}")
print("  KEY ASSUMPTIONS")
print(SEP)
print("  - All behavior (response, turnout, enrichment) is simulated")
print("  - No real customer data is used for decisions")
print("  - Delivery/response rates vary by campaign type and user score")
print("  - Enrichment is partial (90% pref fill, 85% score fill)")
print("  - Only physically turned-up users are enriched")
print("  - Each use case reuses learnings from the previous cycle")
print(f"\n{SEP}")
print("  CORE IDEA")
print(SEP)
print("  'We do not assume customer behavior upfront.")
print("   We activate data safely, observe behavior,")
print("   and use interaction to progressively improve intelligence.'")
print(SEP)
