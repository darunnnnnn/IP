# Unstructured Customer Data Activation & Progressive Enrichment System

A Python-based multi-use-case iterative learning pipeline that simulates real-world customer data activation from raw, unstructured data.

## Overview

This system takes a raw dataset of 10 million customer records and progressively enriches it through 3 campaign cycles, each smarter than the last.

## Pipeline Phases

| Phase | Description |
|---|---|
| Phase 1 | Data loading & validation — separates valid/invalid users |
| Phase 2 | Campaign metadata registry (13 campaigns with type & objective) |
| Phase 3 | Campaign assignment (city / preference / priority modes) |
| Phase 4 | Simulation engine (variable delivery, response, turnout) |
| Phase 5 | Enrichment engine (turnout users only, partial fill) |
| Phase 6 | Master dataset update |
| Phase 7 | Insights & analytics |

## Use Cases (Iterative Learning)

- **UC1 — City-Based**: Target all valid users by city. Response rate: ~12%
- **UC2 — Preference-Based**: Use enriched data for targeted campaigns. Response rate: ~15%
- **UC3 — Priority Targeting**: Use preference + engagement score. Response rate: ~38%

## Key Results (10M records)

| Metric | UC1 | UC2 | UC3 |
|---|---|---|---|
| Messages Sent | 9,029,457 | 6,320,620 | 253,669 |
| Response Rate | 11.98% | 15.28% | 38.12% |
| Turnout Rate | 27.95% | 32.5% | 54.3% |

## How to Run

```bash
pip install pandas numpy
python customer_activation_system.py
```

> Place `customerdataset.csv` in the same directory before running.

## Core Idea

> "We do not assume customer behavior upfront. We activate data safely, observe behavior, and use interaction to progressively improve intelligence."
