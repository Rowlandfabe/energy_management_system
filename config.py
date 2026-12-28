"""
config.py - settings shared by every part of the system.

Keeping these values in one place means every stage (data, models,
streaming, dashboard) uses exactly the same buildings, dates and files.
"""
from pathlib import Path

# ---------------------------------------------------------------
# Folders
# ---------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"              # original BDG2 files
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"  # cleaned files we create
DOCS_DIR = PROJECT_DIR / "docs"                      # reports for the dissertation

# ---------------------------------------------------------------
# BDG2 download links (Miller et al., 2020)
# The files are stored on GitHub with Git LFS, so we use the
# "media.githubusercontent.com" address to get the real CSV files.
# ---------------------------------------------------------------
BDG2_BASE_URL = ("https://media.githubusercontent.com/media/"
                 "buds-lab/building-data-genome-project-2/master/data")
BDG2_FILES = {
    "metadata.csv": f"{BDG2_BASE_URL}/metadata/metadata.csv",
    "weather.csv": f"{BDG2_BASE_URL}/weather/weather.csv",
    "electricity_cleaned.csv": f"{BDG2_BASE_URL}/meters/cleaned/electricity_cleaned.csv",
}

# ---------------------------------------------------------------
# Building selection rule (Objective O2)
# ---------------------------------------------------------------
SITE_ID = "Wolf"                     # BDG2 site in Europe (timezone Europe/Dublin)
PRIMARY_USE = "Education"            # education buildings only
SUB_USE = "College Classroom"        # university teaching buildings
MAX_MISSING_HOURS = 3                # at most 3 missing hours in 2016-2017
MIN_MEAN_KWH = 50                    # average load of at least 50 kWh per hour

# ---------------------------------------------------------------
# Cleaning settings
# ---------------------------------------------------------------
MAX_GAP_TO_FILL_HOURS = 3            # fill gaps of up to 3 hours by straight-line interpolation
FLATLINE_HOURS = 24                  # flag the same reading repeated for 24+ hours

# ---------------------------------------------------------------
# Train/test split (Objective O4): train on 2016, test on 2017
# ---------------------------------------------------------------
TRAIN_START, TRAIN_END = "2016-01-01 00:00", "2016-12-31 23:00"
TEST_START, TEST_END = "2017-01-01 00:00", "2017-12-31 23:00"

# Output files
CLEAN_DATA_FILE = PROCESSED_DIR / "hourly_electricity_weather.csv"
BUILDINGS_FILE = PROCESSED_DIR / "buildings.csv"
DATA_REPORT_FILE = DOCS_DIR / "data_cleansing_report.md"

# ---------------------------------------------------------------
# Real-time feed, alerts and recommendations
# ---------------------------------------------------------------
DATABASE_FILE = PROJECT_DIR / "data" / "energy.db"   # SQLite database the dashboard reads
SECONDS_PER_HOUR = 2          # live replay speed: one hour of readings every 2 seconds

# Alert rule: a reading is "high" when actual use is more than
#   ALERT_STD_MULTIPLIER x the model's normal error  AND  ALERT_MIN_PERCENT above predicted.
# An alert is raised only after ALERT_MIN_HOURS high hours in a row (one high hour may be a blip).
ALERT_STD_MULTIPLIER = 3
ALERT_MIN_PERCENT = 15
ALERT_MIN_HOURS = 2
PERSISTENT_HOURS = 6          # an alert lasting this long is flagged as persistent

# Working hours (anything else, weekends and holidays count as "out of hours")
WORKING_HOURS_START = 7       # 07:00
WORKING_HOURS_END = 19        # 19:00

# Cost and carbon factors (stated assumptions, see the dissertation)
# Price: average UK non-domestic electricity price, Q2 2026, including Climate Change Levy:
#   24.51p per kWh (DESNZ, Quarterly Energy Prices, September 2026)
PRICE_GBP_PER_KWH = 0.2451
# Carbon: UK grid electricity, 2025 government GHG conversion factor: 0.177 kg CO2e per kWh
#   (DESNZ, Greenhouse gas reporting: conversion factors 2025)
CO2_KG_PER_KWH = 0.177
