# University Building Energy Management System

Software for the MSc dissertation **"Real-Time Data Analysis and Visualisation of University
Building Energy Consumption Prediction and Management"** (PROM02, University of Sunderland).

The system receives hourly electricity readings for 10 university teaching buildings, predicts
what each building should be using, raises an alert when use is much higher than predicted,
recommends what to do with the extra cost and carbon, and shows everything on a web dashboard.

Readings can come from two sources, through the same engine (`engine.py`):
- **Replay:** real 2017 readings from the Building Data Genome Project 2 (BDG2), played back as
  if they were arriving live (simulated real time, as agreed with the supervisor).
- **Live input:** meters or a building management system send readings to `/api/ingest`.

## Quick start (Windows, VS Code)

One time only, in a terminal in this folder:
```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python 01_download_data.py        # downloads BDG2 (about 195 MB)
python 02_prepare_data.py         # selects and cleans the 10 buildings
python 03_train_models.py         # trains the prediction models (about 1 minute)
```
(If Windows blocks the activate script: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.)

Then, every time:
```
.venv\Scripts\activate
python run.py
```
The dashboard opens in your browser at http://127.0.0.1:5000 and the replay starts from
6 March 2017 (one hour of data every 2 seconds). Stop with **Ctrl + C**.

| Command | What it does |
|---|---|
| `python run.py` | Replay from 6 March 2017 with the dashboard |
| `python run.py --start 2017-01-01 --speed 1` | Another start date, one hour per second |
| `python run.py --fast` | Replay the whole of 2017 at full speed, then keep the dashboard open |
| `python run.py --live --history-until 2017-03-06` | Live input: wait for meter readings at `/api/ingest` |
| `python send_live_readings.py --start 2017-03-06` | (second terminal) a meter simulator that sends readings over the network |

## What is on the dashboard
- **Headline numbers:** use now against prediction, use, cost and carbon today, active alerts.
- **Actual vs predicted** for any building over the last 48 hours (red dots = abnormal hours).
- **Alerts and recommended actions**, with the reason, extra kWh, cost and CO2.
- **All buildings**, including use per m² so buildings of different sizes compare fairly.
- **This week at a glance:** week-on-week change, share of use while the building is closed, alerts.
- **Prediction accuracy** per building on unseen 2017 data.
- **Alert history** page with filters and a CSV download.

## Live input format
`POST /api/ingest` with one reading or a list of readings as JSON:
```
{"building_id": "Wolf_education_Tori", "timestamp": "2017-03-06 14:00",
 "electricity_kwh": 412.5, "air_temperature_c": 9.1}
```
Each reading is checked (known building, on the hour, not a duplicate or out of order, kWh of
zero or more). Missing hours are allowed. To require a key, set the environment variable
`INGEST_API_KEY`; senders then add the header `X-API-Key`.

## How it was built and evaluated

| Part | Files | Objective |
|---|---|---|
| Data preparation | `01_download_data.py`, `02_prepare_data.py` | O2 |
| Features (incl. feature engineering) | `features.py` | O4 |
| Prediction models | `03_train_models.py` | O4 |
| Feature engineering comparison | `05_feature_engineering.py` (30-45 minutes) | O4 |
| Engine, alerts and recommendations | `engine.py`, `alerts.py`, `database.py` | O5 |
| Real-time feed | `replay.py`, `04_stream.py`, `send_live_readings.py`, `/api/ingest` | O5 |
| Dashboard | `app.py`, `templates/`, `static/`, `run.py` | O6 |
| Effect of the engineered "building open" feature | `08_feature_effects.py` | O4 |
| Injected-anomaly testing | `06_test_alerts.py` | O5, O7 |
| Usability study (SUS) | `07_usability_results.py`, `docs/usability/` | O7 |
| Automated tests (23) | `tests/test_system.py`: run `python -m pytest -v tests/` after `python 04_stream.py --fast` | O6 |

Reports and charts for the dissertation are written to `docs/`. All settings (buildings, dates,
alert rule, price and carbon factors with their sources) are in `config.py`.

**Key results:** random forest hourly CV(RMSE) 9.2% on 2017 (ASHRAE Guideline 14 limit 30%, all
10 buildings pass); feature engineering improved 9 of 10 buildings (Wilcoxon p = 0.002); 82.6%
of +30% injected anomalies detected, median 2 hours; 99.1% of one-hour blips ignored; readings
sent live are predicted identically to the replay.

## Usability study
Use `docs/usability/Usability_Study_Pack.docx`. Load the fixed test state with
`python 04_stream.py --start 2017-03-06 --days 3 --fast`, then `python app.py`.
Enter the answers in `docs/usability/sus_responses.csv` and `task_results.csv`, then run
`python 07_usability_results.py`.

## Data, licences and limitations
BDG2: Miller et al. (2020), *Scientific Data* 7, 368. Chart.js 4.4.1 (MIT licence) is included
in `static/`. Readings are from 2016-2017 at one European site; replayed data is real, only its
timing is simulated. Recommendations are advisory: the energy manager decides what to do.
