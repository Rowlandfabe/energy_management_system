"""
alerts.py - decides when use is abnormal and what action to recommend.

Two jobs:
  1. DETECT (predictive analytics): a reading is "high" when actual use is much more
     than the model predicted. An alert starts after ALERT_MIN_HOURS high hours in a
     row and keeps growing while use stays high.
  2. RECOMMEND (prescriptive analytics): a small set of plain-English rules picks an
     action based on WHEN the waste happened and the WEATHER, and estimates what the
     extra use cost in pounds and CO2.

All the thresholds are in config.py so they can be explained and changed in one place.
"""
from datetime import timedelta

import config


# ---------------------------------------------------------------
# Detection
# ---------------------------------------------------------------
def is_high(actual_kwh, predicted_kwh, normal_error_kwh):
    """True when this hour's use is much higher than predicted.
    Two conditions, both needed:
      - more than ALERT_STD_MULTIPLIER x the model's normal error (so ordinary
        prediction mistakes do not trigger alerts), and
      - at least ALERT_MIN_PERCENT above the prediction (so tiny absolute
        differences in big buildings do not trigger alerts)."""
    excess = actual_kwh - predicted_kwh
    return (excess > config.ALERT_STD_MULTIPLIER * normal_error_kwh
            and excess > config.ALERT_MIN_PERCENT / 100 * predicted_kwh)


def is_out_of_hours(timestamp, is_weekend, is_holiday, is_christmas_break):
    hour = timestamp.hour
    outside_day = hour < config.WORKING_HOURS_START or hour >= config.WORKING_HOURS_END
    return bool(is_weekend or is_holiday or is_christmas_break or outside_day)


# ---------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------
def recommend(short_name, period, average_temperature_c, hours):
    """Pick a recommended action. Rules are checked from top to bottom."""
    if period == "out of hours":
        action = (f"Check that lighting, computers and ventilation in {short_name} switch off "
                  f"out of hours, and that the building management system schedule matches "
                  f"the timetable.")
    elif average_temperature_c is not None and average_temperature_c < 5:
        action = (f"Cold weather: check {short_name} for portable electric heaters, that heating "
                  f"controls are set correctly, and that doors and windows are closed.")
    elif average_temperature_c is not None and average_temperature_c >= 20:
        action = (f"Warm weather: check cooling and ventilation settings in {short_name}, and "
                  f"that windows are closed while cooling runs.")
    else:
        action = (f"Check {short_name} for unscheduled events or equipment left running "
                  f"(for example lab or IT equipment), and confirm the meter is reading correctly.")

    if hours >= config.PERSISTENT_HOURS:
        action = f"Persistent high use for {hours} hours: arrange a site visit. " + action
    return action


def reason_text(actual_kwh, predicted_kwh, start_time, end_time, period):
    """end_time is the START of the last high hour, so the alert runs until one hour later."""
    percent = 100 * (actual_kwh - predicted_kwh) / predicted_kwh
    finish = end_time + timedelta(hours=1)
    return (f"Used {actual_kwh:,.0f} kWh against {predicted_kwh:,.0f} kWh expected "
            f"(+{percent:.0f}%) from {start_time:%a %d %b %H:00} to "
            f"{finish:%a %d %b %H:00}, {period}.")


def cost_and_co2(kwh):
    return round(kwh * config.PRICE_GBP_PER_KWH, 2), round(kwh * config.CO2_KG_PER_KWH, 1)


# ---------------------------------------------------------------
# Tracking alerts building by building as hours arrive
# ---------------------------------------------------------------
class AlertTracker:
    """Keeps track of high hours in a row for ONE building and opens, grows
    and ends alerts. Call update() once per hour with that hour's reading."""

    def __init__(self, building_id, short_name, normal_error_open_kwh, normal_error_closed_kwh):
        self.building_id = building_id
        self.short_name = short_name
        # The model's usual size of error is measured separately for hours when the building
        # is open and when it is closed (iteration 2). Closed-hour use is low and steady, so
        # its normal error is smaller, which lets out-of-hours waste be caught.
        self.normal_error = {1: normal_error_open_kwh, 0: normal_error_closed_kwh}
        self.run = []            # the high hours in the current run
        self.alert_id = None     # database id of the alert currently open, if any

    def update(self, conn, reading):
        """reading: dict with timestamp, actual_kwh, predicted_kwh, air_temperature_c,
        is_weekend, is_holiday, is_christmas_break, is_building_open.
        Returns (high, event): high is True/False for this hour, event is
        'new', 'growing', 'ended' or None."""
        normal_error = self.normal_error[int(reading["is_building_open"])]
        high = is_high(reading["actual_kwh"], reading["predicted_kwh"], normal_error)
        if not high:
            event = "ended" if self.alert_id else None
            if self.alert_id:
                conn.execute("UPDATE alerts SET status = 'ended' WHERE alert_id = ?", (self.alert_id,))
            self.run, self.alert_id = [], None
            return False, event

        self.run.append(reading)
        if len(self.run) < config.ALERT_MIN_HOURS:
            return True, None                             # one high hour may be a blip: wait

        record = self._summarise()
        if self.alert_id is None:
            cursor = conn.execute(
                """INSERT INTO alerts (building_id, start_time, end_time, hours, actual_kwh,
                       predicted_kwh, excess_kwh, excess_cost_gbp, excess_co2_kg, period,
                       reason, recommendation, status)
                   VALUES (:building_id, :start_time, :end_time, :hours, :actual_kwh,
                       :predicted_kwh, :excess_kwh, :excess_cost_gbp, :excess_co2_kg, :period,
                       :reason, :recommendation, 'ongoing')""", record)
            self.alert_id = cursor.lastrowid
            return True, "new"
        conn.execute(
            """UPDATE alerts SET end_time = :end_time, hours = :hours, actual_kwh = :actual_kwh,
                   predicted_kwh = :predicted_kwh, excess_kwh = :excess_kwh,
                   excess_cost_gbp = :excess_cost_gbp, excess_co2_kg = :excess_co2_kg,
                   period = :period, reason = :reason, recommendation = :recommendation
               WHERE alert_id = :alert_id""", {**record, "alert_id": self.alert_id})
        return True, "growing"

    def _summarise(self):
        """Totals and wording for the current run of high hours."""
        actual = sum(r["actual_kwh"] for r in self.run)
        predicted = sum(r["predicted_kwh"] for r in self.run)
        excess = actual - predicted
        cost, co2 = cost_and_co2(excess)
        out_of_hours = sum(is_out_of_hours(r["timestamp"], r["is_weekend"], r["is_holiday"],
                                           r["is_christmas_break"]) for r in self.run)
        period = "out of hours" if out_of_hours > len(self.run) / 2 else "working hours"
        temps = [r["air_temperature_c"] for r in self.run if r["air_temperature_c"] is not None]
        avg_temp = sum(temps) / len(temps) if temps else None
        start, end = self.run[0]["timestamp"], self.run[-1]["timestamp"]
        return {
            "building_id": self.building_id,
            "start_time": f"{start:%Y-%m-%d %H:%M:%S}",
            "end_time": f"{end:%Y-%m-%d %H:%M:%S}",
            "hours": len(self.run),
            "actual_kwh": round(actual, 1),
            "predicted_kwh": round(predicted, 1),
            "excess_kwh": round(excess, 1),
            "excess_cost_gbp": cost,
            "excess_co2_kg": co2,
            "period": period,
            "reason": reason_text(actual, predicted, start, end, period),
            "recommendation": recommend(self.short_name, period, avg_temp, len(self.run)),
        }
