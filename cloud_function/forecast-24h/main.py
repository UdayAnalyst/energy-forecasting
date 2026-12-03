# forecast-24h: YOUR model forecasts Connecticut electricity load for the next 24 hours, every hour.
#
# Every hour (:20, after the weather scrapers at :05 and the ISO-NE scraper at :15) this function:
#   1. loads your live model:          gs://<bucket>/energy/models/model.joblib (+ model_card.json)
#   2. picks the next 24 FULL hours:   if it runs at 2:20 p.m., it forecasts 3 p.m. today ... 2 p.m. tomorrow
#   3. builds the features with make_features(), the SAME code as the Lab 5 notebook:
#        weather  -> the newest NWS forecast for each hour (bdl_weather_forecast_master.csv)
#        load     -> the load at the same hour yesterday (ct_load_5min_hourly_master.csv, live five-minute load)
#   4. adds a low and high value (an 80% range: 10th and 90th percentiles) if your model card says how (Lab 6):
#        "range_method": "quantile_models"  -> two more models, energy/models/model_low.joblib and model_high.joblib
#        "range_method": "offsets_by_hour"  -> "range_offsets_mw": {"low": [24 MW], "high": [24 MW]}, by Connecticut hour
#        "range_method": "range_model"      -> Final project: ONE model, energy/models/model_qrf.joblib, fed the NWS
#                                              forecast only. model.predict(X) returns 3 columns: low, expected, high
#                                              (e.g. a pipeline ending in a quantile forest with default_quantiles=
#                                              [0.1, 0.5, 0.9]). A plain quantile forest also works: it is asked for its
#                                              10th, 50th and 90th percentiles. "quantile_forest" = same thing (older name)
#        "range_method": "hrrr_qrf_pooled"  -> Lab 6C: energy/models/model_qrf.joblib (a quantile forest) on EVERY recent HRRR
#                                              run that covers each hour (weather uncertainty), pooled into one low,
#                                              expected and high. HRRR runs come from Dr. Dave's class file (HRRR_RUNS_URL);
#                                              if it is missing or stale, the NWS forecast is used instead
#        no "range_method" (Lab 5)          -> expected value only (the low and high columns stay empty)
#   5. writes 24 rows (target_hour_utc, predicted_low_mw, predicted_load_mw, predicted_high_mw, ...):
#        gs://<bucket>/energy/forecasts/latest.csv                       <- replaced every hour (Lab 6 reads this one)
#        gs://<bucket>/energy/forecasts/history/<issued time>.csv        <- one file per hour, never overwritten
#        gs://<bucket>/energy/datasets/forecasts_master.csv              <- every forecast you ever made, in one table
# No model yet? It politely does nothing ("status": "no_model"). No ISO-NE data yet? "status": "no_load_data".
# HTTP entrypoint: forecast_24h_http

import io
import json
import logging
import os
import traceback
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from google.cloud import storage
from pandas.tseries.holiday import USFederalHolidayCalendar

PROJECT_ID = os.getenv("PROJECT_ID", "")
GCS_BUCKET = os.getenv("GCS_BUCKET", "")
ENERGY_PREFIX = os.getenv("ENERGY_PREFIX", "energy")
HOURS_AHEAD = int(os.getenv("HOURS_AHEAD", "24"))

MODEL_KEY = f"{ENERGY_PREFIX}/models/model.joblib"
CARD_KEY = f"{ENERGY_PREFIX}/models/model_card.json"
LOW_MODEL_KEY = f"{ENERGY_PREFIX}/models/model_low.joblib"
HIGH_MODEL_KEY = f"{ENERGY_PREFIX}/models/model_high.joblib"
QRF_MODEL_KEY = f"{ENERGY_PREFIX}/models/model_qrf.joblib"
# Lab 6C: the class HRRR file, rewritten every hour at :05 by Dr. Dave's hrrr-bdl job (8 newest runs, 0-48 hours ahead)
HRRR_RUNS_URL = os.getenv("HRRR_RUNS_URL", "https://storage.googleapis.com/opim5512-leaderboard-f26/weather/bdl_hrrr_runs.csv")
HRRR_MAX_AGE_HOURS = 14        # newest run older than this = something is wrong upstream: use the NWS forecast instead
# 20 percentiles, each the middle of a 5% slice of the chances (2.5%, 7.5%, ..., 97.5%), same as the Lab 6C notebook
POOL_QUANTILES = [0.025, 0.075, 0.125, 0.175, 0.225, 0.275, 0.325, 0.375, 0.425, 0.475, 0.525, 0.575, 0.625, 0.675, 0.725,
                  0.775, 0.825, 0.875, 0.925, 0.975]
WEATHER_KEY = f"{ENERGY_PREFIX}/datasets/bdl_weather_forecast_master.csv"
LOAD_KEY = f"{ENERGY_PREFIX}/datasets/ct_load_5min_hourly_master.csv"
LATEST_KEY = f"{ENERGY_PREFIX}/forecasts/latest.csv"
HISTORY_PREFIX = f"{ENERGY_PREFIX}/forecasts/history"
MASTER_KEY = f"{ENERGY_PREFIX}/datasets/forecasts_master.csv"
ISONE_KEY = f"{ENERGY_PREFIX}/datasets/isone_ct_forecast_master.csv"   # written every hour by scraper-isone
# Uday's v5: other weather models (ECMWF, GFS, ICON, GEM) from Open-Meteo, averaged with the NWS forecast
OPEN_METEO_URL = os.getenv("OPEN_METEO_URL", "https://api.open-meteo.com/v1/forecast")
OPEN_METEO_VARS = {"temperature_2m": "temp_f", "dew_point_2m": "dewpoint_f", "relative_humidity_2m": "rel_humidity_pct",
                   "wind_speed_10m": "wind_speed_mph", "cloud_cover": "cloud_cover_pct"}

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")

# ----------------------------------------------------------------------------------------------------------------
# make_features: copied word for word from the Lab 5 notebook (Part 3). Change it there, change it here.
# ----------------------------------------------------------------------------------------------------------------
WEATHER = ["temp_f", "dewpoint_f", "rel_humidity_pct", "wind_speed_mph", "cloud_cover_pct"]
CALENDAR = ["hour", "day_of_week", "month", "is_weekend", "is_holiday"]
FEATURES = CALENDAR + WEATHER + ["load_yesterday_mw"]


def make_features(hours_utc, weather, load):
    """One row of model inputs per hour.
    hours_utc: the hours to describe (UTC).  weather: table indexed by UTC hour with the WEATHER columns.
    load: Connecticut load in MW, indexed by UTC hour (only hours that are already over)."""
    hours_utc = pd.DatetimeIndex(hours_utc)
    local = hours_utc.tz_convert("America/New_York")           # people use electricity on local time
    out = pd.DataFrame(index=hours_utc)
    out["hour"] = local.hour
    out["day_of_week"] = local.dayofweek                       # 0 = Monday ... 6 = Sunday
    out["month"] = local.month
    out["is_weekend"] = (local.dayofweek >= 5).astype(int)
    holidays = USFederalHolidayCalendar().holidays(start="2020-01-01", end="2030-12-31")
    out["is_holiday"] = local.tz_localize(None).normalize().isin(holidays).astype(int)

    for column in WEATHER:
        out[column] = weather[column].reindex(hours_utc).values

    # Same hour yesterday. If that hour isn't over yet (only the last hour of a live forecast),
    # use the hour just before it.
    yesterday = load.reindex(hours_utc - pd.Timedelta(hours=24)).values
    hour_before = load.reindex(hours_utc - pd.Timedelta(hours=25)).values
    out["load_yesterday_mw"] = np.where(np.isnan(yesterday), hour_before, yesterday)
    return out[FEATURES]
# ----------------------------------------------------------------------------------------------------------------


# ----------------------------------------------------------------------------------------------------------------
# Uday's v4 extra inputs (research: recency effect, weekly seasonality, solar, holidays, drift). Used only when the
# card's "features" lists them, so an older card builds exactly the original 11 inputs. Same code in the notebook.
# ----------------------------------------------------------------------------------------------------------------
EXTRA_FEATURES = ["temp_avg24", "temp_lag3", "temp_minus_yday", "load_lastweek_mw", "sun", "solar_est", "near_holiday",
                  "doy_sin", "doy_cos", "trend_days"]
BDL_LAT, BDL_LON = 41.94, -72.68


def sun_height(hours_utc):
    """sin(solar elevation) at Bradley in the middle of each hour, 0 at night (NOAA solar-position formulas)."""
    t = pd.DatetimeIndex(hours_utc) + pd.Timedelta(minutes=30)
    doy = np.asarray(t.dayofyear, dtype=float)
    hr = np.asarray(t.hour, dtype=float) + np.asarray(t.minute, dtype=float) / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hr - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    hour_angle = np.radians((hr * 60 + eqt + 4 * BDL_LON) / 4 - 180)
    lat = np.radians(BDL_LAT)
    return np.clip(np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(hour_angle), 0, None)


def add_extra_features(X, hours_utc, weather, load):
    """Adds EXTRA_FEATURES to X. weather: table indexed by UTC hour with the WEATHER columns (past AND future hours).
    A value that cannot be computed stays NaN; the boosted models handle missing values natively."""
    idx = pd.DatetimeIndex(hours_utc)
    full = pd.date_range(idx.min() - pd.Timedelta(hours=48), idx.max(), freq="h")
    temp = weather["temp_f"].reindex(full).interpolate(limit_direction="both", limit=6)
    X = X.copy()
    X["temp_avg24"] = temp.rolling(24, min_periods=12).mean().shift(1).reindex(idx).values
    X["temp_lag3"] = temp.reindex(idx - pd.Timedelta(hours=3)).values
    X["temp_minus_yday"] = temp.reindex(idx).values - temp.reindex(idx - pd.Timedelta(hours=24)).values
    X["load_lastweek_mw"] = load.reindex(idx - pd.Timedelta(hours=168)).values
    X["sun"] = sun_height(idx)
    cloud = weather["cloud_cover_pct"].reindex(idx).interpolate(limit_direction="both").values
    X["solar_est"] = X["sun"].values * (1 - np.clip(cloud, 0, 100) / 100)
    local = idx.tz_convert("America/New_York")
    day = local.tz_localize(None).normalize()
    holidays = USFederalHolidayCalendar().holidays(start="2020-01-01", end="2030-12-31")
    X["near_holiday"] = np.asarray(day.isin(holidays - pd.Timedelta(days=1)) | day.isin(holidays + pd.Timedelta(days=1)), dtype=int)
    X["doy_sin"] = np.sin(2 * np.pi * local.dayofyear / 365.25)
    X["doy_cos"] = np.cos(2 * np.pi * local.dayofyear / 365.25)
    X["trend_days"] = (idx - pd.Timestamp("2023-01-01", tz="UTC")).days.values / 365.0
    return X
# ----------------------------------------------------------------------------------------------------------------


def read_csv(bucket, key):
    blob = bucket.blob(key)
    if not blob.exists():
        return None
    return pd.read_csv(io.BytesIO(blob.download_as_bytes()))


def latest_weather(forecasts: pd.DataFrame) -> pd.DataFrame:
    """For every target hour, the NEWEST forecast that covers it."""
    forecasts["scraped_hour_utc"] = pd.to_datetime(forecasts["scraped_hour_utc"], utc=True)
    forecasts["target_hour_utc"] = pd.to_datetime(forecasts["target_hour_utc"], utc=True)
    forecasts = forecasts.sort_values(["target_hour_utc", "scraped_hour_utc"])
    newest = forecasts.drop_duplicates("target_hour_utc", keep="last").set_index("target_hour_utc")
    return newest


def forecast_range(bucket, card, X, preds, targets):
    """The low and high ends of your 80% range for each hour, plus how they were made.
    Returns (low, high, method), or (None, None, "none") when your model card asks for no range."""
    method = str(card.get("range_method", "none"))
    if method == "quantile_models":
        if not bucket.blob(LOW_MODEL_KEY).exists() or not bucket.blob(HIGH_MODEL_KEY).exists():
            raise ValueError("Your model card says quantile_models, but model_low.joblib or model_high.joblib is missing.")
        low_model = joblib.load(io.BytesIO(bucket.blob(LOW_MODEL_KEY).download_as_bytes()))
        high_model = joblib.load(io.BytesIO(bucket.blob(HIGH_MODEL_KEY).download_as_bytes()))
        low = low_model.predict(X[FEATURES])
        high = high_model.predict(X[FEATURES])
    elif method == "offsets_by_hour":
        offsets = card["range_offsets_mw"]
        if len(offsets["low"]) != 24 or len(offsets["high"]) != 24:
            raise ValueError("range_offsets_mw needs 24 low and 24 high offsets, one per Connecticut hour (0 = midnight).")
        local_hours = pd.DatetimeIndex(targets).tz_convert("America/New_York").hour
        low = preds + np.array(offsets["low"], dtype=float)[local_hours]
        high = preds + np.array(offsets["high"], dtype=float)[local_hours]
    else:
        return None, None, "none"

    # "range_widen": 1.3 stretches the range 30% around the expected value, no retraining (Lab 6: if the leaderboard
    # says only 65% of actual loads landed inside your 80% range, your range is too narrow)
    widen = float(card.get("range_widen", 1.0))
    low = preds - widen * (preds - low)
    high = preds + widen * (high - preds)
    # The expected value always sits inside its own range
    low = np.minimum(low, preds)
    high = np.maximum(high, preds)
    return low, high, method


def fill_inputs(X, load):
    """Honest gap filling (rare): a missing weather value takes its neighbor; a missing yesterday load the newest load."""
    X[WEATHER] = X[WEATHER].interpolate(limit_direction="both")
    X["load_yesterday_mw"] = X["load_yesterday_mw"].fillna(float(load.iloc[-1]))
    return X


def hrrr_run_tables(card, now):
    """The recent HRRR runs from the class file, newest last: a list of weather tables indexed by UTC hour.
    Returns an empty list when the file is missing or stale."""
    try:
        runs = pd.read_csv(HRRR_RUNS_URL)
    except Exception as err:
        logging.warning("HRRR runs not available: %s", err)
        return []
    runs["init_utc"] = pd.to_datetime(runs["init_utc"], utc=True)
    runs["hour_utc"] = pd.to_datetime(runs["hour_utc"], utc=True)
    inits = sorted(runs["init_utc"].unique())
    if len(inits) == 0 or pd.Timestamp(now) - pd.Timestamp(inits[-1]) > pd.Timedelta(hours=HRRR_MAX_AGE_HOURS):
        return []
    n_runs = int(card.get("hrrr_runs", 8))
    tables = []
    for init in inits[-n_runs:]:
        tables.append(runs[runs["init_utc"] == init].set_index("hour_utc")[WEATHER])
    return tables


def forest_range(bucket, card, X):
    """Final project: ONE model on the NWS forecast only. If model.predict(X) gives 3 columns, they are low, expected
    and high; otherwise the model is a quantile forest and is asked for its 10th, 50th and 90th percentiles. Each row is
    sorted so low <= expected <= high, then range_widen stretches low and high around the expected value.
    Returns (low, expected, high)."""
    if not bucket.blob(QRF_MODEL_KEY).exists():
        raise ValueError("Your model card says " + str(card.get("range_method")) + ", but energy/models/model_qrf.joblib is missing.")
    model = joblib.load(io.BytesIO(bucket.blob(QRF_MODEL_KEY).download_as_bytes()))
    cols = card.get("features", FEATURES) if all(c in X.columns for c in card.get("features", FEATURES)) else FEATURES
    q = np.asarray(model.predict(X[cols]), dtype=float)
    if q.ndim != 2 or q.shape[1] != 3:
        q = np.asarray(model.predict(X[cols], quantiles=[0.1, 0.5, 0.9]), dtype=float)
    q = np.sort(q, axis=1)
    low = q[:, 0]
    expected = q[:, 1]
    high = q[:, 2]
    widen = float(card.get("range_widen", 1.0))
    low = expected - widen * (expected - low)
    high = expected + widen * (high - expected)
    return low, expected, high


def pooled_range(bucket, card, targets, load, nws_weather, now):
    """Lab 6C: the quantile forest's 20 percentiles (2.5%, 7.5%, ..., 97.5%) for every HRRR run that covers an hour, pooled
    into one pile per hour; low, expected and high are the 10th, 50th and 90th percentile of the pile ("hazen": each
    value is the middle of its 5% slice, so a single run gives back exactly its own 10th, 50th and 90th).
    The model's uncertainty is inside each run's percentiles; the weather's is in how much the runs disagree.
    Returns (low, expected, high, info)."""
    if not bucket.blob(QRF_MODEL_KEY).exists():
        raise ValueError("Your model card says hrrr_qrf_pooled, but energy/models/model_qrf.joblib is missing.")
    qrf = joblib.load(io.BytesIO(bucket.blob(QRF_MODEL_KEY).download_as_bytes()))
    tables = hrrr_run_tables(card, now)
    weather_source = "hrrr"
    if len(tables) == 0:
        tables = [nws_weather]
        weather_source = "nws_fallback"
    piles = []
    for i in range(len(targets)):
        piles.append([])
    for table in tables:
        covered = np.asarray(targets.isin(table.index))
        if not covered.any():
            continue
        X = fill_inputs(make_features(targets[covered], table, load), load)
        if X[WEATHER].isna().any().any():
            continue
        q = qrf.predict(X[FEATURES], quantiles=POOL_QUANTILES)
        positions = np.where(covered)[0]
        for j in range(len(positions)):
            piles[positions[j]].extend(q[j])
    # an hour no HRRR run covers (should not happen) gets the NWS forecast
    empty = []
    for i in range(len(targets)):
        if len(piles[i]) == 0:
            empty.append(i)
    if len(empty) > 0:
        X = fill_inputs(make_features(targets[empty], nws_weather, load), load)
        q = qrf.predict(X[FEATURES], quantiles=POOL_QUANTILES)
        for j in range(len(empty)):
            piles[empty[j]].extend(q[j])
    low = np.zeros(len(targets))
    expected = np.zeros(len(targets))
    high = np.zeros(len(targets))
    runs_per_hour = []
    for i in range(len(targets)):
        low[i], expected[i], high[i] = np.quantile(piles[i], [0.1, 0.5, 0.9], method="hazen")
        runs_per_hour.append(len(piles[i]) // len(POOL_QUANTILES))
    widen = float(card.get("range_widen", 1.0))
    low = expected - widen * (expected - low)
    high = expected + widen * (high - expected)
    info = {"weather_source": weather_source, "hrrr_runs_read": len(tables) if weather_source == "hrrr" else 0,
            "runs_per_hour_min": int(min(runs_per_hour)), "runs_per_hour_max": int(max(runs_per_hour))}
    return low, expected, high, info



def open_meteo_weather(cfg):
    """Uday's v5: hourly weather at Bradley from several weather models (Open-Meteo), averaged across models.
    Covers the last 3 days and the next 3, indexed by UTC hour, same units as the NWS table (F, mph, %)."""
    models = cfg.get("models", ["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "gem_seamless"])
    params = {"latitude": BDL_LAT, "longitude": BDL_LON, "hourly": ",".join(OPEN_METEO_VARS), "models": ",".join(models),
              "temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "timezone": "UTC", "past_days": 3, "forecast_days": 3}
    with urllib.request.urlopen(OPEN_METEO_URL + "?" + urllib.parse.urlencode(params), timeout=20) as response:
        hourly = json.loads(response.read().decode())["hourly"]
    out = pd.DataFrame(index=pd.DatetimeIndex(pd.to_datetime(hourly["time"], utc=True)))
    for var, column in OPEN_METEO_VARS.items():
        series = [np.asarray(hourly[k], dtype=float) for k in hourly if k == var or k.startswith(var + "_")]
        if len(series) == 0:
            out[column] = np.nan
            continue
        stack = np.vstack(series)
        have = (~np.isnan(stack)).sum(axis=0)
        out[column] = np.where(have > 0, np.nansum(stack, axis=0) / np.maximum(have, 1), np.nan)
    return out


def blend_weather(nws, other, weight):
    """Average the NWS forecast with the other models' average (weight = share of the other models). An hour only one of
    them covers keeps that one, so a missing source never leaves a hole."""
    idx = nws.index.union(other.index)
    a = nws[WEATHER].reindex(idx).astype(float)
    b = other[WEATHER].reindex(idx).astype(float)
    mixed = (1 - weight) * a + weight * b
    return mixed.where(a.notna() & b.notna(), a.fillna(b))


def apply_isone_blend(bucket, blend, targets, low, preds, high, now):
    """Uday's v3: blend ISO New England's own Connecticut forecast into the expected value, then set the 80% range from
    the blend's past misses. Card: "isone_blend": {"weight": 0.9, "low_offsets_mw": [4 values], "high_offsets_mw": [4]},
    one offset per block of hours ahead (1-6, 7-12, 13-18, 19-24). Only ISO versions published BEFORE now are used.
    Any hour with no ISO forecast keeps the model's own low, expected and high, so a missed scrape never costs an hour."""
    iso = read_csv(bucket, ISONE_KEY)
    if iso is None or len(iso) == 0:
        return low, preds, high, {"isone_blend_hours": 0, "isone_blend_note": "no ISO forecast file"}
    iso["issued_at_utc"] = pd.to_datetime(iso["issued_at_utc"], utc=True)
    iso["target_hour_utc"] = pd.to_datetime(iso["target_hour_utc"], utc=True)
    iso = iso[iso["issued_at_utc"] <= pd.Timestamp(now)].dropna(subset=["isone_forecast_mw"])
    newest = iso.sort_values("issued_at_utc").drop_duplicates("target_hour_utc", keep="last").set_index("target_hour_utc")
    iso_mw = newest["isone_forecast_mw"].reindex(pd.DatetimeIndex(targets)).values.astype(float)
    weight = float(blend.get("weight", 0.9))
    low_off = np.array(blend["low_offsets_mw"], dtype=float)
    high_off = np.array(blend["high_offsets_mw"], dtype=float)
    block = np.minimum(np.arange(len(targets)) // 6, len(low_off) - 1)      # targets are 1, 2, ... 24 hours ahead
    have = ~np.isnan(iso_mw)
    blended = weight * iso_mw + (1 - weight) * preds
    new_preds = np.where(have, blended, preds)
    new_low = np.where(have, blended + low_off[block], low)
    new_high = np.where(have, blended + high_off[block], high)
    new_low = np.minimum(new_low, new_preds)
    new_high = np.maximum(new_high, new_preds)
    return new_low, new_preds, new_high, {"isone_blend_hours": int(have.sum()), "isone_blend_weight": weight,
                                          "isone_issued_at_utc": str(iso["issued_at_utc"].max())}


def short_lead_bias(history, load, now, version):
    """Estimate the one-hour error using actuals available at the forecast cutoff."""
    if history is None or history.empty:
        return 0.0
    rows = history.loc[(history["model_version"] == version) & (history["lead_hours"] == 1)].copy()
    rows["issued_at_utc"] = pd.to_datetime(rows["issued_at_utc"], utc=True, format="mixed")
    rows["target_hour_utc"] = pd.to_datetime(rows["target_hour_utc"], utc=True, format="mixed")
    targets = rows["target_hour_utc"]
    rows = rows.loc[
        (rows["issued_at_utc"] < now)
        & (targets <= now - pd.Timedelta(hours=2))
        & (targets >= now - pd.Timedelta(hours=48))
    ].sort_values("issued_at_utc").drop_duplicates("target_hour_utc", keep="last")
    applied = rows.get("short_lead_bias_applied_mw")
    if applied is None:
        applied = 0.0
    else:
        applied = applied.fillna(0.0)
    residual = rows["target_hour_utc"].map(load[~load.index.duplicated(keep="last")]) - rows["predicted_load_mw"] + applied
    residual = residual.replace([np.inf, -np.inf], np.nan).dropna()
    return float(np.clip(residual.median(), -120, 120)) if len(residual) >= 8 else 0.0


def run_once(dry_run: bool = False) -> dict:
    bucket = storage.Client(project=PROJECT_ID).bucket(GCS_BUCKET)
    if not bucket.blob(MODEL_KEY).exists():
        return {"status": "no_model", "message": f"Upload your model to gs://{GCS_BUCKET}/{MODEL_KEY} (Lab 5, Part 7)."}
    model = joblib.load(io.BytesIO(bucket.blob(MODEL_KEY).download_as_bytes()))
    card = {}
    if bucket.blob(CARD_KEY).exists():
        card = json.loads(bucket.blob(CARD_KEY).download_as_text())
    model_version = str(card.get("trained_at", "unknown"))

    forecasts = read_csv(bucket, WEATHER_KEY)
    if forecasts is None or len(forecasts) == 0:
        return {"status": "no_weather_data", "message": "scraper-weather-forecast has not written its master yet."}
    load_table = read_csv(bucket, LOAD_KEY)
    if load_table is None or len(load_table) == 0:
        return {"status": "no_load_data", "message": "No ISO-NE load yet: add the ISO_NE_USERNAME and ISO_NE_PASSWORD "
                "repository secrets, re-run 'Deploy scraper-isone', and wait for its next run (:15)."}
    load_table["hour_utc"] = pd.to_datetime(load_table["hour_utc"], utc=True)
    load = load_table.set_index("hour_utc")["load_mw_5min_avg"].sort_index()

    now = datetime.now(timezone.utc)
    this_hour = pd.Timestamp(now).floor("h")
    targets = pd.date_range(this_hour + pd.Timedelta(hours=1), periods=HOURS_AHEAD, freq="h")
    weather = latest_weather(forecasts)
    weather_info = {}
    if card.get("weather_blend"):
        try:                     # Uday's v5: a failed download keeps the NWS forecast alone
            other = open_meteo_weather(card["weather_blend"])
            weather = blend_weather(weather, other, float(card["weather_blend"].get("weight", 0.5)))
            weather_info = {"weather_blend": "nws+open_meteo", "open_meteo_hours": int(other["temp_f"].notna().sum())}
        except Exception as err:
            weather_info = {"weather_blend": "nws_only", "weather_blend_error": str(err)[:200]}
    X = make_features(targets, weather, load)

    # Honest gap filling (rare): a missing weather value takes its neighbor; a missing yesterday load takes the newest load
    filled_weather = int(X[WEATHER].isna().sum().sum())
    X[WEATHER] = X[WEATHER].interpolate(limit_direction="both")
    filled_load = int(X["load_yesterday_mw"].isna().sum())
    if card.get("yesterday_fill") == "two_days_ago":
        # Uday's v5: live load arrives ~2 h late, so the last hours have no "yesterday" yet: use the same hour two days ago
        two_days = load.reindex(targets - pd.Timedelta(hours=48)).values
        X["load_yesterday_mw"] = np.where(X["load_yesterday_mw"].isna(), two_days, X["load_yesterday_mw"])
    X["load_yesterday_mw"] = X["load_yesterday_mw"].fillna(float(load.iloc[-1]))
    if X[WEATHER].isna().any().any():
        return {"status": "no_weather_data", "message": "The weather forecast does not cover the next 24 hours yet."}

    preds = model.predict(X[FEATURES])
    range_error = ""
    if any(c in EXTRA_FEATURES for c in card.get("features", [])):
        try:                     # Uday's v4 inputs; if they fail, the blend below still gives a full ISO-based range
            X = add_extra_features(X, targets, weather, load)
        except Exception as err:
            range_error = "extra features: " + str(err)[:200]
    pool_info = {}
    try:                         # a broken range never costs you your expected-value forecast
        if str(card.get("range_method", "none")) in ["range_model", "quantile_forest"]:
            low, model_expected, high = forest_range(bucket, card, X)
            preds = model_expected             # the expected value is the model's middle column (its median)
            range_method = str(card.get("range_method"))
        elif str(card.get("range_method", "none")) == "hrrr_qrf_pooled":
            low, pooled_expected, high, pool_info = pooled_range(bucket, card, targets, load, weather, now)
            preds = pooled_expected            # the expected value is the middle of the pooled pile
            range_method = "hrrr_qrf_pooled"
            if pool_info["weather_source"] != "hrrr":
                range_method = "hrrr_qrf_pooled_nws"
        else:
            low, high, range_method = forecast_range(bucket, card, X, preds, targets)
    except Exception as err:
        low, high, range_method = None, None, "error"
        range_error = str(err)[:300]
    blend_info = {}
    if card.get("isone_blend"):
        if low is None:          # the range model failed: fall back to an ISO-based range around ISO + the old model
            low, high = np.array(preds, dtype=float), np.array(preds, dtype=float)
        try:                     # Uday's v3: a broken blend falls back to the model's own range
            low, preds, high, blend_info = apply_isone_blend(bucket, card["isone_blend"], targets, low, preds, high, now)
        except Exception as err:
            blend_info = {"isone_blend_error": str(err)[:200]}
        if range_method == "error" and blend_info.get("isone_blend_hours", 0) > 0:
            range_method = str(card.get("range_method", "range_model"))   # the ISO fallback gave a full range
    if low is None:
        low = np.full(len(preds), np.nan)
        high = np.full(len(preds), np.nan)
    # The rolling correction was validated for this v5 model and its one-hour lead.
    bias = 0.0
    history = None
    if model_version == "2026-11-30T18:49:17Z":
        try:
            history = read_csv(bucket, MASTER_KEY)
            bias = short_lead_bias(history, load, pd.Timestamp(now), model_version)
        except Exception as err:
            logging.warning("One-hour bias estimate unavailable: %s", err)
    bias_column = np.zeros(len(preds))
    bias_column[0] = bias
    low, preds, high = low + bias_column, preds + bias_column, high + bias_column
    out = pd.DataFrame({"issued_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "target_hour_utc": targets.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "lead_hours": np.arange(1, HOURS_AHEAD + 1),
                        "predicted_low_mw": np.round(low, 1),
                        "predicted_load_mw": np.round(preds, 1),
                        "predicted_high_mw": np.round(high, 1),
                        "model_version": model_version,
                        "range_method": range_method})
    summary = {"status": "ok", "model_version": model_version, "first_target_utc": out["target_hour_utc"].iloc[0],
               "last_target_utc": out["target_hour_utc"].iloc[-1], "newest_load_hour_utc": load.index.max().isoformat(),
               "min_mw": float(out["predicted_load_mw"].min()), "max_mw": float(out["predicted_load_mw"].max()),
               "range_method": range_method,
               "avg_range_width_mw": None if low is None or np.isnan(low).all() else round(float(np.mean(high - low)), 1),
               "range_error": range_error,
               "filled_weather_values": filled_weather, "filled_load_values": filled_load}
    summary.update(pool_info)
    summary.update(blend_info)
    out["short_lead_bias_applied_mw"] = bias_column
    summary.update(weather_info)
    summary["short_lead_bias_applied_mw"] = bias
    if dry_run:
        summary["dry_run"] = True
        return summary

    csv_text = out.to_csv(index=False)
    bucket.blob(LATEST_KEY).upload_from_string(csv_text, content_type="text/csv")
    bucket.blob(f"{HISTORY_PREFIX}/{now.strftime('%Y%m%dT%H%M%SZ')}.csv").upload_from_string(csv_text, content_type="text/csv")
    old = history if history is not None else read_csv(bucket, MASTER_KEY)
    master = out if old is None else pd.concat([old, out], ignore_index=True)
    bucket.blob(MASTER_KEY).upload_from_string(master.to_csv(index=False), content_type="text/csv")
    summary["latest_key"] = LATEST_KEY
    summary["master_rows"] = int(len(master))
    return summary


def forecast_24h_http(request):
    try:
        body = request.get_json(silent=True) or {}
        result = run_once(dry_run=bool(body.get("dry_run", False)))
        logging.info(json.dumps(result)[:500])
        return (json.dumps(result), 200, {"Content-Type": "application/json"})
    except Exception as e:
        logging.error("Error: %s\n%s", e, traceback.format_exc())
        return (json.dumps({"status": "error", "error": str(e)}), 500, {"Content-Type": "application/json"})
