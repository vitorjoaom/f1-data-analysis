"""
F1 Data Cleaning Pipeline
=========================
Loads all Ergast Formula 1 CSVs, cleans and standardizes them,
then exports merged/processed datasets for downstream analysis.
"""

import os
import pandas as pd
import numpy as np

RAW_PATH = r"D:\João Vitor\Documents\DataSets\F1"
OUT_PATH = r"D:\João Vitor\Documents\Programas\F1_Analysis\data"
os.makedirs(OUT_PATH, exist_ok=True)

# ── helpers ──────────────────────────────────────────────────────────────────

def load(name: str) -> pd.DataFrame:
    path = os.path.join(RAW_PATH, f"{name}.csv")
    df = pd.read_csv(path, na_values=["\\N", "N", "", "NA"])
    print(f"[load] {name:30s}  {df.shape[0]:>7,} rows  {df.shape[1]:>3} cols")
    return df


def null_report(df: pd.DataFrame, name: str) -> None:
    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0]
    if len(nulls):
        print(f"\n  [{name}] nulls:\n{nulls.to_string()}")


# ── load ─────────────────────────────────────────────────────────────────────

print("=" * 60)
print("LOADING RAW DATA")
print("=" * 60)

circuits          = load("circuits")
constructors      = load("constructors")
constructor_res   = load("constructor_results")
constructor_stand = load("constructor_standings")
drivers           = load("drivers")
driver_stand      = load("driver_standings")
lap_times         = load("lap_times")
pit_stops         = load("pit_stops")
qualifying        = load("qualifying")
races             = load("races")
results           = load("results")
seasons           = load("seasons")
sprint_results    = load("sprint_results")
status            = load("status")

# ── clean: circuits ───────────────────────────────────────────────────────────

circuits = circuits[["circuitId", "name", "location", "country", "lat", "lng", "alt"]]
circuits["alt"] = pd.to_numeric(circuits["alt"], errors="coerce").fillna(0).astype(int)
circuits.rename(columns={"name": "circuit_name"}, inplace=True)

# ── clean: drivers ────────────────────────────────────────────────────────────

drivers = drivers[["driverId", "driverRef", "number", "code", "forename", "surname",
                    "dob", "nationality"]]
drivers["dob"] = pd.to_datetime(drivers["dob"], errors="coerce")
drivers["full_name"] = drivers["forename"] + " " + drivers["surname"]
drivers["number"] = pd.to_numeric(drivers["number"], errors="coerce")

# ── clean: constructors ───────────────────────────────────────────────────────

constructors = constructors[["constructorId", "constructorRef", "name", "nationality"]]
constructors.rename(columns={"name": "constructor_name"}, inplace=True)

# ── clean: races ──────────────────────────────────────────────────────────────

races = races[["raceId", "year", "round", "circuitId", "name", "date"]]
races["date"] = pd.to_datetime(races["date"], errors="coerce")
races.rename(columns={"name": "race_name"}, inplace=True)

# ── clean: results ────────────────────────────────────────────────────────────

results = results[[
    "resultId", "raceId", "driverId", "constructorId",
    "grid", "position", "positionOrder", "points", "laps",
    "milliseconds", "fastestLap", "rank", "fastestLapTime",
    "fastestLapSpeed", "statusId"
]]
results["position"]       = pd.to_numeric(results["position"],       errors="coerce")
results["grid"]           = pd.to_numeric(results["grid"],           errors="coerce")
results["milliseconds"]   = pd.to_numeric(results["milliseconds"],   errors="coerce")
results["fastestLapSpeed"]= pd.to_numeric(results["fastestLapSpeed"],errors="coerce")
results["fastestLap"]     = pd.to_numeric(results["fastestLap"],     errors="coerce")
results["rank"]           = pd.to_numeric(results["rank"],           errors="coerce")
results["points"]         = pd.to_numeric(results["points"],         errors="coerce").fillna(0)

# convert race time to minutes
results["race_time_min"] = results["milliseconds"] / 60_000

# ── clean: qualifying ─────────────────────────────────────────────────────────

def q_to_seconds(t):
    """Convert 'M:SS.mmm' string to total seconds float."""
    try:
        if pd.isna(t):
            return np.nan
        parts = str(t).split(":")
        return int(parts[0]) * 60 + float(parts[1])
    except Exception:
        return np.nan

qualifying["q1_sec"] = qualifying["q1"].apply(q_to_seconds)
qualifying["q2_sec"] = qualifying["q2"].apply(q_to_seconds)
qualifying["q3_sec"] = qualifying["q3"].apply(q_to_seconds)
qualifying = qualifying[["qualifyId", "raceId", "driverId", "constructorId",
                          "number", "position", "q1_sec", "q2_sec", "q3_sec"]]
qualifying.rename(columns={"position": "quali_position"}, inplace=True)

# ── clean: pit_stops ──────────────────────────────────────────────────────────

pit_stops["duration"] = pd.to_numeric(pit_stops["duration"], errors="coerce")
pit_stops["milliseconds"] = pd.to_numeric(pit_stops["milliseconds"], errors="coerce")
# remove obvious outliers (pit > 5 min → likely safety car/incident)
pit_stops = pit_stops[pit_stops["duration"].between(1, 300, inclusive="both")]

# ── clean: lap_times ─────────────────────────────────────────────────────────

lap_times["milliseconds"] = pd.to_numeric(lap_times["milliseconds"], errors="coerce")
lap_times = lap_times.dropna(subset=["milliseconds"])
# remove laps under 30 s or over 10 min (likely data errors)
lap_times = lap_times[lap_times["milliseconds"].between(30_000, 600_000)]

# ── clean: status ─────────────────────────────────────────────────────────────

status.rename(columns={"status": "status_name"}, inplace=True)

# ── null reports ──────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("NULL REPORTS (after cleaning)")
print("=" * 60)
for df_, name_ in [
    (circuits, "circuits"), (drivers, "drivers"),
    (constructors, "constructors"), (races, "races"),
    (results, "results"), (qualifying, "qualifying"),
    (pit_stops, "pit_stops"), (lap_times, "lap_times"),
]:
    null_report(df_, name_)

# ── build master results table ────────────────────────────────────────────────

master = (
    results
    .merge(races[["raceId", "year", "round", "circuitId", "race_name", "date"]],
           on="raceId", how="left")
    .merge(circuits[["circuitId", "circuit_name", "country", "lat", "lng", "alt"]],
           on="circuitId", how="left")
    .merge(drivers[["driverId", "full_name", "nationality", "dob"]],
           on="driverId", how="left")
    .merge(constructors[["constructorId", "constructor_name", "nationality"]],
           on="constructorId", how="left", suffixes=("_driver", "_constructor"))
    .merge(status[["statusId", "status_name"]], on="statusId", how="left")
)

master["finished"] = master["status_name"] == "Finished"
master["podium"]   = master["positionOrder"].between(1, 3)
master["winner"]   = master["positionOrder"] == 1

# ── build qualifying + race merge ────────────────────────────────────────────

qual_race = qualifying.merge(
    results[["raceId", "driverId", "positionOrder", "points", "laps", "statusId"]],
    on=["raceId", "driverId"], how="inner"
)

# ── export ────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("EXPORTING CLEANED DATA")
print("=" * 60)

master.to_csv(os.path.join(OUT_PATH, "master_results.csv"), index=False)
qual_race.to_csv(os.path.join(OUT_PATH, "qualifying_race.csv"), index=False)
pit_stops.to_csv(os.path.join(OUT_PATH, "pit_stops_clean.csv"), index=False)
lap_times.to_csv(os.path.join(OUT_PATH, "lap_times_clean.csv"), index=False)
circuits.to_csv(os.path.join(OUT_PATH, "circuits_clean.csv"), index=False)
drivers.to_csv(os.path.join(OUT_PATH, "drivers_clean.csv"), index=False)

print(f"  master_results.csv   : {len(master):,} rows")
print(f"  qualifying_race.csv  : {len(qual_race):,} rows")
print(f"  pit_stops_clean.csv  : {len(pit_stops):,} rows")
print(f"  lap_times_clean.csv  : {len(lap_times):,} rows")
print("\n[DONE] Data cleaning complete.")
