"""One-shot data preparation script for the three automotive/motorsport datasets.

Note: Exact SHA-256 checksums of the archived CSV snapshots are recorded in
`results/extended/*/runs.json`. Override `F1DB_ZIP_URL` to pin a specific F1DB tag.
"""

from __future__ import annotations

import io
import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
F1DB_ZIP_URL = os.environ.get(
    "F1DB_ZIP_URL",
    "https://github.com/f1db/f1db/releases/latest/download/f1db-csv.zip",
)


def prepare_vehicle_silhouettes() -> Path:
    """Download UCI Statlog Vehicle Silhouettes (OpenML id=54) and save to CSV."""
    bunch = fetch_openml(data_id=54, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    target_col = bunch.target.name if bunch.target is not None else df.columns[-1]
    df = df.rename(columns={target_col: "target"})
    out = DATA_DIR / "vehicle_silhouettes.csv"
    df.to_csv(out, index=False)
    return out


def prepare_car_evaluation() -> Path:
    """Download UCI Car Evaluation (OpenML id=21) and save to CSV."""
    bunch = fetch_openml(data_id=21, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    target_col = bunch.target.name if bunch.target is not None else df.columns[-1]
    df = df.rename(columns={target_col: "target"})
    out = DATA_DIR / "car_evaluation.csv"
    df.to_csv(out, index=False)
    return out


def prepare_f1_points(min_year: int = 2018, max_year: int = 2024) -> Path:
    """Build strictly pre-race hybrid-era F1 Top-10 points prediction dataset from f1db."""
    req = urllib.request.Request(F1DB_ZIP_URL, headers={"User-Agent": "pso-hpo-data-prep/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        zip_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        races = pd.read_csv(zf.open("f1db-races.csv"))
        results = pd.read_csv(zf.open("f1db-races-race-results.csv"))
        drivers = pd.read_csv(zf.open("f1db-drivers.csv"))

    races = races[(races["year"] >= min_year) & (races["year"] <= max_year)].copy()
    races["race_date"] = pd.to_datetime(races["date"], errors="coerce")
    races = races.rename(columns={"id": "raceId"})

    drivers = drivers[["id", "dateOfBirth"]].rename(columns={"id": "driverId"}).copy()
    drivers["dob"] = pd.to_datetime(drivers["dateOfBirth"], errors="coerce")

    df = results.merge(
        races[["raceId", "circuitId", "race_date", "courseLength", "turns"]],
        on="raceId",
        how="inner",
    )
    df = df.merge(drivers[["driverId", "dob"]], on="driverId", how="left")

    # Sort chronologically so every rolling/expanding feature uses strictly past races.
    df = df.sort_values(["year", "round", "raceId", "driverId"]).reset_index(drop=True)

    # Pre-race grid & qualifying rank (DNS / pit-lane starts mapped cleanly to 21).
    df["grid"] = df["gridPositionNumber"].fillna(21).clip(lower=1, upper=22).astype(float)
    df["quali_pos"] = (
        df["qualificationPositionNumber"].fillna(df["grid"]).clip(lower=1, upper=22).astype(float)
    )
    df["driver_age"] = (df["race_date"] - df["dob"]).dt.days / 365.25
    df["points"] = df["points"].fillna(0.0).astype(float)
    df["finish_pos"] = df["positionDisplayOrder"].astype(float)
    df["in_points"] = (df["positionDisplayOrder"] <= 10).astype(int)
    df["is_dnf"] = df["reasonRetired"].notna().astype(float)

    # Driver strictly past features (.shift(1) after chronological sort).
    grp_drv = df.groupby("driverId", sort=False)
    df["driver_prior_starts"] = grp_drv.cumcount().astype(float)
    df["driver_rolling5_points"] = grp_drv["points"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    df["driver_rolling5_pos"] = grp_drv["finish_pos"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    df["driver_rolling5_dnf_rate"] = grp_drv["is_dnf"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )

    # Driver historical average finish on the same circuit (strictly prior visits).
    grp_drv_circ = df.groupby(["driverId", "circuitId"], sort=False)
    df["driver_circuit_avg_pos"] = grp_drv_circ["finish_pos"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).mean()
    )

    # Constructor strictly past features: aggregate per race FIRST so teammates never leak.
    team_race = (
        df.groupby(["constructorId", "year", "round", "raceId"], as_index=False)
        .agg(team_points=("points", "sum"), team_dnf_rate=("is_dnf", "mean"))
        .sort_values(["year", "round", "raceId"])
    )
    grp_team = team_race.groupby("constructorId", sort=False)
    team_race["constructor_rolling5_points"] = grp_team["team_points"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    team_race["constructor_rolling5_dnf_rate"] = grp_team["team_dnf_rate"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    df = df.merge(
        team_race[
            [
                "constructorId",
                "raceId",
                "constructor_rolling5_points",
                "constructor_rolling5_dnf_rate",
            ]
        ],
        on=["constructorId", "raceId"],
        how="left",
    )

    # Strictly pre-race teammate grid delta.
    race_team_grid = df.groupby(["raceId", "constructorId"])["grid"].transform("mean")
    df["grid_vs_teammate"] = df["grid"] - race_team_grid

    feature_cols = [
        "year",
        "round",
        "grid",
        "quali_pos",
        "courseLength",
        "turns",
        "driver_age",
        "driver_prior_starts",
        "driver_rolling5_points",
        "driver_rolling5_pos",
        "driver_rolling5_dnf_rate",
        "constructor_rolling5_points",
        "constructor_rolling5_dnf_rate",
        "driver_circuit_avg_pos",
        "grid_vs_teammate",
        "in_points",
    ]
    out_df = df[feature_cols].rename(columns={"in_points": "target"})
    out = DATA_DIR / "f1_points_2018_2024.csv"
    out_df.to_csv(out, index=False)
    return out


def prepare_all() -> None:
    """Prepare all three datasets and print a compact summary."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in [
        ("vehicle", prepare_vehicle_silhouettes),
        ("car", prepare_car_evaluation),
        ("f1", prepare_f1_points),
    ]:
        path = fn()
        df = pd.read_csv(path)
        print(
            f"[{name}] saved {path} -> shape={df.shape}, "
            f"target_dist={df['target'].value_counts().to_dict()}"
        )


if __name__ == "__main__":
    prepare_all()
