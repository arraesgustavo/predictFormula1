#!/usr/bin/env python3
"""Collect complete, properly paginated Formula 1 datasets from the Jolpica F1 API.

Replaces the previously truncated Ergast-style CSV dumps (which were capped at 100
rows per season due to missing pagination) by looping over `offset` until all
`MRData.total` records are retrieved and verified.

Source: https://api.jolpi.ca/ergast/f1/ (open-source successor to Ergast F1 API)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = "https://api.jolpi.ca/ergast/f1"
DEFAULT_LIMIT = 100
USER_AGENT = "predictFormula1-data-collector/2.0 (https://github.com/arraesgustavo/predictFormula1)"


def fetch_json(url: str, delay: float = 0.35, max_retries: int = 6) -> dict:
    """Fetch JSON from Jolpica API with polite pacing and 429/5xx backoff."""
    for attempt in range(max_retries):
        if delay > 0:
            time.sleep(delay)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                retry_after = exc.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else min(2.0 ** (attempt + 1), 30.0)
                print(f"  [HTTP {exc.code}] retrying in {wait:.1f}s -> {url}", file=sys.stderr)
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < max_retries - 1:
                wait = min(2.0 ** (attempt + 1), 30.0)
                print(f"  [Network error: {exc}] retrying in {wait:.1f}s -> {url}", file=sys.stderr)
                time.sleep(wait)
                continue
            raise
    raise RuntimeError(f"Failed after {max_retries} attempts: {url}")


def fetch_paginated_races(season: int, endpoint: str, delay: float) -> tuple[list[dict], int]:
    """Fetch all paginated race items for a given season and endpoint (`results`, `qualifying`, or `races`)."""
    offset = 0
    all_races: list[dict] = []
    expected_total: int | None = None

    while True:
        if endpoint == "races":
            url = f"{BASE_URL}/{season}.json?limit={DEFAULT_LIMIT}&offset={offset}"
        else:
            url = f"{BASE_URL}/{season}/{endpoint}.json?limit={DEFAULT_LIMIT}&offset={offset}"

        payload = fetch_json(url, delay=delay)["MRData"]
        total = int(payload["total"])
        if expected_total is None:
            expected_total = total

        races = payload.get("RaceTable", {}).get("Races", [])
        all_races.extend(races)

        offset += DEFAULT_LIMIT
        if offset >= total or not races:
            break

    return all_races, (expected_total or 0)


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect(start_season: int, end_season: int, out_dir: Path, delay: float) -> None:
    races_map: dict[tuple[int, int], dict] = {}
    drivers_map: dict[str, dict] = {}
    constructors_map: dict[str, dict] = {}
    circuits_map: dict[str, dict] = {}
    results_rows: list[dict] = []
    qualifying_rows: list[dict] = []
    season_audit: list[dict] = []

    for season in range(start_season, end_season + 1):
        print(f"Collecting season {season}...")

        # 1. Races schedule
        sched_races, sched_total = fetch_paginated_races(season, "races", delay)
        assert len(sched_races) == sched_total, (
            f"Season {season} races mismatch: got {len(sched_races)} vs total {sched_total}"
        )
        for race in sched_races:
            rnd = int(race["round"])
            race_id = f"{season}_{rnd:02d}"
            circuit = race["Circuit"]
            loc = circuit.get("Location", {})
            cid = circuit["circuitId"]
            circuits_map[cid] = {
                "circuit_id": cid,
                "name": circuit.get("circuitName", ""),
                "lat": loc.get("lat", ""),
                "long": loc.get("long", ""),
                "locality": loc.get("locality", ""),
                "country": loc.get("country", ""),
            }
            races_map[(season, rnd)] = {
                "race_id": race_id,
                "season": season,
                "round": rnd,
                "race_name": race.get("raceName", ""),
                "date": race.get("date", ""),
                "time": race.get("time", ""),
                "circuit_id": cid,
            }

        # 2. Race results (paginated across rounds)
        res_pages, res_total = fetch_paginated_races(season, "results", delay)
        season_res_count = 0
        for race in res_pages:
            rnd = int(race["round"])
            race_id = f"{season}_{rnd:02d}"
            for item in race.get("Results", []):
                drv = item["Driver"]
                con = item["Constructor"]
                did = drv["driverId"]
                con_id = con["constructorId"]

                drivers_map[did] = {
                    "driver_id": did,
                    "given_name": drv.get("givenName", ""),
                    "family_name": drv.get("familyName", ""),
                    "nationality": drv.get("nationality", ""),
                    "dob": drv.get("dateOfBirth", ""),
                }
                constructors_map[con_id] = {
                    "constructor_id": con_id,
                    "name": con.get("name", ""),
                    "nationality": con.get("nationality", ""),
                }

                results_rows.append(
                    {
                        "race_id": race_id,
                        "season": season,
                        "round": rnd,
                        "driver_id": did,
                        "constructor_id": con_id,
                        "grid": int(item.get("grid", 0)),
                        "position": item.get("positionText", ""),
                        "position_order": int(item["position"]),
                        "points": float(item.get("points", 0.0)),
                        "laps": int(item.get("laps", 0)),
                        "status": item.get("status", ""),
                    }
                )
                season_res_count += 1

        assert season_res_count == res_total, (
            f"Season {season} results mismatch: got {season_res_count} vs total {res_total}"
        )

        # 3. Qualifying results (paginated across rounds)
        quali_pages, quali_total = fetch_paginated_races(season, "qualifying", delay)
        season_quali_count = 0
        for race in quali_pages:
            rnd = int(race["round"])
            race_id = f"{season}_{rnd:02d}"
            for item in race.get("QualifyingResults", []):
                drv = item["Driver"]
                con = item["Constructor"]
                qualifying_rows.append(
                    {
                        "race_id": race_id,
                        "season": season,
                        "round": rnd,
                        "driver_id": drv["driverId"],
                        "constructor_id": con["constructorId"],
                        "qualifying_position": int(item["position"]),
                        "q1": item.get("Q1", ""),
                        "q2": item.get("Q2", ""),
                        "q3": item.get("Q3", ""),
                    }
                )
                season_quali_count += 1

        assert season_quali_count == quali_total, (
            f"Season {season} qualifying mismatch: got {season_quali_count} vs total {quali_total}"
        )

        season_audit.append(
            {
                "season": season,
                "races": sched_total,
                "results": season_res_count,
                "qualifying": season_quali_count,
            }
        )
        print(
            f"  -> {sched_total} races | {season_res_count} results | {season_quali_count} qualifying (verified 100%)"
        )

    # Sort deterministically
    races_rows = [races_map[k] for k in sorted(races_map)]
    results_rows.sort(key=lambda r: (r["season"], r["round"], r["position_order"]))
    qualifying_rows.sort(key=lambda r: (r["season"], r["round"], r["qualifying_position"]))
    drivers_rows = [drivers_map[k] for k in sorted(drivers_map)]
    constructors_rows = [constructors_map[k] for k in sorted(constructors_map)]
    circuits_rows = [circuits_map[k] for k in sorted(circuits_map)]

    write_csv(
        out_dir / "races.csv",
        ["race_id", "season", "round", "race_name", "date", "time", "circuit_id"],
        races_rows,
    )
    write_csv(
        out_dir / "results.csv",
        [
            "race_id",
            "season",
            "round",
            "driver_id",
            "constructor_id",
            "grid",
            "position",
            "position_order",
            "points",
            "laps",
            "status",
        ],
        results_rows,
    )
    write_csv(
        out_dir / "qualifying.csv",
        [
            "race_id",
            "season",
            "round",
            "driver_id",
            "constructor_id",
            "qualifying_position",
            "q1",
            "q2",
            "q3",
        ],
        qualifying_rows,
    )
    write_csv(
        out_dir / "drivers.csv",
        ["driver_id", "given_name", "family_name", "nationality", "dob"],
        drivers_rows,
    )
    write_csv(
        out_dir / "constructors.csv",
        ["constructor_id", "name", "nationality"],
        constructors_rows,
    )
    write_csv(
        out_dir / "circuits.csv",
        ["circuit_id", "name", "lat", "long", "locality", "country"],
        circuits_rows,
    )

    metadata = {
        "source": BASE_URL,
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "start_season": start_season,
        "end_season": end_season,
        "totals": {
            "races": len(races_rows),
            "results": len(results_rows),
            "qualifying": len(qualifying_rows),
            "drivers": len(drivers_rows),
            "constructors": len(constructors_rows),
            "circuits": len(circuits_rows),
        },
        "season_audit": season_audit,
    }
    (out_dir / "collection_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print("\nCollection complete and verified:")
    print(json.dumps(metadata["totals"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect complete paginated F1 datasets from Jolpica API.")
    parser.add_argument("--start-season", type=int, default=2014, help="First season to collect (default: 2014)")
    parser.add_argument("--end-season", type=int, default=2025, help="Last season to collect (default: 2025)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "dataset",
        help="Destination directory for CSV files",
    )
    parser.add_argument("--delay", type=float, default=0.35, help="Delay between requests in seconds")
    args = parser.parse_args()
    collect(args.start_season, args.end_season, args.out_dir, args.delay)


if __name__ == "__main__":
    main()
