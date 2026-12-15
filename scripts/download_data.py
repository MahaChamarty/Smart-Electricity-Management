"""Download official datasets for Milestone M2 into data/raw/.

Datasets fetched:
- CU-BEMS (Figshare 11726517): 14 floor CSVs (2018-2019); skips equipment PDFs.
- I-BLEND (Figshare collection 3893581): energy, occupancy, calendar, weather zips.
- BDG2 (buds-lab/building-data-genome-project-2 / Zenodo 3887306): electricity, weather, metadata;
  skips non-electricity meters (chilledwater, gas, hotwater, irrigation, solar, steam, water).
- LEAD1.0 (samy101/lead-dataset): lead1.0-small.zip labelled hourly electricity anomalies.
- Open-Meteo historical archive API: hourly weather for Chulalongkorn Univ (Bangkok) & IIIT Delhi.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"

CUBEMS_ARTICLE_URL = "https://api.figshare.com/v2/articles/11726517"
IBLEND_COLLECTION_URL = "https://api.figshare.com/v2/collections/3893581/articles"

BDG2_FILES = {
    "electricity_cleaned.csv": (
        "https://media.githubusercontent.com/media/buds-lab/"
        "building-data-genome-project-2/master/data/meters/cleaned/electricity_cleaned.csv"
    ),
    "electricity.csv": (
        "https://media.githubusercontent.com/media/buds-lab/"
        "building-data-genome-project-2/master/data/meters/raw/electricity.csv"
    ),
    "weather.csv": (
        "https://media.githubusercontent.com/media/buds-lab/"
        "building-data-genome-project-2/master/data/weather/weather.csv"
    ),
    "metadata.csv": (
        "https://media.githubusercontent.com/media/buds-lab/"
        "building-data-genome-project-2/master/data/metadata/metadata.csv"
    ),
}

LEAD1_URL = "https://raw.githubusercontent.com/samy101/lead-dataset/main/data/lead1.0-small.zip"

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def _file_hashes(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5()
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def _download_file(
    client: httpx.Client,
    url: str,
    dest: Path,
    expected_md5: str | None = None,
    expected_size: int | None = None,
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        md5_hex, sha256_hex = _file_hashes(dest)
        size_ok = expected_size is None or dest.stat().st_size == expected_size
        md5_ok = expected_md5 is None or md5_hex == expected_md5
        if size_ok and md5_ok and dest.stat().st_size > 0:
            print(f"[SKIP] {dest.relative_to(ROOT_DIR)} (already verified)")
            return {
                "path": str(dest.relative_to(ROOT_DIR)).replace("\\", "/"),
                "url": url,
                "size_bytes": dest.stat().st_size,
                "md5": md5_hex,
                "sha256": sha256_hex,
                "expected_md5": expected_md5,
                "verified_md5": expected_md5 is not None and md5_hex == expected_md5,
            }

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", expected_size or 0))
        with (
            tmp_dest.open("wb") as handle,
            tqdm(
                total=total if total > 0 else None,
                unit="B",
                unit_scale=True,
                desc=dest.name,
            ) as bar,
        ):
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                handle.write(chunk)
                bar.update(len(chunk))

    tmp_dest.replace(dest)
    md5_hex, sha256_hex = _file_hashes(dest)
    if expected_md5 is not None and md5_hex != expected_md5:
        raise RuntimeError(
            f"MD5 mismatch for {dest.name}: expected {expected_md5}, got {md5_hex}"
        )

    return {
        "path": str(dest.relative_to(ROOT_DIR)).replace("\\", "/"),
        "url": url,
        "size_bytes": dest.stat().st_size,
        "md5": md5_hex,
        "sha256": sha256_hex,
        "expected_md5": expected_md5,
        "verified_md5": expected_md5 is not None and md5_hex == expected_md5,
    }


def download_cubems(client: httpx.Client) -> tuple[list[dict[str, Any]], list[str]]:
    print("\n=== Downloading CU-BEMS ===")
    article = client.get(CUBEMS_ARTICLE_URL).json()
    records: list[dict[str, Any]] = []
    skipped: list[str] = []
    out_dir = RAW_DIR / "cu_bems"
    for f in sorted(article["files"], key=lambda x: x["name"]):
        name = f["name"]
        if not name.lower().endswith(".csv"):
            skipped.append(f"CU-BEMS/{name} ({f['size']} bytes, non-CSV manual/catalog PDF)")
            continue
        rec = _download_file(
            client,
            url=f["download_url"],
            dest=out_dir / name,
            expected_md5=f.get("computed_md5"),
            expected_size=f.get("size"),
        )
        records.append(rec)
    return records, skipped


def download_iblend(client: httpx.Client) -> list[dict[str, Any]]:
    print("\n=== Downloading I-BLEND ===")
    articles = client.get(IBLEND_COLLECTION_URL).json()
    records: list[dict[str, Any]] = []
    out_dir = RAW_DIR / "i_blend"
    for art in articles:
        details = client.get(f"https://api.figshare.com/v2/articles/{art['id']}").json()
        for f in details.get("files", []):
            dest = out_dir / f["name"]
            rec = _download_file(
                client,
                url=f["download_url"],
                dest=dest,
                expected_md5=f.get("computed_md5"),
                expected_size=f.get("size"),
            )
            records.append(rec)
            extract_dir = out_dir / dest.stem
            if dest.suffix.lower() == ".zip" and not extract_dir.exists():
                print(f"[EXTRACT] {dest.name} -> {extract_dir.relative_to(ROOT_DIR)}")
                with zipfile.ZipFile(dest, "r") as zf:
                    zf.extractall(extract_dir)
    return records


def download_bdg2(client: httpx.Client) -> tuple[list[dict[str, Any]], list[str]]:
    print("\n=== Downloading BDG2 (electricity, weather, metadata) ===")
    out_dir = RAW_DIR / "bdg2"
    records: list[dict[str, Any]] = []
    for name, url in BDG2_FILES.items():
        records.append(_download_file(client, url=url, dest=out_dir / name))
    skipped = [
        "BDG2 non-electricity meters "
        "(chilledwater, gas, hotwater, irrigation, solar, steam, water)",
        "BDG2 kaggle/ files",
    ]
    return records, skipped


def download_lead1(client: httpx.Client) -> list[dict[str, Any]]:
    print("\n=== Downloading LEAD1.0 ===")
    out_dir = RAW_DIR / "lead1"
    dest = out_dir / "lead1.0-small.zip"
    rec = _download_file(client, url=LEAD1_URL, dest=dest)
    extract_dir = out_dir / "extracted"
    if not extract_dir.exists():
        print(f"[EXTRACT] {dest.name} -> {extract_dir.relative_to(ROOT_DIR)}")
        with zipfile.ZipFile(dest, "r") as zf:
            zf.extractall(extract_dir)
    return [rec]


def _detect_iblend_date_range() -> tuple[str, str]:
    """Scan extracted I-BLEND energy CSVs to find min/max local Asia/Kolkata dates."""
    import pandas as pd

    energy_dir = RAW_DIR / "i_blend" / "energy_dataset"
    min_ts: pd.Timestamp | None = None
    max_ts: pd.Timestamp | None = None
    for csv_path in sorted(energy_dir.rglob("*.csv")):
        try:
            df = pd.read_csv(csv_path, usecols=[0])
        except Exception:
            continue
        if df.empty:
            continue
        col = df.columns[0]
        parsed = pd.to_numeric(df[col], errors="coerce").dropna()
        if parsed.empty:
            dt_vals = pd.to_datetime(df[col], errors="coerce").dropna()
            if dt_vals.empty:
                continue
            if dt_vals.dt.tz is None:
                dt_vals = dt_vals.dt.tz_localize("Asia/Kolkata")
            else:
                dt_vals = dt_vals.dt.tz_convert("Asia/Kolkata")
        else:
            unit = "ms" if parsed.median() > 1e11 else "s"
            dt_vals = pd.to_datetime(parsed, unit=unit, utc=True).dt.tz_convert("Asia/Kolkata")
        cur_min, cur_max = dt_vals.min(), dt_vals.max()
        if min_ts is None or cur_min < min_ts:
            min_ts = cur_min
        if max_ts is None or cur_max > max_ts:
            max_ts = cur_max

    if min_ts is None or max_ts is None:
        return "2013-08-01", "2018-02-01"
    return min_ts.strftime("%Y-%m-%d"), max_ts.strftime("%Y-%m-%d")


def download_open_meteo(client: httpx.Client) -> list[dict[str, Any]]:
    print("\n=== Downloading Open-Meteo Historical Weather ===")
    out_dir = RAW_DIR / "weather"
    out_dir.mkdir(parents=True, exist_ok=True)
    delhi_start, delhi_end = _detect_iblend_date_range()
    print(f"Detected I-BLEND date range for Delhi weather: {delhi_start} to {delhi_end}")

    specs = [
        {
            "filename": "bangkok_open_meteo_2018_2019.json",
            "latitude": 13.7384,
            "longitude": 100.5321,
            "start_date": "2018-07-01",
            "end_date": "2019-12-31",
            "timezone": "Asia/Bangkok",
        },
        {
            "filename": "delhi_open_meteo_iblend.json",
            "latitude": 28.5456,
            "longitude": 77.2732,
            "start_date": delhi_start,
            "end_date": delhi_end,
            "timezone": "Asia/Kolkata",
        },
    ]

    records: list[dict[str, Any]] = []
    for spec in specs:
        params = {
            "latitude": spec["latitude"],
            "longitude": spec["longitude"],
            "start_date": spec["start_date"],
            "end_date": spec["end_date"],
            "hourly": (
                "temperature_2m,relative_humidity_2m,"
                "apparent_temperature,shortwave_radiation,precipitation"
            ),
            "timezone": spec["timezone"],
        }
        dest = out_dir / spec["filename"]
        resp = client.get(OPEN_METEO_ARCHIVE_URL, params=params)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        md5_hex, sha256_hex = _file_hashes(dest)
        print(f"[SAVED] {dest.relative_to(ROOT_DIR)} ({dest.stat().st_size} bytes)")
        records.append(
            {
                "path": str(dest.relative_to(ROOT_DIR)).replace("\\", "/"),
                "url": str(resp.url),
                "size_bytes": dest.stat().st_size,
                "md5": md5_hex,
                "sha256": sha256_hex,
                "expected_md5": None,
                "verified_md5": False,
            }
        )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Download M2 datasets into data/raw/")
    parser.add_argument(
        "--only",
        choices=["all", "cubems", "iblend", "bdg2", "lead1", "weather"],
        default="all",
        help="Optional subset to download",
    )
    args = parser.parse_args()

    manifest: dict[str, Any] = {
        "accessed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "datasets": {},
        "skipped": [],
    }
    manifest_path = RAW_DIR / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["accessed_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()

    with httpx.Client(timeout=httpx.Timeout(60.0, read=180.0), follow_redirects=True) as client:
        if args.only in ("all", "cubems"):
            recs, skipped = download_cubems(client)
            manifest["datasets"]["cu_bems"] = recs
            manifest["skipped"] = sorted(set(manifest.get("skipped", []) + skipped))
        if args.only in ("all", "iblend"):
            manifest["datasets"]["i_blend"] = download_iblend(client)
        if args.only in ("all", "bdg2"):
            recs, skipped = download_bdg2(client)
            manifest["datasets"]["bdg2"] = recs
            manifest["skipped"] = sorted(set(manifest.get("skipped", []) + skipped))
        if args.only in ("all", "lead1"):
            manifest["datasets"]["lead1"] = download_lead1(client)
        if args.only in ("all", "weather"):
            manifest["datasets"]["weather"] = download_open_meteo(client)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nWrote manifest to {manifest_path.relative_to(ROOT_DIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
