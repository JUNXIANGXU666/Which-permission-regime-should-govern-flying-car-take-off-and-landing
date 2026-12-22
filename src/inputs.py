"""Retrieve the three Sioux Falls inputs or the four count extracts from the source publishers."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def get(url):
    with urlopen(url, timeout=90) as stream:
        return stream.read()


def sioux():
    folder = ROOT / "inputs/sioux"
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in json.loads(
        (ROOT / "design/benchmark_sha256.json").read_text(encoding="utf8")
    ).items():
        if name not in {"SiouxFalls_net.tntp", "SiouxFalls_node.tntp", "SiouxFalls_trips.tntp"}:
            raise ValueError(name)
        target = folder / name
        data = (
            target.read_bytes()
            if target.exists()
            else get(
                "https://raw.githubusercontent.com/bstabler/TransportationNetworks/master/SiouxFalls/"
                + name
            )
        )
        if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(
                f"{name} differs from the study edition. Check the source history."
            )
        if not target.exists():
            target.write_bytes(data)
        print(name, "verified")


def counts():
    folder = ROOT / "inputs/counts"
    folder.mkdir(parents=True, exist_ok=True)
    for city, code in [("Bristol", 144), ("Manchester", 85)]:
        for year in (2024, 2025):
            target = folder / f"{city}_{year}.json"
            if target.exists():
                continue
            records = []
            page = 1
            while True:
                query = urlencode(
                    {
                        "filter[local_authority_id]": code,
                        "filter[year]": year,
                        "page[size]": 1000,
                        "page[number]": page,
                    }
                )
                response = json.loads(
                    get("https://roadtraffic.dft.gov.uk/api/raw-counts?" + query)
                )
                records.extend(response["data"])
                if response["next_page_url"] is None:
                    break
                if not response["data"] or len(records) >= response["total"]:
                    raise ValueError("Inconsistent pagination")
                page += 1
            if (
                not records
                or len(records) != response["total"]
                or not all(
                    int(row["year"]) == year and int(row["local_authority_id"]) == code
                    for row in records
                )
            ):
                raise ValueError("Check data filters and source release")
            target.write_text(json.dumps(records, ensure_ascii=True), encoding="utf8")
            print(city, year, len(records), "directional hours")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["sioux", "counts"])
    args = parser.parse_args()
    (sioux if args.source == "sioux" else counts)()
