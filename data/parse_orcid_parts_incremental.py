# -*- coding: utf-8 -*-
"""Incrementally append ORCID activity archive parts to an existing parsed CSV set."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from build_orcid_academic_dataset import find_archives, iter_activity_rows


EXP_FIELDNAMES = [
    "person_id", "orcid", "activity_type", "put_code", "title", "role_title",
    "department_name", "academic_role", "field_group", "job_label", "firm",
    "org_key", "org_name", "org_city", "org_region", "org_country",
    "org_id", "org_source", "source_name", "start_date", "end_date",
    "start_year", "end_year",
]
RAW_FIELDNAMES = [name for name in EXP_FIELDNAMES if name != "person_id"]


def load_people(path: Path) -> tuple[dict[str, int], int]:
    person2id: dict[str, int] = {}
    max_id = 0
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid = int(row["person_id"])
            person2id[str(row["orcid"])] = pid
            max_id = max(max_id, pid)
    return person2id, max_id


def load_counter(stats: dict, key: str) -> Counter:
    counter = Counter()
    for item, count in stats.get(key, []):
        counter[str(item)] += int(count)
    return counter


def copy_base_csvs(base_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ["01_people.csv", "04_experience.csv", "raw_orcid_academic_activities.csv"]:
        src = base_dir / name
        dst = out_dir / name
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copyfile(src, dst)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Append ORCID archive parts to an existing parsed CSV directory.")
    parser.add_argument("--base-csv-dir", required=True)
    parser.add_argument("--out-csv-dir", required=True)
    parser.add_argument("--archives-dir", required=True)
    parser.add_argument("--parts", nargs="+", default=["4", "5", "6", "7", "8", "9"])
    parser.add_argument("--max-records-per-archive", type=int, default=0)
    parser.add_argument("--no-education", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_csv_dir)
    out_dir = Path(args.out_csv_dir)
    archives_dir = Path(args.archives_dir)
    stats_path = base_dir / "parse_stats.json"

    if out_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"{out_dir} already exists; pass --overwrite to replace it")
        shutil.rmtree(out_dir)

    copy_base_csvs(base_dir, out_dir)
    base_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    person2id, max_person_id = load_people(out_dir / "01_people.csv")

    role_counts = load_counter(base_stats, "role_counts")
    field_counts = load_counter(base_stats, "field_counts")
    source_counts = load_counter(base_stats, "org_source_counts")
    total_records = int(base_stats.get("records", 0))
    new_records = 0
    new_people = 0

    archives = find_archives(archives_dir, args.parts)
    include_education = not args.no_education

    with (
        (out_dir / "01_people.csv").open("a", newline="", encoding="utf-8") as people_f,
        (out_dir / "04_experience.csv").open("a", newline="", encoding="utf-8") as exp_f,
        (out_dir / "raw_orcid_academic_activities.csv").open("a", newline="", encoding="utf-8") as raw_f,
    ):
        people_writer = csv.DictWriter(people_f, fieldnames=["person_id", "name", "source", "orcid"])
        exp_writer = csv.DictWriter(exp_f, fieldnames=EXP_FIELDNAMES)
        raw_writer = csv.DictWriter(raw_f, fieldnames=RAW_FIELDNAMES)

        for archive in archives:
            rows = iter_activity_rows(archive, include_education, args.max_records_per_archive)
            for row in tqdm(rows, desc=f"parse {archive.name}", unit="xml"):
                orcid = str(row["orcid"])
                if orcid not in person2id:
                    max_person_id += 1
                    person2id[orcid] = max_person_id
                    new_people += 1
                    people_writer.writerow({
                        "person_id": max_person_id,
                        "name": f"orcid_{max_person_id}",
                        "source": "orcid_public_data_file_xml",
                        "orcid": orcid,
                    })
                pid = person2id[orcid]
                exp_writer.writerow({"person_id": pid, **row})
                raw_writer.writerow(row)

                role_counts[str(row["academic_role"])] += 1
                field_counts[str(row["field_group"])] += 1
                source_counts[str(row["org_source"] or "NAME_ONLY")] += 1
                new_records += 1

    combined_stats = {
        "records": total_records + new_records,
        "people": len(person2id),
        "role_counts": role_counts.most_common(),
        "field_counts": field_counts.most_common(),
        "org_source_counts": source_counts.most_common(),
        "archives": list(base_stats.get("archives", [])) + [str(p) for p in archives],
        "include_education": include_education,
        "max_records_per_archive": args.max_records_per_archive,
        "base_csv_dir": str(base_dir),
        "appended_parts": [str(p) for p in args.parts],
        "new_records": new_records,
        "new_people": new_people,
    }
    (out_dir / "parse_stats.json").write_text(
        json.dumps(combined_stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("=" * 80)
    print("Incremental ORCID parse finished")
    print(f"out_csv_dir: {out_dir}")
    print(f"new_records: {new_records}")
    print(f"new_people: {new_people}")
    print(f"total_records: {combined_stats['records']}")
    print(f"total_people: {combined_stats['people']}")


if __name__ == "__main__":
    main()
