# -*- coding: utf-8 -*-
r"""
Build an ORCID academic-career dataset for DAT-TGN.

This script reparses the ORCID public activities XML archives instead of using
the lossy CSV extracted earlier. It keeps organization disambiguation IDs when
available and maps role titles into an academic role taxonomy.

Typical usage:
  python build_orcid_academic_dataset.py \
    --archives-dir data_sources/ORCID_public_data \
    --csv-dir dataset/orcid_academic_csv \
    --out-dir dataset/long_term_orcid_academic
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import re
import tarfile
import time
import unicodedata
import zlib
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm


ORCID_RE = re.compile(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]")
TOKEN_RE = re.compile(r"[a-z0-9]+")


ROLE_ORDER = [
    "undergraduate_student",
    "master_student",
    "phd_student",
    "medical_student",
    "student_or_trainee",
    "postdoc",
    "research_fellow",
    "research_assistant",
    "research_associate",
    "researcher",
    "scientist",
    "teaching_assistant",
    "lecturer",
    "assistant_professor",
    "associate_professor",
    "professor",
    "emeritus_professor",
    "clinical_health",
    "engineer_technical",
    "academic_leadership",
    "admin_staff",
    "industry_professional",
    "education_other",
    "academic_staff_unknown",
    "employment_other",
    "unknown",
]


FIELD_ORDER = [
    "medicine_health",
    "biology_life_sciences",
    "chemistry",
    "physics_astronomy",
    "computer_data",
    "engineering_technology",
    "mathematics_statistics",
    "agriculture_environment",
    "social_sciences",
    "business_economics",
    "law_policy",
    "education",
    "humanities_arts",
    "interdisciplinary_unknown",
]


STAGE_ORDER = [
    "early_student",
    "phd_student",
    "postdoc_fellow",
    "research_staff",
    "teaching_staff",
    "junior_faculty",
    "senior_faculty",
    "clinical_technical",
    "leadership_admin",
    "industry_other",
]


ROLE_TO_STAGE = {
    "undergraduate_student": "early_student",
    "master_student": "early_student",
    "medical_student": "early_student",
    "student_or_trainee": "early_student",
    "education_other": "early_student",
    "phd_student": "phd_student",
    "postdoc": "postdoc_fellow",
    "research_fellow": "postdoc_fellow",
    "research_assistant": "research_staff",
    "research_associate": "research_staff",
    "researcher": "research_staff",
    "scientist": "research_staff",
    "academic_staff_unknown": "research_staff",
    "teaching_assistant": "teaching_staff",
    "lecturer": "teaching_staff",
    "assistant_professor": "junior_faculty",
    "associate_professor": "senior_faculty",
    "professor": "senior_faculty",
    "emeritus_professor": "senior_faculty",
    "clinical_health": "clinical_technical",
    "engineer_technical": "clinical_technical",
    "academic_leadership": "leadership_admin",
    "admin_staff": "leadership_admin",
    "industry_professional": "industry_other",
    "employment_other": "industry_other",
    "unknown": "industry_other",
}


FIELD_KEYWORDS = {
    "medicine_health": {
        "medicine", "medical", "health", "clinical", "clinic", "hospital",
        "nursing", "nurse", "dental", "dentistry", "pharmacy", "pharmacology",
        "psychiatry", "psychology", "surgery", "surgeon", "oncology",
        "cardiology", "neuroscience", "neuro", "publichealth", "epidemiology",
        "biomedicine", "biomedical", "veterinary",
    },
    "biology_life_sciences": {
        "biology", "biological", "life", "genetics", "genomics", "molecular",
        "cell", "microbiology", "botany", "zoology", "ecology", "biochemistry",
        "bioinformatics", "biotechnology", "immunology",
    },
    "chemistry": {
        "chemistry", "chemical", "materials", "polymer", "catalysis",
        "analytical", "organic", "inorganic",
    },
    "physics_astronomy": {
        "physics", "physical", "astronomy", "astrophysics", "space",
        "quantum", "optics", "cosmology",
    },
    "computer_data": {
        "computer", "computing", "informatics", "information", "software",
        "data", "artificial", "intelligence", "machine", "learning", "ai",
        "cyber", "network", "systems",
    },
    "engineering_technology": {
        "engineering", "engineer", "technology", "electrical", "mechanical",
        "civil", "industrial", "robotics", "telecommunication", "aerospace",
        "electronics",
    },
    "mathematics_statistics": {
        "math", "mathematics", "mathematical", "statistics", "statistical",
        "econometrics", "probability",
    },
    "agriculture_environment": {
        "agriculture", "agronomy", "environment", "environmental", "earth",
        "geology", "geography", "climate", "marine", "ocean", "forestry",
        "soil", "ecology",
    },
    "social_sciences": {
        "sociology", "social", "political", "anthropology", "communication",
        "media", "public", "policy", "international", "development",
    },
    "business_economics": {
        "business", "management", "finance", "accounting", "marketing",
        "economics", "economic", "entrepreneurship",
    },
    "law_policy": {
        "law", "legal", "justice", "criminology", "rights",
    },
    "education": {
        "education", "teaching", "pedagogy", "curriculum", "school",
        "learning", "teacher",
    },
    "humanities_arts": {
        "history", "philosophy", "literature", "language", "linguistics",
        "arts", "art", "music", "design", "architecture", "theology",
        "religion", "culture", "cultural",
    },
}


LEGAL_SUFFIXES = {
    "ab", "ag", "as", "asa", "bv", "co", "company", "corp", "corporation",
    "cv", "eirl", "ek", "ev", "gbr", "gmbh", "group", "inc", "incorporated",
    "kg", "kgaa", "limited", "llc", "llp", "lp", "ltd", "nv", "oy", "plc",
    "pte", "pty", "pvt", "sa", "sarl", "sas", "se", "sl", "spa", "srl", "ug",
}


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def find_first(root: ET.Element, name: str) -> Optional[ET.Element]:
    for elem in root.iter():
        if local_name(elem.tag) == name:
            return elem
    return None


def text_under(root: Optional[ET.Element], name: str) -> str:
    if root is None:
        return ""
    for elem in root.iter():
        if local_name(elem.tag) == name and elem.text:
            return elem.text.strip()
    return ""


def normalize_text(value: str) -> str:
    value = "" if value is None else str(value)
    value = unicodedata.normalize("NFKD", value)
    value = value.encode("ascii", "ignore").decode("ascii")
    value = value.lower()
    value = value.replace("&", " and ")
    return " ".join(TOKEN_RE.findall(value))


def normalize_org_name(value: str) -> str:
    norm = normalize_text(value)
    tokens = norm.split()
    while tokens and tokens[-1] in LEGAL_SUFFIXES:
        tokens.pop()
    while tokens and tokens[0] == "the":
        tokens.pop(0)
    return " ".join(tokens) or "unknown_org"


def clean_cell(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    return str(value).strip()


def normalize_org_source(value: object) -> str:
    return normalize_text(clean_cell(value)).replace(" ", "_")


def normalize_org_id(value: object) -> str:
    return clean_cell(value).lower()


def normalize_location(value: object) -> str:
    return normalize_text(clean_cell(value)).replace(" ", "_")


def make_name_fallback_keys(name_norm: pd.Series, country_norm: pd.Series, city_norm: pd.Series, mode: str) -> pd.Series:
    base = "name:" + name_norm
    if mode == "country":
        return base.where(country_norm.eq(""), base + "|" + country_norm)

    country_city = country_norm + "|" + city_norm
    with_location = base + "|" + country_city
    has_location = country_norm.ne("") | city_norm.ne("")
    return base.where(~has_location, with_location)


def apply_company_entity_resolution(
    exp_df: pd.DataFrame,
    args: argparse.Namespace,
    train_until_tid: int,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    mode = args.company_entity_resolution
    stats: Dict[str, object] = {
        "mode": mode,
        "alias_scope": args.company_alias_scope,
        "name_fallback": args.company_name_fallback,
    }
    if mode == "none":
        stats["org_key_unique_before"] = int(exp_df["org_key"].nunique())
        stats["org_key_unique_after"] = int(exp_df["org_key"].nunique())
        exp_df["_org_has_external_id"] = 0
        return exp_df, stats

    org_key_unique_before = int(exp_df["org_key"].nunique())
    source_norm = exp_df["org_source"].map(normalize_org_source)
    id_norm = exp_df["org_id"].map(normalize_org_id)
    has_external_id = source_norm.ne("") & id_norm.ne("")
    canonical_key = source_norm + ":" + id_norm

    name_norm = exp_df["org_name"].map(normalize_org_name)
    country_norm = exp_df["org_country"].map(normalize_location)
    city_norm = exp_df["org_city"].map(normalize_location)
    alias_key = name_norm + "|" + country_norm

    alias_source_mask = has_external_id & name_norm.ne("unknown_org") & country_norm.ne("")
    if args.company_alias_scope == "train":
        alias_source_mask &= exp_df["time_id"].le(train_until_tid)

    alias_pairs = pd.DataFrame({
        "alias_key": alias_key[alias_source_mask],
        "canonical_key": canonical_key[alias_source_mask],
    })
    if alias_pairs.empty:
        alias_map: Dict[str, str] = {}
        ambiguous_aliases = 0
        alias_pair_count = 0
    else:
        pair_counts = (
            alias_pairs
            .groupby(["alias_key", "canonical_key"], sort=False)
            .size()
            .reset_index(name="count")
        )
        if args.company_alias_min_count > 1:
            pair_counts = pair_counts[pair_counts["count"] >= args.company_alias_min_count]
        alias_nunique = pair_counts.groupby("alias_key")["canonical_key"].nunique()
        unambiguous_aliases = set(alias_nunique[alias_nunique == 1].index)
        ambiguous_aliases = int((alias_nunique > 1).sum())
        alias_map = (
            pair_counts[pair_counts["alias_key"].isin(unambiguous_aliases)]
            .drop_duplicates("alias_key")
            .set_index("alias_key")["canonical_key"]
            .to_dict()
        )
        alias_pair_count = int(len(pair_counts))

    new_org_key = exp_df["org_key"].astype("object").copy()
    new_org_key.loc[has_external_id] = canonical_key.loc[has_external_id]

    name_only_mask = ~has_external_id
    matched_keys = alias_key[name_only_mask].map(alias_map)
    matched_mask = name_only_mask.copy()
    matched_mask.loc[name_only_mask] = matched_keys.notna()
    fallback_mask = name_only_mask & ~matched_mask

    if int(matched_mask.sum()) > 0:
        new_org_key.loc[matched_mask] = matched_keys.loc[matched_keys.notna()]
    if int(fallback_mask.sum()) > 0:
        fallback_keys = make_name_fallback_keys(name_norm, country_norm, city_norm, args.company_name_fallback)
        new_org_key.loc[fallback_mask] = fallback_keys.loc[fallback_mask]

    exp_df = exp_df.copy()
    exp_df["org_key"] = new_org_key
    exp_df["_org_has_external_id"] = has_external_id.astype(np.int8)

    stats.update({
        "org_key_unique_before": org_key_unique_before,
        "org_key_unique_after": int(exp_df["org_key"].nunique()),
        "external_id_rows": int(has_external_id.sum()),
        "name_only_rows": int(name_only_mask.sum()),
        "name_only_alias_matched_rows": int(matched_mask.sum()),
        "name_only_fallback_rows": int(fallback_mask.sum()),
        "alias_source_rows": int(alias_source_mask.sum()),
        "alias_pairs": alias_pair_count,
        "alias_map_size": int(len(alias_map)),
        "ambiguous_aliases": ambiguous_aliases,
    })
    return exp_df, stats


def year_from(root: ET.Element, local: str) -> Optional[int]:
    parent = find_first(root, local)
    year = text_under(parent, "year")
    if not year:
        return None
    try:
        return int(year)
    except ValueError:
        return None


def classify_role(role_title: str, department: str, activity_type: str) -> str:
    text = normalize_text(f"{role_title} {department}")
    activity_type = activity_type.lower()
    padded = f" {text} "

    def has(*needles: str) -> bool:
        return any(n in padded for n in needles)

    if has(" professor emeritus ", " emeritus professor "):
        return "emeritus_professor"
    if has(" assistant professor ", " asst professor "):
        return "assistant_professor"
    if has(" associate professor ", " assoc professor "):
        return "associate_professor"
    if has(" postdoc ", " post doctoral ", " postdoctoral ", " post doctorate "):
        return "postdoc"
    if has(" phd ", " ph d ", " doctoral ", " doctorate ", " dphil "):
        return "phd_student"
    if has(" master ", " masters ", " msc ", " m sc ", " maestria ", " mestranda ", " mestrado "):
        return "master_student"
    if has(" bachelor ", " undergraduate ", " bsc ", " b sc ", " licenciatura "):
        return "undergraduate_student"
    if has(" medical student ", " md student ", " m d student "):
        return "medical_student"
    if has(" graduate student ", " student researcher ", " research student "):
        return "phd_student"
    if has(" teaching assistant ", " teaching fellow ", " ta "):
        return "teaching_assistant"
    if has(" lecturer ", " instructor ", " guest lecturer ", " adjunct lecturer "):
        return "lecturer"
    if has(" full professor ", " distinguished professor ", " chair professor ", " professor "):
        return "professor"
    if has(" research fellow ", " fellow researcher "):
        return "research_fellow"
    if has(" research assistant ", " research asistant "):
        return "research_assistant"
    if has(" research associate "):
        return "research_associate"
    if has(" senior scientist ", " principal scientist ", " staff scientist ", " scientist "):
        return "scientist"
    if has(" researcher ", " investigador ", " investigadora ", " chercheur "):
        return "researcher"
    if has(" dean ", " provost ", " rector ", " president ", " director ", " head ", " chair ", " vice president "):
        return "academic_leadership"
    if has(" physician ", " clinician ", " clinical ", " resident ", " surgeon ", " consultant ", " doctor "):
        return "clinical_health"
    if has(" engineer ", " software engineer ", " developer ", " programmer ", " technician ", " technologist "):
        return "engineer_technical"
    if has(" coordinator ", " administrator ", " administrative ", " officer ", " secretary ", " librarian "):
        return "admin_staff"
    if has(" analyst ", " consultant ", " manager ", " specialist ", " advisor "):
        return "industry_professional"
    if activity_type == "education":
        if has(" student ", " trainee ", " intern "):
            return "student_or_trainee"
        return "education_other"
    if role_title.strip() or department.strip():
        return "academic_staff_unknown"
    return "unknown"


def classify_role_with_confidence(role_title: str, department: str, activity_type: str) -> Tuple[str, float, str]:
    role = classify_role(role_title, department, activity_type)
    text = normalize_text(f"{role_title} {department}")
    has_text = bool(text.strip())
    high_precision = {
        "assistant_professor", "associate_professor", "emeritus_professor",
        "postdoc", "phd_student", "master_student", "undergraduate_student",
        "medical_student", "teaching_assistant", "lecturer", "professor",
    }
    medium_precision = {
        "research_fellow", "research_assistant", "research_associate",
        "scientist", "clinical_health", "engineer_technical",
        "academic_leadership", "admin_staff", "industry_professional",
    }
    if role in high_precision:
        return role, 0.95, "high_precision_keyword"
    if role in medium_precision:
        return role, 0.82, "medium_precision_keyword"
    if role == "researcher":
        return role, 0.72, "broad_researcher_keyword"
    if role in {"academic_staff_unknown", "education_other", "employment_other"}:
        return role, 0.50 if has_text else 0.35, "fallback_with_text" if has_text else "fallback_empty_text"
    if role == "unknown":
        return role, 0.25, "unknown"
    return role, 0.65, "default"


def classify_field(role_title: str, department: str, org_name: str) -> str:
    text = normalize_text(f"{role_title} {department} {org_name}")
    tokens = set(text.split())
    compact = text.replace(" ", "")
    scores = Counter()
    for field, keywords in FIELD_KEYWORDS.items():
        for kw in keywords:
            if " " in kw:
                if kw in text:
                    scores[field] += 2
            elif kw in tokens or kw in compact:
                scores[field] += 1
    if not scores:
        return "interdisciplinary_unknown"
    return scores.most_common(1)[0][0]


def build_org_key(org_name: str, org_id: str, org_source: str, city: str, country: str) -> str:
    org_id = (org_id or "").strip()
    org_source = normalize_text(org_source).replace(" ", "_")
    if org_id and org_source:
        return f"{org_source}:{org_id.lower()}"
    norm_name = normalize_org_name(org_name)
    country = normalize_text(country).replace(" ", "_")
    city = normalize_text(city).replace(" ", "_")
    if country or city:
        return f"name:{norm_name}|{country}|{city}"
    return f"name:{norm_name}"


def iter_activity_rows(archive: Path, include_education: bool, max_records: int = 0) -> Iterator[Dict[str, object]]:
    wanted_dirs = ("/employments/", "/educations/") if include_education else ("/employments/",)
    yielded = 0
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".xml"):
                continue
            if not any(part in member.name for part in wanted_dirs):
                continue
            activity_type = "education" if "/educations/" in member.name else "employment"
            match = ORCID_RE.search(member.name)
            if not match:
                continue
            try:
                file_obj = tar.extractfile(member)
                if file_obj is None:
                    continue
                root = ET.fromstring(file_obj.read())
            except Exception:
                continue

            org = find_first(root, "organization")
            org_name = text_under(org, "name")
            if not org_name:
                continue
            address = find_first(org, "address") if org is not None else None
            city = text_under(address, "city")
            region = text_under(address, "region")
            country = text_under(address, "country")
            disamb = find_first(org, "disambiguated-organization") if org is not None else None
            org_id = text_under(disamb, "disambiguated-organization-identifier")
            org_source = text_under(disamb, "disambiguation-source")

            start_year = year_from(root, "start-date")
            if start_year is None:
                continue
            end_year = year_from(root, "end-date")
            role_title = text_under(root, "role-title")
            department = text_under(root, "department-name")
            role_group, role_confidence, role_rule = classify_role_with_confidence(
                role_title, department, activity_type
            )
            field_group = classify_field(role_title, department, org_name)
            job_label = f"{role_group}__{field_group}"
            org_key = build_org_key(org_name, org_id, org_source, city, country)
            source_text = text_under(find_first(root, "source"), "source-name")

            yield {
                "orcid": match.group(0),
                "activity_type": activity_type,
                "put_code": root.attrib.get("put-code", ""),
                "role_title": role_title,
                "department_name": department,
                "title": role_title or department or role_group,
                "academic_role": role_group,
                "role_confidence": f"{role_confidence:.4f}",
                "role_rule": role_rule,
                "role_text_norm": normalize_text(f"{role_title} {department}"),
                "field_group": field_group,
                "job_label": job_label,
                "firm": org_name,
                "org_key": org_key,
                "org_name": org_name,
                "org_city": city,
                "org_region": region,
                "org_country": country,
                "org_id": org_id,
                "org_source": org_source,
                "source_name": source_text,
                "start_date": str(start_year),
                "end_date": "" if end_year is None else str(end_year),
                "start_year": start_year,
                "end_year": "" if end_year is None else end_year,
            }
            yielded += 1
            if max_records and yielded >= max_records:
                return


def find_archives(archives_dir: Path, parts: Sequence[str]) -> List[Path]:
    if parts:
        archives = [
            archives_dir / f"ORCID_2024_10_activities_{part}.tar.gz"
            for part in parts
        ]
    else:
        archives = sorted(archives_dir.glob("ORCID_2024_10_activities_*.tar.gz"))
    missing = [str(p) for p in archives if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing ORCID archives:\n" + "\n".join(missing))
    return archives


def write_orcid_csv(
    archives: Sequence[Path],
    csv_dir: Path,
    include_education: bool,
    max_records_per_archive: int,
) -> Tuple[Path, Path, Dict[str, object]]:
    csv_dir.mkdir(parents=True, exist_ok=True)
    people_path = csv_dir / "01_people.csv"
    exp_path = csv_dir / "04_experience.csv"
    raw_path = csv_dir / "raw_orcid_academic_activities.csv"
    fieldnames = [
        "person_id", "orcid", "activity_type", "put_code", "title", "role_title",
        "department_name", "academic_role", "role_confidence", "role_rule",
        "role_text_norm", "field_group", "job_label", "firm",
        "org_key", "org_name", "org_city", "org_region", "org_country",
        "org_id", "org_source", "source_name", "start_date", "end_date",
        "start_year", "end_year",
    ]
    raw_fieldnames = [name for name in fieldnames if name != "person_id"]
    person2id: Dict[str, int] = {}
    role_counts = Counter()
    field_counts = Counter()
    source_counts = Counter()
    total = 0
    with exp_path.open("w", newline="", encoding="utf-8") as exp_f, raw_path.open("w", newline="", encoding="utf-8") as raw_f:
        exp_writer = csv.DictWriter(exp_f, fieldnames=fieldnames)
        raw_writer = csv.DictWriter(raw_f, fieldnames=raw_fieldnames)
        exp_writer.writeheader()
        raw_writer.writeheader()
        for archive in archives:
            rows = iter_activity_rows(archive, include_education, max_records_per_archive)
            for row in tqdm(rows, desc=f"parse {archive.name}", unit="xml"):
                orcid = str(row["orcid"])
                if orcid not in person2id:
                    person2id[orcid] = len(person2id) + 1
                full_row = {"person_id": person2id[orcid], **row}
                exp_writer.writerow(full_row)
                raw_writer.writerow(row)
                role_counts[str(row["academic_role"])] += 1
                field_counts[str(row["field_group"])] += 1
                source_counts[str(row["org_source"] or "NAME_ONLY")] += 1
                total += 1

    with people_path.open("w", newline="", encoding="utf-8") as people_f:
        writer = csv.DictWriter(people_f, fieldnames=["person_id", "name", "source", "orcid"])
        writer.writeheader()
        for orcid, pid in sorted(person2id.items(), key=lambda kv: kv[1]):
            writer.writerow({
                "person_id": pid,
                "name": f"orcid_{pid}",
                "source": "orcid_public_data_file_xml",
                "orcid": orcid,
            })

    stats = {
        "records": total,
        "people": len(person2id),
        "role_counts": role_counts.most_common(),
        "field_counts": field_counts.most_common(),
        "org_source_counts": source_counts.most_common(),
    }
    return people_path, exp_path, stats


def load_or_write_csv(args: argparse.Namespace) -> Tuple[Path, Path, Dict[str, object]]:
    csv_dir = Path(args.csv_dir)
    people_path = csv_dir / "01_people.csv"
    exp_path = csv_dir / "04_experience.csv"
    stats_path = csv_dir / "parse_stats.json"
    if args.skip_parse and people_path.exists() and exp_path.exists():
        stats = {}
        if stats_path.exists():
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
        return people_path, exp_path, stats
    archives = find_archives(Path(args.archives_dir), args.parts)
    people_path, exp_path, stats = write_orcid_csv(
        archives,
        csv_dir,
        include_education=not args.no_education,
        max_records_per_archive=args.max_records_per_archive,
    )
    stats.update({
        "archives": [str(p) for p in archives],
        "include_education": not args.no_education,
        "max_records_per_archive": args.max_records_per_archive,
    })
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return people_path, exp_path, stats


def role_to_stage(role: object) -> str:
    return ROLE_TO_STAGE.get(str(role), "industry_other")


def choose_job_label(row: pd.Series, job_mode: str) -> str:
    role = str(row["academic_role"])
    field = str(row["field_group"])
    stage = role_to_stage(role)
    if job_mode == "role":
        return role
    if job_mode == "field":
        return field
    if job_mode == "stage":
        return stage
    if job_mode == "stage_field":
        return f"{stage}__{field}"
    return f"{role}__{field}"


def add_hashed_job_text_feature(features: np.ndarray, row: int, token: str, weight: float = 1.0) -> None:
    if not token:
        return
    dim = features.shape[1]
    bucket = zlib.crc32(token.encode("utf-8")) % dim
    sign = 1.0 if (zlib.crc32(("s:" + token).encode("utf-8")) & 1) == 0 else -1.0
    features[row, bucket] += float(weight) * sign


def build_job_text_features(exp_df: pd.DataFrame, job_cnt: int, dim: int) -> np.ndarray:
    features = np.zeros((job_cnt, dim), dtype=np.float32)
    if dim <= 0 or job_cnt <= 0:
        return features
    cols = [
        col for col in ["role_text_norm", "role_title", "department_name", "academic_role", "job_key"]
        if col in exp_df.columns
    ]
    for row in exp_df[["jid", *cols]].itertuples(index=False):
        jid = int(getattr(row, "jid"))
        if not (0 <= jid < job_cnt):
            continue
        text = " ".join(str(getattr(row, col) or "") for col in cols)
        norm = normalize_text(text)
        if not norm:
            continue
        words = norm.split()
        for word in words:
            add_hashed_job_text_feature(features, jid, f"w:{word}", 1.0)
        padded = f" {norm} "
        for n in (3, 4, 5):
            if len(padded) >= n:
                for idx in range(len(padded) - n + 1):
                    add_hashed_job_text_feature(features, jid, f"c:{padded[idx:idx+n]}", 0.25)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-6)


def build_dat_tgn_pickles(args: argparse.Namespace, people_path: Path, exp_path: Path, parse_stats: Dict[str, object]) -> Dict[str, object]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Reading {people_path}")
    people_df = pd.read_csv(people_path)
    print(f"Reading {exp_path}")
    exp_df = pd.read_csv(exp_path)
    if "role_confidence" not in exp_df.columns:
        exp_df["role_confidence"] = exp_df.apply(
            lambda row: classify_role_with_confidence(
                str(row.get("role_title", "") or ""),
                str(row.get("department_name", "") or ""),
                str(row.get("activity_type", "") or ""),
            )[1],
            axis=1,
        )
    exp_df["role_confidence"] = pd.to_numeric(exp_df["role_confidence"], errors="coerce").fillna(0.5).clip(0.05, 1.0)
    if "role_text_norm" not in exp_df.columns:
        role_title_col = exp_df["role_title"] if "role_title" in exp_df.columns else pd.Series("", index=exp_df.index)
        department_col = (
            exp_df["department_name"] if "department_name" in exp_df.columns else pd.Series("", index=exp_df.index)
        )
        exp_df["role_text_norm"] = (
            role_title_col.fillna("").astype(str)
            + " "
            + department_col.fillna("").astype(str)
        ).map(normalize_text)

    exp_df = exp_df.dropna(subset=["person_id", "org_key", "start_year"])
    exp_df["person_id"] = exp_df["person_id"].astype(int)
    exp_df["start_year"] = exp_df["start_year"].astype(int)
    exp_df = exp_df[(exp_df["start_year"] >= args.year_base) & (exp_df["start_year"] <= args.max_year)]
    exp_df["job_key"] = exp_df.apply(lambda row: choose_job_label(row, args.job_mode), axis=1)
    exp_df = exp_df.dropna(subset=["job_key"])

    person_ids = sorted(set(people_df["person_id"].astype(int)) & set(exp_df["person_id"].astype(int)))
    person2id = {pid: idx for idx, pid in enumerate(person_ids)}
    id2person = {idx: pid for pid, idx in person2id.items()}
    user_cnt = len(person2id)
    exp_df = exp_df[exp_df["person_id"].isin(person2id)].copy()
    exp_df["uid"] = exp_df["person_id"].map(person2id).astype(int)
    exp_df["time_id"] = exp_df["start_year"] - args.year_base

    train_until_tid = args.train_split_year - args.year_base
    exp_df, company_resolution_stats = apply_company_entity_resolution(exp_df, args, train_until_tid)
    print(
        "Company entity resolution: "
        f"mode={company_resolution_stats['mode']} "
        f"unique_org_keys={company_resolution_stats['org_key_unique_before']:,}"
        f"->{company_resolution_stats['org_key_unique_after']:,} "
        f"name_only_matched={company_resolution_stats.get('name_only_alias_matched_rows', 0):,}"
    )

    firm_source = exp_df if args.company_vocab == "all" else exp_df[exp_df["time_id"] <= train_until_tid]
    firm_counts = firm_source["org_key"].value_counts()
    if args.company_min_freq > 1:
        firm_counts = firm_counts[firm_counts >= args.company_min_freq]
    if args.company_topk > 0:
        firm_counts = firm_counts.sort_values(ascending=False).head(args.company_topk)
    firm_keys = sorted(firm_counts.index.tolist())
    firm2local = {firm: idx for idx, firm in enumerate(firm_keys)}
    firm2id = {firm: user_cnt + idx for firm, idx in firm2local.items()}
    exp_df["company_local"] = exp_df["org_key"].map(firm2local)
    skipped_company_rows = int(exp_df["company_local"].isna().sum())
    exp_df = exp_df.dropna(subset=["company_local"]).copy()
    exp_df["company_local"] = exp_df["company_local"].astype(int)
    exp_df["cid"] = exp_df["company_local"] + user_cnt
    comp_cnt = len(firm2local)

    job_counts = exp_df["job_key"].value_counts()
    if args.job_min_freq > 1 and args.job_low_freq_mode == "other":
        rare_job = "<rare_job>"
        frequent_jobs = set(job_counts[job_counts >= args.job_min_freq].index)
        exp_df["job_key"] = exp_df["job_key"].where(exp_df["job_key"].isin(frequent_jobs), rare_job)
    elif args.job_min_freq > 1:
        frequent_jobs = set(job_counts[job_counts >= args.job_min_freq].index)
        exp_df = exp_df[exp_df["job_key"].isin(frequent_jobs)].copy()
    job_keys = sorted(exp_df["job_key"].unique().tolist())
    title2id = {job: idx for idx, job in enumerate(job_keys)}
    id2title = {idx: job for job, idx in title2id.items()}
    exp_df["jid"] = exp_df["job_key"].map(title2id).astype(int)
    job_cnt = len(title2id)
    job_text_features = build_job_text_features(exp_df, job_cnt, args.job_text_dim)

    exp_df["field_key"] = exp_df["field_group"].astype(str)
    exp_df["stage_key"] = exp_df["academic_role"].map(role_to_stage)
    field_keys = sorted(exp_df["field_key"].unique().tolist())
    stage_keys = [stage for stage in STAGE_ORDER if stage in set(exp_df["stage_key"])]
    field2id = {field: idx for idx, field in enumerate(field_keys)}
    id2field = {idx: field for field, idx in field2id.items()}
    stage2id = {stage: idx for idx, stage in enumerate(stage_keys)}
    id2stage = {idx: stage for stage, idx in stage2id.items()}
    exp_df["field_id"] = exp_df["field_key"].map(field2id).astype(int)
    exp_df["stage_id"] = exp_df["stage_key"].map(stage2id).astype(int)
    field_cnt = len(field2id)
    stage_cnt = len(stage2id)

    org_meta = (
        exp_df.sort_values(["org_key", "_org_has_external_id", "start_year"], ascending=[True, False, True])
        .drop_duplicates("org_key")
        .set_index("org_key")
        [["org_name", "org_city", "org_region", "org_country", "org_id", "org_source"]]
        .fillna("")
        .to_dict(orient="index")
    )
    id2firm = {}
    for firm, gid in firm2id.items():
        meta = org_meta.get(firm, {})
        display = str(meta.get("org_name") or firm)
        country = str(meta.get("org_country") or "")
        source = str(meta.get("org_source") or "")
        oid = str(meta.get("org_id") or "")
        suffix = " ".join(x for x in [country, source, oid] if x)
        id2firm[gid] = f"{display} {suffix}".strip()

    user_sequences: Dict[int, List[Tuple[int, int, int, int, int, float]]] = defaultdict(list)
    seen_events = set()
    for row in tqdm(exp_df.itertuples(index=False), total=len(exp_df), desc="build sequences"):
        event_key = (int(row.uid), int(row.jid), int(row.cid), int(row.time_id))
        if event_key in seen_events:
            continue
        seen_events.add(event_key)
        user_sequences[int(row.uid)].append(
            (
                int(row.jid), int(row.cid), int(row.time_id),
                int(row.field_id), int(row.stage_id), float(row.role_confidence),
            )
        )

    valid_users = []
    for uid, seq in user_sequences.items():
        seq.sort(key=lambda x: x[2])
        if len(seq) > args.max_careers:
            user_sequences[uid] = seq[: args.max_careers]
        if len(user_sequences[uid]) >= args.min_careers:
            valid_users.append(uid)

    train_users = []
    test_users = set()
    for uid in valid_users:
        seq = user_sequences[uid]
        has_train = any(tid <= train_until_tid for _, _, tid, _, _, _ in seq)
        has_test = any(tid > train_until_tid for _, _, tid, _, _, _ in seq)
        if has_train:
            train_users.append(uid)
        if has_test:
            test_users.add(uid)

    head_list: List[int] = []
    tail_list: List[int] = []
    rel_list: List[int] = []
    time_list: List[int] = []
    duration_list: List[int] = []
    gap_list: List[int] = []
    for uid in valid_users:
        seq = user_sequences[uid]
        for idx, (jid, cid, tid, _, _, _) in enumerate(seq):
            if tid > train_until_tid:
                continue
            next_tid = seq[idx + 1][2] if idx + 1 < len(seq) else tid + 1
            duration = max(next_tid - tid, 1)
            gap = 0 if idx == 0 else max(tid - seq[idx - 1][2], 0)
            head_list.append(uid)
            rel_list.append(jid)
            tail_list.append(cid)
            time_list.append(tid)
            duration_list.append(duration)
            gap_list.append(gap)

    head_arr = np.array(head_list, dtype=np.int64)
    tail_arr = np.array(tail_list, dtype=np.int64)
    rel_arr = np.array(rel_list, dtype=np.int64)
    time_arr = np.array(time_list, dtype=np.int64)
    duration_arr = np.array(duration_list, dtype=np.int64)
    gap_arr = np.array(gap_list, dtype=np.int64)
    with (out_dir / "quad.pickle").open("wb") as f:
        pickle.dump({"data": (head_arr, rel_arr, tail_arr, time_arr, duration_arr, gap_arr)}, f)

    if len(head_arr):
        src_all = np.concatenate([head_arr, tail_arr])
        dst_all = np.concatenate([tail_arr, head_arr])
        rel_all = np.concatenate([rel_arr, rel_arr + job_cnt])
        time_all = np.concatenate([time_arr, time_arr])
        duration_all = np.concatenate([duration_arr, duration_arr])
        gap_all = np.concatenate([gap_arr, gap_arr])
    else:
        src_all = dst_all = rel_all = time_all = duration_all = gap_all = np.array([], dtype=np.int64)
    np.savez_compressed(
        out_dir / "TKG.npz",
        src=src_all.astype(np.int64),
        dst=dst_all.astype(np.int64),
        rel=rel_all.astype(np.int64),
        time=time_all.astype(np.int64),
        duration=duration_all.astype(np.int64),
        gap=gap_all.astype(np.int64),
        num_nodes=np.array([user_cnt + comp_cnt + 2], dtype=np.int64),
        num_rels=np.array([job_cnt * 2], dtype=np.int64),
    )

    entity_first_time: Dict[int, int] = {}
    for uid in valid_users:
        seq = user_sequences[uid]
        if seq:
            entity_first_time[uid] = min(t for _, _, t, _, _, _ in seq)
    for cid, group in exp_df.groupby("cid"):
        entity_first_time[int(cid)] = int(group["time_id"].min())
    app_times_list = [[] for _ in range(user_cnt + comp_cnt)]
    for eid, first_tid in entity_first_time.items():
        if 0 <= eid < len(app_times_list):
            app_times_list[eid] = [int(first_tid)]
    for eid in range(len(app_times_list)):
        if not app_times_list[eid]:
            app_times_list[eid] = [0]

    train_job: Dict[int, List[int]] = {}
    train_comp: Dict[int, List[int]] = {}
    train_dur: Dict[int, List[int]] = {}
    train_start: Dict[int, List[int]] = {}
    train_field: Dict[int, List[int]] = {}
    train_stage: Dict[int, List[int]] = {}
    train_role_confidence: Dict[int, List[float]] = {}
    for uid in tqdm(train_users, desc="build train_data"):
        full_seq = user_sequences[uid]
        train_seq = [
            (j, c, t, field_id, stage_id, role_confidence, idx)
            for idx, (j, c, t, field_id, stage_id, role_confidence) in enumerate(full_seq)
            if t <= train_until_tid
        ]
        if not train_seq:
            continue
        jids, cids, tids, field_ids, stage_ids, role_confidences, original_idx = [], [], [], [], [], [], []
        durations = []
        for local_idx, (jid, cid, tid, field_id, stage_id, role_confidence, idx) in enumerate(train_seq):
            next_tid = full_seq[idx + 1][2] if idx + 1 < len(full_seq) else tid + 1
            jids.append(jid)
            cids.append(cid)
            tids.append(tid)
            field_ids.append(field_id)
            stage_ids.append(stage_id)
            role_confidences.append(float(role_confidence))
            original_idx.append(idx)
            durations.append(max(next_tid - tid, 1))
        train_job[uid] = jids
        train_comp[uid] = cids
        train_dur[uid] = durations
        train_start[uid] = tids
        train_field[uid] = field_ids
        train_stage[uid] = stage_ids
        train_role_confidence[uid] = role_confidences

    test_user_set = set(test_users) & set(train_job.keys())
    test_user_seed = [(uid, train_until_tid + 1) for uid in sorted(test_user_set)]
    user_future_companies = defaultdict(lambda: defaultdict(set))
    user_future_jobs = defaultdict(lambda: defaultdict(set))
    user_future_fields = defaultdict(lambda: defaultdict(set))
    user_future_stages = defaultdict(lambda: defaultdict(set))
    for uid in tqdm(test_user_set, desc="build test_data"):
        for jid, cid, tid, field_id, stage_id, _ in user_sequences[uid]:
            if tid > train_until_tid:
                user_future_companies[uid][tid].add(cid)
                user_future_jobs[uid][tid].add(jid)
                user_future_fields[uid][tid].add(field_id)
                user_future_stages[uid][tid].add(stage_id)

    with (out_dir / "train_data.pickle").open("wb") as f:
        pickle.dump({
            "data": (
                user_cnt, comp_cnt, job_cnt, args.max_year - args.year_base + 1,
                train_job, train_comp, train_dur, train_start, app_times_list,
            )
        }, f)
    with (out_dir / "test_data.pickle").open("wb") as f:
        pickle.dump({
            "data": (
                {u: dict(v) for u, v in user_future_companies.items()},
                {u: dict(v) for u, v in user_future_jobs.items()},
                test_user_seed,
            )
        }, f)
    with (out_dir / "job_aux.pickle").open("wb") as f:
        pickle.dump({
            "data": {
                "field_cnt": field_cnt,
                "stage_cnt": stage_cnt,
                "train_field": train_field,
                "train_stage": train_stage,
                "train_role_confidence": train_role_confidence,
                "future_fields": {u: dict(v) for u, v in user_future_fields.items()},
                "future_stages": {u: dict(v) for u, v in user_future_stages.items()},
                "field2id": field2id,
                "id2field": id2field,
                "stage2id": stage2id,
                "id2stage": id2stage,
                "primary_job_mode": args.job_mode,
            }
        }, f)

    C_app_dict = defaultdict(set)
    J_app_dict = defaultdict(set)
    uc_dict = defaultdict(set)
    uj_dict = defaultdict(set)
    jc_dict = defaultdict(set)
    cj_dict = defaultdict(set)
    for uid, cids in train_comp.items():
        for cid, jid in zip(cids, train_job[uid]):
            C_app_dict[cid].add(uid)
            J_app_dict[jid].add(uid)
            uc_dict[uid].add(cid)
            uj_dict[uid].add(jid)
            jc_dict[jid].add(cid)
            cj_dict[cid].add(jid)
    with (out_dir / "neg_and_app.pickle").open("wb") as f:
        pickle.dump({
            "data": (
                dict(C_app_dict), dict(J_app_dict), dict(uc_dict), dict(uj_dict),
                dict(jc_dict), dict(cj_dict), app_times_list,
            )
        }, f)

    id2person_orcid = dict(zip(people_df["person_id"].astype(int), people_df["orcid"].astype(str)))
    mappings = {
        "person2id": person2id,
        "id2person": id2person,
        "id2person_orcid": {idx: id2person_orcid.get(pid, "") for idx, pid in id2person.items()},
        "firm2id": firm2id,
        "id2firm": id2firm,
        "org_meta": org_meta,
        "title2id": title2id,
        "id2title": id2title,
        "job_text_features": job_text_features,
        "field2id": field2id,
        "id2field": id2field,
        "stage2id": stage2id,
        "id2stage": id2stage,
        "job_mode": args.job_mode,
        "role_order": ROLE_ORDER,
        "field_order": FIELD_ORDER,
        "stage_order": STAGE_ORDER,
        "role_to_stage": ROLE_TO_STAGE,
    }
    with (out_dir / "mappings.pickle").open("wb") as f:
        pickle.dump(mappings, f)

    train_seen_companies = set(cid for vals in train_comp.values() for cid in vals)
    train_seen_jobs = set(jid for vals in train_job.values() for jid in vals)
    future_companies = set(
        cid for by_time in user_future_companies.values() for vals in by_time.values() for cid in vals
    )
    future_jobs = set(
        jid for by_time in user_future_jobs.values() for vals in by_time.values() for jid in vals
    )
    meta = {
        "source": "ORCID public activities XML",
        "csv_dir": str(Path(args.csv_dir)),
        "out_dir": str(out_dir),
        "include_education": not args.no_education,
        "train_split_year": args.train_split_year,
        "year_base": args.year_base,
        "max_year": args.max_year,
        "min_careers": args.min_careers,
        "max_careers": args.max_careers,
        "job_mode": args.job_mode,
        "company_vocab": args.company_vocab,
        "company_min_freq": args.company_min_freq,
        "company_topk": args.company_topk,
        "company_entity_resolution": args.company_entity_resolution,
        "company_alias_scope": args.company_alias_scope,
        "company_alias_min_count": args.company_alias_min_count,
        "company_name_fallback": args.company_name_fallback,
        "company_entity_resolution_stats": company_resolution_stats,
        "job_min_freq": args.job_min_freq,
        "job_low_freq_mode": args.job_low_freq_mode,
        "job_text_dim": args.job_text_dim,
        "role_confidence_mean": float(exp_df["role_confidence"].mean()),
        "role_confidence_p10": float(exp_df["role_confidence"].quantile(0.10)),
        "skipped_company_rows": skipped_company_rows,
        "user_cnt": user_cnt,
        "comp_cnt": comp_cnt,
        "job_cnt": job_cnt,
        "field_cnt": field_cnt,
        "stage_cnt": stage_cnt,
        "time_cnt": args.max_year - args.year_base + 1,
        "raw_records": int(len(exp_df)),
        "valid_users": len(valid_users),
        "train_users": len(train_job),
        "test_users": len(test_user_seed),
        "quadruples_train": int(len(head_list)),
        "graph_edges_train": int(len(src_all)),
        "train_seen_companies": len(train_seen_companies),
        "future_company_unique": len(future_companies),
        "future_company_unseen": len(future_companies - train_seen_companies),
        "train_seen_jobs": len(train_seen_jobs),
        "future_job_unique": len(future_jobs),
        "future_job_unseen": len(future_jobs - train_seen_jobs),
        "future_company_labels": int(sum(len(v) for by_time in user_future_companies.values() for v in by_time.values())),
        "future_job_labels": int(sum(len(v) for by_time in user_future_jobs.values() for v in by_time.values())),
        "future_field_labels": int(sum(len(v) for by_time in user_future_fields.values() for v in by_time.values())),
        "future_stage_labels": int(sum(len(v) for by_time in user_future_stages.values() for v in by_time.values())),
        "top_jobs": exp_df["job_key"].value_counts().head(50).to_dict(),
        "top_fields": exp_df["field_key"].value_counts().head(50).to_dict(),
        "top_stages": exp_df["stage_key"].value_counts().head(50).to_dict(),
        "parse_stats": parse_stats,
    }
    (out_dir / "preprocess_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def default_archives_dir() -> str:
    candidates = [
        Path.cwd() / "ORCID_public_data",
        Path.cwd().parent / "ORCID_public_data",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return str(candidates[0])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build ORCID academic DAT_TGN dataset")
    parser.add_argument("--archives-dir", default=os.environ.get("ORCID_ARCHIVES_DIR", default_archives_dir()))
    parser.add_argument("--csv-dir", default=os.environ.get("ORCID_ACADEMIC_CSV_DIR", str(Path.cwd().parent / "dataset" / "orcid_academic_0_1_2_3")))
    parser.add_argument("--out-dir", default=os.environ.get("DAT_TGN_OUT_DIR", str(Path.cwd().parent / "dataset" / "long_term_orcid_academic")))
    parser.add_argument("--parts", nargs="*", default=["0", "1", "2", "3"])
    parser.add_argument("--skip-parse", action="store_true", help="reuse existing CSV files")
    parser.add_argument("--no-education", action="store_true", help="parse employment only")
    parser.add_argument("--max-records-per-archive", type=int, default=0)
    parser.add_argument("--train-split-year", type=int, default=2015)
    parser.add_argument("--year-base", type=int, default=1970)
    parser.add_argument("--max-year", type=int, default=2025)
    parser.add_argument("--min-careers", type=int, default=2)
    parser.add_argument("--max-careers", type=int, default=50)
    parser.add_argument(
        "--job-mode",
        choices=["role", "field", "role_field", "stage", "stage_field"],
        default="role",
        help=(
            "primary job label. Use role for career-rank MRRJob; field is also "
            "written to job_aux.pickle for auxiliary supervision."
        ),
    )
    parser.add_argument("--job-min-freq", type=int, default=1)
    parser.add_argument("--job-low-freq-mode", choices=["keep", "other"], default="keep")
    parser.add_argument("--job-text-dim", type=int, default=256)
    parser.add_argument("--company-vocab", choices=["all", "train_seen"], default="all")
    parser.add_argument("--company-min-freq", type=int, default=1)
    parser.add_argument("--company-topk", type=int, default=0)
    parser.add_argument(
        "--company-entity-resolution",
        choices=["none", "id_alias"],
        default="id_alias",
        help="canonicalize organization keys before company frequency filtering",
    )
    parser.add_argument(
        "--company-alias-scope",
        choices=["train", "all"],
        default="train",
        help="rows used to learn name/country aliases from external organization IDs",
    )
    parser.add_argument("--company-alias-min-count", type=int, default=1)
    parser.add_argument(
        "--company-name-fallback",
        choices=["country", "city"],
        default="country",
        help="fallback key for name-only rows that cannot be matched to an external ID",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = time.time()
    people_path, exp_path, parse_stats = load_or_write_csv(args)
    meta = build_dat_tgn_pickles(args, people_path, exp_path, parse_stats)
    elapsed = time.time() - start
    print("=" * 80)
    print("ORCID academic dataset built")
    print(f"out_dir: {args.out_dir}")
    print(f"elapsed_sec: {elapsed:.1f}")
    for key in [
        "user_cnt", "comp_cnt", "job_cnt", "valid_users", "train_users", "test_users",
        "quadruples_train", "train_seen_companies", "future_company_unique",
        "future_company_unseen", "train_seen_jobs", "future_job_unique",
        "future_job_unseen",
    ]:
        print(f"{key}: {meta.get(key)}")


if __name__ == "__main__":
    main()
