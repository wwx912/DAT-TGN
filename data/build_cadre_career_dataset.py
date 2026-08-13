#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a DAT_TGN-ready career trajectory dataset from NUAA cadre workbooks."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


warnings.filterwarnings("ignore", message="Workbook contains no default style")

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE_DIR = Path("data_sources/cadre_workbooks")
DEFAULT_RAW_OUT_DIR = Path("dataset/cadre_career_raw")
DEFAULT_DAT_TGN_OUT_DIR = Path("dataset/long_term_cadre")
SCHOOL = "南京航空航天大学"


COL_NAME = "姓名"
COL_STAFF_ID = "工作证号"
COL_WORK_ID = "工号"
COL_JOB_NO = "岗位编号"
COL_POSITION_NAME = "岗位名称"
COL_UNIT_NAME = "单位名称"
COL_UNIT = "单位"
COL_POSITION = "职务"
COL_UNIT_AND_POSITION = "所在单位及职务"
COL_WORK_EXPERIENCE = "工作经历"
COL_CAREER_EXPERIENCE = "任职经历"
COL_RESUME = "简历"
COL_INCUMBENT = "现任职干部"
COL_APPOINTMENT_DATE = "任职日期"
COL_CURRENT_START_DATE = "现任职务始任日期"
COL_POSITION_ATTR = "职务属性"
COL_LEVEL = "级别"
COL_ADMIN_LEVEL = "行政级别"


DATE_TOKEN = r"(?:19|20)\d{2}(?:[.\-/年]\s*\d{1,2})?(?:[.\-/月]\s*\d{1,2})?"
DATE_RANGE_RE = re.compile(
    rf"^\s*(?P<start>{DATE_TOKEN})\s*(?:--|-|－|—|–|至|到|~|～)\s*"
    rf"(?P<end>{DATE_TOKEN}|今|至今|现在|现任|present|current)?\s*(?P<body>.*)$",
    re.IGNORECASE,
)
YEAR_RE = re.compile(r"(19\d{2}|20\d{2})")
MONTH_RE = re.compile(r"(?:19|20)\d{2}[.\-/年]\s*(\d{1,2})")


ROLE_TERMS = [
    "党委常务副书记",
    "党总支副书记",
    "党委副书记",
    "党工委副书记",
    "党委副主任",
    "纪委副书记",
    "常务副院长",
    "常务副主任",
    "副处级纪检监察员",
    "正科级组织员",
    "副科级组织员",
    "正科级干部",
    "副科级干部",
    "党委书记",
    "党总支书记",
    "党支部书记",
    "党工委书记",
    "纪委书记",
    "党委常委",
    "副书记",
    "副部长",
    "副主任",
    "副处长",
    "副院长",
    "副科长",
    "副总经理",
    "部长",
    "主任",
    "处长",
    "院长",
    "科长",
    "书记",
    "校长助理",
    "组织员",
    "辅导员",
    "班主任",
    "秘书",
    "科员",
    "干事",
    "支教",
    "研究员",
    "副研究员",
    "助理研究员",
    "教授",
    "副教授",
    "讲师",
    "工程师",
    "高级工程师",
    "总经理",
    "演员",
]
ROLE_HINTS = tuple(ROLE_TERMS)
SKIP_HISTORY_HINTS = ("学习", "培训班", "研修", "访问学者", "毕业", "获", "学位")
PAREN_RE = re.compile(r"[（(][^（）()]*[）)]")
INTERVAL_PAREN_RE = re.compile(r"[（(]\s*(?:其间|期间|其中|含).*?[）)]")


@dataclass
class CareerEvent:
    person_key: str
    name: str
    title: str
    firm: str
    start_date: str
    end_date: str
    location: str
    raw_position: str
    source_file: str
    source_sheet: str
    source_type: str
    source_row: int


def clean_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).replace("\u3000", " ").replace("\xa0", " ").strip()
    text = re.sub(r"\s+", " ", text)
    if text.casefold() in {"nan", "none", "null", "-", "--"}:
        return ""
    return text


def compact_name(value: Any) -> str:
    return re.sub(r"\s+", "", clean_text(value))


def norm_key(value: Any) -> str:
    text = clean_text(value).casefold()
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE)


def get_value(row: pd.Series, *columns: str) -> str:
    for col in columns:
        if col in row:
            value = clean_text(row.get(col))
            if value:
                return value
    return ""


def find_file(source_dir: Path, required_tokens: Iterable[str]) -> Path | None:
    tokens = tuple(required_tokens)
    matches = [
        path for path in source_dir.glob("*.xlsx")
        if all(token in path.name for token in tokens)
    ]
    if not matches:
        return None
    matches.sort(key=lambda p: (len(p.name), p.name))
    return matches[0]


def normalize_date(value: Any, present: bool = False) -> str:
    text = clean_text(value)
    if not text:
        return "Present" if present else ""
    lowered = text.casefold()
    if any(word in lowered for word in ("present", "current")) or any(word in text for word in ("今", "至今", "现任")):
        return "Present"
    if isinstance(value, pd.Timestamp):
        return f"{value.year:04d}-{value.month:02d}"
    if re.fullmatch(r"\d+(?:\.0)?", text):
        number = float(text)
        if number > 20000:
            try:
                dt = pd.to_datetime(number, unit="D", origin="1899-12-30")
                return f"{dt.year:04d}-{dt.month:02d}"
            except Exception:
                pass
    year_match = YEAR_RE.search(text)
    if not year_match:
        return "Present" if present else ""
    year = int(year_match.group(1))
    month_match = MONTH_RE.search(text)
    month = int(month_match.group(1)) if month_match else 1
    month = max(1, min(month, 12))
    return f"{year:04d}-{month:02d}"


def normalize_history_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).replace("\u3000", " ").replace("\xa0", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("－", "-").replace("—", "-").replace("–", "-")
    text = text.replace("～", "-").replace("~", "-")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s+", "\n", text)
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(rf"(?<!^)\s+(?={DATE_TOKEN}\s*(?:--|-|至|到))", "\n", text)
    return text


def should_skip_history_body(body: str) -> bool:
    body = clean_text(body)
    if not body:
        return True
    if body.startswith(("（其间", "(其间", "其间", "期间")):
        return True
    if any(hint in body for hint in SKIP_HISTORY_HINTS) and not any(role in body for role in ROLE_HINTS):
        return True
    return False


def parse_history_entries(text: Any) -> list[tuple[str, str, str]]:
    text = normalize_history_text(text)
    if not text:
        return []
    entries: list[dict[str, str]] = []
    current: dict[str, str] | None = None
    for raw_line in text.split("\n"):
        line = clean_text(raw_line)
        if not line:
            continue
        match = DATE_RANGE_RE.match(line)
        if match:
            if current and not should_skip_history_body(current["body"]):
                entries.append(current)
            current = {
                "start": normalize_date(match.group("start")),
                "end": normalize_date(match.group("end"), present=True),
                "body": clean_text(match.group("body")),
            }
            continue
        if current and not line.startswith(("（其间", "(其间", "其间")):
            current["body"] = clean_text(f"{current['body']} {line}")
    if current and not should_skip_history_body(current["body"]):
        entries.append(current)

    parsed = []
    for item in entries:
        body = clean_text(INTERVAL_PAREN_RE.sub(" ", item["body"]))
        if should_skip_history_body(body):
            continue
        parsed.append((item["start"], item["end"] or "Present", body))
    return parsed


def split_unit_role(raw_position: Any, fallback_unit: Any = "") -> tuple[str, str]:
    text = clean_text(raw_position)
    fallback = clean_text(fallback_unit)
    if not text:
        return fallback or SCHOOL, "未知岗位"

    text = text.replace(SCHOOL, "")
    text = re.sub(r"^\s*原", "", text)
    rank_notes = [
        note for note in PAREN_RE.findall(text)
        if any(rank in note for rank in ("正科", "副科", "正处", "副处", "正局", "副局"))
    ]
    bare = clean_text(PAREN_RE.sub(" ", text))
    bare = bare.strip(" ，,、/;；")

    best: tuple[int, int, str] | None = None
    for role in ROLE_TERMS:
        for match in re.finditer(re.escape(role), bare):
            candidate = (match.start(), match.end(), role)
            if best is None or candidate[1] > best[1] or (candidate[1] == best[1] and len(role) > len(best[2])):
                best = candidate

    if best:
        start, end, role = best
        firm = bare[:start].strip(" ，,、/;；兼")
        title = bare[start:end].strip()
        if rank_notes and all(note.strip("（）()") not in title for note in rank_notes):
            title = f"{title}{rank_notes[-1]}"
        if not firm:
            firm = fallback or SCHOOL
        return firm, title

    if fallback:
        return fallback, bare
    return bare, "任职经历"


def add_event(
    events: list[CareerEvent],
    people: dict[str, str],
    name: Any,
    raw_position: Any,
    start_date: Any,
    end_date: Any,
    source_file: Path,
    source_sheet: str,
    source_type: str,
    source_row: int,
    fallback_unit: Any = "",
) -> None:
    display_name = compact_name(name)
    if not display_name:
        return
    start = normalize_date(start_date)
    if not start:
        return
    end = normalize_date(end_date, present=True)
    firm, title = split_unit_role(raw_position, fallback_unit=fallback_unit)
    if not firm or not title:
        return
    person_key = compact_name(display_name)
    people.setdefault(person_key, display_name)
    events.append(
        CareerEvent(
            person_key=person_key,
            name=display_name,
            title=title,
            firm=firm,
            start_date=start,
            end_date=end or "Present",
            location="南京",
            raw_position=clean_text(raw_position),
            source_file=source_file.name,
            source_sheet=source_sheet,
            source_type=source_type,
            source_row=int(source_row),
        )
    )


def read_excel(path: Path, header: int, sheet_name: int | str = 0) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.read_excel(path, sheet_name=sheet_name, header=header)


def collect_roster_events(
    path: Path,
    header: int,
    source_type: str,
    events: list[CareerEvent],
    people: dict[str, str],
    skip_existing_people: bool = False,
) -> None:
    df = read_excel(path, header=header)
    sheet = pd.ExcelFile(path).sheet_names[0]
    for idx, row in df.iterrows():
        name = get_value(row, COL_NAME)
        if not name:
            continue
        if skip_existing_people and compact_name(name) in people:
            continue
        history = get_value(row, COL_CAREER_EXPERIENCE, COL_WORK_EXPERIENCE, COL_RESUME)
        fallback_position = get_value(row, COL_UNIT_AND_POSITION, COL_POSITION)
        for start, end, body in parse_history_entries(history):
            add_event(events, people, name, body, start, end, path, sheet, source_type, idx + header + 2)
        current_start = get_value(row, "当前职务任职时间", "任现职时间", "现职务始任时间", "当前职务任职时间")
        if fallback_position and current_start:
            add_event(events, people, name, fallback_position, current_start, "Present", path, sheet, f"{source_type}_current", idx + header + 2)


def collect_chu_events(path: Path, events: list[CareerEvent], people: dict[str, str]) -> None:
    df = read_excel(path, header=1)
    sheet = pd.ExcelFile(path).sheet_names[0]
    for idx, row in df.iterrows():
        name = get_value(row, COL_NAME)
        if not name:
            continue
        history = get_value(row, COL_WORK_EXPERIENCE, COL_RESUME, COL_CAREER_EXPERIENCE)
        fallback_position = get_value(row, COL_UNIT_AND_POSITION)
        for start, end, body in parse_history_entries(history):
            add_event(events, people, name, body, start, end, path, sheet, "chu_current_history", idx + 3)
        current_start = get_value(row, "现职务始任时间", "任现职时间", "现职务任命时间")
        if fallback_position and current_start:
            add_event(events, people, name, fallback_position, current_start, "Present", path, sheet, "chu_current_position", idx + 3)


def collect_ke_events(path: Path, events: list[CareerEvent], people: dict[str, str]) -> None:
    df = read_excel(path, header=0)
    sheet = pd.ExcelFile(path).sheet_names[0]
    for idx, row in df.iterrows():
        name = get_value(row, COL_NAME)
        if not name:
            continue
        unit = get_value(row, COL_UNIT, "业务单位")
        current_position = get_value(row, COL_POSITION)
        history = get_value(row, COL_CAREER_EXPERIENCE)
        for start, end, body in parse_history_entries(history):
            add_event(events, people, name, body, start, end, path, sheet, "ke_current_history", idx + 2, fallback_unit=unit)
        current_start = get_value(row, "当前职务任职时间")
        if current_position and current_start:
            add_event(
                events,
                people,
                name,
                current_position,
                current_start,
                "Present",
                path,
                sheet,
                "ke_current_position",
                idx + 2,
                fallback_unit=unit,
            )


def split_names(value: Any) -> list[str]:
    text = clean_text(value)
    if not text:
        return []
    parts = re.split(r"[、,，;/；\s]+", text)
    return [compact_name(part) for part in parts if compact_name(part)]


def collect_position_events(path: Path, events: list[CareerEvent], people: dict[str, str]) -> None:
    df = read_excel(path, header=0)
    sheet = pd.ExcelFile(path).sheet_names[0]
    for idx, row in df.iterrows():
        names = split_names(get_value(row, COL_INCUMBENT))
        if not names:
            continue
        position = get_value(row, COL_POSITION_NAME, COL_POSITION_ATTR)
        unit = get_value(row, COL_UNIT_NAME)
        start = get_value(row, COL_APPOINTMENT_DATE, COL_CURRENT_START_DATE)
        if not position or not start:
            continue
        for name in names:
            add_event(
                events,
                people,
                name,
                position,
                start,
                "Present",
                path,
                sheet,
                "position_bank_current",
                idx + 2,
                fallback_unit=unit,
            )


def deduplicate_events(events: list[CareerEvent]) -> list[CareerEvent]:
    selected: dict[tuple[str, str, str, str], CareerEvent] = {}
    for event in events:
        key = (
            event.person_key,
            event.start_date,
            norm_key(event.firm),
            norm_key(event.title),
        )
        old = selected.get(key)
        if old is None or len(event.raw_position) > len(old.raw_position):
            selected[key] = event
    return sorted(selected.values(), key=lambda e: (e.person_key, e.start_date, e.firm, e.title, e.source_file))


def write_raw_outputs(events: list[CareerEvent], people: dict[str, str], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    person_keys = sorted({event.person_key for event in events})
    person2id = {key: idx + 1 for idx, key in enumerate(person_keys)}

    people_rows = [
        {
            "person_id": person2id[key],
            "name": people.get(key, key),
            "email": "",
            "phone": "",
            "linkedin": "",
        }
        for key in person_keys
    ]
    exp_rows = [
        {
            "person_id": person2id[event.person_key],
            "title": event.title,
            "firm": event.firm,
            "start_date": event.start_date,
            "end_date": event.end_date,
            "location": event.location,
        }
        for event in events
        if event.person_key in person2id
    ]
    audit_rows = [
        {
            "person_id": person2id[event.person_key],
            **asdict(event),
        }
        for event in events
        if event.person_key in person2id
    ]

    people_df = pd.DataFrame(people_rows)
    exp_df = pd.DataFrame(exp_rows)
    audit_df = pd.DataFrame(audit_rows)
    people_df.to_csv(out_dir / "01_people.csv", index=False, encoding="utf-8-sig")
    exp_df.to_csv(out_dir / "04_experience.csv", index=False, encoding="utf-8-sig")
    audit_df.to_csv(out_dir / "career_events_audit.csv", index=False, encoding="utf-8-sig")

    per_person = exp_df.groupby("person_id").size() if not exp_df.empty else pd.Series(dtype=int)
    summary = {
        "people": int(len(people_df)),
        "events": int(len(exp_df)),
        "people_with_at_least_2_events": int((per_person >= 2).sum()),
        "min_start_year": int(exp_df["start_date"].str[:4].astype(int).min()) if not exp_df.empty else None,
        "max_start_year": int(exp_df["start_date"].str[:4].astype(int).max()) if not exp_df.empty else None,
        "unique_firms": int(exp_df["firm"].nunique()) if not exp_df.empty else 0,
        "unique_titles": int(exp_df["title"].nunique()) if not exp_df.empty else 0,
    }
    with (out_dir / "source_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def run_preprocess(raw_out_dir: Path, dat_tgn_out_dir: Path, args: argparse.Namespace) -> None:
    env = os.environ.copy()
    env.update(
        {
            "DAT_TGN_DATA_DIR": str(raw_out_dir),
            "DAT_TGN_OUT_DIR": str(dat_tgn_out_dir),
            "DAT_TGN_JOB_GRANULARITY": "title",
            "DAT_TGN_TRAIN_SPLIT_YEAR": str(args.train_split_year),
            "DAT_TGN_YEAR_BASE": str(args.year_base),
            "DAT_TGN_MIN_YEAR": str(args.min_year),
            "DAT_TGN_MAX_YEAR": str(args.max_year),
            "DAT_TGN_MIN_CAREERS": str(args.min_careers),
            "DAT_TGN_MAX_CAREERS": str(args.max_careers),
        }
    )
    cmd = [sys.executable, str(SCRIPT_DIR / "preprocess_career_data.py")]
    subprocess.run(cmd, cwd=SCRIPT_DIR, env=env, check=True)


def build(args: argparse.Namespace) -> dict[str, Any]:
    source_dir = Path(args.source_dir)
    raw_out_dir = Path(args.raw_out_dir)
    dat_tgn_out_dir = Path(args.dat_tgn_out_dir)

    source_files = {
        "old_roster": find_file(source_dir, ("20251107", "干部名册")),
        "position_bank": find_file(source_dir, ("干部岗位库",)),
        "chu_current": find_file(source_dir, ("现任处级干部",)),
        "ke_current": find_file(source_dir, ("现任科级干部信息",)),
    }

    missing = [name for name, path in source_files.items() if path is None]
    if missing:
        raise FileNotFoundError(f"Missing expected workbook(s) in {source_dir}: {', '.join(missing)}")

    people: dict[str, str] = {}
    events: list[CareerEvent] = []

    collect_chu_events(source_files["chu_current"], events=events, people=people)
    collect_ke_events(source_files["ke_current"], events=events, people=people)
    collect_roster_events(
        source_files["old_roster"],
        header=0,
        source_type="old_roster_history",
        events=events,
        people=people,
        skip_existing_people=True,
    )
    collect_position_events(source_files["position_bank"], events=events, people=people)

    events = deduplicate_events(events)
    summary = write_raw_outputs(events, people, raw_out_dir)
    summary["source_files"] = {name: str(path) for name, path in source_files.items()}
    summary["raw_out_dir"] = str(raw_out_dir)
    summary["dat_tgn_out_dir"] = str(dat_tgn_out_dir)
    summary["train_split_year"] = int(args.train_split_year)
    summary["year_base"] = int(args.year_base)

    if not args.skip_preprocess:
        run_preprocess(raw_out_dir, dat_tgn_out_dir, args)
        meta_path = dat_tgn_out_dir / "preprocess_meta.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                summary["preprocess_meta"] = json.load(f)

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default=str(DEFAULT_SOURCE_DIR), help="Directory containing the cadre Excel workbooks.")
    parser.add_argument("--raw-out-dir", default=str(DEFAULT_RAW_OUT_DIR), help="Output directory for DAT_TGN raw CSV files.")
    parser.add_argument(
        "--processed-out-dir",
        "--dat_tgn-out-dir",
        dest="dat_tgn_out_dir",
        default=str(DEFAULT_DAT_TGN_OUT_DIR),
        help="Output directory for DAT-TGN pickle/npz files.",
    )
    parser.add_argument("--train-split-year", type=int, default=2024, help="Events after this year become test labels.")
    parser.add_argument("--year-base", type=int, default=1970)
    parser.add_argument("--min-year", type=int, default=1970)
    parser.add_argument("--max-year", type=int, default=2026)
    parser.add_argument("--min-careers", type=int, default=2)
    parser.add_argument("--max-careers", type=int, default=40)
    parser.add_argument("--skip-preprocess", action="store_true", help="Only write 01_people.csv and 04_experience.csv.")
    return parser.parse_args()


def main() -> None:
    summary = build(parse_args())
    compact = {
        "people": summary.get("people"),
        "events": summary.get("events"),
        "people_with_at_least_2_events": summary.get("people_with_at_least_2_events"),
        "unique_firms": summary.get("unique_firms"),
        "unique_titles": summary.get("unique_titles"),
        "raw_out_dir": summary.get("raw_out_dir"),
        "dat_tgn_out_dir": summary.get("dat_tgn_out_dir"),
    }
    if "preprocess_meta" in summary:
        meta = summary["preprocess_meta"]
        compact.update(
            {
                "valid_users": meta.get("valid_users"),
                "train_users": meta.get("train_users"),
                "test_users": meta.get("test_users"),
                "quadruples": meta.get("quadruples"),
                "job_cnt": meta.get("job_cnt"),
                "comp_cnt": meta.get("comp_cnt"),
                "time_cnt": meta.get("time_cnt"),
            }
        )
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
