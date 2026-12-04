"""Parse the DGHS "Daily Dengue Bangladesh" workbooks into district-day records.

One workbook per year, one worksheet per calendar day (360 sheets for 2024,
365 for 2025), each sheet a dated snapshot of national dengue surveillance
broken down to district level.

This module is deliberately pure: it reads workbooks and returns dataclasses.
No database, no network. That keeps it unit-testable in CI, which runs without
the Docker stack and without these workbooks (they are gitignored binaries).

Four properties of the real sheets drive the design. Each was confirmed by
scanning all 725 sheets, and each is a silent-data-loss trap if ignored.

1. Rows are facility-level, not district-level.
   A district gets one "district general" row plus an extra row per named
   medical college hospital. Summing every row double-counts; reading one row
   per district drops the hospitals. We aggregate facility rows by district.

2. District subtotal rows exist on only 434 of 725 sheets (60%).
   `<district> জেলার মোটঃ` rows are absent from most of 2024. They cannot be
   the source of truth, so they are parsed separately and used only as a
   cross-check where present.

3. Column count changes mid-corpus: 296 sheets have 19 columns, 429 have 21.
   The three extra columns are 24-hour death counts, added partway through
   2024. Header text also drifts (`সর্বমোট` vs `সর্বমোট ভর্তি`). Columns are
   therefore resolved by normalised header match per sheet, never hard-coded.

4. Free-text annotation rows record backfills in prose.
   e.g. "গত ২০/০৯/২০২৫ ইং তারিখের ৩টা মৃত্যু আজ রিপোর্টর সাথে সংযুক্ত করা হয়েছে"
   ("3 deaths dated 20/09/2025 have been added to today's report"). These are
   the source's own account of revisions to earlier dates, so they are captured
   verbatim rather than skipped as noise.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from src.ingestion.dghs_districts import DHAKA_CITY, normalize_bangla, resolve_district

BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

# Sheets are named DD.MM.YYYY.
SHEET_DATE_RE = re.compile(r"^\s*(\d{2})\.(\d{2})\.(\d{4})\s*$")

# Header rows. Row 5 carries the merged top tier, row 6 the sub-headers for the
# admission/outcome block.
HEADER_TOP_ROW = 5
HEADER_SUB_ROW = 6
FIRST_DATA_ROW = 7

# Aggregate-row markers. `বিভাগের সর্বমোট` and `বিভাগের মোট` are both used for
# division totals; both must be excluded from district aggregation.
DIVISION_TOTAL_MARKERS = ("বিভাগের সর্বমোট", "বিভাগের মোট")
NATIONAL_TOTAL_MARKER = "সারাদেশের সর্বমোট"
DISTRICT_SUBTOTAL_MARKER = "জেলার মোট"
DHAKA_CITY_MARKER = "ঢাকা মহানগর"

# Sub-header text (row 6) -> field name, matched as a normalised substring so
# `সর্বমোট` and `সর্বমোট ভর্তি` both resolve.
SUB_HEADER_FIELDS = (
    ("সরকারী", "gov_admissions"),
    ("বেসরকারী", "private_admissions"),
    ("মোট", "total_admissions"),
    ("সর্বমোট", "cumulative_admissions"),
    ("মৃত্যু", "deaths_cumulative"),
    ("ছাড়পত্র", "discharged_cumulative"),
)

# Top-tier text (row 5) -> field name, for the two columns that have no row-6
# sub-header of their own.
TOP_HEADER_FIELDS = (
    ("বর্তমানে ভর্তি", "currently_admitted"),
    ("২৪ ঘন্টায় ছাড়পত্র", "discharged_24h"),
)

METRIC_FIELDS = tuple(name for _, name in SUB_HEADER_FIELDS) + tuple(
    name for _, name in TOP_HEADER_FIELDS
)


class ParseError(Exception):
    """A sheet did not match the expected DGHS layout."""


class RowKind(Enum):
    FACILITY = "facility"
    DHAKA_CITY = "dhaka_city"
    DISTRICT_SUBTOTAL = "district_subtotal"
    DIVISION_TOTAL = "division_total"
    NATIONAL_TOTAL = "national_total"
    ANNOTATION = "annotation"
    BLANK = "blank"


@dataclass(frozen=True)
class ColumnLayout:
    """Zero-based column indices for one sheet, resolved from its headers."""

    district: int
    serial: int
    division: int
    facility: int
    metrics: dict[str, int]

    def value(self, row: tuple, field_name: str) -> int | None:
        idx = self.metrics.get(field_name)
        if idx is None or idx >= len(row):
            return None
        return parse_count(row[idx])


@dataclass
class DistrictRecord:
    """One district on one snapshot date, aggregated across its facilities."""

    district: str
    as_of_date: dt.date
    facility_rows: int
    gov_admissions: int | None = None
    private_admissions: int | None = None
    total_admissions: int | None = None
    cumulative_admissions: int | None = None
    deaths_cumulative: int | None = None
    discharged_cumulative: int | None = None
    currently_admitted: int | None = None
    discharged_24h: int | None = None

    def metric(self, name: str) -> int | None:
        return getattr(self, name)


@dataclass
class SheetParse:
    """Everything recovered from a single day-sheet."""

    as_of_date: dt.date
    sheet_name: str
    source_file: str
    column_count: int
    districts: dict[str, DistrictRecord] = field(default_factory=dict)
    subtotals: dict[str, dict[str, int | None]] = field(default_factory=dict)
    national_total: dict[str, int | None] | None = None
    annotations: list[str] = field(default_factory=list)


def parse_count(value: object) -> int | None:
    """Parse a count cell. Blank -> None; Bangla or ASCII digits -> int.

    Blank deliberately becomes None rather than 0. The 24-hour death columns
    are absent from early-2024 sheets, and a missing column is not a zero
    death count - collapsing the two would invent data.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ParseError(f"boolean in a count cell: {value!r}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != int(value):
            raise ParseError(f"non-integer count: {value!r}")
        return int(value)

    text = normalize_bangla(value).translate(BANGLA_DIGITS)
    text = text.replace(",", "")
    if not text or text in {"-", "_"}:
        return None
    if re.fullmatch(r"\d+", text):
        return int(text)
    raise ParseError(f"unparseable count cell: {value!r}")


def parse_sheet_date(sheet_name: str) -> dt.date | None:
    """Parse a DD.MM.YYYY sheet name. Returns None if it is not a date sheet."""
    match = SHEET_DATE_RE.match(sheet_name)
    if not match:
        return None
    day, month, year = (int(g) for g in match.groups())
    try:
        return dt.date(year, month, day)
    except ValueError:
        return None


def resolve_columns(top_row: tuple, sub_row: tuple) -> ColumnLayout:
    """Resolve metric columns from a sheet's two header rows.

    Matched by normalised substring rather than position, so the 19- vs
    21-column layouts and the `সর্বমোট`/`সর্বমোট ভর্তি` drift both resolve.
    """
    metrics: dict[str, int] = {}

    for idx, cell in enumerate(sub_row):
        text = normalize_bangla(cell)
        if not text:
            continue
        for marker, name in SUB_HEADER_FIELDS:
            # `মোট` is a substring of `সর্বমোট`, so an exact-prefix check keeps
            # the total-admissions column from swallowing the cumulative one.
            matched = text == marker if marker == "মোট" else marker in text
            if matched and name not in metrics:
                metrics[name] = idx

    for idx, cell in enumerate(top_row):
        text = normalize_bangla(cell)
        if not text:
            continue
        for marker, name in TOP_HEADER_FIELDS:
            if marker in text and name not in metrics:
                metrics[name] = idx

    missing = [name for _, name in SUB_HEADER_FIELDS if name not in metrics]
    if missing:
        raise ParseError(f"could not resolve header columns: {missing}")

    return ColumnLayout(division=0, serial=1, district=2, facility=3, metrics=metrics)


def classify_row(row: tuple, layout: ColumnLayout) -> RowKind:
    """Decide what a data row is, so aggregates never reach district totals."""
    division = normalize_bangla(row[layout.division] if row else None)
    serial = normalize_bangla(row[layout.serial] if len(row) > layout.serial else None)
    district = normalize_bangla(row[layout.district] if len(row) > layout.district else None)

    if NATIONAL_TOTAL_MARKER in division or NATIONAL_TOTAL_MARKER in serial:
        return RowKind.NATIONAL_TOTAL
    if any(m in serial for m in DIVISION_TOTAL_MARKERS) or any(
        m in division for m in DIVISION_TOTAL_MARKERS
    ):
        return RowKind.DIVISION_TOTAL
    if DISTRICT_SUBTOTAL_MARKER in serial:
        return RowKind.DISTRICT_SUBTOTAL
    if DHAKA_CITY_MARKER in division and not district:
        return RowKind.DHAKA_CITY
    if district:
        return RowKind.FACILITY
    # A non-numeric serial with no district is prose: the backfill notes.
    if serial and not serial.isdigit():
        return RowKind.ANNOTATION
    return RowKind.BLANK


def _subtotal_district(serial: str) -> str:
    """Extract the district name from a `<district> জেলার মোটঃ` label."""
    return normalize_bangla(serial.split(DISTRICT_SUBTOTAL_MARKER)[0])


def _accumulate(record: DistrictRecord, row: tuple, layout: ColumnLayout) -> None:
    """Add one facility row's metrics into its district record."""
    record.facility_rows += 1
    for name in METRIC_FIELDS:
        value = layout.value(row, name)
        if value is None:
            continue
        current = getattr(record, name)
        setattr(record, name, value if current is None else current + value)


def parse_sheet(worksheet, source_file: str) -> SheetParse:
    """Parse one day-sheet into district records plus validation material."""
    as_of_date = parse_sheet_date(worksheet.title)
    if as_of_date is None:
        raise ParseError(f"sheet {worksheet.title!r} is not a DD.MM.YYYY date sheet")

    rows = list(worksheet.iter_rows(values_only=True))
    if len(rows) < FIRST_DATA_ROW:
        raise ParseError(f"sheet {worksheet.title!r} has only {len(rows)} rows")

    layout = resolve_columns(rows[HEADER_TOP_ROW - 1], rows[HEADER_SUB_ROW - 1])
    parsed = SheetParse(
        as_of_date=as_of_date,
        sheet_name=worksheet.title,
        source_file=source_file,
        column_count=worksheet.max_column,
    )

    for row in rows[FIRST_DATA_ROW - 1 :]:
        kind = classify_row(row, layout)

        if kind is RowKind.BLANK:
            continue

        if kind is RowKind.ANNOTATION:
            parsed.annotations.append(normalize_bangla(row[layout.serial]))
            continue

        if kind is RowKind.NATIONAL_TOTAL:
            parsed.national_total = {
                name: layout.value(row, name) for name in METRIC_FIELDS
            }
            continue

        if kind is RowKind.DIVISION_TOTAL:
            continue

        if kind is RowKind.DISTRICT_SUBTOTAL:
            label = _subtotal_district(normalize_bangla(row[layout.serial]))
            try:
                name = resolve_district(label)
            except KeyError:
                # Subtotals are a cross-check, not data. An unrecognised label
                # costs us one check; it must not abort the extraction.
                continue
            parsed.subtotals[name] = {
                field_name: layout.value(row, field_name) for field_name in METRIC_FIELDS
            }
            continue

        district = DHAKA_CITY if kind is RowKind.DHAKA_CITY else resolve_district(row[layout.district])
        record = parsed.districts.get(district)
        if record is None:
            record = DistrictRecord(district=district, as_of_date=as_of_date, facility_rows=0)
            parsed.districts[district] = record
        _accumulate(record, row, layout)

    return parsed


def iter_workbook(path: Path) -> Iterator[SheetParse]:
    """Yield a SheetParse for every date sheet in a workbook, oldest first.

    Sheets are stored newest-first in the source files; they are re-sorted here
    so that cross-sheet comparisons (cumulative differencing) read forward in
    time without every caller having to remember to sort.
    """
    # Imported here, not at module scope, so that the pure parsing logic in
    # this module (parse_count, classify_row, resolve_columns, DistrictRecord)
    # imports and unit-tests anywhere -- including the airflow container and
    # CI, where openpyxl is not installed. Reading an actual workbook is the
    # only thing that needs it, and that is this function.
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        dated = [
            (parse_sheet_date(name), name)
            for name in workbook.sheetnames
            if parse_sheet_date(name) is not None
        ]
        for _, name in sorted(dated):
            yield parse_sheet(workbook[name], source_file=path.name)
    finally:
        workbook.close()
