"""Load parsed DGHS day-sheet records into Postgres.

`parse_dghs.py` reads the workbooks and returns dataclasses; this module owns
the table they land in and the upsert that puts them there. The split keeps
parsing testable without a database, which is what lets the parser's tests run
in CI.

The DDL lives here rather than in `init_db.sql` deliberately. Bug #1 in this
project was a `features.mart` definition in `init_db.sql` that drifted out of
step with the code building the table, and `init_db.sql` only runs on a fresh
data directory anyway, so a table added there never appears on an existing
volume. The module that writes a table defines it.

Quality handling follows one rule: **preserve what the source said and attach a
flag.** Nothing is clipped, rounded or dropped. The audit found 370 negative
cumulative discharges, 261 negative daily discharges, one negative occupancy
and 93 same-snapshot stock-identity failures. A negative inpatient census
cannot describe a physical ward, but silently zeroing it would destroy the
evidence that the source reported it, and those rows are themselves a finding
about reporting quality.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.db import get_db_conn  # noqa: E402
from src.ingestion.dghs_districts import DHAKA_CITY  # noqa: E402
from src.ingestion.parse_dghs import DistrictRecord, iter_workbook  # noqa: E402

log = logging.getLogger(__name__)

DATA_ROOT = REPO_ROOT / "new dataset" / "Dengue data"
WORKBOOKS = [
    DATA_ROOT / "2024" / "3. Daily Dengue Bangladesh 2024 (1).xlsx",
    DATA_ROOT / "2025" / "3. Daily Dengue Bangladesh 2025.xlsx",
]

# Cumulative (year-to-date) series. These may only rise within a year; a fall
# is the source correcting an earlier figure.
CUMULATIVE_FIELDS = (
    "cumulative_admissions",
    "deaths_cumulative",
    "discharged_cumulative",
)

METRIC_COLUMNS = (
    "gov_admissions",
    "private_admissions",
    "total_admissions",
    "cumulative_admissions",
    "deaths_cumulative",
    "discharged_cumulative",
    "currently_admitted",
    "discharged_24h",
)


# ---------------------------------------------------------------------------
# Schema
#
# Keyed on entity_name rather than district_id because Dhaka City is one of the
# 65 reporting entities but is NOT an admin-2 district -- it has no row in
# geo.districts and no geometry. district_id is a nullable foreign key that is
# populated for the 64 real districts and left NULL for the city, so the panel
# stays complete without inventing an identifier.
#
# report_date and as_of_date are both kept although they are equal throughout
# this corpus: the workbooks hold one snapshot per calendar day, so the same
# event date is never observed twice. The pair costs nothing and leaves room
# for a genuinely multi-vintage source later. Until such a source exists, do
# not describe this table as a vintage dataset.
# ---------------------------------------------------------------------------

DDL = """
CREATE TABLE IF NOT EXISTS disease.dghs_daily (
    entity_name            VARCHAR(64) NOT NULL,
    report_date            DATE        NOT NULL,
    as_of_date             DATE        NOT NULL,
    district_id            INTEGER     REFERENCES geo.districts(district_id),

    -- 24-hour flows
    gov_admissions         INTEGER,
    private_admissions     INTEGER,
    total_admissions       INTEGER,
    discharged_24h         INTEGER,

    -- Year-to-date stocks
    cumulative_admissions  INTEGER,
    deaths_cumulative      INTEGER,
    discharged_cumulative  INTEGER,

    -- Point-in-time stock
    currently_admitted     INTEGER,

    -- Provenance and quality
    facility_rows          SMALLINT    NOT NULL,
    quality_flags          TEXT[]      NOT NULL DEFAULT '{}',
    source_file            TEXT        NOT NULL,
    source_sheet           TEXT        NOT NULL,
    ingested_at            TIMESTAMP   NOT NULL DEFAULT NOW(),

    PRIMARY KEY (entity_name, report_date, as_of_date)
);

CREATE INDEX IF NOT EXISTS idx_dghs_daily_report_date
    ON disease.dghs_daily (report_date);
CREATE INDEX IF NOT EXISTS idx_dghs_daily_district_date
    ON disease.dghs_daily (district_id, report_date);
CREATE INDEX IF NOT EXISTS idx_dghs_daily_flagged
    ON disease.dghs_daily (entity_name, report_date)
    WHERE quality_flags <> '{}';
"""

UPSERT = """
INSERT INTO disease.dghs_daily (
    entity_name, report_date, as_of_date, district_id,
    gov_admissions, private_admissions, total_admissions, discharged_24h,
    cumulative_admissions, deaths_cumulative, discharged_cumulative,
    currently_admitted,
    facility_rows, quality_flags, source_file, source_sheet
) VALUES (
    %(entity_name)s, %(report_date)s, %(as_of_date)s, %(district_id)s,
    %(gov_admissions)s, %(private_admissions)s, %(total_admissions)s, %(discharged_24h)s,
    %(cumulative_admissions)s, %(deaths_cumulative)s, %(discharged_cumulative)s,
    %(currently_admitted)s,
    %(facility_rows)s, %(quality_flags)s, %(source_file)s, %(source_sheet)s
)
ON CONFLICT (entity_name, report_date, as_of_date) DO UPDATE SET
    district_id           = EXCLUDED.district_id,
    gov_admissions        = EXCLUDED.gov_admissions,
    private_admissions    = EXCLUDED.private_admissions,
    total_admissions      = EXCLUDED.total_admissions,
    discharged_24h        = EXCLUDED.discharged_24h,
    cumulative_admissions = EXCLUDED.cumulative_admissions,
    deaths_cumulative     = EXCLUDED.deaths_cumulative,
    discharged_cumulative = EXCLUDED.discharged_cumulative,
    currently_admitted    = EXCLUDED.currently_admitted,
    facility_rows         = EXCLUDED.facility_rows,
    quality_flags         = EXCLUDED.quality_flags,
    source_file           = EXCLUDED.source_file,
    source_sheet          = EXCLUDED.source_sheet,
    ingested_at           = NOW();
"""


# ---------------------------------------------------------------------------
# Quality flags — pure, so they unit-test without a database
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PriorStocks:
    """The previous snapshot's cumulative values for one entity, within one year."""

    cumulative_admissions: int | None = None
    deaths_cumulative: int | None = None
    discharged_cumulative: int | None = None


def derive_quality_flags(
    record: DistrictRecord,
    prior: PriorStocks | None = None,
) -> list[str]:
    """Return sorted quality flags for one district-day. Never mutates the record.

    Flags are observations about what the source reported, not corrections.
    A consumer decides whether to exclude a flagged row; this module does not
    decide for it.
    """
    flags: set[str] = set()

    for field in METRIC_COLUMNS:
        value = record.metric(field)
        if value is None:
            flags.add(f"null_{field}")
        elif value < 0:
            flags.add(f"negative_{field}")

    # Same-snapshot stock identity: everyone admitted so far is currently in,
    # discharged, or dead. It fails in 93 of 47,122 complete records, so it is
    # recorded rather than enforced -- the source's own arithmetic, preserved.
    occupancy = record.currently_admitted
    admissions = record.cumulative_admissions
    discharges = record.discharged_cumulative
    deaths = record.deaths_cumulative
    if (
        None not in (occupancy, admissions, discharges, deaths)
        and occupancy != admissions - discharges - deaths
    ):
        flags.add("stock_identity_mismatch")

    # A year-to-date total that falls means an earlier figure was revised.
    if prior is not None:
        for field in CUMULATIVE_FIELDS:
            current = record.metric(field)
            previous = getattr(prior, field)
            if current is not None and previous is not None and current < previous:
                flags.add(f"decreased_{field}")

    return sorted(flags)


def to_row(
    record: DistrictRecord,
    district_ids: dict[str, int],
    source_file: str,
    source_sheet: str,
    prior: PriorStocks | None = None,
) -> dict:
    """Build one upsert parameter dict from a parsed record."""
    return {
        "entity_name": record.district,
        # Equal throughout this corpus: one snapshot per calendar day.
        "report_date": record.as_of_date,
        "as_of_date": record.as_of_date,
        "district_id": district_ids.get(record.district),
        **{field: record.metric(field) for field in METRIC_COLUMNS},
        "facility_rows": record.facility_rows,
        "quality_flags": derive_quality_flags(record, prior),
        "source_file": source_file,
        "source_sheet": source_sheet,
    }


def stocks_of(record: DistrictRecord) -> PriorStocks:
    """Snapshot one record's cumulative values, for the next day's comparison."""
    return PriorStocks(
        cumulative_admissions=record.cumulative_admissions,
        deaths_cumulative=record.deaths_cumulative,
        discharged_cumulative=record.discharged_cumulative,
    )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def ensure_schema(conn) -> None:
    """Create the table and indexes if they do not exist."""
    with conn.cursor() as cur:
        cur.execute(DDL)
    conn.commit()
    log.info("Schema ready: disease.dghs_daily")


def fetch_district_ids(conn) -> dict[str, int]:
    """Map canonical district name -> district_id from geo.districts."""
    with conn.cursor() as cur:
        cur.execute("SELECT district_name, district_id FROM geo.districts;")
        mapping = dict(cur.fetchall())
    log.info("Resolved %d district ids from geo.districts", len(mapping))
    return mapping


def load_workbook_rows(
    path: Path,
    district_ids: dict[str, int],
) -> tuple[list[dict], dict[str, int]]:
    """Parse one workbook into upsert rows. Returns (rows, flag counts).

    Sheets arrive oldest-first from `iter_workbook`, so carrying the previous
    snapshot per entity gives the cumulative-decrease comparison for free.
    Prior stocks reset at a year boundary, since the cumulative columns are
    year-to-date and a January reset is not a revision.
    """
    rows: list[dict] = []
    flag_counts: dict[str, int] = {}
    prior_by_entity: dict[tuple[str, int], PriorStocks] = {}

    for parsed in iter_workbook(path):
        year = parsed.as_of_date.year
        for record in parsed.districts.values():
            key = (record.district, year)
            row = to_row(
                record,
                district_ids,
                source_file=parsed.source_file,
                source_sheet=parsed.sheet_name,
                prior=prior_by_entity.get(key),
            )
            prior_by_entity[key] = stocks_of(record)
            rows.append(row)
            for flag in row["quality_flags"]:
                flag_counts[flag] = flag_counts.get(flag, 0) + 1

    return rows, flag_counts


def load(workbooks: list[Path], dry_run: bool = False) -> int:
    """Parse and upsert every workbook. Returns the number of rows written."""
    missing = [p for p in workbooks if not p.exists()]
    if missing:
        for p in missing:
            log.error("Missing workbook: %s", p)
        log.error(
            "The source workbooks are gitignored. Copy the 'new dataset' folder "
            "in before loading."
        )
        return 0

    conn = None if dry_run else get_db_conn()
    try:
        if dry_run:
            # Without a database there is no geo.districts to resolve against,
            # so every district_id comes back NULL. Row shape and quality flags
            # are still exercised, which is what a dry run is for.
            district_ids: dict[str, int] = {}
        else:
            ensure_schema(conn)
            district_ids = fetch_district_ids(conn)

        total = 0
        all_flags: dict[str, int] = {}
        for path in workbooks:
            log.info("Parsing %s ...", path.name)
            rows, flag_counts = load_workbook_rows(path, district_ids)
            for flag, n in flag_counts.items():
                all_flags[flag] = all_flags.get(flag, 0) + n

            # Dhaka City legitimately has no district_id. Anything else without
            # one means a name reached the loader that geo.districts does not
            # know, which would silently drop that entity from every spatial
            # join downstream.
            if not dry_run:
                unresolved = {
                    r["entity_name"] for r in rows
                    if r["district_id"] is None and r["entity_name"] != DHAKA_CITY
                }
                if unresolved:
                    raise RuntimeError(
                        f"{path.name}: no district_id for {sorted(unresolved)}. "
                        "geo.districts may not be populated — run ingest_boundaries.py."
                    )

            if dry_run:
                log.info("  %s: %d rows (dry run, nothing written)", path.name, len(rows))
            else:
                with conn.cursor() as cur:
                    cur.executemany(UPSERT, rows)
                conn.commit()
                log.info("  %s: %d rows upserted", path.name, len(rows))
            total += len(rows)

        log.info("-" * 60)
        log.info("Rows processed: %d", total)
        if all_flags:
            log.info("Quality flags raised (rows preserved, nothing clipped):")
            for flag, n in sorted(all_flags.items(), key=lambda kv: -kv[1]):
                log.info("  %-36s %6d", flag, n)
        else:
            log.info("No quality flags raised.")
        return total
    finally:
        if conn is not None:
            conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="parse and build rows without touching the database",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    for stream in (sys.stdout, sys.stderr):
        # A redirected stream may not be reconfigurable; the load still runs.
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")

    started = dt.datetime.now()
    total = load(WORKBOOKS, dry_run=args.dry_run)
    log.info("Done in %s", dt.datetime.now() - started)
    return 0 if total else 1


if __name__ == "__main__":
    raise SystemExit(main())
