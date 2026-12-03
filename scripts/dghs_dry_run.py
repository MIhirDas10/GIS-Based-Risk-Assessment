"""Validate the DGHS extractor against the raw workbooks. Writes nothing to the database.

This is the checkpoint before any load. It parses all 725 day-sheets and
reconciles them four ways:

  1. Facility rows summed per district vs the sheet's own
     `<district> জেলার মোটঃ` subtotal rows, where those exist (434 of 725).
  2. All districts summed vs the sheet's `সারাদেশের সর্বমোট` national row.
     This runs on every sheet and is the strongest check available.
  3. Dhaka City annual totals vs the published figures recorded in
     PROJECT_CONTEXT.md section 5.5 (2024: 40,765; 2025: 31,654).
  4. Coverage: every district present on every sheet, no gaps.

It also surfaces the revision signal: where a district's cumulative admissions
jump by more than the 24-hour figure reported on the same sheet, the surplus
was backfilled into earlier dates.

Usage:
    python scripts/dghs_dry_run.py
    python scripts/dghs_dry_run.py --limit 30        # quick pass
    python scripts/dghs_dry_run.py --out report.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingestion.dghs_districts import CANONICAL_DISTRICTS, DHAKA_CITY  # noqa: E402
from src.ingestion.parse_dghs import ParseError, iter_workbook  # noqa: E402

DATA_ROOT = REPO_ROOT / "new dataset" / "Dengue data"
WORKBOOKS = [
    DATA_ROOT / "2024" / "3. Daily Dengue Bangladesh 2024 (1).xlsx",
    DATA_ROOT / "2025" / "3. Daily Dengue Bangladesh 2025.xlsx",
]

# PROJECT_CONTEXT.md section 5.5. These are Dhaka *city* totals and already
# reconcile against published national figures, which is why they are the
# external anchor for this extraction.
EXPECTED_DHAKA_CITY_YTD = {2024: 40_765, 2025: 31_654}

# Metrics that are a 24-hour flow (summable across days) rather than a
# cumulative or point-in-time stock.
FLOW_FIELDS = ("gov_admissions", "private_admissions", "total_admissions")

# Cumulative (year-to-date) series. These can only ever rise; a fall is a
# retro-correction by the source.
CUMULATIVE_FIELDS = ("cumulative_admissions", "deaths_cumulative", "discharged_cumulative")


def _fmt(value: int | None) -> str:
    return "null" if value is None else f"{value:,}"


def _use_utf8_stdout() -> None:
    """Make stdout survive Bangla output.

    The Windows console defaults to cp1252, which cannot encode Bangla (or an
    em dash). The annotation rows this script surfaces are Bangla prose, so
    without this the run dies at the final summary after all the work is done.
    """
    for stream in (sys.stdout, sys.stderr):
        # A redirected or wrapped stream may not be reconfigurable; the report
        # is still worth printing in that case.
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="only parse the first N sheets per workbook")
    parser.add_argument("--out", type=Path, help="write the full JSON report here")
    parser.add_argument("--max-show", type=int, default=12, help="mismatches to print per check")
    args = parser.parse_args()
    _use_utf8_stdout()

    sheets = 0
    parse_errors: list[dict] = []
    subtotal_mismatches: list[dict] = []
    national_mismatches: list[dict] = []
    coverage_gaps: list[dict] = []
    annotations: list[dict] = []
    backfills: list[dict] = []
    non_monotonic: list[dict] = []
    null_vs_zero: list[dict] = []

    subtotal_checks = 0
    national_checks = 0
    column_counts: dict[int, int] = defaultdict(int)
    records_by_year: dict[int, int] = defaultdict(int)
    city_ytd: dict[int, int] = {}
    flow_totals: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    prev_cumulative: dict[str, int] = {}
    prev_admissions: dict[str, int] = {}

    expected_entities = set(CANONICAL_DISTRICTS) | {DHAKA_CITY}

    for workbook in WORKBOOKS:
        if not workbook.exists():
            print(f"MISSING WORKBOOK: {workbook}", file=sys.stderr)
            print(
                "  The source workbooks are gitignored. Copy the 'new dataset' "
                "folder in before running.",
                file=sys.stderr,
            )
            return 2

        print(f"Parsing {workbook.name} ...", flush=True)
        seen_here = 0
        for parsed in iter_workbook(workbook):
            if args.limit and seen_here >= args.limit:
                break
            seen_here += 1
            sheets += 1
            year = parsed.as_of_date.year
            column_counts[parsed.column_count] += 1
            records_by_year[year] += len(parsed.districts)

            try:
                # 1. facility sums vs the sheet's own district subtotals
                for district, subtotal in parsed.subtotals.items():
                    record = parsed.districts.get(district)
                    if record is None:
                        coverage_gaps.append(
                            {
                                "date": parsed.as_of_date.isoformat(),
                                "issue": "subtotal without facility rows",
                                "district": district,
                            }
                        )
                        continue
                    for field_name, expected in subtotal.items():
                        if expected is None:
                            continue
                        subtotal_checks += 1
                        actual = record.metric(field_name)
                        if actual is None:
                            # Every facility row for this district left the cell
                            # blank. The sheet's own subtotal is the authority on
                            # what that means; tracked separately from a real
                            # arithmetic disagreement.
                            null_vs_zero.append(
                                {
                                    "date": parsed.as_of_date.isoformat(),
                                    "district": district,
                                    "field": field_name,
                                    "sheet_subtotal": expected,
                                }
                            )
                        elif actual != expected:
                            subtotal_mismatches.append(
                                {
                                    "date": parsed.as_of_date.isoformat(),
                                    "district": district,
                                    "field": field_name,
                                    "sheet_subtotal": expected,
                                    "summed_facilities": actual,
                                }
                            )

                # 2. all districts vs the sheet's national total row
                if parsed.national_total is not None:
                    for field_name, expected in parsed.national_total.items():
                        if expected is None:
                            continue
                        national_checks += 1
                        actual = sum(
                            value
                            for record in parsed.districts.values()
                            if (value := record.metric(field_name)) is not None
                        )
                        if actual != expected:
                            national_mismatches.append(
                                {
                                    "date": parsed.as_of_date.isoformat(),
                                    "field": field_name,
                                    "sheet_national": expected,
                                    "summed_districts": actual,
                                }
                            )

                # 3. coverage
                missing = expected_entities - set(parsed.districts)
                unexpected = set(parsed.districts) - expected_entities
                if missing or unexpected:
                    coverage_gaps.append(
                        {
                            "date": parsed.as_of_date.isoformat(),
                            "missing": sorted(missing),
                            "unexpected": sorted(unexpected),
                        }
                    )

                # 4. annotations - the source's own account of revisions
                for note in parsed.annotations:
                    annotations.append({"date": parsed.as_of_date.isoformat(), "note": note})

                # 5. revision signal, and running totals for the external anchor
                for district, record in parsed.districts.items():
                    for name in FLOW_FIELDS:
                        value = record.metric(name)
                        if value is not None:
                            flow_totals[year][name] += value

                    if district == DHAKA_CITY and record.cumulative_admissions is not None:
                        city_ytd[year] = record.cumulative_admissions

                    # A cumulative series can only ever rise. Where one falls,
                    # the source has retro-corrected an earlier figure - the
                    # single most direct evidence of a revision there is.
                    for name in CUMULATIVE_FIELDS:
                        cumulative = record.metric(name)
                        if cumulative is None:
                            continue
                        key = f"{year}:{district}:{name}"
                        previous = prev_cumulative.get(key)
                        prev_cumulative[key] = cumulative
                        if previous is None:
                            continue
                        delta = cumulative - previous
                        if delta < 0:
                            non_monotonic.append(
                                {
                                    "date": parsed.as_of_date.isoformat(),
                                    "district": district,
                                    "field": name,
                                    "previous": previous,
                                    "current": cumulative,
                                    "delta": delta,
                                }
                            )

                    # Admissions carry a same-sheet 24-hour figure, so the
                    # cumulative jump can be checked against it directly.
                    cumulative = record.cumulative_admissions
                    reported = record.total_admissions
                    previous = prev_admissions.get(f"{year}:{district}")
                    if cumulative is not None:
                        prev_admissions[f"{year}:{district}"] = cumulative
                    if cumulative is None or reported is None or previous is None:
                        continue
                    implied = cumulative - previous
                    if implied != reported:
                        backfills.append(
                            {
                                "date": parsed.as_of_date.isoformat(),
                                "district": district,
                                "implied_from_cumulative": implied,
                                "reported_24h": reported,
                                "backfill": implied - reported,
                            }
                        )

            except (ParseError, KeyError) as exc:
                parse_errors.append(
                    {
                        "date": parsed.as_of_date.isoformat(),
                        "sheet": parsed.sheet_name,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    # ---------------------------------------------------------------- report
    print()
    print("=" * 68)
    print("DGHS EXTRACTION DRY RUN")
    print("=" * 68)
    print(f"sheets parsed          {sheets}")
    print(f"column layouts         {dict(sorted(column_counts.items()))}")
    print(f"district-day records   {sum(records_by_year.values()):,}  {dict(records_by_year)}")
    print(f"parse errors           {len(parse_errors)}")
    print()

    print(f"[1] district subtotals   {subtotal_checks:,} checks, {len(subtotal_mismatches)} mismatches")
    for item in subtotal_mismatches[: args.max_show]:
        print(
            f"      {item['date']} {item['district']:<16} {item['field']:<22}"
            f" sheet={_fmt(item['sheet_subtotal'])} summed={_fmt(item['summed_facilities'])}"
        )
    if len(subtotal_mismatches) > args.max_show:
        print(f"      ... {len(subtotal_mismatches) - args.max_show} more")

    print(f"[2] national totals      {national_checks:,} checks, {len(national_mismatches)} mismatches")
    for item in national_mismatches[: args.max_show]:
        print(
            f"      {item['date']} {item['field']:<22}"
            f" sheet={_fmt(item['sheet_national'])} summed={_fmt(item['summed_districts'])}"
        )
    if len(national_mismatches) > args.max_show:
        print(f"      ... {len(national_mismatches) - args.max_show} more")

    print(f"[1b] null-vs-zero cells  {len(null_vs_zero)} (all facility cells blank where the sheet subtotal states a value)")
    for item in null_vs_zero[: args.max_show]:
        print(f"      {item['date']} {item['district']:<16} {item['field']:<22} sheet={_fmt(item['sheet_subtotal'])}")
    print(f"[3] coverage gaps        {len(coverage_gaps)}")
    for item in coverage_gaps[: args.max_show]:
        print(f"      {item}")
    if len(coverage_gaps) > args.max_show:
        print(f"      ... {len(coverage_gaps) - args.max_show} more")

    print()
    print("[4] external anchor - Dhaka City year-end cumulative vs PROJECT_CONTEXT 5.5")
    anchor_ok = True
    for year, expected in EXPECTED_DHAKA_CITY_YTD.items():
        actual = city_ytd.get(year)
        if actual is None:
            print(f"      {year}  expected {expected:,}  got — (not parsed)")
            continue
        delta = actual - expected
        flag = "OK" if delta == 0 else f"OFF BY {delta:+,}"
        anchor_ok &= delta == 0
        print(f"      {year}  expected {expected:,}  got {actual:,}   {flag}")

    print()
    print("[5] revision signal")
    print(f"      backfill events (cumulative jump != reported 24h): {len(backfills):,}")
    if backfills:
        largest = sorted(backfills, key=lambda b: abs(b["backfill"]), reverse=True)[:5]
        for item in largest:
            print(
                f"      {item['date']} {item['district']:<16}"
                f" implied={item['implied_from_cumulative']:>6}"
                f" reported={item['reported_24h']:>6}"
                f" backfill={item['backfill']:+,}"
            )
    print(f"      non-monotonic cumulative series (a YTD total that fell): {len(non_monotonic)}")
    for item in sorted(non_monotonic, key=lambda n: n["delta"])[:8]:
        print(
            f"      {item['date']} {item['district']:<16} {item['field']:<22}"
            f" {item['previous']:>7} -> {item['current']:>7}  ({item['delta']:+,})"
        )
    print(f"      source annotations captured: {len(annotations)}")
    for item in annotations[:5]:
        print(f"      {item['date']}  {item['note'][:90]}")

    print()
    clean = not (parse_errors or national_mismatches or coverage_gaps or subtotal_mismatches)
    verdict = "CLEAN" if clean and anchor_ok else "NEEDS REVIEW"
    print(f"VERDICT: {verdict}")
    print("=" * 68)

    if args.out:
        args.out.write_text(
            json.dumps(
                {
                    "sheets": sheets,
                    "column_counts": dict(column_counts),
                    "records_by_year": dict(records_by_year),
                    "parse_errors": parse_errors,
                    "subtotal_checks": subtotal_checks,
                    "subtotal_mismatches": subtotal_mismatches,
                    "national_checks": national_checks,
                    "national_mismatches": national_mismatches,
                    "coverage_gaps": coverage_gaps,
                    "dhaka_city_ytd": city_ytd,
                    "flow_totals": {y: dict(v) for y, v in flow_totals.items()},
                    "backfills": backfills,
                    "non_monotonic": non_monotonic,
                    "null_vs_zero": null_vs_zero,
                    "annotations": annotations,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"full report -> {args.out}")

    return 0 if clean and anchor_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
