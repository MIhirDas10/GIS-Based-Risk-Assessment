"""Bangla -> canonical district-name mapping for the DGHS daily workbooks.

The DGHS day-sheets name districts in Bangla; `geo.districts.district_name` is
populated from the HDX admin-2 shapefile, which names them in English. This
module is the bridge.

Every key here was produced by enumerating the `জেলা` column across all 725
day-sheets in the 2024 and 2025 workbooks, not by transliterating a list from
memory. The scan found exactly 65 distinct strings covering 64 districts: the
single duplicate is Munshiganj, spelled `মুন্সিগিঞ্জ` in 2024 (399 sheets) and
`মুন্সিগঞ্জ` in 2025 (326 sheets). 399 + 326 = 725, so between them the two
spellings account for every sheet and no third variant exists.

That duplicate is the reason this module exists as an explicit table rather
than a transliteration function. An unhandled variant does not raise - it
quietly becomes a 65th district with a year of data in it, and the 64 real
districts each silently lose a year.
"""

from __future__ import annotations

import re
import unicodedata

# Sentinel for `ঢাকা মহানগর` (Dhaka City Corporation). It leads every sheet as
# its own row and is NOT an admin-2 district: the Dhaka district row below it
# is explicitly labelled `(ঢাকা মহানগর ব্যাতিত)` - "excluding Dhaka city". It
# has no shapefile geometry, so it gets a sentinel rather than a district_id,
# and the loader stores it as a separate entity. Roughly a third of national
# cases sit here; folding it into Dhaka district would destroy that signal.
DHAKA_CITY = "Dhaka City"

# Bangla district name -> `geo.districts.district_name` (HDX admin-2 English).
DISTRICT_NAME_MAP: dict[str, str] = {
    "ঢাকা": "Dhaka",
    "ফরিদপুর": "Faridpur",
    "গাজীপুর": "Gazipur",
    "গোপালগঞ্জ": "Gopalganj",
    "কিশোরগঞ্জ": "Kishoreganj",
    "মাদারীপুর": "Madaripur",
    "মানিকগঞ্জ": "Manikganj",
    # Munshiganj: 2024 workbook misspells it with an extra ি (see module docstring).
    "মুন্সিগিঞ্জ": "Munshiganj",
    "মুন্সিগঞ্জ": "Munshiganj",
    "নারায়ণগঞ্জ": "Narayanganj",
    "নরসিংদী": "Narsingdi",
    "রাজবাড়ী": "Rajbari",
    "শরীয়তপুর": "Shariatpur",
    "টাঙ্গাইল": "Tangail",
    "জামালপুর": "Jamalpur",
    "ময়মনসিংহ": "Mymensingh",
    "নেত্রকোনা": "Netrakona",
    "শেরপুর": "Sherpur",
    "বান্দরবান": "Bandarban",
    "ব্রাহ্মনবাড়িয়া": "Brahmanbaria",
    "চাঁদপুর": "Chandpur",
    "চট্টগ্রাম": "Chattogram",
    "কুমিল্লা": "Cumilla",
    "কক্সবাজার": "Cox's Bazar",
    "ফেনী": "Feni",
    "খাগড়াছড়ি": "Khagrachhari",
    "লক্ষীপুর": "Lakshmipur",
    "নোয়াখালী": "Noakhali",
    "রাঙ্গামাটি": "Rangamati",
    "বাগেরহাট": "Bagerhat",
    "চুয়াডাঙ্গা": "Chuadanga",
    "যশোর": "Jashore",
    "ঝিনাইদহ": "Jhenaidah",
    "খুলনা": "Khulna",
    "কুষ্টিয়া": "Kushtia",
    "মাগুরা": "Magura",
    "মেহেরপুর": "Meherpur",
    "নড়াইল": "Narail",
    "সাতক্ষীরা": "Satkhira",
    "বগুড়া": "Bogura",
    "চাপাইনবাবগঞ্জ": "Chapainababganj",
    "জয়পুরহাট": "Joypurhat",
    "নওগাঁ": "Naogaon",
    "নাটোর": "Natore",
    "পাবনা": "Pabna",
    "রাজশাহী": "Rajshahi",
    "সিরাজগঞ্জ": "Sirajganj",
    "দিনাজপুর": "Dinajpur",
    "গাইবান্ধা": "Gaibandha",
    "কুড়িগ্রাম": "Kurigram",
    "লালমনিরহাট": "Lalmonirhat",
    "নীলফামারী": "Nilphamari",
    "পঞ্চগড়": "Panchagarh",
    "রংপুর": "Rangpur",
    "ঠাকুরগাঁও": "Thakurgaon",
    "বরগুনা": "Barguna",
    "বরিশাল": "Barishal",
    "ভোলা": "Bhola",
    "ঝালকাঠি": "Jhalokati",
    "পটুয়াখালী": "Patuakhali",
    "পিরোজপুর": "Pirojpur",
    "হবিগঞ্জ": "Habiganj",
    "মৌলভীবাজার": "Moulvibazar",
    "সুনামগঞ্জ": "Sunamganj",
    "সিলেট": "Sylhet",
}

# The 64 admin-2 districts, derived from the map so the two can never drift.
CANONICAL_DISTRICTS: frozenset[str] = frozenset(DISTRICT_NAME_MAP.values())


class UnknownDistrictError(KeyError):
    """A `জেলা` cell did not match any known spelling.

    Raised rather than skipped on purpose: a skip loses a district silently,
    and the sheet totals would still reconcile against the division subtotals,
    so nothing downstream would notice.
    """


def normalize_bangla(value: object) -> str:
    """NFKC-normalise, strip non-breaking spaces, and collapse whitespace.

    Bangla text in these workbooks arrives with inconsistent Unicode
    composition and stray NBSPs from the Word template the sheets are pasted
    from. Without NFKC two visually identical names can compare unequal.
    """
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).replace(" ", " ")
    return re.sub(r"\s+", " ", text).strip()


def resolve_district(raw: object) -> str:
    """Map a raw `জেলা` cell to a canonical English district name."""
    name = normalize_bangla(raw)
    try:
        return DISTRICT_NAME_MAP[name]
    except KeyError as exc:
        raise UnknownDistrictError(
            f"unmapped district name {name!r}; add it to DISTRICT_NAME_MAP "
            f"in {__name__} rather than letting the row be dropped"
        ) from exc
