"""Sync companies and contacts from an operator-owned, read-only database.

Some operators run their own scraping/enrichment pipeline and keep its
output in a Postgres (or MySQL) database rather than a CSV. This module
pulls from exactly three tables — ``public.companies``,
``public.leads_contacts`` and ``public.signals`` (read for the specific
evidence behind each company's score, not a join target for contacts) —
and never issues anything but ``SELECT``. Nothing is written back to that
database.

Configure the connection string as ``SCRAPER_DB_URL`` in ``.env``. Safe to
re-run on a schedule (e.g. daily, once the source refreshes): company and
contact dedup follow the same rules as every other intake path (domain /
external_id for companies, email / LinkedIn URL / name+company for
prospects), so a re-run only adds what's new. A contact with no email at
all (e.g. LinkedIn-only data, no address found yet) is still imported, with
a blank, unverified email — not every source finds one, and a name with no
way to reach them yet is still worth having in People.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone

from sellbird.models.company import Company
from sellbird.models.prospect import Prospect

logger = logging.getLogger("sellbird.scraper_db")

SOURCE = "scraper_db"

# The heartbeat's own pass (tick, below): the source is an operator-run
# pipeline that doesn't refresh faster than this, so checking more often
# would just be a connection nobody needed to open.
SYNC_EVERY_HOURS = 24
LAST_SYNC_KEY = "scraper_db_last_sync"

_COMPANY_SQL = """
    SELECT id, company_name, company_domain, location, headquarters_location,
           industry, company_industry, sector, employee_count, revenue_range,
           software, total_score, lead_score, migration_risk, signal_count,
           company_url
    FROM public.companies
"""

# Scoped to only the companies actually pulled above, so a country filter on
# companies doesn't leave contacts attached to a company we didn't import.
_CONTACT_SQL = """
    SELECT company_id, full_name, first_name, last_name, title, email,
           linkedin_url, phone, source_provider
    FROM public.leads_contacts
    WHERE company_id = ANY(%(company_ids)s)
"""

# The actual evidence behind a company's score — scoped to the domains we
# actually pulled above, same reasoning as the contacts query.
_SIGNALS_SQL = """
    SELECT company_domain, reason, signal_type, confidence
    FROM public.signals
    WHERE lower(company_domain) = ANY(%(domains)s) AND reason IS NOT NULL AND reason != ''
    ORDER BY confidence DESC NULLS LAST, detected_at DESC
"""
# Per-domain, how many of its best reasons to keep.
REASONS_PER_COMPANY = 2
_REASON_MAX_LEN = 220


def _reasons_by_domain(signal_rows: list[dict]) -> dict[str, list[str]]:
    """The top, distinct reasons for each domain, best-confidence first.

    The source table can carry near-duplicate rows (the same finding
    re-detected on a later run, sometimes literally annotated "Duplicate of
    ID ..."); skip those rather than show the same sentence twice.
    """
    by_domain: dict[str, list[str]] = {}
    for row in signal_rows:
        domain = (row.get("company_domain") or "").strip().lower()
        reason = (row.get("reason") or "").strip()
        if not domain or not reason or reason.lower().startswith("duplicate of"):
            continue
        kept = by_domain.setdefault(domain, [])
        if len(kept) >= REASONS_PER_COMPANY or reason in kept:
            continue
        kept.append(reason[:_REASON_MAX_LEN])
    return by_domain


def _software_list(raw) -> list[str]:
    """``software`` is a jsonb column; accept a list of strings or of
    ``{"name": ...}``-shaped objects, and ignore anything else."""
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw:
        if isinstance(item, str) and item:
            out.append(item)
        elif isinstance(item, dict):
            name = item.get("name") or item.get("software")
            if name:
                out.append(str(name))
    return out


async def _connect(db_url: str):
    try:
        import psycopg
        from psycopg.rows import dict_row
    except ImportError as exc:
        raise RuntimeError(
            "sync-scraper-db needs the 'psycopg' driver. Install it with: "
            "pip install -e '.[scraper-db]'"
        ) from exc
    conn = await psycopg.AsyncConnection.connect(db_url, autocommit=True)
    conn.row_factory = dict_row
    return conn


async def sync(state, db_url: str | None = None, country: str | None = None,
                pipeline_origin: str | None = None, domains: list[str] | None = None,
                actor: str = "cli") -> dict:
    """Pull companies + contacts into Sellbird. Returns summary counts.

    ``country`` restricts companies to ones whose ``location`` or
    ``headquarters_location`` mentions it (a simple substring match — this
    data is free text, not a normalized country code). ``pipeline_origin``
    restricts to companies whose ``pipeline_origins`` tag array (how the
    operator's own pipeline found them, e.g. "resale") contains it — note
    this column is frequently empty even for companies the operator's own
    app otherwise classifies that way, so it under-matches; a curated
    ``domains`` list (company_domain, case-insensitive) is the reliable way
    to scope to an operator-exported list. All three can be combined; only
    contacts belonging to a matched company are pulled.
    """
    db_url = (db_url or os.environ.get("SCRAPER_DB_URL", "")).strip()
    if not db_url:
        raise ValueError("SCRAPER_DB_URL is not set in .env")

    counts = {
        "companies_seen": 0, "companies_added": 0,
        "contacts_seen": 0, "contacts_added": 0,
        "contacts_already_here": 0, "contacts_blocked": 0,
    }

    conditions = []
    params: dict = {}
    if country:
        conditions.append("(location ILIKE %(country_pattern)s OR headquarters_location ILIKE %(country_pattern)s)")
        params["country_pattern"] = f"%{country}%"
    if pipeline_origin:
        # pipeline_origins is a plain `json` array column (not jsonb), so a
        # containment operator isn't available; match its JSON text instead,
        # quoted so "resale" doesn't also match e.g. "pre-resale".
        conditions.append("pipeline_origins::text ILIKE %(origin_pattern)s")
        params["origin_pattern"] = f'%"{pipeline_origin}"%'
    if domains:
        conditions.append("lower(company_domain) = ANY(%(domains_filter)s)")
        params["domains_filter"] = [d.strip().lower() for d in domains if d.strip()]
    company_sql = _COMPANY_SQL + (" WHERE " + " AND ".join(conditions) if conditions else "")

    conn = await _connect(db_url)
    try:
        async with conn.cursor() as cur:
            await cur.execute(company_sql, params)
            company_rows = await cur.fetchall()

        domains = sorted({(r.get("company_domain") or "").strip().lower()
                           for r in company_rows if r.get("company_domain")})
        reasons_by_domain: dict[str, list[str]] = {}
        if domains:
            async with conn.cursor() as cur:
                await cur.execute(_SIGNALS_SQL, {"domains": domains})
                reasons_by_domain = _reasons_by_domain(await cur.fetchall())

        remote_to_local: dict[int, str] = {}
        remote_info: dict[int, dict] = {}
        for row in company_rows:
            counts["companies_seen"] += 1
            notes = []
            domain_key = (row.get("company_domain") or "").strip().lower()
            reasons_here = reasons_by_domain.get(domain_key, [])
            if reasons_here:
                # No "Why selected:" label: the dashboard's own column header
                # already says that, and register.py drops its generic
                # "Found via scraper_db" prefix whenever this is present.
                notes.append(" | ".join(reasons_here))
            if row.get("sector"):
                notes.append(f"Sector: {row['sector']}")
            if row.get("revenue_range"):
                notes.append(f"Revenue: {row['revenue_range']}")
            if row.get("lead_score"):
                notes.append(f"Lead score: {row['lead_score']}")
            if row.get("migration_risk"):
                notes.append("Migration risk flagged by scraper pipeline")
            software = _software_list(row.get("software"))
            if software:
                # Not tech_stack: that field means "Scout found this on their
                # own site" and the Writer treats it as fact to assert in an
                # email. This is the operator's own pipeline's software
                # guess for the company, unverified against the site itself
                # (confirmed wrong often enough, by hand, to matter) — a
                # note for a human to weigh, never a claim to send.
                notes.append("Software per the scraper pipeline, not verified on their "
                             "site: " + ", ".join(software))

            signals = []
            if row.get("total_score") or row.get("signal_count"):
                signals.append({
                    "type": "scraper_db_score",
                    "detail": (f"total_score={row.get('total_score')}, "
                               f"signal_count={row.get('signal_count')}"),
                    "found_at": "",
                })

            company = Company(
                name=row.get("company_name") or "",
                domain=(row.get("company_domain") or "").strip(),
                website=row.get("company_url") or "",
                industry=row.get("industry") or row.get("company_industry") or "",
                company_size=row.get("employee_count") or "",
                location=row.get("location") or row.get("headquarters_location") or "",
                source=SOURCE,
                external_id=f"{SOURCE}:{row['id']}",
                notes="; ".join(notes),
                signals=signals,
            )
            local_id = await state.add_company(company)
            remote_to_local[row["id"]] = local_id
            remote_info[row["id"]] = {
                "name": company.name, "industry": company.industry,
                "company_size": company.company_size,
                "website": company.website or company.domain,
            }
            counts["companies_added"] += 1

        async with conn.cursor() as cur:
            await cur.execute(_CONTACT_SQL, {"company_ids": list(remote_to_local.keys())})
            contact_rows = await cur.fetchall()

        emails = [r["email"].strip().lower() for r in contact_rows if r.get("email")]
        blocked = await state.suppressed_among(emails) if emails else {}

        for row in contact_rows:
            counts["contacts_seen"] += 1
            email = (row.get("email") or "").strip().lower()
            linkedin_url = (row.get("linkedin_url") or "").strip()
            first, last = row.get("first_name") or "", row.get("last_name") or ""
            if not first and not last and row.get("full_name"):
                first, _, last = row["full_name"].partition(" ")
            first, last = first.strip(), last.strip()

            # A contact with none of these has nothing to dedup on and
            # nothing useful to show — not every source finds an email
            # (e.g. LinkedIn-only contacts), so email is no longer required.
            if not email and not linkedin_url and not (first and last):
                continue
            if email and email in blocked:
                counts["contacts_blocked"] += 1
                continue

            info = remote_info.get(row.get("company_id"), {})
            if await state.prospect_exists(
                email=email, linkedin_url=linkedin_url,
                first_name=first, last_name=last, company=info.get("name", ""),
            ):
                counts["contacts_already_here"] += 1
                continue

            company_id = remote_to_local.get(row.get("company_id"), "")
            provider = (row.get("source_provider") or "").strip()
            prospect = Prospect(
                company_id=company_id,
                first_name=first, last_name=last,
                email=email,
                # Not yet checked by Sellbird's own verifier — stays a
                # guess (never auto-sent) until a verifier key confirms it.
                # Blank when there's no email at all yet (never a guess).
                email_status="guess" if email else "",
                phone=row.get("phone") or "",
                linkedin_url=linkedin_url,
                title=row.get("title") or "",
                source=f"{SOURCE}:{provider}" if provider else SOURCE,
                source_url=info.get("website", ""),
                company=info.get("name", ""),
                industry=info.get("industry", ""),
                company_size=info.get("company_size", ""),
            )
            await state.add_prospect(prospect, lead_source="import")
            counts["contacts_added"] += 1
    finally:
        await conn.close()

    await state.log_action("scraper_db_synced", actor, counts)
    return counts


async def last_sync(state) -> datetime | None:
    value = await state.get_setting(LAST_SYNC_KEY)
    try:
        return datetime.fromisoformat(value) if value else None
    except (TypeError, ValueError):
        return None


async def tick(state) -> dict | None:
    """The heartbeat's own pass: sync from the operator's database when one
    is due. Does nothing until ``SCRAPER_DB_URL`` is set in ``.env`` — most
    operators never set it, and this must be a silent no-op for them, not a
    warning every cycle. Scoped to ``data/resale_domains.txt`` when present,
    the same default the CLI uses, so an operator who settled on a curated
    list isn't suddenly pulled from everywhere just because this runs on
    its own now."""
    db_url = os.environ.get("SCRAPER_DB_URL", "").strip()
    if not db_url:
        return None
    last = await last_sync(state)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    if last is not None and now - last < timedelta(hours=SYNC_EVERY_HOURS):
        return None
    # Set before syncing, like every other tick in this codebase: a source
    # that's down or misconfigured must not be retried every single cycle.
    await state.set_setting(LAST_SYNC_KEY, now.isoformat())

    domains = None
    from sellbird.paths import PROJECT_ROOT
    default_path = PROJECT_ROOT / "data" / "resale_domains.txt"
    if default_path.is_file():
        domains = [line.strip() for line in default_path.read_text(encoding="utf-8").splitlines()
                   if line.strip()]

    try:
        return await sync(state, db_url=db_url, domains=domains, actor="main")
    except Exception as e:
        logger.warning(f"Scraper DB sync failed: {type(e).__name__}: {e}")
        return None
