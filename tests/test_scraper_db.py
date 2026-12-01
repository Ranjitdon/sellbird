"""sellbird.integrations.scraper_db: reads three tables from an operator's
own database (companies, leads_contacts, signals) and nothing else, never
writes back to it, and dedups the way every other intake path does."""

import os
import tempfile

import pytest
import pytest_asyncio

from sellbird.integrations import scraper_db
from sellbird.state import StateManager


@pytest_asyncio.fixture
async def state():
    with tempfile.TemporaryDirectory() as tmpdir:
        sm = StateManager(os.path.join(tmpdir, "test.db"))
        await sm.init_db()
        yield sm


class FakeCursor:
    def __init__(self, rows):
        self._rows = rows
        self.calls = []

    async def execute(self, sql, params=None):
        self.calls.append((sql, params))

    async def fetchall(self):
        return self._rows

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False


class FakeConn:
    """Each ``cursor()`` call in ``sync`` is answered in turn: companies,
    then signals (only when a domain was found), then contacts."""

    def __init__(self, company_rows, signal_rows, contact_rows):
        self._answers = [company_rows, signal_rows, contact_rows]
        self._i = 0
        self.closed = False

    def cursor(self):
        rows = self._answers[self._i]
        self._i += 1
        return FakeCursor(rows)

    async def close(self):
        self.closed = True


def _patch_connect(monkeypatch, conn):
    async def fake_connect(db_url):
        return conn
    monkeypatch.setattr(scraper_db, "_connect", fake_connect)


# ── _reasons_by_domain ──

def test_reasons_by_domain_keeps_the_best_few_and_skips_duplicates():
    rows = [
        {"company_domain": "Acme.com", "reason": "Job posting mentions Teamcenter", "confidence": 0.9},
        {"company_domain": "acme.com", "reason": "News: raised a Series B", "confidence": 0.7},
        {"company_domain": "acme.com", "reason": "Duplicate of ID 1, same finding", "confidence": 0.9},
        {"company_domain": "acme.com", "reason": "A third reason nobody keeps", "confidence": 0.5},
        {"company_domain": "", "reason": "No domain, so it can't be attributed", "confidence": 0.9},
        {"company_domain": "other.com", "reason": "", "confidence": 0.9},
    ]
    out = scraper_db._reasons_by_domain(rows)
    assert out == {"acme.com": ["Job posting mentions Teamcenter", "News: raised a Series B"]}


def test_reasons_by_domain_truncates_long_text():
    rows = [{"company_domain": "acme.com", "reason": "x" * 500, "confidence": 1.0}]
    out = scraper_db._reasons_by_domain(rows)
    assert len(out["acme.com"][0]) == scraper_db._REASON_MAX_LEN


# ── _software_list ──

def test_software_list_accepts_strings_and_named_objects():
    assert scraper_db._software_list(["Teamcenter", {"name": "NX"}, {"software": "Polarion"}, 42, None]) == \
        ["Teamcenter", "NX", "Polarion"]


def test_software_list_rejects_non_lists():
    assert scraper_db._software_list(None) == []
    assert scraper_db._software_list("Teamcenter") == []


# ── sync() ──

@pytest.mark.asyncio
async def test_sync_requires_a_connection_string(state, monkeypatch):
    # Some other test in the suite may have loaded the real .env (which can
    # legitimately carry a live SCRAPER_DB_URL) into process-wide os.environ
    # first; this test must still see "unset" regardless of run order.
    monkeypatch.delenv("SCRAPER_DB_URL", raising=False)
    with pytest.raises(ValueError):
        await scraper_db.sync(state, db_url="")


@pytest.mark.asyncio
async def test_sync_pulls_companies_contacts_and_why_selected_notes(state, monkeypatch):
    company_rows = [{
        "id": 1, "company_name": "Acme Forge", "company_domain": "acme.example",
        "location": "Springfield, US", "headquarters_location": None,
        "industry": "Industrial Equipment", "company_industry": None, "sector": "Forging",
        "employee_count": "500-1000", "revenue_range": "$50M-$100M", "software": ["Teamcenter"],
        "total_score": 80, "lead_score": "A", "migration_risk": True, "signal_count": 2,
        "company_url": "https://acme.example",
    }]
    signal_rows = [
        {"company_domain": "acme.example", "reason": "Hiring a Teamcenter administrator", "confidence": 0.9},
    ]
    contact_rows = [{
        "company_id": 1, "full_name": "Nora Vale", "first_name": "", "last_name": "",
        "title": "Director of Engineering", "email": "nora@acme.example",
        "linkedin_url": "", "phone": "", "source_provider": "apollo",
    }]
    _patch_connect(monkeypatch, FakeConn(company_rows, signal_rows, contact_rows))

    counts = await scraper_db.sync(state, db_url="postgresql://fake")
    assert counts == {
        "companies_seen": 1, "companies_added": 1,
        "contacts_seen": 1, "contacts_added": 1,
        "contacts_already_here": 0, "contacts_blocked": 0,
    }

    company = await state.get_company_by_domain("acme.example")
    assert company.external_id == "scraper_db:1"
    assert "Hiring a Teamcenter administrator" in company.notes
    assert "Why selected:" not in company.notes  # the dashboard's own column header says that
    assert "Sector: Forging" in company.notes
    assert "Migration risk flagged" in company.notes
    assert company.tech_stack == ["Teamcenter"]

    prospect = await state.get_prospect_by_email("nora@acme.example")
    assert prospect.first_name == "Nora" and prospect.last_name == "Vale"
    assert prospect.company == "Acme Forge" and prospect.industry == "Industrial Equipment"
    assert prospect.email_status == "guess"  # never auto-sent until a verifier confirms it
    assert prospect.company_id == company.id


@pytest.mark.asyncio
async def test_sync_combines_several_reasons_with_a_separator_not_a_repeated_label(state, monkeypatch):
    company_rows = [{
        "id": 1, "company_name": "Acme Industrial Partners", "company_domain": "maya.example",
        "location": "", "headquarters_location": "", "industry": "", "company_industry": "",
        "sector": "", "employee_count": "", "revenue_range": "", "software": None,
        "total_score": 0, "lead_score": "", "migration_risk": False, "signal_count": 0,
        "company_url": "",
    }]
    signal_rows = [
        {"company_domain": "maya.example", "reason": "Long-term Siemens partner hiring for Teamcenter.",
         "confidence": 1.0},
        {"company_domain": "maya.example", "reason": "The role involves customizing NX and Teamcenter.",
         "confidence": 0.9},
    ]
    _patch_connect(monkeypatch, FakeConn(company_rows, signal_rows, []))

    await scraper_db.sync(state, db_url="postgresql://fake")
    company = await state.get_company_by_domain("maya.example")
    assert "Why selected:" not in company.notes
    assert company.notes == (
        "Long-term Siemens partner hiring for Teamcenter. | "
        "The role involves customizing NX and Teamcenter."
    )


@pytest.mark.asyncio
async def test_sync_imports_a_linkedin_only_contact_with_no_email(state, monkeypatch):
    """The user's goal is outreach on both email and LinkedIn, so a contact
    found via LinkedIn with no address yet still lands in People — blank,
    unverified email rather than being left out entirely."""
    company_rows = [{
        "id": 1, "company_name": "Acme", "company_domain": "acme.example",
        "location": "", "headquarters_location": "", "industry": "", "company_industry": "",
        "sector": "", "employee_count": "", "revenue_range": "", "software": None,
        "total_score": 0, "lead_score": "", "migration_risk": False, "signal_count": 0,
        "company_url": "",
    }]
    contact_rows = [
        {"company_id": 1, "full_name": "Wayne Bishop", "first_name": "", "last_name": "",
         "title": "President", "email": None,
         "linkedin_url": "https://ca.linkedin.com/in/wayne-bishop-example", "phone": "",
         "source_provider": "linkedin"},
        {"company_id": 1, "full_name": "Nora Vale", "first_name": "Nora", "last_name": "Vale",
         "title": "CTO", "email": "nora@acme.example", "linkedin_url": "", "phone": "",
         "source_provider": ""},
        # No email, no LinkedIn URL, no name at all: nothing to dedup or show.
        {"company_id": 1, "full_name": "", "first_name": "", "last_name": "",
         "title": "Someone", "email": None, "linkedin_url": "", "phone": "", "source_provider": ""},
    ]
    _patch_connect(monkeypatch, FakeConn(company_rows, [], contact_rows))
    counts = await scraper_db.sync(state, db_url="postgresql://fake")
    assert counts["contacts_seen"] == 3
    assert counts["contacts_added"] == 2  # Wayne (LinkedIn-only) + Nora (email); the blank row is skipped

    linkedin_only = await state.prospect_exists(
        linkedin_url="https://ca.linkedin.com/in/wayne-bishop-example")
    assert linkedin_only
    rows = await state.get_prospects_by_status("new")
    wayne = next(p for p in rows if p.linkedin_url == "https://ca.linkedin.com/in/wayne-bishop-example")
    assert wayne.first_name == "Wayne" and wayne.last_name == "Bishop"
    assert wayne.email == "" and wayne.email_status == ""  # no guess made up from nothing

    # A second sync (the daily re-run) adds nothing new — dedup on
    # LinkedIn URL this time, since there's no email to key on.
    _patch_connect(monkeypatch, FakeConn(company_rows, [], contact_rows))
    counts2 = await scraper_db.sync(state, db_url="postgresql://fake")
    assert counts2["companies_added"] == 1  # add_company dedups internally; still "seen+handled"
    assert counts2["contacts_added"] == 0
    assert counts2["contacts_already_here"] == 2


@pytest.mark.asyncio
async def test_sync_never_imports_a_suppressed_address(state, monkeypatch):
    await state.add_suppression("address", "blocked@acme.example", "manual", source="test")
    company_rows = [{
        "id": 1, "company_name": "Acme", "company_domain": "acme.example",
        "location": "", "headquarters_location": "", "industry": "", "company_industry": "",
        "sector": "", "employee_count": "", "revenue_range": "", "software": None,
        "total_score": 0, "lead_score": "", "migration_risk": False, "signal_count": 0,
        "company_url": "",
    }]
    contact_rows = [{"company_id": 1, "full_name": "Blocked", "first_name": "", "last_name": "",
                     "title": "CTO", "email": "blocked@acme.example", "linkedin_url": "",
                     "phone": "", "source_provider": ""}]
    _patch_connect(monkeypatch, FakeConn(company_rows, [], contact_rows))
    counts = await scraper_db.sync(state, db_url="postgresql://fake")
    assert counts["contacts_blocked"] == 1
    assert counts["contacts_added"] == 0
    assert await state.get_prospect_by_email("blocked@acme.example") is None


@pytest.mark.asyncio
async def test_sync_country_filter_is_passed_through_as_a_query_param(state, monkeypatch):
    calls = []

    class SpyCursor(FakeCursor):
        async def execute(self, sql, params=None):
            calls.append((sql, params))
            await super().execute(sql, params)

    class SpyConn(FakeConn):
        def cursor(self):
            rows = self._answers[self._i]
            self._i += 1
            return SpyCursor(rows)

    _patch_connect(monkeypatch, SpyConn([], [], []))
    await scraper_db.sync(state, db_url="postgresql://fake", country="Canada")
    sql, params = calls[0]
    assert "location ILIKE" in sql
    assert params == {"country_pattern": "%Canada%"}


@pytest.mark.asyncio
async def test_sync_pipeline_origin_filter_is_passed_through_as_a_query_param(state, monkeypatch):
    calls = []

    class SpyCursor(FakeCursor):
        async def execute(self, sql, params=None):
            calls.append((sql, params))
            await super().execute(sql, params)

    class SpyConn(FakeConn):
        def cursor(self):
            rows = self._answers[self._i]
            self._i += 1
            return SpyCursor(rows)

    _patch_connect(monkeypatch, SpyConn([], [], []))
    await scraper_db.sync(state, db_url="postgresql://fake", pipeline_origin="resale")
    sql, params = calls[0]
    assert "pipeline_origins::text ILIKE" in sql
    assert params == {"origin_pattern": '%"resale"%'}


@pytest.mark.asyncio
async def test_sync_combines_country_and_pipeline_origin_filters(state, monkeypatch):
    calls = []

    class SpyCursor(FakeCursor):
        async def execute(self, sql, params=None):
            calls.append((sql, params))
            await super().execute(sql, params)

    class SpyConn(FakeConn):
        def cursor(self):
            rows = self._answers[self._i]
            self._i += 1
            return SpyCursor(rows)

    _patch_connect(monkeypatch, SpyConn([], [], []))
    await scraper_db.sync(state, db_url="postgresql://fake", country="Canada", pipeline_origin="resale")
    sql, params = calls[0]
    assert "location ILIKE" in sql and "pipeline_origins::text ILIKE" in sql and " AND " in sql
    assert params == {"country_pattern": "%Canada%", "origin_pattern": '%"resale"%'}


@pytest.mark.asyncio
async def test_sync_domains_filter_lowercases_and_strips(state, monkeypatch):
    calls = []

    class SpyCursor(FakeCursor):
        async def execute(self, sql, params=None):
            calls.append((sql, params))
            await super().execute(sql, params)

    class SpyConn(FakeConn):
        def cursor(self):
            rows = self._answers[self._i]
            self._i += 1
            return SpyCursor(rows)

    _patch_connect(monkeypatch, SpyConn([], [], []))
    await scraper_db.sync(state, db_url="postgresql://fake",
                          domains=[" Acme.COM ", "beta.example", "", "  "])
    sql, params = calls[0]
    assert "lower(company_domain) = ANY" in sql
    assert params == {"domains_filter": ["acme.com", "beta.example"]}
