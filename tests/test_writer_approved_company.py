"""Writer only drafts for a prospect at a company marked "Proceed".

Marking approved_for_contacts is how the operator skips a company they've
looked at and don't want pursued, without deleting its people. A prospect
with no company at all (a lead, a mention) isn't covered by this: there's
no company to approve or withhold.
"""

import pytest

from sellbird.agents.writer import Writer
from sellbird.models.company import Company
from sellbird.models.prospect import Prospect
from tests.test_writer_retry import CONFIG, FakeBrain, GOOD, add, state, status  # noqa: F401


async def company(state, n, approved: bool):
    cid = await state.add_company(Company(name=f"Co{n}", domain=f"co{n}.example"))
    if approved:
        await state.set_companies_approved([cid], True)
    return cid


async def add_at(state, n, company_id):
    return await state.add_prospect(Prospect(
        first_name=f"P{n}", last_name="Doe", title="Owner", company=f"Co{n}",
        industry="Roofing", email=f"p{n}@co{n}.test", email_status="verified",
        company_id=company_id,
    ))


@pytest.mark.asyncio
async def test_a_prospect_at_an_unapproved_company_is_held_back(state):
    cid = await company(state, 1, approved=False)
    pid = await add_at(state, 1, cid)
    await Writer(FakeBrain(reply=GOOD), state, CONFIG, None).run()
    assert await status(state, pid) == "new"


@pytest.mark.asyncio
async def test_a_prospect_at_an_approved_company_is_written_for(state):
    cid = await company(state, 1, approved=True)
    pid = await add_at(state, 1, cid)
    await Writer(FakeBrain(reply=GOOD), state, CONFIG, None).run()
    assert await status(state, pid) == "queued"


@pytest.mark.asyncio
async def test_a_prospect_with_no_company_is_unaffected(state):
    pid = await add(state, 1)  # company_id left blank, as in every other writer test
    await Writer(FakeBrain(reply=GOOD), state, CONFIG, None).run()
    assert await status(state, pid) == "queued"


@pytest.mark.asyncio
async def test_approving_later_picks_the_prospect_back_up_next_cycle(state):
    cid = await company(state, 1, approved=False)
    pid = await add_at(state, 1, cid)
    writer = Writer(FakeBrain(reply=GOOD), state, CONFIG, None)
    await writer.run()
    assert await status(state, pid) == "new"
    await state.set_companies_approved([cid], True)
    await writer.run()
    assert await status(state, pid) == "queued"


@pytest.mark.asyncio
async def test_only_the_unapproved_one_is_held_back(state):
    approved_cid = await company(state, 1, approved=True)
    unapproved_cid = await company(state, 2, approved=False)
    approved_pid = await add_at(state, 1, approved_cid)
    unapproved_pid = await add_at(state, 2, unapproved_cid)
    await Writer(FakeBrain(reply=GOOD), state, CONFIG, None).run()
    assert await status(state, approved_pid) == "queued"
    assert await status(state, unapproved_pid) == "new"


@pytest.mark.asyncio
async def test_holding_a_prospect_back_logs_the_count(state, caplog):
    import logging
    cid = await company(state, 1, approved=False)
    pid = await add_at(state, 1, cid)
    caplog.set_level(logging.INFO, logger="sellbird.writer")
    await Writer(FakeBrain(reply=GOOD), state, CONFIG, None).run()
    assert "Holding off on 1 prospect(s)" in caplog.text
    assert pid  # keep the id referenced; the assertion above is the point
