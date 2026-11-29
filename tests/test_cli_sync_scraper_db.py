"""`sellbird sync-scraper-db` CLI wiring: the data/resale_domains.txt default,
and the --all-companies / --domains-file overrides."""

from types import SimpleNamespace

import pytest

import sellbird.cli as cli
import sellbird.config as sellbird_config
import sellbird.paths as sellbird_paths
import sellbird.state as sellbird_state
from sellbird.integrations import scraper_db


class FakeStateManager:
    def __init__(self, *a, **k):
        pass

    async def init_db(self):
        pass


def _args(**overrides):
    base = {"country": "", "pipeline_origin": "", "domains_file": "", "all_companies": False}
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(sellbird_paths, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(sellbird_state, "StateManager", FakeStateManager)
    monkeypatch.setattr(sellbird_config, "load_env", lambda: None)
    calls = []

    async def fake_sync(state, db_url=None, country=None, pipeline_origin=None, domains=None):
        calls.append({"country": country, "pipeline_origin": pipeline_origin, "domains": domains})
        return {"companies_seen": 0, "companies_added": 0, "contacts_seen": 0,
                "contacts_added": 0, "contacts_already_here": 0, "contacts_blocked": 0}
    monkeypatch.setattr(scraper_db, "sync", fake_sync)
    return calls


def test_defaults_to_resale_domains_file_when_present(env, tmp_path, capsys):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "resale_domains.txt").write_text("acme.example\nbeta.example\n", encoding="utf-8")

    cli.cmd_sync_scraper_db(_args())

    assert env[0]["domains"] == ["acme.example", "beta.example"]
    assert "resale_domains.txt" in capsys.readouterr().out


def test_no_default_file_means_no_domain_filter(env):
    cli.cmd_sync_scraper_db(_args())
    assert env[0]["domains"] is None


def test_all_companies_flag_bypasses_the_default_file(env, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "resale_domains.txt").write_text("acme.example\n", encoding="utf-8")

    cli.cmd_sync_scraper_db(_args(all_companies=True))

    assert env[0]["domains"] is None


def test_explicit_domains_file_overrides_the_default(env, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "resale_domains.txt").write_text("acme.example\n", encoding="utf-8")
    custom = tmp_path / "custom.txt"
    custom.write_text("other.example\n", encoding="utf-8")

    cli.cmd_sync_scraper_db(_args(domains_file=str(custom)))

    assert env[0]["domains"] == ["other.example"]


def test_missing_explicit_domains_file_exits_with_a_message(env, tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.cmd_sync_scraper_db(_args(domains_file=str(tmp_path / "nope.txt")))
    assert "No such file" in capsys.readouterr().out
