from typer.testing import CliRunner

from relay import settings
from relay.cli import app


def test_migrate_and_db_check(fresh_db, monkeypatch):
    _, url = fresh_db
    monkeypatch.setenv("DATABASE_URL", url)
    settings.get_settings.cache_clear()
    try:
        runner = CliRunner()
        result = runner.invoke(app, ["db-check"])
        assert result.exit_code == 0, result.output
        assert "PENDING" in result.output

        result = runner.invoke(app, ["migrate"])
        assert result.exit_code == 0, result.output
        assert "applied 0001_init" in result.output
        assert "already up to date" in runner.invoke(app, ["migrate"]).output

        result = runner.invoke(app, ["db-check"])
        assert "0001_init  applied" in result.output
        assert "decisions" in result.output
    finally:
        settings.get_settings.cache_clear()
