"""Token file handling. No network: the stored token is unexpired, so nothing refreshes."""

from __future__ import annotations

import json
import stat
from datetime import UTC, datetime, timedelta

import pytest

from relay.gmail import auth


def write_token(path, expiry: datetime, refresh_token: str | None = "r") -> None:
    data = {
        "token": "access",
        "refresh_token": refresh_token,
        "token_uri": "https://oauth2.googleapis.com/token",
        "client_id": "cid",
        "client_secret": "csecret",
        "scopes": auth.SCOPES,
        "expiry": expiry.replace(tzinfo=None).isoformat() + "Z",
    }
    path.write_text(json.dumps(data))


def test_scopes():
    assert auth.SCOPES == [
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.compose",
    ]


def test_token_path_per_account(tmp_path):
    assert auth.token_path("A@Example.test", tmp_path) == tmp_path / "a@example.test.token.json"
    first = auth.token_path("a@example.test", tmp_path)
    assert auth.token_path("b@example.test", tmp_path) != first
    with pytest.raises(ValueError):
        auth.token_path("../evil@example.test", tmp_path)


def test_load_credentials_missing(tmp_path):
    with pytest.raises(auth.AuthError, match="relay gmail auth"):
        auth.load_credentials("nobody@example.test", tmp_path)


def test_load_credentials_valid_token_without_refresh(tmp_path):
    path = auth.token_path("me@example.test", tmp_path)
    write_token(path, datetime.now(UTC) + timedelta(hours=1))
    creds = auth.load_credentials("me@example.test", tmp_path)
    assert creds.valid
    assert creds.token == "access"


def test_load_credentials_expired_without_refresh_token(tmp_path):
    path = auth.token_path("me@example.test", tmp_path)
    write_token(path, datetime.now(UTC) - timedelta(hours=1), refresh_token=None)
    with pytest.raises(auth.AuthError):
        auth.load_credentials("me@example.test", tmp_path)


def test_expired_token_is_refreshed_and_saved(tmp_path, monkeypatch):
    path = auth.token_path("me@example.test", tmp_path)
    write_token(path, datetime.now(UTC) - timedelta(hours=1))

    def fake_refresh(self, request):
        self.token = "new-access"
        self.expiry = datetime.now(UTC).replace(tzinfo=None) + timedelta(hours=1)

    monkeypatch.setattr("google.oauth2.credentials.Credentials.refresh", fake_refresh)
    creds = auth.load_credentials("me@example.test", tmp_path)
    assert creds.token == "new-access"
    assert json.loads(path.read_text())["token"] == "new-access"


def test_save_credentials_is_private(tmp_path):
    from google.oauth2.credentials import Credentials

    creds = Credentials(token="t", refresh_token="r", client_id="c", client_secret="s")
    path = tmp_path / "nested" / "x.token.json"
    auth.save_credentials(creds, path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
