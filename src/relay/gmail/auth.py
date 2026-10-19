"""OAuth for Gmail: installed-app flow, one token file per account.

Tokens live at `{google_token_dir}/{email}.token.json` (git-ignored). Any number
of accounts can be authorized; each is a separate file.
"""

from __future__ import annotations

import os
from pathlib import Path

import psycopg
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from relay import repo
from relay.models import Account
from relay.settings import get_settings

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    # Needed by the later drafting phase; requested now so users authorize once.
    # WARNING: gmail.compose permits SENDING as well as drafting. The scope does
    # not enforce "draft only", so no code in this repo may call
    # `users.messages.send` (or `users.drafts.send`). The no-send guarantee is a
    # code rule enforced in review.
    "https://www.googleapis.com/auth/gmail.compose",
]


class AuthError(RuntimeError):
    """No usable credentials for an account (run `relay gmail auth`)."""


def token_path(email: str, token_dir: str | Path | None = None) -> Path:
    email = email.strip().lower()
    if not email or "/" in email or "\\" in email or email.startswith("."):
        raise ValueError(f"unsafe email for a token filename: {email!r}")
    directory = Path(token_dir if token_dir is not None else get_settings().google_token_dir)
    return directory / f"{email}.token.json"


def save_credentials(creds: Credentials, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Create with 0600 so tokens are never briefly world-readable.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(creds.to_json())
    os.chmod(path, 0o600)


def load_credentials(email: str, token_dir: str | Path | None = None) -> Credentials:
    """Load the stored token for `email`, refreshing (and re-saving) it if expired."""
    path = token_path(email, token_dir)
    if not path.exists():
        raise AuthError(f"no token for {email} at {path}; run `relay gmail auth`")
    creds = Credentials.from_authorized_user_file(str(path), SCOPES)
    if not creds.valid:
        if creds.refresh_token:
            creds.refresh(Request())
            save_credentials(creds, path)
        else:
            raise AuthError(f"token for {email} is invalid and has no refresh token; re-auth")
    return creds


def authorize(conn: psycopg.Connection, secrets_path: str | None = None) -> Account:
    """Run the browser OAuth flow, store the token, and upsert the account row."""
    secrets = secrets_path or get_settings().google_client_secrets_path
    if not Path(secrets).exists():
        raise AuthError(
            f"Google client secrets file not found at {secrets}. Create an OAuth client "
            "(Desktop app) in Google Cloud console and save its JSON there."
        )
    flow = InstalledAppFlow.from_client_secrets_file(secrets, SCOPES)
    # offline + consent forces Google to return a refresh token on every run.
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")

    service = build("gmail", "v1", credentials=creds, cache_discovery=False)
    profile = service.users().getProfile(userId="me").execute()
    email = profile["emailAddress"].strip().lower()

    save_credentials(creds, token_path(email))
    return repo.upsert_account(conn, Account(email=email))
