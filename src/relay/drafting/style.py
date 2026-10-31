"""The user's voice as a document: a versioned, append-only style profile per mailbox.

The drafting prompt carries the latest profile as of the draft's `as_of`, so the voice
rules are data that can be learned and replayed, not text baked into the system prompt.
With no stored version, `DEFAULT_STYLE_PROFILE` applies.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime

import psycopg
from psycopg.types.json import Jsonb

# Relationship groups of the counterpart; the seeded profile has one subsection per group.
GROUPS = ("recruiters", "colleagues", "friends_family", "vendors_support", "other")
GROUP_LABELS = {
    "recruiters": "Recruiters",
    "colleagues": "Colleagues",
    "friends_family": "Friends and family",
    "vendors_support": "Vendors and support",
    "other": "Other",
}
BY_RELATIONSHIP = "By relationship"

DEFAULT_STYLE_PROFILE = """\
# How the user writes

## Openers
- Start with the answer or the ask. No filler openers.
- Never open with "I hope this finds you well", "Hope you're doing well" or "Thank you \
for reaching out".
- Reuse the thread's greeting (first name or not, "Hi" or "Hey"). If the thread has none, \
copy the greeting from the user's mail to this person.

## Length
- Short and plain. Say what needs saying and stop.
- Match the length and register of the user's past mail to this person.

## Structure
- Plain paragraphs. No bullet lists unless the thread itself uses them.
- Write the body only: no subject line, no quoted earlier messages.

## Sign-off
- Reuse the thread's sign-off ("Thanks,", "Best,", first name or none). If the thread has \
none, copy the sign-off from the user's mail to this person.

## Never
- No filler openers or pleasantries that carry no information.
- No bullet lists unless the thread uses them.
- No long preamble before the point.
"""


def latest_style_profile(
    conn: psycopg.Connection, account_email: str, *, as_of: datetime | None = None
) -> tuple[int, str] | None:
    """(version, markdown) of the newest profile of the mailbox, ignoring versions created
    after `as_of`; None when none is stored (callers then use `DEFAULT_STYLE_PROFILE`)."""
    row = conn.execute(
        """
        select version, profile_md from style_profiles
        where account_email = %(email)s
          and (%(as_of)s::timestamptz is null or created_at <= %(as_of)s::timestamptz)
        order by version desc
        limit 1
        """,
        {"email": account_email.strip().lower(), "as_of": as_of},
    ).fetchone()
    return (row[0], row[1]) if row else None


def insert_style_profile(
    conn: psycopg.Connection,
    account_email: str,
    profile_md: str,
    provenance: dict | None = None,
) -> int:
    """Append the next version for the mailbox and return its number. Never edits a row."""
    email = account_email.strip().lower()
    row = conn.execute(
        """
        insert into style_profiles (account_email, version, profile_md, provenance)
        select %(email)s, coalesce(max(version), 0) + 1, %(md)s, %(prov)s
        from style_profiles where account_email = %(email)s
        returning version
        """,
        {"email": email, "md": profile_md, "prov": Jsonb(provenance or {})},
    ).fetchone()
    return row[0]


def style_profile_or_default(
    conn: psycopg.Connection, account_email: str, *, as_of: datetime | None = None
) -> tuple[int | None, str]:
    """(version or None for the default, markdown)."""
    found = latest_style_profile(conn, account_email, as_of=as_of)
    return found if found else (None, DEFAULT_STYLE_PROFILE)


# --- relationship groups ------------------------------------------------------------------

_VENDOR_LOCAL = re.compile(
    r"^(no-?reply|do-?not-?reply|support|billing|notifications?|team|hello|info|help|sales|careers)"
)
_MAILER_DOMAIN = re.compile(
    r"\.(bamboohr\.com|greenhouse\.io|lever\.co|ashbyhq\.com|workday\.com)$"
)
_RECRUITER_DOMAIN = re.compile(r"talent|recruit|hire|hiring|staffing|careers|jobs")
# Plurals and stems are allowed ("recruiter", "opportunity"): a bare `\brecruit\b` never matches.
_RECRUITER_SUBJECT = re.compile(
    r"\b(roles?|positions?|interviews?|applications?|hiring|recruit\w*|opportunit\w*"
    r"|offer letter|take-?home)\b",
    re.I,
)
_FREEMAIL = re.compile(
    r"^(gmail\.com|googlemail\.com|yahoo\..+|hotmail\..+|outlook\..+|icloud\.com|me\.com"
    r"|live\..+|aol\.com|proton\.me|protonmail\.com)$"
)


def is_freemail(domain: str) -> bool:
    """True for a consumer mail domain (gmail.com, outlook.*, ...)."""
    return bool(_FREEMAIL.match((domain or "").strip().lower()))


def is_mailer_domain(domain: str) -> bool:
    """True for a subdomain of a hiring-mailer domain (the same test `rule_group` uses)."""
    return bool(_MAILER_DOMAIN.search((domain or "").strip().lower()))


def rule_group(email: str, subjects: Sequence[str] = ()) -> str | None:
    """The relationship group an address falls in by deterministic rules, or None.

    In order: vendors_support (automated local part, or a subdomain of a hiring-mailer
    domain), recruiters (recruiting words in the domain or in any thread subject),
    friends_family (a free-mail domain). `subjects` may be empty: then only the address counts.
    """
    local, _, domain = (email or "").strip().lower().rpartition("@")
    if not local or not domain:
        return None
    if _VENDOR_LOCAL.match(local) or _MAILER_DOMAIN.search(domain):
        return "vendors_support"
    if _RECRUITER_DOMAIN.search(domain) or any(
        _RECRUITER_SUBJECT.search(s or "") for s in subjects
    ):
        return "recruiters"
    if _FREEMAIL.match(domain):
        return "friends_family"
    return None


def _split_profile(profile_md: str) -> tuple[str, dict[str, str]]:
    """(the profile without its `## By relationship` section, {label: subsection text})."""
    general: list[str] = []
    subs: dict[str, list[str]] = {}
    in_rel, label = False, None
    for line in profile_md.splitlines():
        if line.startswith("## "):
            in_rel = line[3:].strip().lower() == BY_RELATIONSHIP.lower()
            label = None
            if not in_rel:
                general.append(line)
            continue
        if not in_rel:
            general.append(line)
        elif line.startswith("### "):
            label = line[4:].strip().lower()
            subs[label] = [line]
        elif label is not None:
            subs[label].append(line)
    return "\n".join(general), {k: "\n".join(v).rstrip() for k, v in subs.items()}


def profile_for_group(profile_md: str, group: str | None) -> str:
    """The profile as the drafter should see it for a counterpart of `group`.

    The general sections stay as they are. Of `## By relationship` only the subsection of
    `group` is kept; with no group, an unknown group, or no such subsection the whole
    relationship section is removed. A profile without that section is returned unchanged.
    """
    if not any(
        line.startswith("## ") and line[3:].strip().lower() == BY_RELATIONSHIP.lower()
        for line in profile_md.splitlines()
    ):
        return profile_md
    general, subs = _split_profile(profile_md)
    general = general.rstrip("\n")
    wanted = subs.get(GROUP_LABELS.get(group or "", "").lower())
    if not wanted:
        return general + "\n"
    return f"{general}\n\n## {BY_RELATIONSHIP}\n{wanted}\n"


def counterpart_group(
    conn: psycopg.Connection, account_email: str, counterpart_emails: Sequence[str | None]
) -> str | None:
    """The relationship group of the counterpart, by the mapping the newest seeded profile
    stored (`provenance.groups`, keyed by address), else by the address rules alone.

    The mapping is not a style version, so it is read without an `as_of`. The newest row
    that carries a mapping wins, so a later learned or hand-written version (which has none)
    does not lose it.
    """
    emails = [e.strip().lower() for e in counterpart_emails if e and e.strip()]
    if not emails:
        return None
    row = conn.execute(
        """
        select provenance -> 'groups' from style_profiles
        where account_email = %s and jsonb_typeof(provenance -> 'groups') = 'object'
        order by version desc
        limit 1
        """,
        (account_email.strip().lower(),),
    ).fetchone()
    mapping = row[0] if row and isinstance(row[0], dict) else {}
    for email in emails:
        entry = mapping.get(email)
        group = entry.get("group") if isinstance(entry, dict) else entry
        if group in GROUPS:
            return group
    for email in emails:
        if (group := rule_group(email)) is not None:
            return group
    return None
