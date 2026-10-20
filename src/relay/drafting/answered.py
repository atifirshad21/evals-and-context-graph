"""Did the user already answer a counterpart, from any account or thread?

A person can mail one Gmail account and get the reply from the other, in a different
thread. Looking only inside the triggering thread misses that, so the card stays open.
These helpers look at the counterpart's address instead.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

import psycopg
from psycopg.rows import class_row

from relay.models import Message
from relay.triage.context import normalize_email, not_draft_sql, not_reaction_sql


def counterpart_emails(conn: psycopg.Connection, thread_id: UUID | str) -> list[str]:
    """Lowercased addresses the user is talking to in a thread.

    Every inbound sender that is not one of the user's own account addresses, plus every
    `person_emails` sibling of those addresses (the same human's other addresses).
    """
    rows = conn.execute(
        """
        select distinct lower(trim(coalesce(substring(m.from_email from '<([^>]*)>'),
                                            m.from_email)))
        from messages m
        where m.thread_id = %s and m.direction = 'inbound' and m.from_email is not null
        """,
        (thread_id,),
    ).fetchall()
    own = {r[0].lower() for r in conn.execute("select email from accounts").fetchall()}
    senders = {a for (raw,) in rows if (a := normalize_email(raw)) and a not in own}
    if not senders:
        return []
    sibling_rows = conn.execute(
        """
        select pe2.email
        from person_emails pe
        join person_emails pe2 on pe2.person_id = pe.person_id
        where pe.email = any(%s)
        """,
        (sorted(senders),),
    ).fetchall()
    return sorted(senders | {r[0] for r in sibling_rows if r[0] not in own})


def user_replied_after(
    conn: psycopg.Connection,
    *,
    counterpart_emails: list[str],
    after: datetime,
    exclude_thread_id: UUID | str | None = None,
) -> Message | None:
    """The earliest real outbound message, from any account, to or cc'ing a counterpart.

    Drafts and reactions do not count. Only mail sent strictly after `after` counts.
    Recipients are matched on the bare lowercased address, whether stored as `a@b.c`
    or `Name <a@b.c>`. `exclude_thread_id` skips one thread.
    """
    addrs = sorted({a for e in counterpart_emails if (a := normalize_email(e))})
    if not addrs:
        return None
    with conn.cursor(row_factory=class_row(Message)) as cur:
        cur.execute(
            f"""
            select m.*
            from messages m
            where m.direction = 'outbound'
              and {not_draft_sql("m")}
              and {not_reaction_sql("m")}
              and m.sent_at > %(after)s
              and (%(exclude)s::uuid is null or m.thread_id <> %(exclude)s::uuid)
              and exists (
                  select 1
                  from unnest(
                      coalesce(m.to_emails, '{{}}') || coalesce(m.cc_emails, '{{}}')
                  ) as t(raw_addr)
                  where lower(trim(coalesce(substring(t.raw_addr from '<([^>]*)>'), t.raw_addr)))
                        = any(%(addrs)s)
              )
            order by m.sent_at, m.id
            limit 1
            """,
            {"after": after, "exclude": exclude_thread_id, "addrs": addrs},
        )
        return cur.fetchone()
