"""Worlds for the graph tests, modelled on three real cases (names and addresses invented).

Acme: four threads in two mailboxes about one application; the rejection arrives in a
thread the user never replied to, from a hiring mailer.
Vandelay: two roles at one company, one rejection.
"""

from __future__ import annotations

from types import SimpleNamespace

from relay import repo
from relay.models import Account
from test_drafting_support import add_message, add_thread, day

RAE = "rae@acme.co"
ASHBY = "no-reply@ashbyhq.com"
GREENHOUSE = "no-reply@us.greenhouse-mail.io"
VANDELAY_HR = "hiring@vandelay.ai"


def headers(from_value: str) -> dict:
    return {"headers": [{"name": "From", "value": from_value}]}


def accounts(conn):
    me = repo.upsert_account(conn, Account(email="me@example.test", display_name="Pat Doe"))
    me2 = repo.upsert_account(conn, Account(email="me2@example.test"))
    return me, me2


def acme_world(conn) -> SimpleNamespace:
    """Four Acme threads. The rejection is in t4 (Ashby), day 12; t3 (second mailbox) ends
    with the user's message on day 10, so it is a follow-up candidate on day 20."""
    me, me2 = accounts(conn)
    t1 = add_thread(
        conn, me, "st-1", "Acme - Business Development Representative (BDR) - Next Steps"
    )
    add_message(conn, me, t1, "st1-a", "inbound", day(0),
                "Thanks for applying. The next steps for the role are a short call.",
                from_email=RAE, to_emails=[me.email])  # fmt: skip
    add_message(conn, me, t1, "st1-b", "outbound", day(1), "Thursday works for me.",
                to_emails=[RAE])  # fmt: skip
    t2 = add_thread(conn, me, "st-2", "Acme Application Update")
    add_message(conn, me, t2, "st2-a", "inbound", day(5),
                "A quick update on your application: we are still reviewing candidates.",
                from_email=RAE, to_emails=[me.email])  # fmt: skip
    t3 = add_thread(conn, me2, "st-3", "BDR (Hooli)")
    add_message(conn, me2, t3, "st3-a", "inbound", day(2),
                "Following up on the interview for the BDR position.",
                from_email=RAE, to_emails=[me2.email])  # fmt: skip
    add_message(conn, me2, t3, "st3-b", "outbound", day(3), "Thanks Rae, sounds good.",
                to_emails=[RAE])  # fmt: skip
    add_message(conn, me2, t3, "st3-c", "inbound", day(8), "Can you send your availability?",
                from_email=RAE, to_emails=[me2.email])  # fmt: skip
    last = add_message(conn, me2, t3, "st3-d", "outbound", day(10), "Sent over, any news?",
                       to_emails=[RAE])  # fmt: skip
    t4 = add_thread(conn, me, "st-4", "Acme Application Update")
    rejection = add_message(
        conn, me, t4, "st4-a", "inbound", day(12),
        "Hi Pat,\n\nAfter review we have decided not to move forward with your application.",
        from_email=ASHBY, to_emails=[me.email], raw=headers("Acme via Ashby <" + ASHBY + ">"),
    )  # fmt: skip
    return SimpleNamespace(me=me, me2=me2, t1=t1, t2=t2, t3=t3, t4=t4, last=last,
                           rejection=rejection)  # fmt: skip


def vandelay_world(conn) -> SimpleNamespace:
    """Two Vandelay AI roles. t1/t2 are the role threads, t3 is an ATS reminder that does not say
    which role, t4 rejects the Research Program Associate role (day 9)."""
    me, me2 = accounts(conn)
    t1 = add_thread(
        conn, me, "ab-1", "Interview Confirmation: Research Program Associate @ Vandelay AI"
    )
    add_message(conn, me, t1, "ab1-a", "inbound", day(0), "Your interview is confirmed.",
                from_email=GREENHOUSE, to_emails=[me.email],
                raw=headers("Vandelay AI via Greenhouse <" + GREENHOUSE + ">"))  # fmt: skip
    add_message(conn, me, t1, "ab1-b", "outbound", day(1), "Confirmed, thank you.",
                to_emails=[GREENHOUSE])  # fmt: skip
    t2 = add_thread(conn, me, "ab-2", "Expert Operations @ Vandelay AI")
    add_message(conn, me, t2, "ab2-a", "inbound", day(2), "We would like to talk about the role.",
                from_email=VANDELAY_HR, to_emails=[me.email])  # fmt: skip
    add_message(conn, me, t2, "ab2-b", "outbound", day(3), "Happy to talk.",
                to_emails=[VANDELAY_HR])  # fmt: skip
    t3 = add_thread(
        conn, me, "ab-3", "Reminder for interview with Vandelay AI for the Research P..."
    )
    add_message(conn, me, t3, "ab3-a", "inbound", day(6),
                "This is a reminder about your interview.",
                from_email=GREENHOUSE, to_emails=[me.email])  # fmt: skip
    t4 = add_thread(conn, me, "ab-4", "Update on Research Program Associate @ Vandelay AI")
    rejection = add_message(
        conn, me, t4, "ab4-a", "inbound", day(9),
        "We regret to inform you that we are not moving forward.",
        from_email=VANDELAY_HR, to_emails=[me.email],
    )  # fmt: skip
    return SimpleNamespace(me=me, me2=me2, t1=t1, t2=t2, t3=t3, t4=t4, rejection=rejection)
