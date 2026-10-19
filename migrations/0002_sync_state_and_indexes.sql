-- 0002_sync_state_and_indexes: Gmail sync state, lookup indexes, uniqueness guards.
-- accounts is a reference table (not an event table), so it may be altered and
-- updated. Every statement is idempotent-safe and works on an empty database.

-- ---------------------------------------------------------------------------
-- Sync state. sync_watermark is the start time of the last sync that finished
-- with zero errors; the next incremental sync searches from there. It is set by
-- our own code, never derived from sender-controlled headers.
-- ---------------------------------------------------------------------------

alter table accounts add column if not exists sync_watermark    timestamptz;
alter table accounts add column if not exists last_full_sync_at timestamptz;

-- ---------------------------------------------------------------------------
-- Known-sender lookups ("any message to/cc this address") scan the array columns.
-- ---------------------------------------------------------------------------

create index if not exists messages_to_emails_gin_idx on messages using gin (to_emails);
create index if not exists messages_cc_emails_gin_idx on messages using gin (cc_emails);

-- ---------------------------------------------------------------------------
-- Uniqueness guards for the triage workflow's check-then-insert code, so two
-- concurrent runs cannot both write the same row. These are append-only event
-- tables, so pre-existing duplicates cannot be deleted; if any exist this
-- statement fails loudly rather than hiding them.
-- ---------------------------------------------------------------------------

-- At most one draft_followup decision per message.
create unique index if not exists triage_decisions_one_draft_followup_idx
    on triage_decisions (message_id)
    where label = 'draft_followup';

-- At most one miss per message. The unique index also serves lookups by
-- message_id, so the plain index from 0001 is now redundant.
create unique index if not exists triage_misses_message_id_key
    on triage_misses (message_id);
drop index if exists triage_misses_message_id_idx;
