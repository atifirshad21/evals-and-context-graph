-- 0012_prune: make room in the database.
--
-- 1. messages_fts_idx (from 0011) was 116 MB, 40% of the database, and had never been
--    scanned: the one full-text query (drafting/context.py `_similar_cases`) indexes
--    subject || body, a different expression, and the planner chose a sequential scan
--    even for the exact expression. The 14 MB table scans in milliseconds without it.
-- 2. accounts.retention_days: how long inbound mail is kept for an account before
--    `relay gmail prune` removes it (null = keep everything). Threads with drafts or
--    outcomes, and the user's own outbound mail, are never pruned regardless.

drop index if exists messages_fts_idx;

alter table accounts add column if not exists retention_days integer
    check (retention_days is null or retention_days > 0);
