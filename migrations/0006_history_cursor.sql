-- 0006_history_cursor: Gmail history API cursor per account.
-- history_id is the Gmail mailbox historyId up to which every change has been
-- synced. Incremental sync lists users.history from it instead of re-listing and
-- re-fetching every recent thread. Null means "not seeded yet": the next sync runs
-- the window-based search and then stores the current historyId. Our own code sets
-- it (a history id is opaque and only meaningful to Gmail), and it is cleared when
-- Gmail reports the id too old (HTTP 404). accounts is a reference table, so a
-- plain ALTER and UPDATE are allowed.

alter table accounts add column if not exists history_id text;
