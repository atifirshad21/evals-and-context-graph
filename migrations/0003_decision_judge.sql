-- 0003_decision_judge: keep the edit judge's full verdict on the decision row.
-- Shape: {"category", "explanation", "missing_items": [...], "model", "prompt_version"}.
-- The context-gap analysis (relay draft gaps) reads judge->'missing_items'.
-- Adding a column is allowed on an append-only table: the triggers from 0001 only
-- block row UPDATE / DELETE / TRUNCATE. Existing rows keep judge = null.

alter table decisions add column if not exists judge jsonb;

comment on column decisions.judge is
    'Edit judge verdict: category, explanation, missing_items, model, prompt_version. Null for non-edit decisions and for rows logged before 0003.';
