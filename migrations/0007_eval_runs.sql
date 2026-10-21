-- 0007_eval_runs: persisted results of `relay triage eval` and `relay evals replay`.
-- Until now these were only printed. One row per run, so the dashboard can show how the
-- numbers moved as prompts and rules changed. `config` is what was run, `metrics` is the
-- aggregate result: counts and rates only, never message text. Append-only like the other
-- event tables: a run is never edited; a re-run is a new row.

create table eval_runs (
    id            uuid primary key default gen_random_uuid(),
    kind          text not null check (kind in ('triage_eval', 'replay')),
    name          text not null,
    account_email text,
    config        jsonb not null default '{}',
    metrics       jsonb not null default '{}',
    created_at    timestamptz not null default now()
);
create index eval_runs_kind_created_at_idx on eval_runs (kind, created_at);

create trigger eval_runs_append_only
    before update or delete on eval_runs
    for each row execute function forbid_mutation();
create trigger eval_runs_no_truncate
    before truncate on eval_runs
    for each statement execute function forbid_mutation();

alter table eval_runs enable row level security;
