-- 0014_ratings: the user's own 1-5 ratings of how much a draft reads like they wrote it.
--
-- The rubric judge now scores voice (does the draft sound like the user). A model's opinion
-- of voice is only worth acting on once it agrees with the user's, so the user rates drafts
-- (`relay evals rate`) and `relay evals calibrate` compares the judge's voice_match with
-- those ratings and stores the result as an eval_runs row of kind 'calibration'. Only a
-- passing calibration lets the voice score drive revisions and style learning.
--
-- Rows are never updated: a changed mind is a newer row for the same draft (the latest one
-- counts). Ratings hold the user's note, which can quote their mail; RLS is on.

create table draft_ratings (
    id         uuid primary key default gen_random_uuid(),
    draft_id   uuid not null references drafts (id),
    rating     int not null check (rating between 1 and 5),
    note       text,
    rater      text not null default 'user',
    created_at timestamptz default clock_timestamp()
);
create index draft_ratings_draft_id_idx on draft_ratings (draft_id);

create trigger draft_ratings_append_only
    before update or delete on draft_ratings
    for each row execute function forbid_mutation();
create trigger draft_ratings_no_truncate
    before truncate on draft_ratings
    for each statement execute function forbid_mutation();

alter table draft_ratings enable row level security;

-- eval_runs learns the 'calibration' kind. Rows written inside one transaction must still
-- sort (the newest calibration decides whether voice is trusted), so created_at moves from
-- now() to clock_timestamp() like the other event tables.
alter table eval_runs drop constraint eval_runs_kind_check;
alter table eval_runs
    add constraint eval_runs_kind_check check (kind in ('triage_eval', 'replay', 'calibration'));
alter table eval_runs alter column created_at set default clock_timestamp();
