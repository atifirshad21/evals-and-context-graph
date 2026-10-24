-- 0015_held_drafts: a draft with open questions is held back from Gmail.
-- With ask-first drafting the agent does not save a Gmail draft while it still has
-- questions for the user; it logs a 'held' entry instead (no Gmail draft exists, so
-- gmail_draft_id is null). A held draft holds nothing in Gmail: the current Gmail draft for
-- a draft row is still its latest entry unless that entry is 'deleted' or 'held'.

alter table gmail_drafts alter column gmail_draft_id drop not null;
alter table gmail_drafts drop constraint gmail_drafts_action_check;
alter table gmail_drafts add constraint gmail_drafts_action_check
    check (action in ('created', 'replaced', 'deleted', 'held'));
alter table gmail_drafts add constraint gmail_drafts_held_has_no_id
    check ((action = 'held') = (gmail_draft_id is null));
