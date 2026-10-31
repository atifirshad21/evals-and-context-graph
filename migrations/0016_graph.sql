-- 0016_graph: a small typed graph that connects threads about the same thing.
--
-- Relay stores threads, people, meetings and decisions, but nothing tied two threads about
-- the same application together: a rejection in one thread was invisible to the others.
-- graph_nodes holds organizations and opportunities (an application or a conversation with
-- an organization, optionally for one role). graph_edges holds the typed links:
--
--   thread  -ABOUT->    opportunity      the thread is about this application or conversation
--   opportunity -AT->   organization     whose opportunity it is
--   person  -WORKS_AT-> organization     a counterpart who writes from the organization's domain
--   message -CLOSES->   opportunity      the message (a rejection) closes the opportunity
--
-- Both tables are append-only. Nodes never change: a new domain for an organization is not
-- written back, it is derived at read time from the mail linked to its opportunities
-- (attrs.domains holds the domains seen when the node was created). The current state of an
-- edge is its latest row per (src_kind, src_id, rel, dst_kind, dst_id); a row with
-- active = false retracts it. valid_from is when the fact became true in the mail (the
-- thread's first message, the rejection's sent_at), created_at is when the row was written.
-- Edge endpoints are polymorphic, so they carry no foreign keys. Both timestamps default to
-- clock_timestamp(), not now(), so rows written in one transaction still sort.
--
-- Organization key: the normalised name (lowercase, alphanumerics and single spaces, trailing
-- legal suffixes such as inc, llc, ltd, ai removed). Opportunity key:
-- '<org key>|<application|conversation>|<role key or general>'.

create table graph_nodes (
    id         uuid primary key default gen_random_uuid(),
    kind       text not null check (kind in ('organization', 'opportunity')),
    key        text not null,
    label      text not null,
    attrs      jsonb not null default '{}',
    created_at timestamptz not null default clock_timestamp(),
    unique (kind, key)
);

create table graph_edges (
    id             uuid primary key default gen_random_uuid(),
    src_kind       text not null check (src_kind in ('thread', 'person', 'message', 'opportunity')),
    src_id         uuid not null,
    rel            text not null check (rel in ('ABOUT', 'AT', 'WORKS_AT', 'CLOSES')),
    dst_kind       text not null check (dst_kind in ('organization', 'opportunity')),
    dst_id         uuid not null,
    valid_from     timestamptz not null,
    active         boolean not null default true,   -- false retracts the edge
    method         text not null check (method in ('rule', 'model', 'manual')),
    evidence       text,                            -- e.g. the rejection phrase
    model          text,
    prompt_version text,
    created_at     timestamptz not null default clock_timestamp()
);

create index graph_edges_src_idx on graph_edges (src_kind, src_id, rel, created_at desc);
create index graph_edges_dst_idx on graph_edges (dst_kind, dst_id, rel);

create trigger graph_nodes_append_only
    before update or delete on graph_nodes
    for each row execute function forbid_mutation();
create trigger graph_nodes_no_truncate
    before truncate on graph_nodes
    for each statement execute function forbid_mutation();
create trigger graph_edges_append_only
    before update or delete on graph_edges
    for each row execute function forbid_mutation();
create trigger graph_edges_no_truncate
    before truncate on graph_edges
    for each statement execute function forbid_mutation();

alter table graph_nodes enable row level security;
alter table graph_edges enable row level security;
