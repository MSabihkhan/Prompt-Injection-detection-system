-- One row per API call (app/api/monitoring.py): request rate, error rate and latency for Grafana.
-- No request body is stored. Safe to run more than once.

create table if not exists api_requests (
    id          bigint generated always as identity primary key,
    created_at  timestamptz not null default now(),
    method      text             not null,
    path        text             not null,
    status_code smallint         not null,
    latency_ms  double precision not null
);
create index if not exists api_requests_created_at_idx on api_requests (created_at);

alter table api_requests enable row level security;

-- service_role exists only on Supabase; the local docker Postgres (which runs this file at init) skips it.
do $$
begin
    if exists (select 1 from pg_roles where rolname = 'service_role') then
        grant select, insert on public.api_requests to service_role;
        grant usage, select on sequence api_requests_id_seq to service_role;
    end if;
end $$;
