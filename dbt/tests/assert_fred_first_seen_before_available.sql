-- Independent audit of the FRED release dates (Phase 5.3). ALFRED vintages are FRED's own metadata; the bronze
-- JSON files are our own record: bronze.fred_first_seen.first_seen_at = first time our ingestion downloaded
-- the value (UTC). A value cannot have been usable before we saw it, so for every FRED observation that the
-- gold uses (DFF, DGS2, DTWEXBGS) or could use (all series of silver.fred), available_date must be >= the
-- first BR business day strictly after the BRT date of first_seen_at (the day of the download never counts,
-- whatever the hour: conservative).
-- Scope: only observations dated on/after var first_seen_audit_start ("daqui para frente"). Everything older
-- was first seen by the 26/11/2026 backfill, decades after its publication, so first_seen_at says nothing
-- about it; those rows are only recorded (silver.fred.first_seen_at). Observations never seen with a value
-- (first_seen_at NULL) are not audited: they are not in bronze either.
-- Post-Phase 8: silver.fred now FLOORS available_date at this very date (a late download only makes the value
-- older in gold, see warn_fred_first_seen_delays), so this test can no longer fail "forever" after a missed
-- run; it stays as the guard that the floor is applied (remove the greatest() in fred.sql and it fails).
with f as (
    select series_id, obs_date, available_date, first_seen_at,
        cast(timezone('America/Sao_Paulo', timezone('UTC', first_seen_at)) as date) as first_seen_date_br
    from {{ ref('fred') }}
    where first_seen_at is not null
      and obs_date >= cast('{{ var("first_seen_audit_start") }}' as date)
),
br_bd as (
    select date from {{ ref('calendar_br') }} where is_business_day
)
select f.*, (select min(b.date) from br_bd b where b.date > f.first_seen_date_br) as min_available_date
from f
where f.available_date < (select min(b.date) from br_bd b where b.date > f.first_seen_date_br)
