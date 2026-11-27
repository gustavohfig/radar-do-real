-- Leakage (9): the Brent observation used on D was already public before D's PTAX.
-- Phase 5.3: Brent is the ICE front-month future BZ=F (Yahoo), no longer the EIA spot via FRED (whose ALFRED
-- release dates proved unreliable). A BZ=F bar of day t settles at ~19:30 London on t, so it is public by
-- the PTAX (~13h BRT) of any later day. Independent re-check, straight from bronze.yahoo (not from
-- silver.yahoo_daily.available_date):
--   * the bar used (D - brent_age_days) is a clean bronze bar (close inside [low, high], O/H/L <> 0);
--   * it is dated strictly before D;
--   * it is the LATEST clean bar dated before D (no stale observation while a newer close was public).
with used as (
    select date, date - brent_age_days as obs_date
    from {{ ref('features_daily') }}
    where brent_age_days is not null
),
bars as (
    select date
    from {{ source('bronze', 'yahoo') }}
    where ticker = 'BZ=F'
      and close is not null and close between low and high
      and coalesce(open, 0) <> 0 and coalesce(high, 0) <> 0 and coalesce(low, 0) <> 0
)
select u.date, u.obs_date,
    case
        when not exists (select 1 from bars b where b.date = u.obs_date) then 'not a clean BZ=F bar'
        when u.obs_date >= u.date then 'bar not before D'
        else 'a newer bar was already public'
    end as reason
from used u
where not exists (select 1 from bars b where b.date = u.obs_date)
   or u.obs_date >= u.date
   or exists (select 1 from bars b where b.date > u.obs_date and b.date < u.date)
