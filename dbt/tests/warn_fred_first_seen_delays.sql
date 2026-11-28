{{ config(severity='warn') }}
-- Visibility, not a failure (post-Phase 8): FRED observations whose available_date was pushed later by our
-- own late first download (silver.fred.first_seen_available_date > first BR business day after release_date).
-- It happens when the daily routine misses days after a US release (CI incident, cron off). No leakage: the
-- value is only used after we saw it, so the gold just carries an older value / larger *_age_days for a few
-- days. The dbt log shows the count ("WARN n"); a recurring count means the schedule runs too early or fails.
with f as (
    select * from {{ ref('fred') }} where first_seen_available_date is not null
),
br_bd as (
    select date from {{ ref('calendar_br') }} where is_business_day
)
select f.series_id, f.obs_date, f.release_date, f.first_seen_at, f.first_seen_available_date, f.available_date,
    (select min(b.date) from br_bd b where b.date > f.release_date) as release_available_date
from f
where f.first_seen_available_date > (select min(b.date) from br_bd b where b.date > f.release_date)
