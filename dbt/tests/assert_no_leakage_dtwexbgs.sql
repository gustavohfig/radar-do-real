-- Leakage (3): the DTWEXBGS (weekly H.10) value used on D was published by D. The week of obs_date is
-- released on the following Monday at 16:15 ET (after the PTAX), so the earliest usable day is that
-- Tuesday: Monday-of-obs-week + 8 days <= D. Joining by obs_date would violate this.
select date, dtwexbgs_obs_date, dtwexbgs_available_date
from {{ ref('features_daily') }}
where dtwexbgs is not null
  and (dtwexbgs_available_date > date
       or cast(date_trunc('week', dtwexbgs_obs_date) as date) + 8 > date)
