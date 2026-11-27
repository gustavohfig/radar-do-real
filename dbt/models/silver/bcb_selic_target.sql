-- Selic target (SGS 432, % p.a.), calendar days. The API ships future dates up to the next Copom meeting:
-- they are dropped here (date <= today in BRT). Changes take effect on the day after the Copom decision
-- (Wednesday evening -> Thursday), so the value dated D is public before D's PTAX: available_date = date.
select
    cast(date as date) as date,
    cast(value as double) as selic_target_pct_aa,
    cast(date as date) as available_date
from {{ source('bronze', 'bcb_sgs') }}
where series_code = 432
  and date <= {{ today_br() }}
