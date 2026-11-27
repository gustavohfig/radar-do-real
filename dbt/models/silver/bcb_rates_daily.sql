-- Daily BR rates on BR business days: effective Selic (SGS 11, % p.d.; SGS 1178, % p.a. base 252) and CDI
-- (SGS 12, % p.d.), Plano Real onwards. CDI annualized here: ((1 + d/100)^252 - 1) * 100.
-- The rate of day d is only published after d's close (evening of d / next morning), so it is usable from the
-- next BR business day after d (available_date = first business day > date).
with sgs as (
    select series_code, date, value
    from {{ source('bronze', 'bcb_sgs') }}
    where series_code in (11, 1178, 12)
      and date >= cast('{{ var("real_start_date") }}' as date)
),
pivoted as (
    select
        date,
        max(value) filter (where series_code = 11) as selic_eff_pct_ad,
        max(value) filter (where series_code = 1178) as selic_eff_pct_aa,
        max(value) filter (where series_code = 12) as cdi_pct_ad
    from sgs
    group by date
),
bd as (
    select date as bd_date from {{ ref('calendar_br') }} where is_business_day
)
select
    cast(p.date as date) as date,
    cast(p.selic_eff_pct_ad as double) as selic_eff_pct_ad,
    cast(p.selic_eff_pct_aa as double) as selic_eff_pct_aa,
    cast(p.cdi_pct_ad as double) as cdi_pct_ad,
    cast((power(1 + p.cdi_pct_ad / 100, 252) - 1) * 100 as double) as cdi_pct_aa,
    cast(bd.bd_date as date) as available_date
from pivoted p
asof left join bd on bd.bd_date > p.date
