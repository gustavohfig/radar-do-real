-- IPCA monthly change (SGS 433), one row per reference month (dated day 1 of the month).
-- IBGE releases month M around day 8-12 of M+1 (09:00 BRT). Without the exact release date we use a
-- conservative rule: release_rule_date = day 15 of M+1, available_date = first BR business day >= that date.
with src as (
    select cast(date as date) as ref_month, value as ipca_mom_pct
    from {{ source('bronze', 'bcb_sgs') }}
    where series_code = 433
),
with_12m as (
    select
        ref_month,
        ipca_mom_pct,
        case when count(*) over w = 12
             then (exp(sum(ln(1 + ipca_mom_pct / 100)) over w) - 1) * 100 end as ipca_12m_pct
    from src
    window w as (order by ref_month rows between 11 preceding and current row)
),
rule as (
    select *, cast(ref_month + interval 1 month + interval 14 day as date) as release_rule_date
    from with_12m
    -- first month released inside the BRL calendar (June/1994 -> 15/07/1994)
    where ref_month >= date '1994-06-01'
),
bd as (
    select date as bd_date from {{ ref('calendar_br') }} where is_business_day
)
select
    cast(r.ref_month as date) as ref_month,
    cast(r.ipca_mom_pct as double) as ipca_mom_pct,
    cast(r.ipca_12m_pct as double) as ipca_12m_pct,
    cast(r.release_rule_date as date) as release_rule_date,
    cast(bd.bd_date as date) as available_date
from rule r
asof left join bd on bd.bd_date >= r.release_rule_date
