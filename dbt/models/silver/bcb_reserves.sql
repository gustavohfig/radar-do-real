-- International reserves (SGS 13621, US$ million), BR business days. Not used by gold yet.
-- Conservative availability: next BR business day after date.
with src as (
    select date, value
    from {{ source('bronze', 'bcb_sgs') }}
    where series_code = 13621
),
bd as (
    select date as bd_date from {{ ref('calendar_br') }} where is_business_day
)
select
    cast(s.date as date) as date,
    cast(s.value as double) as reserves_usd_mn,
    cast(bd.bd_date as date) as available_date
from src s
asof left join bd on bd.bd_date > s.date
