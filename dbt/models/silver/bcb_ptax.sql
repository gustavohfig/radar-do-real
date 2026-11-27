-- PTAX (BCB SGS 1 = sell, 10813 = buy), one row per published date, Plano Real onwards.
-- Published at ~13h BRT on the same day -> available_date = date.
with sgs as (
    select series_code, date, value
    from {{ source('bronze', 'bcb_sgs') }}
    where series_code in (1, 10813)
      and date >= cast('{{ var("real_start_date") }}' as date)
),
pivoted as (
    select
        date,
        max(value) filter (where series_code = 1) as ptax_sell,
        max(value) filter (where series_code = 10813) as ptax_buy
    from sgs
    group by date
)
select
    cast(p.date as date) as date,
    cast(p.ptax_sell as double) as ptax_sell,
    cast(p.ptax_buy as double) as ptax_buy,
    -- 1994-07-01: administered opening parity (1.0000 / 0.9000), not a market price.
    p.date = date '1994-07-01' as is_regime_start_outlier,
    coalesce(c.is_dec31_repeat, false) as is_dec31_repeat,
    cast(case when p.date <> date '1994-07-01' then p.ptax_sell - p.ptax_buy end as double) as spread,
    cast(case when p.date <> date '1994-07-01'
         then 1e4 * (p.ptax_sell - p.ptax_buy) / ((p.ptax_sell + p.ptax_buy) / 2) end as double) as spread_bps,
    cast(p.date as date) as available_date
from pivoted p
left join {{ ref('calendar_br') }} c on c.date = p.date
