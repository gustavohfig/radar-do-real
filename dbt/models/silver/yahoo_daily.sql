-- Yahoo Finance daily bars, cleaned. One row per (ticker, date), date = bar date in the exchange time zone.
-- Dropped: bars with open/high/low = 0, close outside [low, high], NULL close, ^BVSP before the Plano Real,
-- and the bar of the CURRENT exchange day at build time (partial). The partial-bar rule deliberately does not
-- use loaded_at: the bronze upsert keeps the old loaded_at when a re-read is identical, so a "loaded before the
-- close" rule could drop a valid bar forever (e.g. a shortened US session). A bar from a past day that was
-- partial when ingested is fixed by the next incremental run (10-day lookback re-reads it).
-- Availability: every ticker closes after the PTAX (13h BRT) -> usable from the next BR business day.
with src as (
    select
        ticker, date, open, high, low, close, adj_close, volume, currency, exchange_tz, loaded_at,
        cast(timezone(exchange_tz, now()) as date) as today_local
    from {{ source('bronze', 'yahoo') }}
),
clean as (
    select *
    from src
    where close is not null
      and coalesce(open, 0) <> 0 and coalesce(high, 0) <> 0 and coalesce(low, 0) <> 0
      and close between low and high
      and not (ticker = '^BVSP' and date < cast('{{ var("real_start_date") }}' as date))
      and date < today_local
),
bd as (
    select date as bd_date from {{ ref('calendar_br') }} where is_business_day
)
select
    cast(c.ticker as varchar) as ticker,
    cast(c.date as date) as date,
    cast(c.open as double) as open,
    cast(c.high as double) as high,
    cast(c.low as double) as low,
    cast(c.close as double) as close,
    cast(c.adj_close as double) as adj_close,
    cast(c.volume as bigint) as volume,
    cast(c.currency as varchar) as currency,
    cast(c.exchange_tz as varchar) as exchange_tz,
    cast(bd.bd_date as date) as available_date
from clean c
asof left join bd on bd.bd_date > c.date
