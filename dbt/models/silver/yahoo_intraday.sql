-- Yahoo Finance 1h bars, cleaned. One row per (ticker, interval, ts_utc). Not used by gold yet.
-- Same quality filters as the daily model; a bar is partial when it has not ended yet at build time
-- (ts_utc + 1h > now, in UTC). Like the daily model, the rule does not depend on loaded_at.
select
    cast(ticker as varchar) as ticker,
    cast(interval as varchar) as interval,
    cast(ts_utc as timestamp) as ts_utc,
    cast(date_local as date) as date_local,
    cast(open as double) as open,
    cast(high as double) as high,
    cast(low as double) as low,
    cast(close as double) as close,
    cast(volume as bigint) as volume,
    cast(exchange_tz as varchar) as exchange_tz
from {{ source('bronze', 'yahoo_intraday') }}
where close is not null
  and coalesce(open, 0) <> 0 and coalesce(high, 0) <> 0 and coalesce(low, 0) <> 0
  and close between low and high
  and ts_utc + interval 1 hour <= cast(timezone('UTC', now()) as timestamp)
