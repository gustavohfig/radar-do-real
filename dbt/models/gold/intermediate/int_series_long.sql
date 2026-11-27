-- All non-PTAX numeric series in long format, each row with the date it becomes usable (available_date).
-- Returns/changes are computed over the series' OWN observation sequence (previous valid observation),
-- before any join to the BR calendar, so they never look past obs_date.
-- When several observations share one available_date (e.g. a whole H.10 week, or Fri/Sat/Sun of DFF), only
-- the latest obs_date is kept (the gold picks, per D, the most recent observation already available).
with obs as (
    select 'dtwexbgs' as series_key, obs_date, available_date, value, {{ var('max_age_weekly_fred') }} as max_age_days
    from {{ ref('fred') }} where series_id = 'DTWEXBGS' and value is not null
    union all
    select 'dgs2', obs_date, available_date, value, {{ var('max_age_daily_fred') }}
    from {{ ref('fred') }} where series_id = 'DGS2' and value is not null
    union all
    select 'dff', obs_date, available_date, value, {{ var('max_age_daily_fred') }}
    from {{ ref('fred') }} where series_id = 'DFF' and value is not null
    union all
    -- Phase 5.3: the market series come from observable closing prices (Yahoo), not from FRED, whose vintage
    -- dates are not publication times. A close of day t (exchange calendar) is public long before the PTAX of
    -- the next BR business day: available_date = next BR business day after t (silver.yahoo_daily).
    -- dgs10 keeps its name (gold contract, ML, explain.py) but is the Cboe 10y yield index ^TNX.
    select 'dgs10', date, available_date, close, {{ var('max_age_daily_market') }}
    from {{ ref('yahoo_daily') }} where ticker = '^TNX'
    union all
    select 'vix', date, available_date, close, {{ var('max_age_daily_market') }}
    from {{ ref('yahoo_daily') }} where ticker = '^VIX'
    union all
    -- Brent: ICE front-month future BZ=F (starts 2007-07-30; one 17-day hole in Apr/2009), own age limit
    select 'brent', date, available_date, close, {{ var('max_age_brent') }}
    from {{ ref('yahoo_daily') }} where ticker = 'BZ=F'
    union all
    select 'dxy_ice', date, available_date, close, {{ var('max_age_daily_market') }}
    from {{ ref('yahoo_daily') }} where ticker = 'DX-Y.NYB'
    union all
    select 'ibov', date, available_date, close, {{ var('max_age_daily_market') }}
    from {{ ref('yahoo_daily') }} where ticker = '^BVSP'
    union all
    select 'ewz', date, available_date, close, {{ var('max_age_daily_market') }}
    from {{ ref('yahoo_daily') }} where ticker = 'EWZ'
    union all
    select 'selic_eff_aa', date, available_date, selic_eff_pct_aa, {{ var('max_age_daily_market') }}
    from {{ ref('bcb_rates_daily') }} where selic_eff_pct_aa is not null
    union all
    select 'cdi_aa', date, available_date, cdi_pct_aa, {{ var('max_age_daily_market') }}
    from {{ ref('bcb_rates_daily') }} where cdi_pct_aa is not null
    union all
    select 'selic_target', date, available_date, selic_target_pct_aa, {{ var('max_age_selic_target') }}
    from {{ ref('bcb_selic_target') }}
),
with_changes as (
    select
        *,
        case when value > 0 and lag(value, 1) over w > 0 then ln(value / lag(value, 1) over w) end as ret_1,
        case when value > 0 and lag(value, 5) over w > 0 then ln(value / lag(value, 5) over w) end as ret_5,
        value - lag(value, 5) over w as chg_5,
        -- with release dates an older observation can be published AFTER a newer one (e.g. a late ALFRED
        -- vintage next to a calendar-rule date): a return may only be used once every observation it reads
        -- is public, so it carries the latest available_date among them
        max(available_date) over (partition by series_key order by obs_date rows between 1 preceding and current row)
            as ret_1_available_date,
        max(available_date) over (partition by series_key order by obs_date rows between 5 preceding and current row)
            as ret_5_available_date
    from obs
    where available_date is not null
    window w as (partition by series_key order by obs_date)
)
select
    cast(series_key as varchar) as series_key,
    cast(obs_date as date) as obs_date,
    cast(available_date as date) as available_date,
    cast(value as double) as value,
    cast(ret_1 as double) as ret_1,
    cast(ret_5 as double) as ret_5,
    cast(chg_5 as double) as chg_5,
    cast(ret_1_available_date as date) as ret_1_available_date,
    cast(ret_5_available_date as date) as ret_5_available_date,
    cast(max_age_days as integer) as max_age_days
from with_changes
qualify row_number() over (partition by series_key, available_date order by obs_date desc) = 1
