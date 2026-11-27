-- Leakage (10): a return/change used on D reads the observation used on D and its predecessors in the series'
-- own sequence (1 back for *_ret_1d, 5 back for *_ret_5d / vix_chg_5d / dtwexbgs_ret_5obs). Every one of
-- those observations must already be available on D (silver available_date <= D). With real release dates
-- an older observation can be published after a newer one, so this is not implied by the level checks.
-- Phase 5.3 (`de`): vix and brent now come from the Yahoo closes ^VIX and BZ=F (no longer FRED VIXCLS /
-- DCOILBRENTEU), so their observation sequences are read from silver.yahoo_daily; the checks are unchanged.
with obs as (
    select 'dxy_ice' as k, date as obs_date, available_date from {{ ref('yahoo_daily') }} where ticker = 'DX-Y.NYB'
    union all select 'ibov', date, available_date from {{ ref('yahoo_daily') }} where ticker = '^BVSP'
    union all select 'ewz', date, available_date from {{ ref('yahoo_daily') }} where ticker = 'EWZ'
    union all select 'brent', date, available_date from {{ ref('yahoo_daily') }} where ticker = 'BZ=F'
    union all select 'vix', date, available_date from {{ ref('yahoo_daily') }} where ticker = '^VIX'
    union all select 'dtwexbgs', obs_date, available_date from {{ ref('fred') }} where series_id = 'DTWEXBGS' and value is not null
),
seq as (
    select *, row_number() over (partition by k order by obs_date) as n from obs
),
used as (
    select date, 'dxy_ice' as k, date - dxy_ice_age_days as obs_date, dxy_ice_ret_1d is not null as has1, dxy_ice_ret_5d is not null as has5 from {{ ref('features_daily') }}
    union all select date, 'ibov', date - ibov_age_days, ibov_ret_1d is not null, ibov_ret_5d is not null from {{ ref('features_daily') }}
    union all select date, 'ewz', date - ewz_age_days, ewz_ret_1d is not null, ewz_ret_5d is not null from {{ ref('features_daily') }}
    union all select date, 'brent', date - brent_age_days, brent_ret_1d is not null, brent_ret_5d is not null from {{ ref('features_daily') }}
    union all select date, 'vix', date - vix_age_days, false, vix_chg_5d is not null from {{ ref('features_daily') }}
    union all select date, 'dtwexbgs', dtwexbgs_obs_date, false, dtwexbgs_ret_5obs is not null from {{ ref('features_daily') }}
)
select u.date, u.k, u.obs_date, p.obs_date as input_obs_date, p.available_date as input_available_date
from used u
join seq s on s.k = u.k and s.obs_date = u.obs_date
join seq p on p.k = u.k
          and ((u.has1 and p.n between s.n - 1 and s.n) or (u.has5 and p.n between s.n - 5 and s.n))
where p.available_date > u.date
