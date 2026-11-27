-- Leakage (7): the return/change features of the non-PTAX series are recomputed straight from silver, over
-- each series' own observation sequence, ending at the observation used on D (D - *_age_days, or
-- dtwexbgs_obs_date). That observation must be dated strictly before D. A return computed with lead() or over
-- a later observation fails here. Added by the reviewer (Phase 5).
-- Phase 5.3 (`de`): vix and brent now come from the Yahoo closes ^VIX and BZ=F (no longer FRED VIXCLS /
-- DCOILBRENTEU), so their observation sequences are read from silver.yahoo_daily; the checks are unchanged.
with obs as (
    select 'dxy_ice' as k, date as obs_date, close as v from {{ ref('yahoo_daily') }} where ticker = 'DX-Y.NYB'
    union all
    select 'ibov', date, close from {{ ref('yahoo_daily') }} where ticker = '^BVSP'
    union all
    select 'ewz', date, close from {{ ref('yahoo_daily') }} where ticker = 'EWZ'
    union all
    select 'brent', date, close from {{ ref('yahoo_daily') }} where ticker = 'BZ=F'
    union all
    select 'vix', date, close from {{ ref('yahoo_daily') }} where ticker = '^VIX'
    union all
    select 'dtwexbgs', obs_date, value from {{ ref('fred') }} where series_id = 'DTWEXBGS' and value is not null
),
seq as (
    select *, row_number() over (partition by k order by obs_date) as n from obs
),
used as (
    select date, 'dxy_ice' as k, date - dxy_ice_age_days as obs_date, dxy_ice_ret_1d as r1, dxy_ice_ret_5d as r5, null::double as c5
    from {{ ref('features_daily') }} where dxy_ice_age_days is not null
    union all
    select date, 'ibov', date - ibov_age_days, ibov_ret_1d, ibov_ret_5d, null
    from {{ ref('features_daily') }} where ibov_age_days is not null
    union all
    select date, 'ewz', date - ewz_age_days, ewz_ret_1d, ewz_ret_5d, null
    from {{ ref('features_daily') }} where ewz_age_days is not null
    union all
    select date, 'brent', date - brent_age_days, brent_ret_1d, brent_ret_5d, null
    from {{ ref('features_daily') }} where brent_age_days is not null
    union all
    select date, 'vix', date - vix_age_days, null, null, vix_chg_5d
    from {{ ref('features_daily') }} where vix_age_days is not null
    union all
    select date, 'dtwexbgs', dtwexbgs_obs_date, null, dtwexbgs_ret_5obs, null
    from {{ ref('features_daily') }} where dtwexbgs_obs_date is not null
),
cmp as (
    select
        u.date, u.k, u.obs_date, s.n is null as obs_not_found,
        u.r1, ln(s.v / s1.v) as exp_r1,
        u.r5, ln(s.v / s5.v) as exp_r5,
        u.c5, s.v - s5.v as exp_c5
    from used u
    left join seq s on s.k = u.k and s.obs_date = u.obs_date
    left join seq s1 on s1.k = u.k and s1.n = s.n - 1
    left join seq s5 on s5.k = u.k and s5.n = s.n - 5
)
select *
from cmp
where obs_not_found
   or obs_date >= date
   or (r1 is not null and (exp_r1 is null or abs(r1 - exp_r1) > 1e-9))
   or (r5 is not null and (exp_r5 is null or abs(r5 - exp_r5) > 1e-9))
   or (c5 is not null and (exp_c5 is null or abs(c5 - exp_c5) > 1e-9))
