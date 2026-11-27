-- Leakage (8): rate levels without an *_age_days column (dgs2, selic_eff_aa) plus the other D-1 levels are
-- recomputed from silver as "latest observation with available_date <= D" (range join, no as-of) and that
-- observation must be dated strictly before D. Catches a same-day join (e.g. DGS2 by obs_date), which
-- assert_no_leakage_market_lag cannot see because dgs2 has no age column. Added by the reviewer (Phase 5).
-- Phase 5.2 (`de`): the forward-fill limit is now per series (FRED daily series use max_age_daily_fred = 14,
-- BCB rates keep max_age_daily_market = 10), so the window below uses each observation's own limit.
-- Phase 5.3 (`de`): dgs10 and vix now come from the Yahoo closes ^TNX and ^VIX (D-1, max_age_daily_market).
with obs as (
    select 'dgs2' as k, obs_date, available_date, value, {{ var('max_age_daily_fred') }} as max_age from {{ ref('fred') }} where series_id = 'DGS2' and value is not null
    union all
    select 'dgs10', date, available_date, close, {{ var('max_age_daily_market') }} from {{ ref('yahoo_daily') }} where ticker = '^TNX'
    union all
    select 'dff', obs_date, available_date, value, {{ var('max_age_daily_fred') }} from {{ ref('fred') }} where series_id = 'DFF' and value is not null
    union all
    select 'vix', date, available_date, close, {{ var('max_age_daily_market') }} from {{ ref('yahoo_daily') }} where ticker = '^VIX'
    union all
    select 'selic_eff_aa', date, available_date, selic_eff_pct_aa, {{ var('max_age_daily_market') }} from {{ ref('bcb_rates_daily') }} where selic_eff_pct_aa is not null
    union all
    select 'cdi_aa', date, available_date, cdi_pct_aa, {{ var('max_age_daily_market') }} from {{ ref('bcb_rates_daily') }} where cdi_pct_aa is not null
),
got as (
    select date, 'dgs2' as k, dgs2 as v from {{ ref('features_daily') }}
    union all select date, 'dgs10', dgs10 from {{ ref('features_daily') }}
    union all select date, 'dff', dff from {{ ref('features_daily') }}
    union all select date, 'vix', vix from {{ ref('features_daily') }}
    union all select date, 'selic_eff_aa', selic_eff_aa from {{ ref('features_daily') }}
    union all select date, 'cdi_aa', cdi_aa from {{ ref('features_daily') }}
),
expected as (
    select g.date, g.k, g.v, max(o.obs_date) as exp_obs_date, arg_max(o.value, o.obs_date) as exp_v
    from got g
    left join obs o
      on o.k = g.k
     and o.available_date <= g.date
     and o.obs_date >= g.date - o.max_age
    where g.v is not null
    group by all
)
select *
from expected
where exp_obs_date is null
   or exp_obs_date >= date
   or abs(v - exp_v) > 1e-12
