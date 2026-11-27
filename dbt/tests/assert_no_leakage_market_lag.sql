-- Leakage (3b): every lagged market value used on D was already public before D's PTAX.
--   * Yahoo closes (DXY, Ibovespa, EWZ, and since Phase 5.3 also VIX ^VIX, Brent BZ=F and the 10y yield
--     ^TNX behind dgs10) and BR daily rates close/publish after the PTAX of their own day: the observation
--     used must be an actual clean bar of the ticker, dated strictly before D (age >= 1). Focus >= 3.
--   * FRED series still in the gold (DFF, DGS2, DTWEXBGS): checked against the FIRST PUBLICATION recorded in
--     bronze.fred_first_release (ALFRED): the observation used on D (D - *_age_days, or dtwexbgs_obs_date)
--     must have first_release_date < D (FRED releases land at/after 13h BRT, so the release day itself is
--     excluded). First vintages more than 30 days after the observation are the ALFRED bulk load (not a
--     publication) and are not checked here. Independently of ALFRED, the calendar rule (2nd US business day
--     after the observation; H.10: Monday after the week) is a floor: DFF/DGS2 ages are >= 3 and DTWEXBGS
--     >= 4 calendar days (rule + next BR business day).
--     The rule itself is recomputed in assert_fred_release_dates_consistent.
with used as (
    select date, 'DFF' as series_id, date - dff_age_days as obs_date from {{ ref('features_daily') }} where dff_age_days is not null
    union all select date, 'DGS2', date - dgs2_age_days from {{ ref('features_daily') }} where dgs2_age_days is not null
    union all select date, 'DTWEXBGS', dtwexbgs_obs_date from {{ ref('features_daily') }} where dtwexbgs_obs_date is not null
),
used_yahoo as (
    select date, '^TNX' as ticker, date - dgs10_age_days as obs_date from {{ ref('features_daily') }} where dgs10_age_days is not null
    union all select date, '^VIX', date - vix_age_days from {{ ref('features_daily') }} where vix_age_days is not null
    union all select date, 'BZ=F', date - brent_age_days from {{ ref('features_daily') }} where brent_age_days is not null
    union all select date, 'DX-Y.NYB', date - dxy_ice_age_days from {{ ref('features_daily') }} where dxy_ice_age_days is not null
    union all select date, '^BVSP', date - ibov_age_days from {{ ref('features_daily') }} where ibov_age_days is not null
    union all select date, 'EWZ', date - ewz_age_days from {{ ref('features_daily') }} where ewz_age_days is not null
),
first_release as (
    {{ first_release_select() }}
)
select u.date, u.series_id, u.obs_date, fr.first_release_date, 'used before its FRED first release' as reason
from used u
join first_release fr on fr.series_id = u.series_id and fr.obs_date = u.obs_date
where fr.first_release_date >= u.date
  and fr.first_release_date <= fr.obs_date + 30
union all
select u.date, u.series_id, u.obs_date, null, 'observation not before D'
from used u
where u.obs_date >= u.date
union all
select u.date, u.ticker, u.obs_date, null, 'Yahoo observation not before D or not a clean bar'
from used_yahoo u
where u.obs_date >= u.date
   or not exists (select 1 from {{ source('bronze', 'yahoo') }} b
                  where b.ticker = u.ticker and b.date = u.obs_date
                    and b.close between b.low and b.high and b.open <> 0 and b.high <> 0 and b.low <> 0)
union all
select date, null, null, null, 'age below the minimum'
from {{ ref('features_daily') }}
where cdi_age_days < 1 or dxy_ice_age_days < 1 or ibov_age_days < 1 or ewz_age_days < 1
   or dff_age_days < 3 or dgs2_age_days < 3 or dgs10_age_days < 1 or vix_age_days < 1
   or brent_age_days < 1 or dtwexbgs_age_days < 4 or focus_age_days < 3
