-- gold.features_daily: one row per BR business day D with a published PTAX (key = date).
-- Decision anchor: the PTAX fixing of D (~13h BRT). EVERY feature uses only information available by then:
--   * PTAX of D and earlier;
--   * any other series through its silver `available_date` (as-of join available_date <= D), with a
--     forward-fill limited to N calendar days (dbt vars max_age_*); older values become NULL;
--   * Yahoo closes (incl. VIX ^VIX, Brent BZ=F and the 10y yield ^TNX, which feeds `dgs10`) and BR daily
--     rates are therefore D-1 (they close/publish after 13h BRT); the FRED series (DFF, DGS2, DTWEXBGS) are
--     usable only from the first BR business day AFTER release_date = the later of the calendar rule and the
--     strict ALFRED first vintage (see silver.fred).
-- Targets (target_*) are the ONLY columns that look forward (D+1 / D+5 business days of the calendar).
-- They must never feed a feature; dbt/tests/assert_targets_match_calendar.sql,
-- assert_no_feature_correlates_with_target.sql and the assert_no_leakage_*.sql tests check this.
--
-- News features (Phase 4/6) will enter in the `news` CTE placeholder below: a silver model aggregated per
-- availability date (published_at_utc converted to BRT, cut at 13h of D) joined with `available_date <= D`.
with cal as (
    select date, business_day_seq
    from {{ ref('calendar_br') }}
    where is_business_day and not is_projected
),
cal_all as (
    select date, business_day_seq from {{ ref('calendar_br') }} where is_business_day
),
ptax as (
    select
        c.date,
        c.business_day_seq,
        p.ptax_sell,
        p.ptax_buy,
        p.spread,
        p.spread_bps,
        -- the 1994-07-01 administered parity is not used as a price (returns touching it are NULL)
        case when not p.is_regime_start_outlier then ln(p.ptax_sell) end as log_p,
        case when not p.is_regime_start_outlier then p.ptax_sell end as p_clean
    from cal c
    join {{ ref('bcb_ptax') }} p on p.date = c.date
),
ptax_feat as (
    select
        *,
        log_p - lag(log_p, 1) over w as ret_1d,
        log_p - lag(log_p, 5) over w as ret_5d,
        log_p - lag(log_p, 21) over w as ret_21d,
        avg(p_clean) over w21 as ma21,
        count(p_clean) over w21 as n21,
        avg(p_clean) over w63 as ma63,
        count(p_clean) over w63 as n63,
        lead(log_p, 1) over w - log_p as target_ret_1d,
        lead(log_p, 5) over w - log_p as target_ret_5d
    from ptax
    window
        w as (order by business_day_seq),
        w21 as (order by business_day_seq rows between 20 preceding and current row),
        w63 as (order by business_day_seq rows between 62 preceding and current row)
),
ptax_vol as (
    select
        *,
        stddev_samp(ret_1d) over w21 * sqrt(252) as vol_21d,
        count(ret_1d) over w21 as nvol21
    from ptax_feat
    window w21 as (order by business_day_seq rows between 20 preceding and current row)
),
keys as (
    select distinct series_key from {{ ref('int_series_long') }}
),
series_asof as (
    -- For each D and series: the MOST RECENT observation already available on D (available_date <= D),
    -- within the forward-fill limit. A range join instead of an as-of on available_date: with real release
    -- dates availability is not monotone in obs_date (an older observation can be released after a newer
    -- one), and an as-of would then pick the older value.
    select c.date, s.*
    from cal c
    join {{ ref('int_series_long') }} s
      on s.available_date <= c.date
     and s.obs_date >= c.date - s.max_age_days
    qualify row_number() over (partition by c.date, s.series_key order by s.obs_date desc) = 1
),
series_ok as (
    -- forward-fill limit already applied in the join (calendar days between obs_date and D <= max_age_days);
    -- a return/change is NULL while one of the observations it reads is not public yet on D
    select
        * replace (
            case when ret_1_available_date <= date then ret_1 end as ret_1,
            case when ret_5_available_date <= date then ret_5 end as ret_5,
            case when ret_5_available_date <= date then chg_5 end as chg_5
        ),
        date - obs_date as age_days
    from series_asof
),
series_wide as (
    select
        date,
        max(value) filter (where series_key = 'selic_target') as selic_target,
        max(value) filter (where series_key = 'selic_eff_aa') as selic_eff_aa,
        max(value) filter (where series_key = 'cdi_aa') as cdi_aa,
        max(age_days) filter (where series_key = 'cdi_aa') as cdi_age_days,
        max(value) filter (where series_key = 'dff') as dff,
        max(age_days) filter (where series_key = 'dff') as dff_age_days,
        max(value) filter (where series_key = 'dgs2') as dgs2,
        max(age_days) filter (where series_key = 'dgs2') as dgs2_age_days,
        max(value) filter (where series_key = 'dgs10') as dgs10,
        max(age_days) filter (where series_key = 'dgs10') as dgs10_age_days,
        max(value) filter (where series_key = 'dtwexbgs') as dtwexbgs,
        max(ret_5) filter (where series_key = 'dtwexbgs') as dtwexbgs_ret_5obs,
        max(obs_date) filter (where series_key = 'dtwexbgs') as dtwexbgs_obs_date,
        max(available_date) filter (where series_key = 'dtwexbgs') as dtwexbgs_available_date,
        max(age_days) filter (where series_key = 'dtwexbgs') as dtwexbgs_age_days,
        max(ret_1) filter (where series_key = 'dxy_ice') as dxy_ice_ret_1d,
        max(ret_5) filter (where series_key = 'dxy_ice') as dxy_ice_ret_5d,
        max(age_days) filter (where series_key = 'dxy_ice') as dxy_ice_age_days,
        max(value) filter (where series_key = 'vix') as vix,
        max(chg_5) filter (where series_key = 'vix') as vix_chg_5d,
        max(age_days) filter (where series_key = 'vix') as vix_age_days,
        max(ret_1) filter (where series_key = 'brent') as brent_ret_1d,
        max(ret_5) filter (where series_key = 'brent') as brent_ret_5d,
        max(age_days) filter (where series_key = 'brent') as brent_age_days,
        max(ret_1) filter (where series_key = 'ibov') as ibov_ret_1d,
        max(ret_5) filter (where series_key = 'ibov') as ibov_ret_5d,
        max(age_days) filter (where series_key = 'ibov') as ibov_age_days,
        max(ret_1) filter (where series_key = 'ewz') as ewz_ret_1d,
        max(ret_5) filter (where series_key = 'ewz') as ewz_ret_5d,
        max(age_days) filter (where series_key = 'ewz') as ewz_age_days
    from series_ok
    group by date
),
ipca as (
    select c.date, i.ref_month, i.ipca_mom_pct, i.ipca_12m_pct, i.available_date
    from cal c
    asof left join {{ ref('bcb_ipca') }} i on i.available_date <= c.date
),
focus as (
    select f.*,
        f.date - f.focus_fx_eoy_bulletin_date <= {{ var('max_age_focus') }} as fx_eoy_ok,
        f.date - f.focus_fx_month_bulletin_date <= {{ var('max_age_focus') }} as fx_month_ok,
        f.date - f.focus_selic_bulletin_date <= {{ var('max_age_focus') }} as selic_ok,
        f.date - f.focus_ipca_bulletin_date <= {{ var('max_age_focus') }} as ipca_ok
    from {{ ref('int_focus_daily') }} f
),
-- news: placeholder for Phase 4/6 (no dependency yet)
joined as (
    select
        p.date,
        cast(dayofweek(p.date) as integer) as day_of_week,
        -- PTAX (D)
        p.ptax_sell,
        p.ptax_buy,
        p.ret_1d as fx_ret_1d,
        p.ret_5d as fx_ret_5d,
        p.ret_21d as fx_ret_21d,
        case when p.nvol21 = 21 then p.vol_21d end as fx_vol_21d,
        case when p.n21 = 21 then ln(p.p_clean / p.ma21) end as fx_dist_ma21,
        case when p.n63 = 63 then ln(p.p_clean / p.ma63) end as fx_dist_ma63,
        p.spread as fx_spread,
        p.spread_bps as fx_spread_bps,
        -- BR rates
        s.selic_target,
        s.selic_eff_aa,
        s.cdi_aa,
        s.cdi_age_days,
        -- US rates: DFF/DGS2 from FRED (after release_date), dgs10 = ^TNX close (D-1)
        s.dff,
        s.dff_age_days,
        s.dgs2,
        s.dgs2_age_days,
        s.dgs10,
        s.dgs10_age_days,
        s.dgs10 - s.dgs2 as us_slope_10y_2y,
        s.selic_target - s.dff as diff_selic_dff,
        s.cdi_aa - s.dff as diff_cdi_dff,
        s.selic_target - s.dgs2 as diff_selic_dgs2,
        -- global
        s.dtwexbgs,
        s.dtwexbgs_ret_5obs,
        s.dtwexbgs_obs_date,
        s.dtwexbgs_available_date,
        s.dtwexbgs_age_days,
        s.dxy_ice_ret_1d,
        s.dxy_ice_ret_5d,
        s.dxy_ice_age_days,
        s.vix,
        s.vix_chg_5d,
        s.vix_age_days,
        s.brent_ret_1d,
        s.brent_ret_5d,
        s.brent_age_days,
        s.ibov_ret_1d,
        s.ibov_ret_5d,
        s.ibov_age_days,
        s.ewz_ret_1d,
        s.ewz_ret_5d,
        s.ewz_age_days,
        -- Focus
        case when f.fx_eoy_ok then f.focus_fx_eoy_median end as focus_fx_eoy_median,
        case when f.fx_eoy_ok then ln(f.focus_fx_eoy_median / p.p_clean) end as focus_fx_eoy_gap,
        case when f.fx_month_ok then f.focus_fx_month_median end as focus_fx_month_median,
        case when f.fx_month_ok then ln(f.focus_fx_month_median / p.p_clean) end as focus_fx_month_gap,
        case when f.fx_month_ok then f.focus_fx_month_reference end as focus_fx_month_reference,
        -- after the last Copom meeting of the year the Focus drops the current-year Selic (it is already
        -- known): fall back to the Selic target in force on D and flag it
        case when f.selic_ok then coalesce(f.focus_selic_eoy_median, s.selic_target) end as focus_selic_eoy_median,
        f.selic_ok and f.focus_selic_eoy_median is null and s.selic_target is not null as focus_selic_eoy_is_fallback,
        case when f.ipca_ok then f.focus_ipca_eoy_median end as focus_ipca_eoy_median,
        case when f.ipca_ok then s.selic_target - f.focus_ipca_eoy_median end as real_rate_exante,
        f.focus_fx_eoy_bulletin_date,
        f.focus_fx_eoy_available_date,
        f.focus_fx_month_bulletin_date,
        f.focus_fx_month_available_date,
        f.focus_selic_bulletin_date,
        f.focus_selic_available_date,
        f.focus_ipca_bulletin_date,
        f.focus_ipca_available_date,
        p.date - f.focus_fx_eoy_bulletin_date as focus_age_days,
        -- IPCA (last released by D)
        case when p.date - i.available_date <= {{ var('max_age_ipca_days_since_release') }} then i.ipca_mom_pct end as ipca_mom_pct,
        case when p.date - i.available_date <= {{ var('max_age_ipca_days_since_release') }} then i.ipca_12m_pct end as ipca_12m_pct,
        i.ref_month as ipca_ref_month,
        i.available_date as ipca_available_date,
        p.date - i.available_date as ipca_days_since_release,
        -- targets (forward-looking, NOT features)
        t1.date as target_date_1d,
        t5.date as target_date_5d,
        p.target_ret_1d,
        p.target_ret_5d,
        case when p.target_ret_1d is not null then p.target_ret_1d > 0 end as target_up_1d,
        case when p.target_ret_5d is not null then p.target_ret_5d > 0 end as target_up_5d
    from ptax_vol p
    left join series_wide s on s.date = p.date
    left join focus f on f.date = p.date
    left join ipca i on i.date = p.date
    left join cal_all t1 on t1.business_day_seq = p.business_day_seq + 1
    left join cal_all t5 on t5.business_day_seq = p.business_day_seq + 5
)
select
    cast(date as date) as date,
    day_of_week,
    cast(ptax_sell as double) as ptax_sell,
    cast(ptax_buy as double) as ptax_buy,
    cast(fx_ret_1d as double) as fx_ret_1d,
    cast(fx_ret_5d as double) as fx_ret_5d,
    cast(fx_ret_21d as double) as fx_ret_21d,
    cast(fx_vol_21d as double) as fx_vol_21d,
    cast(fx_dist_ma21 as double) as fx_dist_ma21,
    cast(fx_dist_ma63 as double) as fx_dist_ma63,
    cast(fx_spread as double) as fx_spread,
    cast(fx_spread_bps as double) as fx_spread_bps,
    cast(selic_target as double) as selic_target,
    cast(selic_eff_aa as double) as selic_eff_aa,
    cast(cdi_aa as double) as cdi_aa,
    cast(cdi_age_days as integer) as cdi_age_days,
    cast(dff as double) as dff,
    cast(dff_age_days as integer) as dff_age_days,
    cast(dgs2 as double) as dgs2,
    cast(dgs2_age_days as integer) as dgs2_age_days,
    cast(dgs10 as double) as dgs10,
    cast(dgs10_age_days as integer) as dgs10_age_days,
    cast(us_slope_10y_2y as double) as us_slope_10y_2y,
    cast(diff_selic_dff as double) as diff_selic_dff,
    cast(diff_cdi_dff as double) as diff_cdi_dff,
    cast(diff_selic_dgs2 as double) as diff_selic_dgs2,
    cast(dtwexbgs as double) as dtwexbgs,
    cast(dtwexbgs_ret_5obs as double) as dtwexbgs_ret_5obs,
    cast(dtwexbgs_obs_date as date) as dtwexbgs_obs_date,
    cast(dtwexbgs_available_date as date) as dtwexbgs_available_date,
    cast(dtwexbgs_age_days as integer) as dtwexbgs_age_days,
    cast(dxy_ice_ret_1d as double) as dxy_ice_ret_1d,
    cast(dxy_ice_ret_5d as double) as dxy_ice_ret_5d,
    cast(dxy_ice_age_days as integer) as dxy_ice_age_days,
    cast(vix as double) as vix,
    cast(vix_chg_5d as double) as vix_chg_5d,
    cast(vix_age_days as integer) as vix_age_days,
    cast(brent_ret_1d as double) as brent_ret_1d,
    cast(brent_ret_5d as double) as brent_ret_5d,
    cast(brent_age_days as integer) as brent_age_days,
    cast(ibov_ret_1d as double) as ibov_ret_1d,
    cast(ibov_ret_5d as double) as ibov_ret_5d,
    cast(ibov_age_days as integer) as ibov_age_days,
    cast(ewz_ret_1d as double) as ewz_ret_1d,
    cast(ewz_ret_5d as double) as ewz_ret_5d,
    cast(ewz_age_days as integer) as ewz_age_days,
    cast(focus_fx_eoy_median as double) as focus_fx_eoy_median,
    cast(focus_fx_eoy_gap as double) as focus_fx_eoy_gap,
    cast(focus_fx_month_median as double) as focus_fx_month_median,
    cast(focus_fx_month_gap as double) as focus_fx_month_gap,
    cast(focus_fx_month_reference as date) as focus_fx_month_reference,
    cast(focus_selic_eoy_median as double) as focus_selic_eoy_median,
    coalesce(focus_selic_eoy_is_fallback, false) as focus_selic_eoy_is_fallback,
    cast(focus_ipca_eoy_median as double) as focus_ipca_eoy_median,
    cast(real_rate_exante as double) as real_rate_exante,
    cast(focus_fx_eoy_bulletin_date as date) as focus_fx_eoy_bulletin_date,
    cast(focus_fx_eoy_available_date as date) as focus_fx_eoy_available_date,
    cast(focus_fx_month_bulletin_date as date) as focus_fx_month_bulletin_date,
    cast(focus_fx_month_available_date as date) as focus_fx_month_available_date,
    cast(focus_selic_bulletin_date as date) as focus_selic_bulletin_date,
    cast(focus_selic_available_date as date) as focus_selic_available_date,
    cast(focus_ipca_bulletin_date as date) as focus_ipca_bulletin_date,
    cast(focus_ipca_available_date as date) as focus_ipca_available_date,
    cast(focus_age_days as integer) as focus_age_days,
    cast(ipca_mom_pct as double) as ipca_mom_pct,
    cast(ipca_12m_pct as double) as ipca_12m_pct,
    cast(ipca_ref_month as date) as ipca_ref_month,
    cast(ipca_available_date as date) as ipca_available_date,
    cast(ipca_days_since_release as integer) as ipca_days_since_release,
    -- ML filter: every main feature present (targets excluded on purpose)
    (fx_ret_1d is not null and fx_ret_5d is not null and fx_ret_21d is not null and fx_vol_21d is not null
     and fx_dist_ma21 is not null and fx_dist_ma63 is not null and fx_spread is not null
     and selic_target is not null and cdi_aa is not null and dff is not null and dgs2 is not null
     and dgs10 is not null and dtwexbgs is not null and dxy_ice_ret_1d is not null and vix is not null
     and brent_ret_1d is not null and ibov_ret_1d is not null and ewz_ret_1d is not null
     and focus_fx_eoy_median is not null and focus_fx_month_median is not null
     and focus_selic_eoy_median is not null and focus_ipca_eoy_median is not null
     and ipca_12m_pct is not null) as is_complete,
    cast(target_date_1d as date) as target_date_1d,
    cast(target_date_5d as date) as target_date_5d,
    cast(target_ret_1d as double) as target_ret_1d,
    cast(target_ret_5d as double) as target_ret_5d,
    target_up_1d,
    target_up_5d
from joined
order by date
