-- Leakage (1): every Focus feature on D comes from a bulletin already PUBLISHED by D.
-- Independent re-check of the rule: the bulletin's statistic date must be in an earlier ISO week than D's
-- Monday release, i.e. Monday of the week after bulletin_date <= D, and its available_date <= D.
with f as (
    select date, 'fx_eoy' as ds, focus_fx_eoy_bulletin_date as b, focus_fx_eoy_available_date as a, focus_fx_eoy_median as v from {{ ref('features_daily') }}
    union all select date, 'fx_month', focus_fx_month_bulletin_date, focus_fx_month_available_date, focus_fx_month_median from {{ ref('features_daily') }}
    union all select date, 'selic', focus_selic_bulletin_date, focus_selic_available_date, focus_selic_eoy_median from {{ ref('features_daily') }} where not focus_selic_eoy_is_fallback
    union all select date, 'ipca', focus_ipca_bulletin_date, focus_ipca_available_date, focus_ipca_eoy_median from {{ ref('features_daily') }}
)
select *
from f
where v is not null
  and (b is null or a is null
       or a > date
       or b >= date
       or cast(date_trunc('week', b) as date) + 7 > date)
