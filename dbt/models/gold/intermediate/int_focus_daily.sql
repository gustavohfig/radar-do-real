-- Focus expectations as known on each BR business day D (calc_base = 0, the series with the longest history).
-- For each dataset, the bulletin used on D is the LATEST bulletin_date whose available_date <= D; the
-- reference is then chosen inside that single bulletin (never mixing references from older bulletins):
--   annual_*       -> reference_year = year(D)
--   monthly_cambio -> nearest reference_month >= month of D
with cal as (
    select date from {{ ref('calendar_br') }} where is_business_day and not is_projected
),
focus as (
    select * from {{ ref('bcb_focus') }}
    where calc_base = 0 and median is not null and available_date is not null
      and dataset in ('annual_cambio', 'annual_selic', 'annual_ipca', 'monthly_cambio')
),
bulletins as (
    select dataset, max(bulletin_date) as bulletin_date, available_date
    from focus
    group by dataset, available_date
),
grid as (
    select c.date, d.dataset
    from cal c
    cross join (select distinct dataset from bulletins) d
),
chosen as (
    select g.date, g.dataset, b.bulletin_date, b.available_date
    from grid g
    asof left join bulletins b on b.dataset = g.dataset and b.available_date <= g.date
),
annual as (
    select c.date, c.dataset, c.bulletin_date, c.available_date, f.median
    from chosen c
    left join focus f
      on f.dataset = c.dataset and f.bulletin_date = c.bulletin_date and f.reference_year = year(c.date)
    where c.dataset like 'annual_%'
),
monthly as (
    select
        c.date, c.dataset, c.bulletin_date, c.available_date,
        arg_min(f.median, f.reference_month) as median,
        min(f.reference_month) as reference_month
    from chosen c
    left join focus f
      on f.dataset = c.dataset and f.bulletin_date = c.bulletin_date
     and f.reference_month >= cast(date_trunc('month', c.date) as date)
    where c.dataset = 'monthly_cambio'
    group by all
)
select
    cal.date,
    max(a.median) filter (where a.dataset = 'annual_cambio') as focus_fx_eoy_median,
    max(a.median) filter (where a.dataset = 'annual_selic') as focus_selic_eoy_median,
    max(a.median) filter (where a.dataset = 'annual_ipca') as focus_ipca_eoy_median,
    max(m.median) as focus_fx_month_median,
    max(m.reference_month) as focus_fx_month_reference,
    -- bulletin used for each dataset (for the leakage tests)
    max(a.bulletin_date) filter (where a.dataset = 'annual_cambio') as focus_fx_eoy_bulletin_date,
    max(a.available_date) filter (where a.dataset = 'annual_cambio') as focus_fx_eoy_available_date,
    max(a.bulletin_date) filter (where a.dataset = 'annual_selic') as focus_selic_bulletin_date,
    max(a.available_date) filter (where a.dataset = 'annual_selic') as focus_selic_available_date,
    max(a.bulletin_date) filter (where a.dataset = 'annual_ipca') as focus_ipca_bulletin_date,
    max(a.available_date) filter (where a.dataset = 'annual_ipca') as focus_ipca_available_date,
    max(m.bulletin_date) as focus_fx_month_bulletin_date,
    max(m.available_date) as focus_fx_month_available_date
from cal
left join annual a on a.date = cal.date
left join monthly m on m.date = cal.date
group by cal.date
