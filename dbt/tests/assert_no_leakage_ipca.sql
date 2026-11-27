-- Leakage (2): the IPCA used on D was released by D (conservative rule: day 15 of M+1).
-- Also checks that no LATER release was already available (we use the latest one, not a stale one).
select g.date, g.ipca_ref_month, g.ipca_available_date
from {{ ref('features_daily') }} g
where g.ipca_mom_pct is not null
  and (g.ipca_available_date > g.date
       or g.date < cast(g.ipca_ref_month + interval 1 month + interval 14 day as date)
       or exists (select 1 from {{ ref('bcb_ipca') }} i
                  where i.available_date <= g.date and i.ref_month > g.ipca_ref_month))
