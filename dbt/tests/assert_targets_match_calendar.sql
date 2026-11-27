-- Leakage (4): targets of D equal the log returns recomputed independently from silver.bcb_ptax at the
-- business days D+1 / D+5 of the calendar (join by business_day_seq, not by window functions).
with c as (
    select c.date, c.business_day_seq, p.ptax_sell, p.is_regime_start_outlier
    from {{ ref('calendar_br') }} c
    join {{ ref('bcb_ptax') }} p on p.date = c.date
    where c.is_business_day
),
expected as (
    select d.date,
        case when not d.is_regime_start_outlier then ln(d1.ptax_sell / d.ptax_sell) end as exp_1d,
        case when not d.is_regime_start_outlier then ln(d5.ptax_sell / d.ptax_sell) end as exp_5d
    from c d
    left join c d1 on d1.business_day_seq = d.business_day_seq + 1
    left join c d5 on d5.business_day_seq = d.business_day_seq + 5
)
select g.date, g.target_ret_1d, e.exp_1d, g.target_ret_5d, e.exp_5d
from {{ ref('features_daily') }} g
left join expected e on e.date = g.date
where (g.target_ret_1d is null) <> (e.exp_1d is null)
   or (g.target_ret_5d is null) <> (e.exp_5d is null)
   or abs(g.target_ret_1d - e.exp_1d) > 1e-12
   or abs(g.target_ret_5d - e.exp_5d) > 1e-12
   or g.target_date_1d <= g.date or g.target_date_5d <= g.target_date_1d
   or (g.target_up_1d is not null and g.target_up_1d <> (g.target_ret_1d > 0))
