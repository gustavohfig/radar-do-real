-- Leakage (6): the PTAX features of D are recomputed with self-joins over business_day_seq (no window
-- functions) using only business days <= D. A window that peeks forward (ROWS ... FOLLOWING, lead, a centered
-- moving average) changes the value and fails here. Added by the reviewer (Phase 5).
with p as (
    select
        c.date,
        c.business_day_seq as seq,
        case when not b.is_regime_start_outlier then b.ptax_sell end as px
    from {{ ref('calendar_br') }} c
    join {{ ref('bcb_ptax') }} b on b.date = c.date
    where c.is_business_day and not c.is_projected
),
rets as (
    select a.seq, ln(a.px / b.px) as ret
    from p a
    join p b on b.seq = a.seq - 1
),
ma as (
    select
        d.seq,
        count(w.px) filter (where w.seq >= d.seq - 20) as n21,
        avg(w.px) filter (where w.seq >= d.seq - 20) as ma21,
        count(w.px) as n63,
        avg(w.px) as ma63
    from p d
    join p w on w.seq between d.seq - 62 and d.seq
    group by d.seq
),
vol as (
    select d.seq, count(r.ret) as n, stddev_samp(r.ret) * sqrt(252) as vol21
    from p d
    join rets r on r.seq between d.seq - 20 and d.seq
    group by d.seq
),
expected as (
    select
        d.date,
        ln(d.px / l1.px) as ret_1d,
        ln(d.px / l5.px) as ret_5d,
        ln(d.px / l21.px) as ret_21d,
        case when m.n21 = 21 then ln(d.px / m.ma21) end as dist_ma21,
        case when m.n63 = 63 then ln(d.px / m.ma63) end as dist_ma63,
        case when v.n = 21 then v.vol21 end as vol_21d
    from p d
    left join p l1 on l1.seq = d.seq - 1
    left join p l5 on l5.seq = d.seq - 5
    left join p l21 on l21.seq = d.seq - 21
    left join ma m on m.seq = d.seq
    left join vol v on v.seq = d.seq
),
cmp as (
    select g.date, 'fx_ret_1d' as feature, g.fx_ret_1d as got, e.ret_1d as exp from {{ ref('features_daily') }} g join expected e using (date)
    union all
    select g.date, 'fx_ret_5d', g.fx_ret_5d, e.ret_5d from {{ ref('features_daily') }} g join expected e using (date)
    union all
    select g.date, 'fx_ret_21d', g.fx_ret_21d, e.ret_21d from {{ ref('features_daily') }} g join expected e using (date)
    union all
    select g.date, 'fx_dist_ma21', g.fx_dist_ma21, e.dist_ma21 from {{ ref('features_daily') }} g join expected e using (date)
    union all
    select g.date, 'fx_dist_ma63', g.fx_dist_ma63, e.dist_ma63 from {{ ref('features_daily') }} g join expected e using (date)
    union all
    select g.date, 'fx_vol_21d', g.fx_vol_21d, e.vol_21d from {{ ref('features_daily') }} g join expected e using (date)
)
select *
from cmp
where (got is null) <> (exp is null)
   or abs(got - exp) > 1e-9
