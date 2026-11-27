-- Brazilian FX business-day calendar.
-- History (<= last PTAX): a business day is a day with a PTAX published (operational definition), except a
-- 31/12 that only repeats the previous PTAX (no new fixing; it would create a fake zero return).
-- Future (> last PTAX): weekday, not in seed br_holidays, not 31/12. Coverage ends where the seed ends.
with ptax as (
    select date, value
    from {{ source('bronze', 'bcb_sgs') }}
    where series_code = 1
      and date >= cast('{{ var("real_start_date") }}' as date)
),
ptax_flags as (
    select
        date,
        strftime(date, '%m-%d') = '12-31'
            and value = lag(value) over (order by date) as is_dec31_repeat
    from ptax
),
bounds as (
    select
        cast('{{ var("real_start_date") }}' as date) as start_date,
        (select max(date) from ptax) as last_ptax_date,
        make_date(cast((select max(year(holiday_date)) from {{ ref('br_holidays') }}) as integer), 12, 31) as end_date
),
days as (
    select cast(unnest(generate_series(b.start_date, b.end_date, interval 1 day)) as date) as date
    from bounds b
),
flagged as (
    select
        d.date,
        isodow(d.date) <= 5 as is_weekday,
        p.date is not null as has_ptax,
        coalesce(p.is_dec31_repeat, false) as is_dec31_repeat,
        h.holiday_date is not null as is_seed_holiday,
        h.holiday_name,
        d.date > b.last_ptax_date as is_projected
    from days d
    cross join bounds b
    left join ptax_flags p on p.date = d.date
    left join {{ ref('br_holidays') }} h on h.holiday_date = d.date
),
final as (
    select
        *,
        case
            when not is_projected then has_ptax and not is_dec31_repeat
            else is_weekday and not is_seed_holiday and strftime(date, '%m-%d') <> '12-31'
        end as is_business_day
    from flagged
)
select
    cast(date as date) as date,
    is_weekday,
    has_ptax,
    is_dec31_repeat,
    is_seed_holiday,
    cast(holiday_name as varchar) as holiday_name,
    is_projected,
    is_business_day,
    cast(case when is_business_day
         then row_number() over (partition by is_business_day order by date) end as integer) as business_day_seq
from final
