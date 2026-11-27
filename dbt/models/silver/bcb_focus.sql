-- BCB Focus market expectations, one row per (dataset, bulletin date, reference, calc base).
-- `bulletin_date` is the statistic date (Olinda `Data`), NOT the publication date. The Focus is released on
-- Monday (~08:25 BRT) with the daily statistics up to the previous Friday. Availability rule:
--   available_date = first BR business day >= Monday of the week after bulletin_date
-- (Monday holiday -> Tuesday). A Saturday bulletin (e.g. 2000-07-08) falls in the same ISO week as the
-- preceding Monday, so it becomes available on the following Monday, without duplicating any row.
with src as (
    select
        case
            when endpoint = 'ExpectativasMercadoAnuais' and indicator like 'C%mbio' then 'annual_cambio'
            when endpoint = 'ExpectativasMercadoAnuais' and indicator = 'Selic' then 'annual_selic'
            when endpoint = 'ExpectativasMercadoAnuais' and indicator = 'IPCA' then 'annual_ipca'
            when endpoint = 'ExpectativaMercadoMensais' and indicator like 'C%mbio' then 'monthly_cambio'
            when endpoint = 'ExpectativasMercadoSelic' and indicator = 'Selic' then 'selic_meeting'
        end as dataset,
        endpoint,
        indicator,
        indicator_detail,
        date as bulletin_date,
        reference,
        calc_base,
        median,
        mean,
        std_dev,
        min,
        max,
        respondents
    from {{ source('bronze', 'bcb_focus') }}
),
parsed as (
    select
        *,
        case when dataset like 'annual_%' then try_cast(reference as integer) end as reference_year,
        case when dataset = 'monthly_cambio'
             then try_strptime('01/' || reference, '%d/%m/%Y')::date end as reference_month,
        case when dataset = 'selic_meeting'
             then try_cast(regexp_extract(reference, '^R(\d+)/(\d{4})$', 1) as integer) end as meeting_number,
        case when dataset = 'selic_meeting'
             then try_cast(regexp_extract(reference, '^R(\d+)/(\d{4})$', 2) as integer) end as meeting_year,
        cast(date_trunc('week', bulletin_date) as date) + 7 as next_monday
    from src
    where dataset is not null
),
bd as (
    select date as bd_date from {{ ref('calendar_br') }} where is_business_day
)
select
    cast(p.dataset as varchar) as dataset,
    cast(p.endpoint as varchar) as endpoint,
    cast(p.indicator as varchar) as indicator,
    cast(p.indicator_detail as varchar) as indicator_detail,
    cast(p.bulletin_date as date) as bulletin_date,
    cast(p.reference as varchar) as reference,
    cast(p.reference_year as integer) as reference_year,
    cast(p.reference_month as date) as reference_month,
    cast(p.meeting_number as integer) as meeting_number,
    cast(p.meeting_year as integer) as meeting_year,
    cast(p.calc_base as integer) as calc_base,
    cast(p.median as double) as median,
    cast(p.mean as double) as mean,
    cast(p.std_dev as double) as std_dev,
    cast(p.min as double) as min_value,
    cast(p.max as double) as max_value,
    cast(p.respondents as integer) as respondents,
    cast(bd.bd_date as date) as available_date
from parsed p
asof left join bd on bd.bd_date >= p.next_monday
