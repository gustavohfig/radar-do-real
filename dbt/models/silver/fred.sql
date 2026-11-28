-- FRED series, long format, one row per (series_id, obs_date). Missing observations (source ".") keep the row
-- with value NULL and is_missing = true. Values are the latest vintage only (see ingestion/README.md).
--
-- Availability (decision anchor = PTAX fixing, ~13h BRT on D). Never joined by obs_date.
-- Phase 5.3: ALFRED vintage dates are FRED metadata, not publication times (same-day VIX vintages, VIX
-- "released" the day BEFORE a US-holiday observation, Brent released before its own date, realtime_start
-- clamped to the start of the requested window...). So the vintage can only DELAY a value, never advance it:
--   release_date = greatest(first_release_date if obs_date < first_release_date <= obs_date + 30, rule)
-- i.e. the most conservative of the strict first vintage (same day or earlier -> ignored; > 30 days -> ALFRED
-- bulk load, ignored) and the calendar rule, which always exists:
--   - daily_us   (DGS10, DGS2, DFF, VIXCLS): 2nd US business day after obs_date;
--   - weekly_eia (DCOILBRENTEU): first Wednesday >= obs_date + 2 days, Friday if that week (Thursday..
--     Wednesday) had a US holiday;
--   - weekly_h10 (DTWEXBGS, DEXBZUS): Monday after the observation week, Tuesday if that Monday is a US
--     holiday.
-- release_source = 'alfred' when the vintage is strictly later than the rule (it set the date), else 'rule'.
-- available_date = first BR business day AFTER release_date (FRED releases land at/after the PTAX), and never
-- before first_seen_available_date (below).
-- The gold reads only DFF, DGS2 and DTWEXBGS from here; VIX, Brent and the 10y yield come from Yahoo closes.
-- first_seen_at: first download of the value by our own ingestion (bronze.fred_first_seen), an independent
-- upper bound of the publication time. For observations dated on/after var first_seen_audit_start,
-- first_seen_available_date = first BR business day strictly after the BRT date of first_seen_at, and
-- available_date = greatest(first BR business day after release_date, first_seen_available_date): we can only
-- use a value after WE saw it. If the daily routine misses days after a release (CI incident, cron off), the
-- value just becomes usable later (an older age in gold), instead of failing every build forever (the
-- first_seen table is insert-only). warn_fred_first_seen_delays makes those cases visible;
-- assert_fred_first_seen_before_available keeps guarding the rule. Older observations were first seen by the
-- 26/11/2026 backfill, decades after publication, so first_seen_at is only recorded for them.
-- US business days: weekdays that are not US holidays. A US holiday is a weekday where DGS10 is "." OR absent
-- (bond market closed); this is only known inside the DGS10 history (1962 .. last DGS10 date): outside it every
-- weekday is assumed to be a business day.
with src as (
    select series_id, date as obs_date, value, value_raw, realtime_start
    from {{ source('bronze', 'fred') }}
),
-- bronze.fred_first_release is optional: without it (fresh bronze, test fixture) the build still runs, with
-- every observation on the rule (macro first_release_select keeps the source() lineage).
first_release as (
    {{ first_release_select() }}
),
dgs10 as (
    select date, value from {{ source('bronze', 'fred') }} where series_id = 'DGS10'
),
us_days as (
    select
        cast(d as date) as date,
        isodow(cast(d as date)) <= 5 as is_weekday
    from (
        select unnest(generate_series(
            (select min(obs_date) from src),
            (select max(obs_date) from src) + interval 90 day,
            interval 1 day)) as d
    )
),
us_calendar as (
    select
        u.date,
        u.is_weekday,
        u.is_weekday
            and not (u.date between (select min(date) from dgs10) and (select max(date) from dgs10)
                     and (g.date is null or g.value is null))
            as is_us_business_day
    from us_days u
    left join dgs10 g on g.date = u.date
),
us_bd as (
    select date, row_number() over (order by date) as us_seq
    from us_calendar where is_us_business_day
),
us_holidays as (
    select date from us_calendar where is_weekday and not is_us_business_day
),
base as (
    select
        s.*,
        case
            when s.series_id in ('DTWEXBGS', 'DEXBZUS') then 'weekly_h10'
            when s.series_id = 'DCOILBRENTEU' then 'weekly_eia'
            else 'daily_us'
        end as availability_rule,
        case
            when fr.first_release_date > s.obs_date and fr.first_release_date <= s.obs_date + 30
                then fr.first_release_date
        end as alfred_release_date
    from src s
    left join first_release fr on fr.series_id = s.series_id and fr.obs_date = s.obs_date
),
-- rule: daily_us -> 2nd US business day after obs_date
daily_rule as (
    select b.series_id, b.obs_date, u2.date as rule_release_date
    from base b
    asof left join us_bd u1 on u1.date > b.obs_date
    left join us_bd u2 on u2.us_seq = u1.us_seq + 1
    where b.availability_rule = 'daily_us'
),
weekly_rule as (
    select
        b.series_id,
        b.obs_date,
        case
            when b.availability_rule = 'weekly_h10' then
                case when exists (select 1 from us_holidays h
                                  where h.date = cast(date_trunc('week', b.obs_date) as date) + 7)
                     then cast(date_trunc('week', b.obs_date) as date) + 8
                     else cast(date_trunc('week', b.obs_date) as date) + 7 end
            else  -- weekly_eia
                case when exists (select 1 from us_holidays h
                                  where h.date between b.obs_date + 2 + cast((3 - isodow(b.obs_date + 2) + 7) % 7 as integer) - 6
                                                   and b.obs_date + 2 + cast((3 - isodow(b.obs_date + 2) + 7) % 7 as integer))
                     then b.obs_date + 2 + cast((3 - isodow(b.obs_date + 2) + 7) % 7 as integer) + 2
                     else b.obs_date + 2 + cast((3 - isodow(b.obs_date + 2) + 7) % 7 as integer) end
        end as rule_release_date
    from base b
    where b.availability_rule in ('weekly_h10', 'weekly_eia')
),
rules as (
    select * from daily_rule
    union all
    select * from weekly_rule
),
resolved as (
    select
        b.*,
        r.rule_release_date,
        -- greatest() ignores NULL: no usable vintage -> the rule alone
        greatest(r.rule_release_date, b.alfred_release_date) as release_date,
        case when b.alfred_release_date > r.rule_release_date then 'alfred' else 'rule' end as release_source
    from base b
    left join rules r on r.series_id = b.series_id and r.obs_date = b.obs_date
),
bd as (
    select date as bd_date from {{ ref('calendar_br') }} where is_business_day
),
first_seen as (
    select
        series_id, obs_date, first_seen_at,
        case when obs_date >= cast('{{ var("first_seen_audit_start") }}' as date)
             then cast(timezone('America/Sao_Paulo', timezone('UTC', first_seen_at)) as date)
        end as first_seen_date_br
    from ({{ first_seen_select() }}) fs0
),
first_seen_floor as (
    select fs.series_id, fs.obs_date, fs.first_seen_at, bdf.bd_date as first_seen_available_date
    from first_seen fs
    asof left join bd bdf on bdf.bd_date > fs.first_seen_date_br
),
released as (
    select r.*, bd.bd_date as release_available_date
    from resolved r
    asof left join bd on bd.bd_date > r.release_date
)
select
    cast(r.series_id as varchar) as series_id,
    cast(r.obs_date as date) as obs_date,
    cast(r.value as double) as value,
    r.value is null as is_missing,
    cast(r.realtime_start as date) as realtime_start,
    cast(r.availability_rule as varchar) as availability_rule,
    cast(r.release_date as date) as release_date,
    cast(r.release_source as varchar) as release_source,
    cast(r.rule_release_date as date) as rule_release_date,
    -- greatest() ignores NULL: outside the audit scope (or never seen) the release rule alone
    cast(greatest(r.release_available_date, fs.first_seen_available_date) as date) as available_date,
    cast(fs.first_seen_at as timestamp) as first_seen_at,
    cast(fs.first_seen_available_date as date) as first_seen_available_date
from released r
left join first_seen_floor fs on fs.series_id = r.series_id and fs.obs_date = r.obs_date
