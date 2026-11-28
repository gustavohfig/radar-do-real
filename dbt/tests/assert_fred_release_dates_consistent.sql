-- Reviewer test (Phase 5.1), adapted by `de` in Phases 5.2 and 5.3. The release / availability columns of
-- silver.fred are recomputed straight from bronze (bronze.fred for the US calendar, bronze.fred_first_release
-- for the vintages, calendar_br for the BR days) and never from the model's CTEs. One row per violation:
--   * the calendar rule is recomputed EXACTLY (5.3, replaces the 5.2 window "weekday between obs + 2 and
--     obs + 7", which allowed a rule date one US business day early):
--       - daily_us (DGS10, DGS2, DFF, VIXCLS): the 2nd US business day strictly after obs_date, where a US
--         business day is a weekday that is not a US holiday, and a US holiday is a weekday inside the DGS10
--         history with DGS10 "." or absent;
--       - weekly_eia (DCOILBRENTEU): first Wednesday >= obs + 2 days, + 2 days if that Thursday..Wednesday
--         week had a US holiday;
--       - weekly_h10 (DTWEXBGS, DEXBZUS): Monday after the observation week, Tuesday if it is a US holiday;
--     and rule_release_date must equal it;
--   * release_date = greatest(rule, strict vintage), the vintage counting only if obs < vintage <= obs + 30
--     (5.3: a same-day or earlier vintage is NOT a publication time and is ignored; reviewer v1 and 5.2
--     accepted the same day). So release_date is never before the rule (acceptance criterion of Phase 5.3);
--   * release_source = 'alfred' iff the strict vintage is later than the rule;
--   * release_date > obs_date, and available_date = the first BR business day strictly after release_date,
--     floored (post-Phase 8) by the first BR business day strictly after the BRT date of our own first
--     download (bronze.fred_first_seen, recomputed here) for observations dated >= first_seen_audit_start.
with f as (
    select * from {{ ref('fred') }}
),
fr as (
    {{ first_release_select() }}
),
fs as (
    {{ first_seen_select() }}
),
dgs10 as (
    select date, value from {{ source('bronze', 'fred') }} where series_id = 'DGS10'
),
days as (
    select cast(d as date) as date
    from (select unnest(generate_series((select min(obs_date) from f),
                                        (select max(obs_date) from f) + interval 90 day,
                                        interval 1 day)) as d)
),
us_cal as (
    select d.date,
        isodow(d.date) <= 5 as is_weekday,
        isodow(d.date) <= 5
            and not (d.date between (select min(date) from dgs10) and (select max(date) from dgs10)
                     and coalesce((select g.value from dgs10 g where g.date = d.date), 'NaN'::double)
                         = 'NaN'::double) as is_us_bd
    from days d
),
us_bd as (
    select date, row_number() over (order by date) as n from us_cal where is_us_bd
),
br_bd as (
    select date from {{ ref('calendar_br') }} where is_business_day
),
expected as (
    select f.series_id, f.obs_date,
        case
            when f.series_id in ('DGS10', 'DGS2', 'DFF', 'VIXCLS') then
                (select u2.date from us_bd u2
                 where u2.n = (select min(u1.n) from us_bd u1 where u1.date > f.obs_date) + 1)
            when f.series_id = 'DCOILBRENTEU' then
                f.obs_date + 2 + cast((3 - isodow(f.obs_date + 2) + 7) % 7 as integer)
                + case when exists (select 1 from us_cal c where c.is_weekday and not c.is_us_bd
                                    and c.date between f.obs_date + 2 + cast((3 - isodow(f.obs_date + 2) + 7) % 7 as integer) - 6
                                                   and f.obs_date + 2 + cast((3 - isodow(f.obs_date + 2) + 7) % 7 as integer))
                       then 2 else 0 end
            when f.series_id in ('DTWEXBGS', 'DEXBZUS') then
                cast(date_trunc('week', f.obs_date) as date) + 7
                + case when exists (select 1 from us_cal c where c.is_weekday and not c.is_us_bd
                                    and c.date = cast(date_trunc('week', f.obs_date) as date) + 7)
                       then 1 else 0 end
        end as exp_rule
    from f
),
checks as (
    select f.series_id, f.obs_date, f.rule_release_date, e.exp_rule, fr.first_release_date, f.release_date,
        f.release_source, f.available_date,
        case when f.obs_date >= cast('{{ var("first_seen_audit_start") }}' as date)
             then cast(timezone('America/Sao_Paulo', timezone('UTC', fs.first_seen_at)) as date)
        end as seen_date_br,
        case when fr.first_release_date > f.obs_date and fr.first_release_date <= f.obs_date + 30
             then fr.first_release_date end as strict_vintage
    from f
    join expected e on e.series_id = f.series_id and e.obs_date = f.obs_date
    left join fr on fr.series_id = f.series_id and fr.obs_date = f.obs_date
    left join fs on fs.series_id = f.series_id and fs.obs_date = f.obs_date
),
reasons as (
    select c.*,
        case
            when c.exp_rule is null or c.rule_release_date is distinct from c.exp_rule
                then 'rule_release_date differs from the recomputed calendar rule'
            when c.release_date < c.rule_release_date then 'release before the calendar rule'
            when c.release_date is distinct from greatest(c.exp_rule, c.strict_vintage)
                then 'release_date is not greatest(rule, strict vintage)'
            when c.release_source is distinct from
                 (case when c.strict_vintage > c.exp_rule then 'alfred' else 'rule' end)
                then 'release_source inconsistent with rule / vintage'
            when c.release_date <= c.obs_date then 'release not after observation'
            when c.available_date is distinct from greatest(
                    (select min(b.date) from br_bd b where b.date > c.release_date),
                    (select min(b.date) from br_bd b where b.date > c.seen_date_br))
                then 'available_date is not max(1st BR business day after release, after our 1st download)'
        end as reason
    from checks c
)
select * from reasons where reason is not null
