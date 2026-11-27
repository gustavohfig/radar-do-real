-- The holiday seed (used only for future dates) must reproduce the PTAX gaps in the years already observed:
-- a weekday has no PTAX <=> it is a seed holiday (31/12 has its own rule and is excluded).
select date, has_ptax, is_seed_holiday, holiday_name
from {{ ref('calendar_br') }}
where not is_projected
  and year(date) >= (select min(year(holiday_date)) from {{ ref('br_holidays') }})
  and is_weekday
  and strftime(date, '%m-%d') <> '12-31'
  and has_ptax = is_seed_holiday
