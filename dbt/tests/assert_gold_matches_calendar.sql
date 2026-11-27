-- Gold has exactly one row per non-projected business day of the calendar (no gaps, no extras).
select coalesce(c.date, g.date) as date, c.date is null as extra_in_gold, g.date is null as missing_in_gold
from (select date from {{ ref('calendar_br') }} where is_business_day and not is_projected) c
full outer join {{ ref('features_daily') }} g on g.date = c.date
where c.date is null or g.date is null
