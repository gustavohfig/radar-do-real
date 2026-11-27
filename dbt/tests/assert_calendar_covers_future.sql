-- The projected calendar must cover the 5-business-day target horizon (and some slack): at least 10
-- projected business days after the last PTAX. Fails when br_holidays needs a new year.
select count(*) as projected_business_days
from {{ ref('calendar_br') }}
where is_projected and is_business_day
having count(*) < 10
