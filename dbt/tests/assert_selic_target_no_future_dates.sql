-- Silver never keeps the Selic target dates the API publishes ahead of time (next Copom meeting).
select date from {{ ref('bcb_selic_target') }} where date > {{ today_br() }}
