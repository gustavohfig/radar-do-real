-- Leakage (5): sanity check - no feature may be (almost) perfectly correlated with a target.
-- Columns are discovered from the relation, so new features are covered automatically.
{%- set cols = adapter.get_columns_in_relation(ref('features_daily')) -%}
{%- set feats = [] -%}
{%- for c in cols -%}
  {%- if not c.name.startswith('target_') and c.dtype | lower in ('double', 'integer', 'bigint', 'float') -%}
    {%- do feats.append(c.name) -%}
  {%- endif -%}
{%- endfor %}
with corrs as (
{%- for f in feats %}
    select '{{ f }}' as feature,
        corr({{ f }}, target_ret_1d) as corr_1d,
        corr({{ f }}, target_ret_5d) as corr_5d
    from {{ ref('features_daily') }}
    {% if not loop.last %}union all{% endif %}
{%- endfor %}
)
-- constant columns give corr = NaN (DuckDB orders NaN above every number), so they are skipped
select * from corrs
where (not isnan(corr_1d) and abs(corr_1d) > 0.9)
   or (not isnan(corr_5d) and abs(corr_5d) > 0.9)
