{# The bronze.fred_first_release relation, or none when the table does not exist (fresh bronze / fixture). #}
{% macro first_release_relation() -%}
    {{ return(_bronze_relation('fred_first_release')) }}
{%- endmacro %}

{# The bronze.fred_first_seen relation, or none when the table does not exist. #}
{% macro first_seen_relation() -%}
    {{ return(_bronze_relation('fred_first_seen')) }}
{%- endmacro %}

{% macro _bronze_relation(name) -%}
    {%- set src = source('bronze', name) -%}
    {%- if execute -%}
        {{ return(adapter.get_relation(src.database, src.schema, src.identifier)) }}
    {%- else -%}
        {{ return(none) }}
    {%- endif -%}
{%- endmacro %}

{# SELECT of (series_id, obs_date, first_release_date) from bronze.fred_first_release, empty without it. #}
{% macro first_release_select() -%}
    {%- set rel = first_release_relation() -%}
    {%- if rel is not none -%}
    select series_id, obs_date, first_release_date from {{ source('bronze', 'fred_first_release') }}
    {%- else -%}
    select cast(null as varchar) as series_id, cast(null as date) as obs_date, cast(null as date) as first_release_date
    where false
    {%- endif -%}
{%- endmacro %}

{# SELECT of (series_id, obs_date, first_seen_at) from bronze.fred_first_seen, empty without it. #}
{% macro first_seen_select() -%}
    {%- set rel = first_seen_relation() -%}
    {%- if rel is not none -%}
    select series_id, obs_date, first_seen_at from {{ source('bronze', 'fred_first_seen') }}
    {%- else -%}
    select cast(null as varchar) as series_id, cast(null as date) as obs_date, cast(null as timestamp) as first_seen_at
    where false
    {%- endif -%}
{%- endmacro %}
