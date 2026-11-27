{# Current calendar date in Brazil (BRT), independent of the session time zone. #}
{% macro today_br() -%}
    cast(timezone('America/Sao_Paulo', now()) as date)
{%- endmacro %}
