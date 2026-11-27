-- S3 (Phase 5.3): bronze.fred_first_release and bronze.fred_first_seen are optional for the build (a fresh
-- bronze or the test fixture runs on the calendar rule alone), so a missing table would otherwise be silent.
-- In the prod target both MUST exist: one row per missing table fails the build. Other targets pass.
{% if target.name == 'prod' %}
    {% if first_release_relation() is none %}
select 'bronze.fred_first_release' as missing_table
    {% if first_seen_relation() is none %} union all select 'bronze.fred_first_seen' {% endif %}
    {% elif first_seen_relation() is none %}
select 'bronze.fred_first_seen' as missing_table
    {% else %}
select cast(null as varchar) as missing_table where false
    {% endif %}
{% else %}
select cast(null as varchar) as missing_table where false
{% endif %}
