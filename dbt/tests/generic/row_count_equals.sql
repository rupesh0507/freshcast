{% test row_count_equals(model, expected) %}
-- Fails when the model's row count differs from `expected`. Skipped (passes) if expected is
-- empty/None, e.g. when a caller does not know the source row count.
{% if expected is none or expected | string | trim in ['', 'None', 'none', 'null'] %}
select 1 as skipped where false
{% else %}
select count(*) as actual, {{ expected }} as expected
from {{ model }}
having count(*) <> {{ expected }}
{% endif %}
{% endtest %}
