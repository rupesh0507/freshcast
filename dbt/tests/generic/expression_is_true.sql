{% test expression_is_true(model, expression) %}
-- Fails with every row where the expression is false or NULL.
select *
from {{ model }}
where not coalesce(({{ expression }}), false)
{% endtest %}
