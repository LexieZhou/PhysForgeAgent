# Problem

{{ view.setup }}

## Conventions

- Units: {{ view.conventions.units }}
- Signs: {{ view.conventions.signs }}
- Normalization: {{ view.conventions.normalization }}
{% for item in view.conventions.other %}
- {{ item }}
{% endfor %}
