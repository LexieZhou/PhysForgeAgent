# Repair challenge {{ challenge.challenge_id }} (round {{ challenge.round }})

Problem type: {{ challenge.problem_types | join(", ") }}. {{ challenge.problem_type_rationale }}

## Current challenge (task prompt, rubric, reference solution)

```json
{{ challenge_json }}
```

## Paper material

{{ paper }}

## Grading results of the last render

{{ scores }}

## Defects found by the attributor

Defect roots and their labels (each root is one defect; later items that share its cause need no separate fix): {% for root, labels in roots.items() %}`{{ root }}`: {{ labels | join(", ") }}{% if not loop.last %}; {% endif %}{% endfor %}

```json
{{ attributions }}
```

Fix these defects, following the rules, then call `submit_repair`.
