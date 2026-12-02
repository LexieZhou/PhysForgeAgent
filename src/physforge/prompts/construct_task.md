# Build challenge {{ challenge_id }} (request {{ request.request_id }}, subfield {{ request.subfield }})

{{ description }}

## Anchor paper: arXiv:{{ anchor.arxiv_id }}v{{ anchor.version }}

Title: {{ anchor.title }}
Authors: {{ anchor.authors | join(", ") }}
Published: {{ anchor.journal_ref or anchor.doi or "unpublished preprint" }}

Abstract: {{ anchor.abstract }}

## Result judged reproducible by the anchor search (a starting point, not a requirement)

{% if claim %}
- Target: {{ claim.target_result }}
- Where: {{ claim_location }}
{% if claim.paper_value %}
- Paper's value: {{ claim.paper_value }}
{% endif %}
- How to reproduce: {{ claim.method_sketch }}
{% if claim.concerns %}
- Concerns: {{ claim.concerns }}
{% endif %}
{% else %}
- (none recorded)
{% endif %}

## Recent challenge scenarios in this subfield (do not repeat one: same system and same kind of question)

{% if scenarios %}
{% for s in scenarios %}
- [{{ s.problem_types | join(", ") }}] {{ s.summary }}
{% endfor %}
{% else %}
- (none yet)
{% endif %}

## Paper contents (section number, title, numbered equations)

{% for line in contents %}
{{ line }}
{% endfor %}
{% if macros %}

## Macro definitions from the paper's preamble

```latex
{{ macros }}
```
{% endif %}

## Paper text{% if truncated %} (first {{ shown_chars }} of {{ total_chars }} characters; use `read_section` for the rest){% endif %}

```latex
{{ paper_text }}
```

---

Build one challenge with {{ min_checkpoints }}–{{ max_checkpoints }} checkpoints from this paper, verify it with `code_exec`, then call `submit_challenge`.
