# Synthesis request {{ request.request_id }}

## Subfield: {{ request.subfield }}

{{ description }}

Target arXiv categories (the anchor's primary category must be one of them): {{ request.arxiv_categories | join(", ") }}

## Instruction

{{ request.instruction }}

## Lineage memory

Papers already used as anchors in this subfield (any version counts as used; the code check rejects them):
{% if used %}
{% for u in used %}
- {{ u }}
{% endfor %}
{% else %}
- (none yet)
{% endif %}
{% if exclude %}

Also excluded for this request (used by the request this one reissues): {{ exclude | join(", ") }}
{% endif %}

Recent challenge scenarios in this subfield (newest first; do not pick an anchor whose natural challenge would repeat one of these):
{% if scenarios %}
{% for s in scenarios %}
- [{{ s.problem_types | join(", ") }}{% if s.arxiv_id %}; from {{ s.arxiv_id }}{% endif %}] {{ s.summary }}
{% endfor %}
{% else %}
- (none yet)
{% endif %}
{% if rejections %}

Papers rejected by earlier anchor searches (you may reconsider them only if the reason no longer applies):
{% for r in rejections %}
- {{ r }}
{% endfor %}
{% endif %}

## Budget

You have {{ max_attempts }} attempts (each `arxiv_search` and each `arxiv_fetch` uses one). Find one anchor that passes all six checks, then call `finish`.
