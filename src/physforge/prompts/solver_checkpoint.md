{% if first %}
{% include "_problem.md" %}

This problem is solved in {{ n_steps }} steps, given to you one at a time. After you submit each step, you will be told its correct answer; use that value in the later steps.

{% endif %}
{% if carryover %}
The correct answer to step {{ carryover.step }} ({{ carryover.item_id }}) is:

{{ carryover.value }}

Use this value from now on, even if your own answer differed.

{% endif %}
## Step {{ step }} of {{ n_steps }}

{{ question }}

{% include "_answer.md" %}
