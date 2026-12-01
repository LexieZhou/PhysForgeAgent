# Challenge {{ challenge.challenge_id }} (round {{ challenge.round }})

Problem type: {{ problem_types }}. {{ challenge.problem_type_rationale }}

## Task prompt (exactly what the solver saw, besides its generic instructions)

{{ task }}

## Reference solution and rubric (hidden from the solver)

{{ reference }}

## Paper material

{{ paper }}

## Grading results

{{ scores }}

## Run A trajectory (whole problem in one go)

{{ run_a }}

## Run B trajectory (checkpoints in order; after each step the solver was told that step's standard-answer value)

{{ run_b }}

---

Attribute every unsatisfied item: {{ unsatisfied | join(", ") }}. Follow the procedure, then call `submit_attribution` with exactly one attribution per item listed.
