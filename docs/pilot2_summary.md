# Pipeline summary

- requests: 6 (6 original, 0 reissues); done: 6
- challenges with a final record: 6; validated: 5 (rescued by the strong solver: 1)
- yield: 5/6 original requests ended with a validated challenge
- cost: $23.16 total, $3.86 per original request, $4.63 per validated challenge
- wall-clock per request: median 147 min, max 244 min
- difficulty probe: 6 challenges probed, 4 hardened (7 hardening rounds in all), 1 accepted while still probe-solved

## By subfield

| subfield | requests | quality | difficulty | no challenge | cost |
|---|---|---|---|---|---|
| quant-ph | 3 | validated 3 | hard 1, solved 2 | - | $11.40 |
| stat-mech | 3 | unverified 1, validated 2 | hard 1, solved 1, unsolved 1 | - | $11.76 |

## Rubric / Task defects per challenge, by round

Counted per challenge rendered in that round (a fully satisfied round counts 0/0). WorkGenesis reference: 1.66 Rubric / 0.92 Task in the initial version, 0 after 3 rounds.

| round | challenges | Rubric / challenge | Task / challenge |
|---|---|---|---|
| 0 | 6 | 0.00 | 0.00 |

## Cost by role

| role | cost |
|---|---|
| attributor | $0.30 |
| constructor | $16.77 |
| solver | $3.45 |
| strong_solver | $2.64 |

## Requests

| request | anchor | challenge | quality | difficulty | rounds | probe | cost | note |
|---|---|---|---|---|---|---|---|---|
| quant-ph-20261204T020544-821b | 2305.03436v1 | c13f0ee62 | validated | solved | 1 | solved → solved → not solved | $4.07 |  |
| quant-ph-20261204T031823-dd9f | 2311.14172v3 | cc7a51611 | validated | hard | 1 | no submission → no submission | $2.31 |  |
| quant-ph-20261204T055233-2b96 | 2011.02148v1 | cc86cef8f | validated | solved | 1 | solved → solved → solved | $5.02 |  |
| stat-mech-20261204T032512-3b37 | 2604.01796v2 | cfecf7ad8 | validated | hard | 1 | solved → solved → no submission → no submission | $4.06 |  |
| stat-mech-20261204T083409-f21f | 2212.12022v2 | c920608f7 | unverified | unsolved | 1 | no submission → solved → no submission → no submission | $5.86 |  |
| stat-mech-20261204T123749-b352 | 2507.20915v2 | c3ec50b68 | validated | solved | 1 | not solved | $1.85 |  |
