# Team and algorithm
Team members; method name; exact rerun command for each official seed (101, 202, 303), identical except for `--seed`.

## Hypothesis
Which federated training limitation does your algorithm address, and why should the change help?

## Method
Describe client updates, server aggregation, and message encoding. Identify all communicated auxiliary state and its byte cost.

## Controlled comparison
Compare with supplied FedAvg using the same architecture, seeds, client schedule, communication limit, local computation limits, and comparable tuning effort. Report validation performance across seeds, actual bytes, local steps, and runtime. Explain any budget differences.

## Ablation
Remove one central algorithmic change while keeping the other settings fixed. What does the result establish?


## Limitations
Discuss variability, failure modes, and which clients benefit or suffer. Do not claim a privacy guarantee merely because training is federated.

## Integrity
Cite source implementations. Declare compliance with the no-label-lookup and no-external-data assessment rules.