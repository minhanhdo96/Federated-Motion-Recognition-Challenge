# Team and algorithm
Team members; method name; final configuration; exact rerun command.

## Hypothesis
Which federated training limitation does your algorithm address, and why should the change help?

## Method
Describe client updates, server aggregation, and message encoding. Identify all communicated auxiliary state and its byte cost.

## Controlled comparison
Compare with supplied FedAvg using the same architecture, seeds, client schedule, communication limit, local computation limits, and comparable tuning effort. Report validation performance across seeds, actual bytes, local steps, and runtime. Explain any budget differences.

## Ablation
Remove one central algorithmic change while keeping the other settings fixed. What does the result establish?

## Search and reproducibility
Attach experiment_log.csv, list dependencies, and identify the single frozen configuration. State which libraries and external references were used. Cite source implementations. Declare compliance with the no-label-lookup and no-external-data assessment rules.

## Limitations
Discuss variability, failure modes, and which clients benefit or suffer. Do not claim a privacy guarantee merely because training is federated.
