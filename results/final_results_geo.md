# Final results

Events 439, events with offside 85, offside players 102.

## Module A (kick + team)

| input | jF1@5 | P | R | team acc | timing MAE (frames) | jF1@3 | jF1@1 |
|---|---|---|---|---|---|---|---|
| clean | 0.850 | 0.850 | 0.850 | 0.952 | 0.72 | 0.838 | 0.733 |
| noisy | 0.653 | 0.621 | 0.688 | 0.938 | 1.22 | 0.616 | 0.445 |

## Offside (player level F1 / event level F1 / boundary acc)

| condition | rule | Module B | Module B (event-gated) |
|---|---|---|---|
| C1_gt_kick_clean | 0.845 / 0.857 / 0.859 | 0.798 / 0.812 / 0.822 | 0.772 / 0.780 / 0.811 |
| C2_moduleA_kick_clean | 0.750 / 0.760 / 0.855 | 0.730 / 0.741 / 0.819 | 0.712 / 0.720 / 0.813 |
| C3_moduleA_kick_noisy | 0.545 / 0.545 / 0.837 | 0.532 / 0.553 / 0.794 | 0.527 / 0.547 / 0.787 |
