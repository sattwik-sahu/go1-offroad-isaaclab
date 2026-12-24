# Results of the full run

W&B run `11jzy8z3`, 3,370 iterations, finished 2026-12-16. Best policy of that run: iteration 2950.

**Recommended for a robot with a payload: iteration 3800**, see the next section.

## With payload and delay

Training went on from iteration 2950 (logged as 3400 to 4100) with a 0 to 4 kg box on the back and 0 to 20 ms delay.
Harder ground, unseen terrain. "Fell" / velocity error / turn rate error:

| Terrain seed | Load, delay | Iteration 2950 | Iteration 3800 |
|---|---|---|---|
| 1042 | none | 0.2 % / 0.107 / 0.080 | 0.3 % / 0.118 / 0.085 |
| 1042 | 3 kg, 20 ms | 1.4 % / 0.142 / 0.143 | 0.8 % / 0.128 / 0.117 |
| 7 | 2.5 kg, 10 ms | 0.4 % / 0.118 / 0.100 | 0.4 % / 0.122 / 0.094 |
| 7 | 3 kg, 20 ms | 1.2 % / 0.140 / 0.143 | 0.8 % / 0.127 / 0.117 |

Iteration 3800 gives up a little accuracy in easy conditions and is better in hard ones. Without load and with little
delay, 2950 remains the better choice. The last checkpoint (4099) fell more often than 3800 in most tests.

Files: `logs/rsl_rl/go1_offroad/2026-12-16_04-14-06_full/` (`model_3800.pt`, `leapp/`,
`evaluation_payload_delay.json`), W&B artifact `go1-offroad-policy:best`.

## Without payload and delay

Tested on terrain that was not used in training, 8,192 robots for 20 s per test, with sensor noise, pushes and
navigation-like commands. "Harder ground" has slopes to 30°, 25 mm bumps, friction from 0.2 and sinking to 25 mm.

### Choosing: terrain seed 1042

| Iteration | Fell, harder ground | Fell, hardest row | Fell, slippery | Velocity error | Fell, first ground |
|---|---|---|---|---|---|
| 1250 | 5.3 % | 22.3 % | 9.5 % | 0.116 m/s | 0.3 % |
| 2500 | 0.3 % | 1.7 % | 0.8 % | 0.112 m/s | 0.0 % |
| 2800 | 0.3 % | 1.9 % | 0.2 % | 0.109 m/s | 0.0 % |
| **2950** | **0.2 %** | **0.6 %** | 0.3 % | **0.107 m/s** | 0.0 % |
| 3200 | 0.3 % | 1.3 % | 0.5 % | 0.109 m/s | 0.0 % |
| 3369 | 0.3 % | 1.2 % | 0.7 % | 0.108 m/s | 0.0 % |

### Confirming: terrain seed 7, harder ground

| Iteration | Fell | Fell, hardest row | Fell, slippery | Velocity error |
|---|---|---|---|---|
| 1250 | 5.1 % | 23.6 % | 9.6 % | 0.115 m/s |
| **2950** | **0.2 %** | **0.7 %** | **0.2 %** | **0.107 m/s** |
| 3369 | 0.3 % | 2.2 % | 0.4 % | 0.108 m/s |

All checkpoints from 2500 on are close. Velocity error stays highest on the steepest row (0.15 m/s) and on slippery
ground (0.12 to 0.14 m/s). All figures: `evaluation_comparison.json` in the run folder.

### Where it is

- W&B model artifact `go1-offroad-policy:iteration-2950`: checkpoint, LEAPP bundle, settings, evaluation.
- `logs/rsl_rl/go1_offroad/2026-12-15_17-52-57_full/`: `model_2950.pt`, `leapp/`.
- `logs/backups/full_11jzy8z3_model_2950_best.pt`.

The exported bundle was run in the robot controller: same outputs as the reference, all safety tests passed, and it ran
on mock hardware. It has not been tried on a real robot.
