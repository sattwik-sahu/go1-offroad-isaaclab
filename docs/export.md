# Export with LEAPP

```bash
docker/run.sh export                 # newest checkpoint
docker/run.sh export <run folder>    # a particular one
```

The bundle lands in `logs/rsl_rl/go1_offroad/<run>/leapp/`:

| File | Content |
|---|---|
| `Go1Offroad-Locomotion-GO1.onnx` | the calculation |
| `Go1Offroad-Locomotion-GO1.yaml` | meaning, order and units of every input and output |
| `..._initial_values.safetensors` | start values of the history |
| `reference.csv` | 200 made-up sensor readings with the correct answers, to check a converted file |
| `log.txt`, `.png`, `checkpoint.txt` | check results, a drawing, and the checkpoint used |

## Why LEAPP and not a plain ONNX file

A plain export contains only the network. Scaling, the 10-step history, joint order and gains must then be rebuilt by
hand on the robot, and a mistake there looks like a bad policy. LEAPP records the whole path from raw sensor values to
joint targets and gains. The robot passes in raw numbers and gets back targets.

```
angular velocity, orientation, cmd_vel, joint angles, joint speeds
        │                          ┌──────────── history, last action ◄──┐
        ▼                          ▼                                     │
   scaling, gravity ──► 10-step history ──► network ──► pose + 0.25 × ───┤
                                                                         ▼
                                              12 joint targets, kp, kd
```

## Checks

1. LEAPP replays recorded steps through the ONNX file and compares with PyTorch.
2. `scripts/export_policy.py` checks joint order, the 50 Hz rate, kp = 25 and kd = 0.5, and runs the file on the CPU.
3. NVIDIA's runtime runs the file in [deploy_jetson.md](deploy_jetson.md).

## Four problems found on the way

- **bfloat16.** Training runs hidden layers in bfloat16, the exported file in float32. Outputs differed by about 0.0003
  rad, enough to fail LEAPP's check. The export therefore runs PyTorch in float32 too.
- **Zero gains.** Isaac Lab 3.0.0's exporter does not know motors that run inside Newton and wrote kp = kd = 0. The robot
  would have gone limp. The export script supplies the right values and refuses to finish if they are wrong.
- **Frozen gravity.** With my own gravity function, the exported orientation handling went wrong and errors grew with
  every step. Isaac Lab has special export support for its own `projected_gravity`, so the task uses that one.
- **Integer counters.** NVIDIA's runtime passes only float32 to a policy, Isaac Lab's history counters are int64. The policy stopped
  at its first step. The export script now converts them at the border of the file. 200 recorded steps give identical results.

Keep this in mind when you add an observation: run the export on a smoke checkpoint *before* a long training run.

`isaaclab leapp deploy --task Go1Offroad-Locomotion-GO1 --pipeline <bundle>.yaml` runs the bundle in simulation.
