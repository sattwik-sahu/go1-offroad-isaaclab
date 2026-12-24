# Terrain and ground

Code: `src/go1_offroad/terrains/`, `mdp/ground.py`. Settings: `conf/terrain/`, `conf/ground/`

## Shape of the ground

1. Smooth 2D noise is made at three sizes: 8 m hills, 4 m dips and 2 m undulations, and added up.
2. Small 0.5 m bumps are added on top. Their height differs by region.
3. The result is a height map with one value every 10 cm (a DEM).
4. Newton gets it as a height field, which is faster and more reliable for contacts than a loose triangle mesh.

The map is 10 rows × 16 columns of 8 m patches. Rows get harder:

| | Row 0 | Row 9 |
|---|---|---|
| Slope (95 % of the ground is flatter) | 2° | 30° |
| Small bumps, standard deviation | 0 | 25 mm |

**Curriculum.** Robots start on rows 0 to 3. A robot that collects more than 75 % of the possible velocity reward moves
to a harder row. Below 50 % it moves to an easier one. Isaac Lab's default looks at distance walked instead, which
misjudges robots that were told to walk slowly or change direction.

**Change from the plan.** The plan had a separate noise image per patch. I made one continuous landscape whose
difficulty rises along it, so there are no steps where patches meet.

## Ground properties

The map is divided into irregular regions (Voronoi cells, about 2.5 m across). Each region draws its own values.
Between regions the values blend over 30 cm.

| Property | Range | Meaning |
|---|---|---|
| `friction` | 0.2 to 1.2 | mud or wet leaves to rubber on concrete |
| `rolling` | 0.1 to 5 mm | resistance against the round foot rolling |
| `sink_depth` | 1 to 25 mm | **squishiness**: how far a foot sinks when two feet carry the robot |
| `damping_ratio` | 0.3 to 1.2 | **bounciness**: below 1 the ground springs back, above it is dead |
| `roughness` | 0 to 1 | share of the small bumps that the region gets |

Every 20 ms the code looks up the values under each foot and writes them to that foot's contact settings.

### From sink depth to simulation

The contact acts as a spring and a damper:

```
stiffness ke = 64 N / sink_depth                    64 N = half the robot's weight
damping   kd = 2 · damping_ratio · √(ke · 6.5 kg)    capped at 800 N s/m
```

Two things about the solver cost me time, so keep them in mind when you change the physics:

- **`cone="elliptic"` is required.** With `pyramidal`, the ground came out 3 to 4 times too stiff, and its stiffness
  changed with friction. Pyramidal is about 35 % faster, which is tempting.
- **`solref_mode = 0`** tells the solver to read `ke` and `kd` as real forces. The default means something else.

### Checked in simulation (`tests/test_ground_physics.py`)

| Check | Result |
|---|---|
| Sink depth 1.0 / 2.5 / 5.0 / 7.5 mm requested | 0.8 / 2.0 / 4.0 / 6.0 mm measured, always about 20 % less |
| Friction 0.15 / 0.25 / 0.40 requested | 0.16 / 0.25 / 0.40 measured while sliding |
| Less damping | foot rebounds more |
| Hard landing on the softest ground | 24 mm deep, then recovers. Nothing falls through |

## What this model cannot do

- The ground springs back fully. There are no footprints, no mud piling up, and no sand flowing away.
- It is not sticky. You chose this. A foot is never held back when it lifts.
- The bumps are 10 cm wide at the least. There are no stones, steps, gaps or loose objects.
- The policy is blind. It only feels the ground through its joints and IMU.

## Effects of changing settings

| Change | Expect |
|---|---|
| Higher `slope_deg` or `roughness_std` | slower learning, higher steps, more energy used |
| Lower `friction` minimum | shorter, more careful steps; below about 0.2 slopes become impossible |
| Higher `sink_depth` maximum | higher foot lift; 25 mm is the most that was tested, feet went at most 23 mm deep |
| Smaller `cell_size` | properties change within a step, so adapting gets harder |
| `ground=uniform` | an easy baseline to see what the regions cost |

After changing anything here, run `docker/run.sh test`.

## Harder ground from iteration 1250

By iteration 1250 of W&B run `11jzy8z3` the first terrain was mastered, so its limits were raised and training went on
from that checkpoint. The same policy on both, 2,048 robots for 20 s each (`scripts/play.py`, training seed 42):

| | Before: 20°, 12 mm bumps, friction from 0.3, sink to 15 mm | After: 30°, 25 mm, 0.2, 25 mm |
|---|---|---|
| Robots that fell | 0.3 % | 5.4 % |
| Fell on the hardest row | 1.6 % | 30.6 % |
| Velocity error | 0.089 m/s | 0.114 m/s |
| Deepest foot below the surface | 21 mm | 23 mm |

The new limits are in `conf/`. The Python defaults in `terrains/cfg.py` still hold the first, easier values.

## Ditches

Steep-walled trenches carved into the landscape (`ditches_per_patch` and `ditch_*` in `conf/terrain/offroad.yaml`,
`carve_ditches` in `terrains/world.py`). About two per 8 × 8 m patch, 0.3 to 0.8 m wide, 2 to 6 m long, with rounded
ends. The depth grows with the difficulty row, from 3 cm to 15 cm (70 to 100% of that per ditch). 15 cm is about half
the Go1's standing height: deep enough to stop a policy that has only seen 2.5 cm bumps, low enough to climb.

The actor is blind: it can only feel a ditch through its legs and body, not see it coming. The critic's height scan
does see it. Off by default in code, so runs trained before 2026-12-21 replay on their own terrain. Currently also off
in `conf/terrain/offroad.yaml`; set `ditches_per_patch: 2.0` to use them.
