# coiled-muscle-modeling

Simulations of coiled and supercoiled artificial muscles, made of twisted nylon fibers that contract when they are heated. Each fiber is a Cosserat rod, solved with [PyElastica](https://github.com/GazzolaLab/PyElastica).

The repository has two uses:

- It reproduces the simulations in Figures 4 and 5 of [Tsai et al., *Advanced Science* 2026](https://doi.org/10.1002/advs.202521604).
- It is a library for putting coiled muscles into your own simulations, alone, in series, or attached to a rigid body.

## Installation

The project is managed with [uv](https://docs.astral.sh/uv/getting-started/installation/) and needs Python 3.10 or 3.11, which uv installs if it is missing.

```bash
git clone https://github.com/Ali-7800/coiled-muscle-modeling.git
cd coiled-muscle-modeling
uv sync
```

This also installs [MeshPyElastica](https://github.com/Ali-7800/MeshPyElastica) and [SVT](https://github.com/Ali-7800/SVT) from GitHub. Run the tests with `uv run pytest`.

To use the library in another uv project, add it from GitHub, which brings the other two along:

```bash
uv add "coiled-muscle-modeling @ git+https://github.com/Ali-7800/coiled-muscle-modeling.git"
```

## Quick start

This heats a 10 mm coiled muscle without a load and prints how much it contracts. It also saves a page in `QuickStart/` that shows the muscle in a browser.

```python
import numpy as np
from svt import SI, Measured

from coiled_muscle_modeling import (
    MuscleUnits,
    SamuelPaperMonocoil,
    SingleMuscleSimSettings,
    muscle_strain,
    muscle_stretching_actuation_simulator,
)

muscle = SamuelPaperMonocoil(
    coil_radius_modifier=1.0,
    fiber_radius_modifier=1.0,
    muscle_length=Measured(10, MuscleUnits.mm()),
    unit_collection=SI(),
)
settings = SingleMuscleSimSettings(
    sim_name="QuickStart",
    additional_identifier="",
    final_time=2.0,
    constrain_settings=SingleMuscleSimSettings.ConstrainSettings("Actuation"),
    forcing_settings=SingleMuscleSimSettings.ForcingSettings(
        force_magnitude=0.0,
        desired_muscle_strain=0.0,
        start_force_direction=np.array([0.0, 0.0, -1.0]),
        end_force_direction=np.array([0.0, 0.0, 1.0]),
        ramp_up_duration=1.0,
    ),
    actuation_settings=SingleMuscleSimSettings.ActuationSettings(
        actuate=True, actuation_duration=1.0
    ),
    post_processing_settings=SingleMuscleSimSettings.PostProcessingSettings(
        save_folder="QuickStart"
    ),
)
analysis, _ = muscle_stretching_actuation_simulator(muscle, settings)
strain = muscle_strain(analysis, muscle.geometry.direction)[-1]
print(f"Strain: {100 * strain:.1f} %")
```

## Reproducing the paper

Run the scripts with `uv run python`, for example `uv run python examples/figure_5/equilibrium_stroke.py monocoil`. They save their results in the current folder. `monocoil` is the coiled muscle and `supercoil` the supercoiled one. Shorten a run with `--final-time`, or `--points` for a curve, but the muscle may then not reach its final strain.

| Figure | Script in `examples/` | Result |
|---|---|---|
| 4A, B, E | `figure_4/muscle_models.py` | the two muscle models, heated without a load |
| 5B | `figure_5/antagonistic_arm.py` | the arm with a biceps and a triceps muscle |
| 5D | `figure_5/passive_curve.py`, `figure_5/active_curve.py` | stress against strain at room temperature and heated, next to the measurements |
| 5E | `figure_5/equilibrium_stroke.py` | the antagonistic stroke, where the passive curve crosses the inverted total curve |

The Cosserat rod strokes in Figure 5E come from that crossing and not from the arm simulation:

| Muscle | Simulated curves | Measured curves | Arm simulation |
|---|---|---|---|
| Coiled | 7.7 % | 7.2 % | 13.5 % |
| Supercoiled | 17.5 % | 16.9 % | about 19 % |

The simulated strokes use five forces per curve, so other values of `--points` change them slightly. The supercoiled muscle has three fibers in contact and takes much longer: allow under a minute per force for the coiled muscle and several minutes for the supercoiled one.

For the coiled muscle, the Figure 5 scripts use the nominal radii at room temperature. When it is heated they use a coil radius factor of 1.08 and a fiber radius factor of 0.92, which fits the measured total curve better.

## Building your own simulation

| To simulate | Use | Example in `examples/` |
|---|---|---|
| one muscle, pulled or heated | `muscle_stretching_actuation_simulator` | `single_muscle/tensile_test.py` |
| one muscle over several load cycles | `muscle_stretching_actuation_simulator_multicycle` | `single_muscle/passive_curve_after_cycling.py` |
| a stress-strain curve | `simulate_isobaric_curve`, `simulate_isometric_curve` | `figure_5/curve_common.py` |
| two muscles joined end to end | `series_muscle_contraction_simulation` | `multiple_muscles/muscles_in_series.py` |
| two muscles that turn a rigid body | `parallel_muscle_contraction_simulation` | `multiple_muscles/rigid_beam.py` |
| many geometries at once | `grid_muscle_stretching_actuation_simulator` | `multiple_muscles/geometry_grid.py` |

The rigid body can be any mesh, as a MeshPyElastica `GeneralRigidBody`. `SamuelPaperMonocoil` and `SamuelPaperSupercoil` are the muscles of the paper. For a different geometry, subclass `HierarchicalMuscleBase` as they do in `coiled_muscle_modeling/muscle/library.py`.

The octopus arm and trunk code still uses an earlier interface and does not run.

## Experimental data

The measurements are in [`coiled_muscle_modeling/muscle/experimental_data`](coiled_muscle_modeling/muscle/experimental_data/README.md): the curves used in the paper, strain against temperature, and ten repeated passive and active measurements per muscle. The repeats were made on different samples than the paper curves, so the two do not coincide. The coiled repeats are much stiffer.

## Citation

If you use this code or data, please cite:

> S. Tsai, L. Cheng, A. Albazroun, et al., "Hierarchical Artificial Muscle with Nonlinear Elasticity for Antagonistic and Cyclic Robotics," *Advanced Science* 13 (2026): e21604, https://doi.org/10.1002/advs.202521604

```bibtex
@article{tsai2026hierarchical,
  title   = {Hierarchical Artificial Muscle with Nonlinear Elasticity for Antagonistic and Cyclic Robotics},
  author  = {Tsai, Samuel and Cheng, Liuyang and Albazroun, Ali and Wang, Qiong and Kim, Jeongmin and Tekinalp, Arman and Kim, Soonwook and Simcox, Charlie and Downing, Ryne and Sivaramakrishnan, Vagish and Carsello, Grace and Bimrose, Miles and Eom, Wonsik and King, William P. and Gazzola, Mattia and Tawfick, Sameh},
  journal = {Advanced Science},
  volume  = {13},
  pages   = {e21604},
  year    = {2026},
  doi     = {10.1002/advs.202521604}
}
```
