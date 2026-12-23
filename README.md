# coiled-muscle-modeling

This repository is for developing models of Twisted and Coiled Polymer Actuators (TCPAs) using `pyelastica`, an open-source numerical Cosserat rod system solver.

## Installation

The project is managed with [uv](https://docs.astral.sh/uv/getting-started/installation/) and needs Python 3.10 or 3.11, which uv installs if it is missing.

```bash
git clone https://github.com/Ali-7800/coiled-muscle-modeling.git
cd coiled-muscle-modeling
uv sync
```

This also installs [MeshPyElastica](https://github.com/Ali-7800/MeshPyElastica) and [SVT](https://github.com/Ali-7800/SVT) from GitHub. Run the tests with `uv run pytest`.
