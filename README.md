# coiled-muscle-modeling

This repository is for developing models of Twisted and Coiled Polymer Actuators (TCPAs) using `pyelastica`, an open-source numerical Cosserat rod system solver.

## Installation

Below are steps of how to install `coiled-muscle-modeling`. `poetry` is used to manage
the project, although most of the important commands will be provided in `Makefile`.

1. Clone!

First **create the fork repository and clone** to your local machine.

2. Virtual python workspace: `conda`, `pyenv`, or `venv`.

We recommend using python version above 3.10.

```bash
conda create --name coiled-muscle-modeling-env
conda activate coiled-muscle-modeling-env
conda install python==3.10
```

3. Setup [`poetry`](https://python-poetry.org) and `dependencies`!

```bash
make poetry-download
make install
make pre-commit-install
```

