# Experimental data

Measurements of coiled (`Monocoil`) and supercoiled (`Supercoil`) muscles. The `paper_` files hold the curves used for [Tsai et al., Advanced Science 2026](https://doi.org/10.1002/advs.202521604). Each file has two columns.

| File | First column | Second column |
|------|--------------|---------------|
| `paper_passive.txt` | strain in % | stress in MPa, at room temperature |
| `paper_active.txt` | strain in % | stress in MPa, with the muscle heated |
| `strain_temperature.txt` | temperature in °C | strain in mm/mm, negative in contraction |
| `Passive/1.txt` to `10.txt` | strain in % | force in N, for 10 repeated measurements |
| `Active/1.txt` to `10.txt` | strain in % | force in N, for 10 repeated measurements with the muscle heated |

The repeated measurements were made on different samples than the `paper_` curves, so the two do not coincide.

The library reads these files directly. `conversion_notebook.ipynb` converts a file, or a folder of repeated measurements, to `.dat` files that `MuscleCurve.load` and `MuscleCurve.load_list` open. A `.dat` file may not open with a different version of SVT.
