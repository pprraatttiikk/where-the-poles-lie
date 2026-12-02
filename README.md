# Where the Poles Lie

**Variational Quantum Algorithms for Spectral Functions in Correlated Lattice Models**

Pratik Shree Oli · Reed College · May 2026  
Advisor: Darrell Schroeter

[Read the full thesis (PDF)](thesis.pdf)

## Repository

- `thesis.pdf` — final thesis.
- `latex/` — LaTeX source and available figures.
- `research-code/` — Python modules and Jupyter notebook (VQE, SSVQE, Hubbard and t-J models, Green's functions, and exact diagonalization).

## Research code

```sh
cd research-code
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab notebook.ipynb
```

Run the notebook from `research-code/`. The original notebook used Python 3.13.11; exact dependency versions were not supplied. Generated plots and CSV files are written to the configured output directory. Notebook outputs have been cleared.

## LaTeX

The final PDF is included unchanged. The source uses the Reed thesis class and BibTeX. Some original figure and listing files were outside the supplied LaTeX archive; see [missing assets](latex/MISSING_ASSETS.md). Once those files are restored, build from `latex/` with `latexmk -pdf thesis.tex` (TeX Live or MacTeX with the required packages).

## Citation

Oli, P. S. (2026). *Where the Poles Lie: Variational Quantum Algorithms for Spectral Functions in Correlated Lattice Models*. Undergraduate thesis, Reed College.
