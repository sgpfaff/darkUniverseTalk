# Dark matter: a talk for a high-school space club

Interactive widget and simulation movies for a 30-minute introduction to dark matter.

**Try the widget:** https://sgpfaff.github.io/darkUniverseTalk/

## What's here
- `widgets/orbits/` — galaxy orbits widget (open `index.html` in any browser, no install needed).
  - *Toy galaxy*: orbit speed depends on how much mass is inside the orbit; spreading the mass out makes the speeds flat.
  - *NGC 3198*: see the galaxy, predict star speeds from the visible matter, compare with measurements, then add invisible matter.
  - *Fit a galaxy*: fit the invisible matter in five more galaxies yourself.
  - `src.html` is the source; `scripts/build_widgets.py` inlines the galaxy data to make `index.html`.
- `sim/` — a small GPU particle-mesh cosmological simulation (PyTorch) and the scripts that render the movies:
  with vs. without dark matter, a zoom into a Milky-Way-mass halo, a galaxy-cluster zoom, and a "raisin bread" expanding-universe Short.
  `sim/test_linear_growth.py` checks the code against linear theory.
- `sim/desi3d.py` — 3D fly-throughs of the DESI DR1 galaxy map.
- `scripts/prep_galaxies.py` — turns SPARC rotation curves into the widget's galaxy data (`data/galaxies.json`).

The movies are attached to the GitHub releases rather than stored in the repository.

## Data and credits
- Rotation curves: SPARC — Lelli, McGaugh & Schombert 2016, AJ 152, 157 (http://astroweb.cwru.edu/SPARC/).
- Galaxy map: DESI Data Release 1 (DESI Collaboration 2025), Bright Galaxy Survey clustering catalogues (https://data.desi.lbl.gov/doc/releases/dr1/).
- Initial conditions: CAMB (Lewis, Challinor & Lasenby 2000) with Planck 2018 cosmological parameters.
