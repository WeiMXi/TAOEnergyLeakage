# Physics inputs

The simulation accepts a frozen source table named `ibd_forward_source_ibdxsec.root`.
Its histograms encode the incoming energy distribution, conditional lab-angle CDF,
kinematic targets and particle masses. The fixed model fractions are listed below.

| Isotope | Fission fraction |
| --- | ---: |
| U-235 | 0.58 |
| U-238 | 0.07 |
| Pu-239 | 0.30 |
| Pu-241 | 0.05 |

The source uses the weighted sum of the four fluxes multiplied by the total
cross section once and normalized over the modeled energy interval. The
conditional angle distribution is independent of the isotope fractions.
Schema 2 requires the listed order and fractions. A source file must pass both the source-contract validator and the
C++ sampler checks. The table is an external input. A source-only checkout can
build and analyze a release matrix without generating this table.

The model uses [IBDxsec](https://github.com/tomalak7/IBDxsec) with the
`result_LO` prescription and two-body kinematics. See
[arXiv:2512.07956](https://arxiv.org/abs/2512.07956). Above 10 MeV the model
extends beyond its quoted sub-per-mille accuracy range.

The 20 keV grid represents the benchmark curves in
[arXiv:2405.18008, Fig. 4](https://arxiv.org/abs/2405.18008).
The blue curve drives the fold. The orange curve is the FV650 comparator.
No green curve enters the calculation. Each energy is treated as a lower bin edge.
The software license covers project code. Third-party inputs retain their own terms.
