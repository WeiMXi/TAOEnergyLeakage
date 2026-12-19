# TAO Energy-Leakage Response Simulation (`10^8` IBD Coincidence Production)

**Independent research.** This project models a simplified TAO geometry. The authors are responsible for the model, assumptions and simulation results. Neither the JUNO nor the TAO Collaboration has issued this software or its data as an official release.

The Geant4 11.4.3 simulation and spectrum-folding package generates the conditional prompt energy-leakage response matrices ($R < 800\,\mathrm{mm}$ and $R < 650\,\mathrm{mm}$) of the Taishan Antineutrino Observatory (TAO) and folds them into the 20-keV benchmark leakage spectrum from arXiv:2405.18008 Fig. 4.

---

## 1. Repository Layout

```text
TAOEnergyLeakage/
├── CMakeLists.txt                       # CMake build configuration (C++23, Geant4 >= 11.4.2 + ROOT >= 6.36, no GUI)
├── README.md                            # Overview, physics specification, build & reproduction guide
├── include/tao/                         # C++ headers
│   ├── Config.hpp                       # Material fractions (0.1 wt% GdLS) and geometry parameters
│   ├── Core.hpp                         # Canonical 5 keV binning and step-deposit accounting helpers
│   ├── ReactorSource.hpp                # Joint finite-cylinder reactor core & detector vertex 1/L^2 sampler
│   ├── IBDSourceSampler.hpp             # Correlated 2-body IBD kinematics & importance-weighted sampler
│   ├── Coincidence.hpp                  # Truth prompt-delayed coincidence cuts and nuclear-Q audit ledger
│   └── CoincidenceMatrices.hpp          # Compact matrix accumulator (FV800 + FV650 + 1 mm R marginals)
├── src/                                 # C++ implementation
│   ├── Config.cpp
│   ├── Core.cpp
│   ├── ReactorSource.cpp
│   ├── IBDSourceSampler.cpp
│   ├── Coincidence.cpp
│   ├── CoincidenceSimulation.cpp        # Geant4 11.4.3 transport (EM opt4 + HP elastic + HP isotope capture)
│   ├── CoincidenceOutput.cpp            # ROOT persistence and JSON metadata manifest writer
│   ├── CoincidenceMatrices.cpp          # Flow-preserving weighted ratio & variance serialization
│   └── coincidence_main.cpp             # CLI entry point (`tao_coincidence`)
├── data/                                # Physics inputs (see data/README.md)
│   ├── README.md                        # Input provenance and schema description
│   ├── arxiv2405_18008_fig4_20keV_grid.csv # 20-keV benchmark grid used for spectrum folding (arXiv:2405.18008 Fig. 4)
│   └── ibd_forward_source_ibdxsec.root  # External IBD source table (not tracked in git; see data/README.md)
├── scripts/                             # Environment & production orchestration
│   ├── setup_environment.sh             # Self-contained conda-forge Geant4 + ROOT toolchain installer
│   ├── with_environment.sh              # Deterministic compiler, Geant4, and ROOT environment wrapper
│   ├── run_timed.py                     # Subprocess wall-clock and peak RSS profiler
│   └── run_coincidence_production.py    # Fail-closed 100 x 1M multi-process campaign runner
├── tools/                               # Shared Python utilities, matrix I/O, merger, folding & release tools
│   ├── campaign_utils.py                # Shared atomic filesystem, JSON digest, lock, and timing helpers
│   ├── root_utils.py                    # Shared ROOT histogram, moment-validation, and atomic-write helpers
│   ├── coincidence_matrix_io.py         # Fail-closed ROOT matrix reader/writer and scientific validator
│   ├── coincidence_response.py          # Event-tree coincidence reader and diagnostic summaries
│   ├── merge_coincidence_matrices.py    # Streaming raw-moment merger across 100 independent shards
│   ├── fold_leakage_spectrum.py         # Fold the 100M matrix into the 20-keV benchmark leakage spectrum
│   ├── prepare_release.py               # Sanitize and package validated 100M matrices, folded CSV, and checksums
│   └── source_contract.py               # Source-table validation for production admission
└── tests/                               # CTest (C++ and Python unit tests)
```

---

## 2. Physics & Selection Specification

- **IBD Cross Section & Kinematics**:
  - Differential and total inverse beta decay ($\bar{\nu}_e + p \to e^+ + n$) cross sections from `IBDxsec` (`result_LO`, O. Tomalak, Q. Liu, and Y.-F. Li, *Phys. Rev. D* **114**, 053010 (2026), `arXiv:2512.07956` (`Tomalak:2025jtn`)).
  - Exact two-body laboratory phase-space mapping with correlated positron and neutron four-momenta.
  - Importance proposal $q(E_\nu) = 0.5\,p(E_\nu) + 0.5\,u(E_\nu)$ over $1.81\text{--}15.0\,\mathrm{MeV}$ with exact event weight $w = p/q$.
- **Reactor Core & Detector Geometry**:
  - Fixed model fission fractions in isotope order U-235, U-238, Pu-239, Pu-241 are **0.58, 0.07, 0.30, 0.05**.
  - Effective TS1 uniform cylindrical core ($R = 1.85\,\mathrm{m}$, $H = 4.2\,\mathrm{m}$) centered at $(-43200, 0, 0)\,\mathrm{mm}$ ($43.2\,\mathrm{m}$ baseline) with exact joint core-to-vertex $1/L^2$ rejection sampling.
  - Primary IBD vertices generated within $R < 800\,\mathrm{mm}$ inside a spherical GdLS volume of radius $900\,\mathrm{mm}$ ($\rho = 0.916\,\mathrm{g\,cm^{-3}}$, $0.1\,\mathrm{wt\%}\ \mathrm{Gd}$, $\mathrm{H}:0.1201$, $\mathrm{C}:0.8776$, $\mathrm{N}:0.0004$, $\mathrm{O}:0.0009$, $\mathrm{Gd}:0.001$).
- **Geant4 11.4.3 Transport**:
  - `G4EmStandardPhysics_option4` (including native 2/3-$\gamma$ positron annihilation), `G4HadronElasticPhysicsHP`, and `G4NeutronCaptureProcess` paired with `G4NeutronRadCaptureHP` + isotope-resolved `G4NeutronHPCaptureXS` ($0\text{--}20\,\mathrm{MeV}$).
  - Prompt integration window: $200\,\mathrm{ns}$ (non-capture-family LS depositions, including prompt neutron recoil). Capture-family descendants are tracked to a $200\,\mu\mathrm{s}$ horizon and scored separately as delayed energy.
- **Truth-Level Coincidence Selection (No Muon Veto)**:
  - Single neutron capture in GdLS with $2\,\mu\mathrm{s} < t_{\mathrm{capture}} < 100\,\mu\mathrm{s}$, $\Delta R(\text{prompt, delayed}) < 500\,\mathrm{mm}$, and $4\,\mathrm{MeV} < E_{\mathrm{delayed,dep}}^{\mathrm{LS}} < 10\,\mathrm{MeV}$.
  - Evaluated simultaneously for both fiducial volumes **$R_{\mathrm{prompt}} < 800\,\mathrm{mm}$ (`FV800`)** and **$R_{\mathrm{prompt}} < 650\,\mathrm{mm}$ (`FV650`)**.
  - The liquid scintillator temperature is fixed at **223.15 K** (−50 °C). The production validator rejects other temperatures. The density and elemental fractions remain fixed. The observable is deposited energy before optical transport, detector resolution and reconstruction.

## Licensing and data

[BSD-3-Clause](LICENSE) covers the original software. See [physics inputs](data/README.md) and [citation metadata](CITATION.cff). The 100M outputs belong in GitHub Releases only. No historical acceptance number is used for this temperature.

## 3. Build & Verification

### 3.0 Create the Local Toolchain (once)

The setup script targets Linux x86-64. The build needs Geant4 11.4.3 and ROOT 6.36.10. To create a self-contained conda-forge environment:

```bash
bash scripts/setup_environment.sh
```

The environment is installed at `~/opt/tao-env` (override with
`TAO_ENV_PREFIX`). `scripts/with_environment.sh` auto-detects it and exports
the C++ compiler, ROOT, Geant4, and every Geant4 dataset variable. For native
installations, set `TAO_GCC_PREFIX`, `TAO_G4_PREFIX`, and `TAO_ROOT_PREFIX`.
Set `TAO_CC` and `TAO_CXX` if the compiler binaries use nonstandard names.

### 3.1 Compile and Run Unit Tests (`CTest`)

```bash
bash scripts/with_environment.sh cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
bash scripts/with_environment.sh cmake --build build -j16
bash scripts/with_environment.sh ctest --test-dir build --output-on-failure
```

### 3.2 Run Python Test Suite Directly

```bash
bash scripts/with_environment.sh python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 4. Running the Simulation & Reproducing the $10^8$ Matrix

Place the external source table `ibd_forward_source_ibdxsec.root` in `data/` before transport (see `data/README.md` for its required schema). The default production plan uses 100 independent runs of one million events. The first run gates worker admission. Local campaign files include machine-specific audit information. Distribute only the prepared release assets.

### 4.1 Single-Shard Smoke Run (Matrix Mode)

```bash
bash scripts/with_environment.sh ./build/tao_coincidence \
    --production-matrices \
    --events 10000 \
    --seed 2026110000 \
    --source-table data/ibd_forward_source_ibdxsec.root \
    --job-id demo-shard \
    --output runs/demo_shard.root
```

### 4.2 Full $10^8$-Event Production Campaign ($100 \times 10^6$ Shards, 16 Workers)

```bash
bash scripts/with_environment.sh python -B scripts/run_coincidence_production.py \
    --campaign-dir runs/run_100m \
    --source-table data/ibd_forward_source_ibdxsec.root \
    --executable build/tao_coincidence \
    --workers 16
```

### 4.3 Fold the Matrix into the 20-keV Leakage Spectrum

```bash
bash scripts/with_environment.sh python tools/fold_leakage_spectrum.py \
    --matrices runs/run_100m/final/coincidence.root \
    --grid-csv data/arxiv2405_18008_fig4_20keV_grid.csv \
    --output runs/leakage_spectrum.csv \
    --expected-events 100000000
```

To analyze a downloaded release, substitute its ROOT file for `--matrices`. No source table is needed for folding. The output file must be new. Columns `Folded_ThisWork_FV650` and `Folded_ThisWork_FV800` hold conditional predictions. Each 20 keV input bin is split equally among four 5 keV bins. Row normalization includes flow bins. The CSV retains the grid window only. Absolute rates require a separate energy-dependent selection efficiency.

### 4.4 Prepare release assets

After a successful production run, use the same campaign arguments with `--resume --verify-only`. Then run

```bash
bash scripts/with_environment.sh python tools/prepare_release.py runs/run_100m/final/coincidence.root ../release
```

The new directory contains a ROOT matrix, folded CSV and SHA256SUMS. Verify checksums from that directory with `sha256sum -c SHA256SUMS`. Local receipts are excluded. Run seeds, diagnostics, cuts and temperature remain available in the matrix.

For a production run with a custom shard layout, pass the original production plan with
`--campaign-plan path/to/plan.json`. The packager checks the plan digest, shard
identities, event counts and embedded acceptance receipts before removing
private provenance. The plan stays with the private campaign records.

## 5. ROOT Output Schema (100M Matrix)

All 2D matrices have $2400 \times 2400$ regular $5\,\mathrm{keV}$ bins spanning $0\text{--}12\,\mathrm{MeV}$ ($X = T_{e^+} + 2m_e$, $Y = E_{\mathrm{prompt,dep}}^{\mathrm{LS}}$) plus underflow/overflow bins:

- **`Normalized/Energy_leakage_FV800`** (`TH2D`): Conditional selected response matrix $P(Y_j \mid X_i, \mathrm{PassAll}, R < 800\,\mathrm{mm})$.
- **`Normalized/Energy_leakage_FV650`** (`TH2D`): Conditional selected response matrix $P(Y_j \mid X_i, \mathrm{PassAll}, R < 650\,\mathrm{mm})$.
- **`Preselection/Energy_leakage_FV800`** & **`Preselection/Energy_leakage_FV650`** (`TH2D`): Pre-selection control matrices.
- **`RawProposal/{Pre, Selected, Pre_FV650, Selected_FV650}`** (`TH2D`): Raw integer event counts.
- **`Weighted_Response/SumW_*`** & **`SumW2_*`** (`TH2D`): Importance weight sums and squared-weight sums.
- **`Denominators/{Count, SumW, SumW2}_*`** (`TH1D`): Flow-inclusive per-row denominators.
- **`Diagnostic/RadiusFinePre_*`** & **`RadiusFineSelected_*`** (`TH1D`): $1\,\mathrm{mm}$-binned truth radius distributions over $0\text{--}800\,\mathrm{mm}$.
