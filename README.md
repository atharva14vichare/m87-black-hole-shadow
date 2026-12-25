# Does M87* need a ring?

An independent re-analysis of public Event Horizon Telescope data of the black hole in M87, from interferometric visibilities to the mass of the black hole.

![Best sources with and without a ring](figures/fig3_shapes.png)

*The best source with a ring (top) and without one (bottom) for each independent data set. In 2017 a source made of three blobs reproduces the closure data almost as well as a ring. On 21 April 2018, with a new telescope in Greenland, the best source without a ring turns out to be a ring built from blobs.*

## The question

The famous picture of the black hole in M87 is a reconstruction. The telescope array measures only a few hundred numbers per night, and an infinite number of images fit them. Most teams that re-analysed the data found a ring, and one argued that it is an artifact. This project asks a sharper question than "what does it look like?":

> If sources with and without a ring get the same number of parameters and the same search effort, how strongly do the data prefer the ring, and which measurements decide it?

The main analysis uses only closure quantities, combinations of measurements in which every telescope's calibration error cancels exactly. A second test then adds what is known about the calibration.

The answer in short: a source with a ring is preferred on every night. In 2017 a source made of a few blobs comes close, though, and it takes the calibration of the telescopes, or the better array of 2018, to tell the two apart.

## Results

### How strongly do the data prefer a ring?

A ring is preferred on every night, but how strongly depends on how hard the alternative is allowed to try. The table lists how far the best source with a ring is ahead of the best source without one. BIC is the Bayesian information criterion: positive differences favour the ring, 6 to 10 counts as strong and more than 10 as very strong. ln B is the logarithm of the full Bayes factor, for which 3 to 5 is strong and more than 5 very strong.

| Data set | Simple alternatives, up to 13 parameters (BIC) | Flexible alternatives, up to 32 (BIC) | The same (ln B) | With amplitude calibration (BIC) |
|---|---|---|---|---|
| 5+6 April 2017 | +388 | +6 | +10 | +6 |
| 10+11 April 2017 | +303 | +11 | +19 | +36 |
| 21 April 2018 | +870 | +53 | +42 | +62 |
| 25 April 2018 | +42 | +16 | +22 | +38 |

In the first column the case looks closed. In the second it is much closer, at least for 2017: two blobs above a bar, a source that the search found by itself, imitate the ring well. Two further results separate them. Adding the telescopes' amplitude calibration raises the lead of the ring to +36 or more on three of the four data sets, but leaves it at +6 on 5+6 April 2017. On 21 April 2018 the lead drops from +53 to +13 without the telescope in Spain and to +16 without the one in Greenland, so the long baselines to these two do most of the work.

![Which measurements separate the ring from its best impostor](figures/fig4_tiebreakers.png)

*Left: the lead of the ring with closures alone and after adding the amplitude calibration. Right: the lead on 21 April 2018 after removing one telescope at a time.*

### Does the ring change?

The diameter is 44.4 ± 1.1 µas over the four data sets, against 43.9 ± 0.6 µas published by the Event Horizon Telescope Collaboration. The average diameter is the same in both years (the ratio is 1.00), while the bright side moves by about 62°. This is expected if gravity sets the size of the ring and the gas sets its brightness.

![Diameter and bright side on each night](figures/fig7_epochs.png)

### What does the black hole weigh?

Ray tracing of 300 simulated accretion flows gives the ratio between ring diameter and mass. The result is 6.1 (+0.8/−1.0) billion solar masses at a distance of 16.8 Mpc. This agrees with the value of the Event Horizon Telescope Collaboration (6.5 ± 0.7) and, within the errors, with the lower value from the motions of stars measured with JWST and Keck (5.4). The error is large because the size of the ring depends on where the gas shines, and not on gravity alone.

![Ray-traced black holes and the calibration factor](figures/fig8_kerr.png)

## How it was checked

Every step was tested against something known before it was applied to M87*.

| Check | Outcome |
|---|---|
| Scan-averaged data against the visibility counts in EHT Paper VI, Table 1 | identical on all four nights of 2017 |
| Random station gains added to the data | closures unchanged to numerical precision |
| Closure likelihood against a fit of every gain, and calibrated likelihood against the full covariance matrix | equal |
| Analytic derivatives of all models against finite differences | equal |
| Ray-traced shadow against Bardeen's formula for a spinning black hole | within 1% |
| Bayesian evidence against nested sampling, on models where nested sampling is reliable | equal within errors |
| Error bars, on 100 simulated rings | the 68% intervals contain the true diameter 58% of the time, so the errors of single data sets are about 1.3 times too small; the error of the mean would grow from 1.1 to 1.2 µas |
| Global search, on 160 simulated skies | missed the true solution in 1 of them |
| Whole comparison, on 32 simulated impostors and 38 simulated black holes | with calibration, the ring wins for 0 impostors and 29 black holes, so it rarely sees a false ring but can miss a real one ([figure](figures/fig5_validation.png)) |
| Images made without assuming a ring, on one simulated ring and one simulated impostor | both look like a ring (96% and 77% of samples), so images alone do not decide the question |

## Run it

Everything runs on a laptop. It was developed on an Apple M2 with 8 GB of memory and needs about 250 MB of disk space, including the Python environment.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest                            # 40 tests, about 40 s, no download needed
umbra fetch                       # download and verify the public EHT data (7 MB)
python examples/one_night.py      # quick demo: fit one night with and without a ring
umbra all -j 2                    # full analysis with two workers; every job is cached, so it can be interrupted
```

The full analysis takes about 20 hours of processor time, so roughly 10 hours with two workers. On a Mac, `taskpolicy -c utility umbra all -j 2` caps the clock speed and keeps the fan quiet, at 70 to 80% of the full speed.

Stages can also be run one at a time (`umbra --help`). To redo a stage, delete its folder in `results/`. Only `results/summary.json` is stored here; the individual fits are too many to include and are rebuilt by the pipeline.

## Repository map

| Path | Contents |
|---|---|
| [`src/umbra/data.py`](src/umbra/data.py) | Download, parsing, scan averaging |
| [`src/umbra/closure.py`](src/umbra/closure.py) | Closure phases and amplitudes, exact covariance, likelihood |
| [`src/umbra/systematics.py`](src/umbra/systematics.py) | Error floor measured from closures that carry no source information |
| [`src/umbra/models.py`](src/umbra/models.py) | Rings, disks and Gaussians with analytic Fourier transforms and derivatives |
| [`src/umbra/fit.py`](src/umbra/fit.py) | Global search, Bayesian evidence, nested-sampling cross-check |
| [`src/umbra/imaging.py`](src/umbra/imaging.py) | Non-parametric imaging by Hamiltonian Monte Carlo |
| [`src/umbra/kerr.py`](src/umbra/kerr.py) | Ray tracing around a spinning black hole |
| [`src/umbra/synth.py`](src/umbra/synth.py) | Synthetic observations with real coverage and noise |
| [`src/umbra/cli.py`](src/umbra/cli.py) | The pipeline: what is run, and how often |
| [`src/umbra/summary.py`](src/umbra/summary.py) | From raw results to the numbers quoted here |
| [`examples/one_night.py`](examples/one_night.py) | A small demo to run and change |
| [`tests/`](tests) | Checks against theory, finite differences and independent algorithms |

## Where this can go

1. Replace the toy accretion flows with public simulation libraries. This attacks the largest error in the mass.
2. Add the 2021 observations of M87* and the 2017 data of Sgr A*, which varies within a single night.
3. Swap the Gaussian random field for a diffusion model in PyTorch, and test with the same simulations whether it invents rings.
4. Repeat the leave-one-telescope-out experiment for stations that do not exist yet, to find where a new dish would teach us most.
5. Extend the closures to polarized light, which traces magnetic fields near the horizon.

## Data and references

The data are public, released by the Event Horizon Telescope Collaboration under the ODC Public Domain Dedication ([details](data/README.md)). This project is not affiliated with the collaboration. It analyses the same data as earlier work, so it is an independent check and not an independent detection.

Main references:

- Event Horizon Telescope Collaboration 2019, ApJL 875, L1, L3, L4 and L6 (first results, data, imaging, modelling)
- Event Horizon Telescope Collaboration 2024, A&A 681, A79 (2018 observations)
- Event Horizon Telescope Collaboration 2025, A&A 704, A91 (ring in 2017, 2018 and 2021)
- Miyoshi, Kato & Makino 2022, ApJ 933, 36 (the argument that the ring is an artifact)
- Blackburn et al. 2020, ApJ 894, 31 (closure statistics)
- Johnson et al. 2020, Science Advances 6, eaaz1310 (ring model)
- Liepold et al. 2026, arXiv:2611.05486 (mass from JWST and Keck)

## License

Code is under the [MIT license](LICENSE).

