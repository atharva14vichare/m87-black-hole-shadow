# Does M87* need a ring?

Everyone has seen the picture of the black hole in M87: an orange ring around a dark centre. But the Event Horizon Telescope doesn't take pictures. It records a few hundred numbers per night, and many different images fit them. Most groups that looked at the data again found a ring. One group said the ring is an artifact.

I wanted to check this myself with the public data. I fit sources with a ring and sources without one, gave both the same number of parameters and the same search effort, and asked which the data prefer.

![Best fits with and without a ring](figures/fig3_shapes.png)

*Best fit with a ring (top) and without one (bottom).*

## What came out

The ring wins on all four data sets, but in 2017 it is closer than I expected. Two blobs sitting above a bar fit those nights almost as well. The numbers below show how far the ring is ahead in BIC. Above 10 counts as very strong.

| Data | Closures only | With telescope calibration |
|---|---|---|
| 5+6 April 2017 | 6 | 6 |
| 10+11 April 2017 | 11 | 36 |
| 21 April 2018 | 53 | 62 |
| 25 April 2018 | 16 | 38 |

"Closures" are combinations of measurements in which each telescope's own errors cancel, so the first column doesn't depend on the calibration at all.

The ring is 44.4 ± 1.1 µas across (the EHT team found 43.9 ± 0.6). Its size is the same in 2017 and 2018, but the bright side moves.

![Ring size and bright side on each night](figures/fig7_epochs.png)

To get a mass I ray-traced 300 simple gas flows around spinning black holes. That gives 6.1 (+0.8/−1.0) billion solar masses. The error is big because we don't know exactly where the gas glows.

I also ran everything on fake data. Out of 32 simulated sources without a ring, none passed as a ring once the calibration was used ([plot](figures/fig5_validation.png)).

## Known problems

- The lead on 5+6 April 2017 is small.
- The method can miss a real ring. It found one in 29 of 38 simulated black holes.
- Error bars for single data sets are about 1.3 times too small. I can explain only part of that.
- The gas flows are simple, with no magnetic fields, so treat the mass as a rough estimate.

## Running it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                          # about a minute, no download needed
umbra fetch                     # gets the EHT data, 7 MB
python examples/one_night.py    # quick demo on one night
umbra all -j 2                  # everything, about 10 hours on a laptop
```

You can stop `umbra all` at any time and start it again later. It skips what is already done. `umbra --help` lists the steps, and the code is in [`src/umbra`](src/umbra).

## Data and papers

The data come from the EHT Collaboration's public releases ([details](data/README.md)). I'm not part of the collaboration.

- EHT Collaboration 2019, ApJL 875, L1, L3, L4, L6
- EHT Collaboration 2024, A&A 681, A79
- EHT Collaboration 2025, A&A 704, A91
- Miyoshi, Kato & Makino 2022, ApJ 933, 36 (argues against the ring)
- Blackburn et al. 2020, ApJ 894, 31 (closure statistics)
- Johnson et al. 2020, Science Advances 6, eaaz1310 (ring model)

MIT [license](LICENSE).
