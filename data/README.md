# Data

`umbra fetch` downloads 16 CSV files (about 7 MB) from the Event Horizon Telescope Collaboration's public repositories into `data/raw/` and checks them against `checksums.json`.

| Release | Nights used | Reference |
|---|---|---|
| [2019-D01-01](https://github.com/eventhorizontelescope/2019-D01-01) | 5, 6, 10, 11 April 2017 (2 bands each) | EHTC 2019, ApJL 875, L3 |
| [2024-D01-01](https://github.com/eventhorizontelescope/2024-D01-01) | 21, 25 April 2018 (4 bands each) | EHTC 2024, A&A 681, A79 |

The data are released under the ODC Public Domain Dedication and License. They are not redistributed here.

The files define the baseline from station 1 to station 2 as (x1 − x2)/λ, which goes with the Fourier kernel exp(+2πi…). The reader negates (u, v) so that the rest of the code can use exp(−2πi…). Skipping this step rotates every image by 180°.
