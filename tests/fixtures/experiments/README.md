# UCI Wine — frozen real-data validation fixture

Source: https://archive.ics.uci.edu/dataset/109/wine

Download: https://archive.ics.uci.edu/static/public/109/wine.zip

Attribution: Aeberhard, S. & Forina, M. (1992). *Wine* [Dataset]. UCI Machine
Learning Repository. https://doi.org/10.24432/C5PC7J

License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

`wine.data` and `wine.names` are unchanged files from the official archive,
downloaded 2026-09-07. The data has 178 rows, 13 numeric features and 3 classes.
SHA-256 of `wine.data`:
`6be6b1203f3d51df0b553a70e57b8a723cd405683958204f96d23d7cd6aea659`.

`tests/experiment_data.py` maps labels 1–3 to 0–2 and creates a fixed stratified
split using seed 20260907: 105 train, 34 validation, 39 test rows. No rows are
discarded. The schema rejects duplicate IDs or identical feature rows across
splits. Neither scaling nor classifier fitting uses validation/test labels.

This tests execution on real measurements. The report/gap used by the test is
explicitly an engineering fixture, not a gap discovered by literature research.
