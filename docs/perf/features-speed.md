# Faster feature builds (FL-27)

`make features` on a synthetic table shaped like IEEE-CIS: 300,000 rows from
`tests.fixtures.make_fixture --rows 300000`, widened to 435 columns with 400 random float
columns in silver and the gold splits. Three runs per version with `make bench-features`
(fresh process, timeline cache removed each run), 4 CPUs, Polars 1.x. Real IEEE-CIS
numbers: run `make bench-features` on `main` and on this branch.

| Version | Wall time (median) | Peak memory (median) |
|---|---:|---:|
| Before (`main` at 0cff61d) | 2.66 s | 1,469 MB |
| Features as lazy queries run together (`collect_all`) | 2.41 s | 1,546 MB |
| + silver scanned lazily, only the 12 feature columns read | 2.06 s | 1,127 MB |
| + one split built, written and dropped at a time | **2.02 s** | **1,014 MB** |

Where the time went before (one run): reading all of silver 0.23 s (the pruned read takes
0.01 s), the twelve features one after another 0.99 s (the two history features 0.2 s
each), joining and writing the three splits 0.79 s. There was no row-wise Python to
replace: every feature was already a Polars expression or join.

**Outputs unchanged.** The bytes of `features_{train,val,test}.parquet` and a hash of
their rows are identical before and after (train file
`075505d511a7…`, rows `188c0814af1a…`); `tests/unit/test_features_cli.py` checks the
lazy build against the eager computation and that a rebuild writes identical files.
Because the feature tables are byte-identical, every model trained on them is unchanged.

**Training.** Mixed precision (`torch.autocast` with a gradient scaler), pinned memory
and non-blocking copies were already on for CUDA (FL-13); this story also pins the
validation loader. `make bench-epoch DEVICE=cuda` (a cell in
`notebooks/train_on_gpu.ipynb`) times seconds per epoch for FP32, AMP, and AMP with two
loader workers. On a CPU the AMP rows are FP32 runs, so the GPU numbers are still to come.
