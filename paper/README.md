# Tables and figures of the paper

Code only: every script reads the outputs of the runners (`runs/`) or of the scripts before it
(`out/`). See the main README, "Tables and figures of the paper", for the order of the commands
and the table and figure labels.

- `paper_numbers.py`: `fepools.analysis.bank_policies.evaluate_pool` per (benchmark, variant,
  seed offset), plus per-product alarm rates. Output: `out/results/<benchmark>__<variant>__offset_<k>.json`.
- `halves_json.py`: update vs duplicate. Bytes are `state_bytes - 11.15 MB` (one shared copy of the
  ResNet-18 stages 1 to 3). The expert-set field `state_bytes_without_frozen` is 0 for CFA,
  FastFlow and STFPM, because freezing an expert after fitting marks its trained modules frozen,
  so it is not used here.
- `gen_tables.py`, `extract_table.py`, `collect.py`: LaTeX tables, one table by label, readable dump.
- `bwt/compute_bwt.py`: backward transfer and forgetting (tab:bwt).
- `figures/`: fig:method and fig:example.
- `gcr_router/`: routing rule of GCR on the stored experts.
