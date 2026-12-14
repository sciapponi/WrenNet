# Legacy distillation configs

These files use the pre-refactoring schema (`training.*`, `loss.*`, `dataset.*`) and are **not loaded**
by the current trainer (`train_distillation.py` / `birds_distillation_edge.cli.train`), which reads only from
`config/` at the repository root.

They are kept as a record of past experiments. For new runs use `config/distillation.yaml`
(see "Custom Species Training" in the main README).
