# Model packages

Run model commands from the root of momoku-infra with `python -m training.models.<name>`.
The first package is [mix9](mix9/README.md). Keep each model's training
operators, tests that require a specific accelerator, profile defaults and
reproduction commands together. The top-level `training/scripts` directory
also contains the original Mix9 launchers for existing callers.

When adding another family, give it an independent directory and entry point.
Document its input representation, supported board and rule, training recipe,
GPU requirements and how its binary is consumed. Use a separate upstream
checkout for incompatible patches. Share code only once the interface works
for both families. In particular, the Mix9 line length, codebook size and
binary serializer are specific to Mix9.

For each new optimized path, compare the reference forward outputs and gradients,
measure warm training steps on the same inputs and verify that the intended
engine accepts a pilot export. Keep datasets, weights and machine-specific
paths outside version control. Evaluate playing strength with the audited
real-clock gates in the [experiment ledger](../../docs/EXPERIMENTS.md).
