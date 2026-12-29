# Reproducing validation v1

Run modules from the repository root in the original Python environment. Use the versions and hashes in [the seal](../../results_paper/validation_v1/protocol_manifest.json) and the recorded historical archives, including the earlier results_publication/v1 audit. Preserve checkout line endings. The seal hashes raw bytes. Install wandb==0.32.0 for the optional exporter. The [combined report](../../results_paper/validation_v1/REPORT.md) describes the scope and caveats.

## Existing evidence

Seed 4026 is closed. The following commands verify and read the existing local artifacts. The table command also runs validation-only sanity checks on the E2/E5 models. Keep the local NPZ caches alongside the published CSVs to verify the byte hashes. They are deliberately Git-ignored. The two tables modules use the original complete archive, including the frozen run folders. A source-only checkout needs the archived evidence bundle.

~~~sh
python -m paper.validation.tables
python -m paper.validation.figures
python -m paper.validation.literature
python -m paper.validation.export_wandb --offline
python -m pytest
~~~

The W&B exporter creates one post-hoc run in wireless-signal-analyzer with trial, epoch and evaluation tables. Without an API key it uses offline mode. With a key it defaults to online unless WANDB_MODE or --offline overrides it. Use the recorded final offline ID in wandb_offline.json. Export tests and previous drafts are separate runs. The code never submits a training job.

## Replication in a separate empty study workspace only

These are the original stages, in order. Keep the recorded study intact. Reproducing the same seed does not create new evidence. The generated manifest contains timestamps and version metadata, so compare the design, policies, normalized array hashes and metrics, not the digest of a fresh timestamped manifest against the historical digest. The protocol requires a matching digest for its own manifest. The original 3026 cache predates the additional deterministic type probabilities. That field is unused in fitting.

~~~sh
python -m paper.validation.protocol calibrate
python -m paper.validation.protocol freeze
python -m paper.validation.protocol confirm <sha256-printed-by-freeze>
python -m paper.validation.diagnostics
python -m paper.validation.latency --warm 8 --repeats 50
python -m paper.validation.timing_control
~~~

The primary benchmark uses the production service and the supplemental benchmark uses a private timing-only application on loopback. Run each in isolation. Rendering the manuscript uses tectonic --outdir ../results_paper/validation_v1 manuscript.tex from paper/. Review the claim matrix and limitations manually for any new study. A method change after the reveal belongs in exploratory_post_confirmation/ and requires a new untouched seed.
