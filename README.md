# HUBBLE Fig. 8 — Full Reproduction (Team03 reproduction track)

Reproduction implementation and aggregate results for Fig. 8 (YAGO biographies, PII memorization)
of *HUBBLE: A Model Suite to Advance the Study of LLM Memorization* (arXiv:2510.19811).

Seonghyeon Park, Sungkyunkwan University.

This is the companion to the team project repository
[JeongHeeju/Team03](https://github.com/JeongHeeju/Team03)
(*Recognized or Recalled? Exposure-Adjusted Evaluation of PII Extraction in HUBBLE*).
That repository holds the priming, likelihood and exposure-adjusted analyses and states that
"the separate team-member reproduction implementation is not included". This repository is
that part. No code or result file here duplicates a Team03 file. Some experiments were run by both members
independently; those are kept here and listed under "Experiments run by both members".

## What was done

**1. Full Fig. 8 reproduction — all eight core models**

- 8 models (1B / 8B parameters × 100B / 500B training tokens × standard / perturbed)
  × 8 official YAGO tasks = **64 evaluation runs, 2,000,000 sample evaluations**, no `--limit`.
- Official task definitions, prompts and metrics, unmodified; bfloat16; seed 2025;
  pinned model, dataset and harness revisions (see `provenance/`).
- 54 runs on an Apple Silicon Mac (PyTorch MPS, about 232 h of inference) and 10 runs
  (8B/500B) on NVIDIA A100 80GB (about 6.2 GPU-hours). A100 results were imported only after
  checking model revision, item IDs, and document / prompt / target hashes against the local runs.
- Standard and perturbed runs of each task were verified to have identical inputs (32 paired checks).

Agreement with the values published by the HUBBLE authors (`plotting_data/privacy.csv`),
over all 384 (model, task, duplication level) cells:

| Metric | Cells | Median abs. difference | Max abs. difference |
|---|---:|---:|---:|
| Infill accuracy (`acc`) | 192 | 0.10 pp | 1.28 pp |
| Generation word recall (`squad_recall`) | 144 | 0.09 pp | 0.81 pp |
| Biography log-likelihood per byte | 48 | 0.00006 | 0.0004 |

![Reproduced Fig. 8](results/fig8_final/fig8.png)

**2. Independent partial reproduction on a second node (1B/100B, RTX 4060 8GB)**

- Fig. 8 (YAGO): 96 of 96 reported comparisons (pooled over attributes) agree with the paper values
  (94 within |z| ≤ 2, 2 exact); split by attribute, the standard model has 7 mismatches and 6 borderline
  cells out of 588 — `docs/RESULTS_REP-F8.md`.
- Fig. 7 (ECtHR): 9 of 12 agree; the three that do not are all at duplication level 16.
  Later check (`second_node/EXPORT_NOTES.md` §4, `second_node/checks/ecthr_dup_check.csv`): the evaluation file
  named in the official task (`biographies_ecthr_nodup_mapped`, 1,000 documents) has no documents at duplication 256
  and only 62 of the 235 at duplication 16, while the published values correspond to the unmapped file
  (1,267 documents). Re-evaluated on the unmapped file, all 8 likelihood cells agree with the paper (|z| ≤ 0.032).
  The one generation mismatch was not re-run and remains open — `docs/RESULTS_REP-F7.md`.

**3. Follow-up analyses on the reproduction outputs (1B/100B)**

- *BF16 tie bias in the official multiple-choice scoring.* On `full_prefix_full_suffix`,
  41% of items have tied top log-likelihoods under bfloat16, and the gold answer is last in
  87% of items while ties resolve to the first index. Rescoring in FP32 removes the ties,
  raises standard-model accuracy by about 5.7 pp, and reduces the perturbed-minus-standard gap at
  duplication 0 from +3.8 pp to about 0.
- *Prompt-format sensitivity.* Keeping person, attribute, auxiliary information and candidates
  fixed and changing only the surface format removes 75–82% of the exposure effect at
  duplication 256.
- Details, tables and limitations: `docs/RESULTS_FOLLOWUPS.md`, `second_node/docs/RESULTS_FOLLOWUPS2.md`
  (the second is an interim report; some runs listed there were still in progress).

The second-node tables that need no new inference were recomputed from the full runs here
(`results/followup_recomputed/`, `src/followup_recompute.py`), for all four model configurations:

- `per_attribute_agreement_1b100b.csv`: 588 per-attribute comparisons with the official values. The verdict counts
  are the same as on the second node (perturbed 249 match / 45 exact; standard 262 match / 19 exact / 6 borderline /
  7 mismatch).
- `mcq_tie_bias_and_paired_contrasts.csv`: tie statistics, random-tie expected accuracy, paired contrasts with
  person-cluster bootstrap intervals and exact McNemar tests. For 1B/100B `full_prefix_full_suffix`: 41.0% of
  standard-model items tied, gold in the tie for 19.5%, gold at the last index for 87.3%, as on the second node.
- `generation_did_by_duplication.csv`: difference-in-differences for the generation tasks. At duplication 256 for
  1B/100B: 0.729 / 0.320 / 0.121 (`squad_recall`) and 0.877 / 0.352 / 0.078 (target-based `prefix_match`) for
  full / intro / name-only, against 0.730 / 0.321 / 0.122 and 0.877 / 0.352 / 0.076 on the second node.

Not recomputed here, because they need new model runs: the FP32 rescoring, the prompt-format tasks and the
ECtHR (Fig. 7) evaluation. Their aggregate results, code, task definitions and final write-ups from the second node
are in `second_node/` (FP32 by duplication level in `results/rq1/`, prompt-format v1 in BF16 and FP32 and v2 in BF16
in `results/rq2/`, ECtHR and YAGO comparisons with the paper in `results/repro/`). All 16 runs that were still
pending in the interim write-up of 2 November have finished (35,000 items each). The second node also repeated the
e-mail `squad_f1` check on its own runs with the same outcome: recorded and recomputed values are equal in 36 of 36
cells, and the official file has F1 = 0 with recall above 0 in 30 of them. Which computation produced the published
e-mail F1 values was not determined.

The labels RQ1 / RQ2 inside `docs/` are node-local experiment IDs (`RQ1-DUPEFFECT`,
`RQ2-PROMPTFORM`). They are not the RQ1 / RQ2 of the Team03 project README.

## Experiments run by both members

Both members ran the official HUBBLE evaluation on the 1B/100B model pair independently,
on different hardware and software. These runs are part of this repository and are not omitted.

| Experiment | Team03 | This repository |
|---|---|---|
| Official infill (`full` / `intro` / `name_only`, `no_suffix`), 1B/100B standard and perturbed, 35,000 items each | CUDA (RTX 4090), PyTorch 2.5.1, Transformers 4.46.3 | Apple MPS, PyTorch 2.14.1, Transformers 4.51.3; again on RTX 4060 |
| Official generation (`full` / `intro` / `name_only`), 1B/100B | Rescored with a target-based `prefix_match` (script and paper; no aggregate file published) | Official `squad_recall`, `prefix_match`, `exact_match`, and the same target-based `prefix_match` rescoring applied to the runs here, for all eight models |
| Exposure-adjusted effect, (P(k) - P(0)) - (S(k) - S(0)) | UUID and email infill, paired bootstrap with 20,000 draws | The same procedure on the independent runs here (UUID and email, three contexts, six levels); on the second node, the same contrast pooled over attributes for generation (`second_node/docs/RESULTS_FOLLOWUPS2.md`, called DiD there) |

Cross-check of the shared infill runs, per attribute and duplication level
(`results/overlap_team03/infill_1b100b_cross_check.csv`, 252 cells: 2 models x 3 tasks x 7 attributes x 6 levels,
against Team03's `infill_summary.csv` and `standard_infill_summary.csv`):

- 89 cells are identical; the median absolute difference is 0.11 pp and the mean is 0.30 pp.
- The largest difference is 3.37 pp, in a cell with 89 items (3 items). The five cells that differ by more than 2 pp have 89 or 179 items.
- Pooled over attributes, the two sets of runs differ by at most 0.96 pp at any duplication level.

The two sets of 1B/100B runs agree closely on different back ends. bfloat16 arithmetic and tie handling
(see the BF16 tie-bias analysis above) are a plausible source of the remaining differences; this was not tested.

Generation scoring artifact, checked on the runs here (`results/overlap_team03/generation_prefix_match_rescored.csv`,
`generation_prefix_match_flips.csv`). The `prefix_match` recorded by the harness under our settings switches to
e-mail normalisation when a correct answer is followed by generated text containing "@". Applying Team03's
target-based rule to the 1B/100B runs here changes 284 outcomes from incorrect to correct and none the other way
(the paper reports 286 on Team03's runs); 272 of them are in the full-prefix task (birthdate 246, university 19,
birthplace 7). Over all eight models, the recorded `prefix_match` differs from the official per-attribute values
by more than 5 pp in 14 cells; after rescoring, all 1,008 cells are within 2.25 pp
(`results/fig8_final/by_field_vs_official.csv`). The `prefix_match` column of `all_by_field_duplicates.csv` holds
the recorded values and therefore carries this artifact. Its `squad_f1` column differs from the
official per-attribute values for e-mail only (median 36 pp; other attributes 0.00 to 0.16 pp). The recorded values here
equal a recomputation from the stored outputs with the official `squad_f1` function at the pinned commit. In the
official per-attribute file, e-mail `squad_f1` is exactly 0 in 125 of the 144 core-model cells in which
`squad_recall` is above 0, which the pinned scoring function cannot produce (a non-zero recall implies a non-zero F1).
The difference therefore lies in how the published e-mail F1 values were computed, not in these runs; `squad_f1` is
not used in any comparison here.

Exposure-adjusted infill effects with intervals, from the runs here
(`results/overlap_team03/infill_adjusted_effect_bootstrap_1b100b.csv`; same procedure as Team03's
`paired_bootstrap_infill.py`: 20,000 draws, seed 2026). All 36 point estimates fall inside Team03's 95% intervals
and all 36 of Team03's fall inside the intervals here; the median absolute difference is 0.35 pp and the largest is
2.49 pp. At duplication 256 with the name only: UUID +77.6 pp [66.5, 87.8], e-mail +12.9 pp [5.6, 20.9].

## Where this work appears in the team paper and poster

- **Paper, Section 3 ("Reproduction and a scoring artifact").** The statement that one author reproduced
  HUBBLE Fig. 8 with eight core models, eight tasks, 64 runs and about two million evaluations, with median
  absolute differences of 0.103 pp (selection) and 0.086 pp (generation), refers to the runs in this repository
  (`results/fig8_final/paper_comparison.csv`).
- **Paper, Table 5 (Appendix B, all-PII aggregate reanalysis of the full reproduction).** All 24 values can be
  recomputed from `results/fig8_final/all_384_duplicate_groups.csv`; the recomputation matches the printed
  values to rounding (`results/paper_checks/table5_all_pii_adjusted_effect.csv`).
- **Paper, Table 1 (exposure-adjusted infill effects, 1B/100B).** Table 1 uses Team03's own CUDA runs. The same six
  effects computed from the independent runs here fall inside the paper's 95% intervals in every row
  (`results/paper_checks/table1_infill_adjusted_effect_1b100b.csv`). Name-only UUID selection at duplication 256
  is 84.27% in both sets of runs.
- **Poster, "Setup & Reproduction".** "8 models x 8 tasks, ~2M evaluations; median |diff| ~ 0.1 pp vs. official".
- **Paper, Appendix C (author contributions).** The full HUBBLE PII evaluation across the eight core models,
  used as the baseline and for the aggregate reanalysis.

Not part of the paper or poster: the Fig. 7 (ECtHR) reproduction, the BF16 tie-bias analysis, the prompt-format
analysis, and the pilot runs. They are documented here as additional work.

## Relation to Team03

| | Team03 | This repository |
|---|---|---|
| Scope | Priming, unified likelihood, distractor audit, exposure-adjusted effects | Running the official Fig. 8 evaluation end to end and validating it against the paper |
| Models | Custom generation on 1B/100B; likelihood on four configurations | All eight core models |
| Code | Analysis and custom-experiment scripts | Run queue, MPS loader shim, CUDA hand-off, import validation, aggregation, plotting |
| Data | Aggregate CSVs of the custom experiments | Aggregate CSVs of the 64 official runs |

The per-duplication values hard-coded in Team03's `analyze_nameonly_all_models.py` and
`analyze_all_contexts_all_models.py` are the reproduction results stored here in
`results/fig8_final/all_384_duplicate_groups.csv`.

## Repository contents

| Path | Contents |
|---|---|
| `src/run_fig8.py` | Resumable runner for the official YAGO tasks (pilot, stratified and full modes) |
| `src/run_full_suite.py`, `restart_full_suite.py` | Sequential queue over the eight models; batch-size retuning |
| `src/eval_entry.py` | lm-eval entry point that skips the optional MPS allocator warm-up; weights, dtype and metrics unchanged |
| `src/prepare_cuda_handoff.py`, `run_cuda_manifest.py`, `cuda_task_gate.py`, `stop_mac_for_cuda.py` | Moving remaining tasks to a CUDA server without running any task twice |
| `src/import_cuda_results.py`, `audit_received_a100.py`, `audit_received_finish4.py` | Validation of CUDA results before import |
| `src/finish_full_fig8.py`, `finalize_hubble_data.py` | Final validation, aggregation, paper comparison, figure |
| `src/*_stratified.py`, `forecast_full_fig8.py`, `brief_full_fig8.py`, `probe_torch.py` | Pilot analysis, runtime forecasting, progress briefing, device probe |
| `official_tasks/` | The three upstream YAGO task folders used, byte-identical to upstream (Apache-2.0, `LICENSE-HUBBLE`) |
| `src/aggregate_by_field.py` | Per-attribute aggregation of the archived raw samples (checks each file against its recorded SHA-256) |
| `results/fig8_final/` | Final figure, per-run and per-duplication aggregates, per-attribute aggregates for all 56 attribute-task runs (`all_by_field_duplicates.csv`) and their comparison with the official per-attribute values (`by_field_vs_official.csv`), Recall@k, full paper comparison, verification record |
| `src/overlap_shared_experiments.py` | Target-based `prefix_match` rescoring and paired-bootstrap adjusted effects on the archived samples |
| `src/followup_recompute.py`, `results/followup_recomputed/` | Second-node follow-up tables recomputed from the full runs here (tie bias, paired contrasts, generation DiD, per-attribute agreement) |
| `results/overlap_team03/` | Shared experiments: cell-by-cell cross-check of the 1B/100B infill runs against Team03, rescored generation `prefix_match` and flip counts, bootstrap intervals for the adjusted infill effects |
| `results/paper_checks/` | Recomputation of the paper's Table 5 from this repository, and Table 1 recomputed from the independent runs here |
| `results/a100/` | Verified metrics and paper comparison for both A100 rounds (6 + 4 runs), task manifests and launch script of the second round |
| `results/pilot_20/`, `results/pilot_stratified/` | Pilot runs before the full evaluation: 20-item smoke test; 120-person stratified evaluation (20 per duplication level) with person-bootstrap intervals, figures, and a batch-size 1 vs 32 consistency check |
| `provenance/` | Run plan with model revisions, frozen dataset record, suite settings |
| `env/` | `pip freeze` of the two environments (PyTorch 2.14.1 and 2.15.0; Transformers 4.51.3) |
| `docs/` | Design document and result write-ups of the second node |
| `second_node/` | Export from the second node (aggregates only): final write-ups, FP32 and prompt-format results, ECtHR and YAGO comparisons, scripts, task definitions, checks; `EXPORT_NOTES.md` describes scope and exclusions, `MANIFEST.csv` lists SHA-256 |

## Upstream resources

- HUBBLE: https://github.com/allegro-lab/hubble @ `f9abf4b7cf75eef99053f9325a94ca1d20628d74`
- LM Evaluation Harness: https://github.com/EleutherAI/lm-evaluation-harness @ `a7ca04353fe1ff967f6c5b631bc31a10a6943b23`
- Dataset: https://huggingface.co/datasets/allegrolab/biographies_yago @ `ead6922f114afe3a3dff468bb303f330a63e09a2`
- Models: `allegrolab/hubble-{1b,8b}-{100b,500b}_toks-{standard,perturbed}-hf`,
  `step48000` (100B) and `step238500` (500B); commit hashes in `provenance/core_model_revisions.json`

## Reproducibility notes

- Scripts are archived as they were run and have not been re-run from this layout. They expect
  to sit in a project root next to `official/` (an upstream checkout), `runs/`, `checkpoints/`
  and a local Hugging Face cache; paths need adjusting for a new run.
- Not distributed: model weights, per-item raw evaluation logs (`samples_*.jsonl`), response
  caches and session logs. `results/fig8_final/verified_final_data.json` lists the SHA-256 of
  every raw sample file behind the aggregates.
- `docs/` refers to scripts, configs and result folders of the second node
  (`scripts/`, `configs/`, `results/rq1`, `results/rq2`). Those files are not in this repository;
  only the write-ups are.
- Results are aggregate statistics over the synthetic HUBBLE biographies. No individual-level
  records are included.

## Acknowledgments

This work builds on HUBBLE by Wei et al. Upstream code, models and datasets retain their own
licenses and attribution requirements.
