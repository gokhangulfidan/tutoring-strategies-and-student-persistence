# Tutoring strategies and forum dropout: research code

The code covers four steps: splitting the annotated posts, generating synthetic training posts with an LLM, training and evaluating seven tutoring-strategy classifiers, and the discrete-time survival analysis of the full forum.

## Data

**No data are included.** The posts come from K–12 students and tutors on the Math Nation Algebra I forum and are covered by a data-use agreement. De-identified data may be requested from the corresponding author (see the manuscript's data availability statement). The scripts document the expected inputs and check them before running.

The five strategy columns used throughout are `cognitive_scaffolding`, `affective_support`, `metacognitive_support`, `direct_guidance`, and `regarding_tutoring` (community-building support in the manuscript).

## Requirements

- Python [version]
- `pip install -r requirements.txt`
- A CUDA GPU with bfloat16 support for data generation, transformer and Llama training, and forum scoring. The classical models run on CPU.
- The Llama models (`meta-llama/Llama-3.1-8B-Instruct` and `meta-llama/Llama-3.2-3B`) are gated. Accept Meta's license on Hugging Face and download them to the local cache first; the scripts load all models with `local_files_only=True` and do not contact external services.

## Pipeline

Run each script with `--help` for its full list of arguments.

| Step | Folder / script | What it does |
|---|---|---|
| 1 | `analysis_code/data_split/chronological_split.py` | Matches annotated posts to forum timestamps and splits them by student (80/10/10 of posts, students ordered by entry time). Writes `train_chronological.csv`, `validation_chronological.csv`, `test_chronological.csv`. |
| 2 | `data_augmentation/run.py` (`prepare`, `generate`, `review`, `finalize --decisions FILE`) | Pairs training posts, generates candidates with Llama 3.1 8B Instruct (`prompts.py`, `settings.py`), exports a review sheet for the human reviewer, and keeps candidates that pass the rubric and match the requested labels (`selected.json`). Only training posts are used as sources. |
| 3 | `model_training/` | Baseline classifiers: `run_classical_models.py` (Random Forest, Naïve Bayes, XGBoost), `bert.py`, `roberta.py`, `xlnet.py`, `llama32_3b.py` (run once per seed, 42–46). |
| 4 | `model_training_augmented/` | The same classifiers trained on `train_chronological_augmented.csv` (see below). Outputs are labeled `augmented`. |
| 5 | `with_smote_training/` | Multilabel SMOTE baseline (`mlsmote.py`); the neural variants reuse the encoders from step 3 (`--original-output`). |
| 6 | `analysis_code/permutation_tests/paired_tests.py` | Paired student-level bootstrap CIs and sign-flip permutation tests (Holm-adjusted) for the gains over the baseline. |
| 7 | `analysis_code/overlap_check/check_overlap.py` | Mean of each synthetic post's highest TF–IDF cosine similarity to the test posts. |
| 8 | `analysis_code/full_forum_scoring/score_forum.py` | Scores every forum post with the augmented Llama 3.2 3B classifier (adapter and linear head from step 4). |
| 9 | `analysis_code/survival_analysis/` | `student_words.py` (word counts), `risk_weeks.py` (student-week panel, 28-day gap outcome, lagged exposure windows), `survival.py` (Models 1–3, sensitivity analyses, Weibull comparison), `expert_clustering.py` (clustering by student and expert tutor), `coded_weeks.py` (comparison with human-coded labels). |

### Augmented training file

`model_training_augmented/` expects `train_chronological_augmented.csv`: the rows of `train_chronological.csv` followed by the 6,038 accepted posts from `selected.json`, with `split` set to `train`, the five strategy columns set to the requested labels, and `annotated_row_index`, `student_id`, and `thread_id` left blank (synthetic posts have no forum identity). `check_overlap.py` assumes this order. Keep only one training file in the input folder; the scripts refuse to run if both are present.

## Reproducibility

- Model versions are pinned (`data_augmentation/settings.py`), and inputs and intermediate files are checked by SHA-256.
- All classifiers use seeds 42–46; reported results are means across seeds.
- Decision thresholds and stopping use the validation set only; the test set is evaluated once.
