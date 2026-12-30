# Quantum-Inspired NLP and Abstractive Summarization

**Dr. Gönül Altay**  
[GitHub](https://github.com/GonulALTAY) · [ORCID](https://orcid.org/0000-0002-7251-4487)

## Research focus

My doctoral research investigates how language models can retain scientific information when generating abstractive summaries of Turkish scientific texts. I am particularly interested in source–summary alignment, the limits of conventional evaluation metrics, and the challenges that arise in less-represented languages.

The experimental framework explores supervised fine-tuning, low-rank adaptation, quantum-inspired attention alignment, quantum kernels and Born-rule-based alignment. The research notebook contains six fine-tuning configurations, each configured for five random seeds, and examines beam search and sampling as alternative decoding strategies.

This repository makes the **statistical post-processing** component available for inspection. It supports further analysis of already-computed evaluation scores without exposing the original training pipeline or model implementations.

## What is included

- Seed-level descriptive statistics: mean, sample standard deviation and Student-t confidence intervals.
- Paired comparisons of beam search and sampling, or of separate experiments with genuinely matched seed-level conditions.
- Percentile bootstrap intervals for the observed mean difference.
- Two-sided sign-flip permutation tests, using exact enumeration for small samples.
- Input validation, explicit seed matching and tests with synthetic scores.

The supported metrics reflect the research notebook's evaluation outputs:

| Evaluation dimension | Exported metrics |
| --- | --- |
| Reference-based overlap | ROUGE-1, ROUGE-2, ROUGE-L, ROUGE-Lsum |
| Semantic similarity | BERTScore F1 |
| Abstractive behavior | Novel 1-, 2-, 3- and 4-gram rates |
| Extractive behavior | Coverage, density and compression |
| Diversity and repetition | Repeated trigrams, distinct bigrams and self-BLEU |

These metrics offer complementary views of generated summaries. High overlap or semantic similarity alone does not establish factual accuracy or preservation of numerical evidence.

## Getting started

Python 3.10 or newer is recommended.

```bash
python -m pip install -r requirements.txt
```

The analysis consumes already-computed numerical summaries in the notebook's JSON export format. Place your own local result files in a structure such as:

```text
results/
  experiment/
    seed_11/
      test_summary__beam.json
      test_summary__sampling.json
    seed_22/
      test_summary__beam.json
      test_summary__sampling.json
    ...
```

The contents are JSON objects mapping supported metric names to numerical values. The following is a **synthetic format example only**, not an experimental result:

```json
{
  "rouge1": 0.40,
  "rouge2": 0.20,
  "bertscore_f1": 0.75
}
```

Aggregate available metrics across seeds:

```bash
python -m statistics_tools.analyze_results aggregate \
  --results results/experiment \
  --output outputs/aggregates.csv
```

Compare decoding strategies using precomputed ROUGE-1 scores:

```bash
python -m statistics_tools.analyze_results compare \
  --results results/experiment \
  --mode-a beam --mode-b sampling \
  --metric rouge1 \
  --output outputs/beam_vs_sampling.json
```

Compare two separately generated experiment directories using the same decoding strategy:

```bash
python -m statistics_tools.analyze_results compare \
  --results results/experiment_a \
  --other-results results/experiment_b \
  --mode-a beam --mode-b beam \
  --metric rouge1 \
  --output outputs/experiment_comparison.json
```

The comparison requires identical seed IDs and a valid score for each matched seed. **Matching seed labels alone is insufficient** to establish comparability: confirm that data splits, evaluation conditions and metric implementations are equivalent before comparing experiments. For example, stemming and metric definitions must be consistent.

The analysis never trains models or reads source documents. It will not overwrite an existing output file.

## Statistical review and adaptation

This is a reviewed, portable adaptation of the notebook's statistical routines, rather than a verbatim export of its original analysis.

The research notebook contains different statistical implementations across configurations. To make the standalone analysis consistent and transparent, the following changes were made:

- Seed identities are explicitly matched rather than relying on the ordering of files. Per-example scores from different runs are not pooled as independent observations.
- All aggregate confidence intervals use Student-t quantiles. With a single observed seed, sample standard deviations and confidence intervals are not reported.
- The original bootstrap tail fractions are replaced by a percentile interval for the paired mean difference; they are not presented as conventional null-hypothesis p-values.
- The sign-flip permutation statistic is compared with the absolute observed mean difference, rather than merely checking whether a randomized difference is below zero. Exact enumeration is used for up to 16 matched pairs; larger comparisons use Monte Carlo sign flips with the plus-one correction.
- Missing or non-finite paired scores are rejected rather than silently converting them to a different comparison.

The exact two-sided test assumes exchangeability of the signs under the null hypothesis (e.g., symmetry of paired differences). With five nonzero paired observations, the smallest possible two-sided exact p-value is 2/32 = 0.0625. Bootstrap intervals from so few seeds should be interpreted cautiously. Seed-wise variation is not a substitute for uncertainty across independent datasets or populations. Multiple comparisons require an appropriate analysis plan and multiplicity control; this script does not apply a multiple-testing adjustment.

The revised analysis is intended for transparent follow-up evaluation. It is not evidence that the original thesis or any publication used these exact revised procedures, and it does not establish or revise any reported scientific finding.

## Verification

```bash
python -m unittest discover -s tests -v
```

The tests use synthetic numerical scores and cover confidence intervals, exact permutation probabilities, sign symmetry, invalid inputs, reproducibility, seed matching and missing metrics. Original evaluation JSON files were not supplied with the notebook, so the research results have not been recomputed in this repository.

## Research material and access

The original notebook, model architectures, training configurations, attention-alignment implementations, quantum circuits, research dataset, predictions and model weights are **not** included in this public repository.

Researchers interested in additional materials may contact the author directly with their affiliation, research purpose and the specific materials requested. Any access is subject to approval and applicable permissions.

This is a partial release. No licence for the underlying research implementations is granted by this repository.
