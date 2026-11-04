# CS4120 Final Project: Emotion Detection in Text
Northeastern University
Fall 2026

## Project Overview
This project compares three NLP approaches for emotion classification:
1. Rule/lexicon-based classification (NRC Emotion Lexicon + keyword mappings)
2. TF-IDF + Logistic Regression
3. DistilBERT transformer (fine-tuned)

## Dataset
Hugging Face: [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) (`split` configuration)
- 16,000 train / 2,000 validation / 2,000 test examples
- 6 labels: sadness, joy, love, anger, fear, surprise
- The dataset has no sarcasm label, so sarcasm/indirect language is only examined qualitatively and through proxy subsets (negation / contrast words).

## Repository Contents
| File | Description |
| --- | --- |
| `CS4120_Group12_Final_Project.ipynb` | Full pipeline: data exploration, all three models, final test comparison, error analysis |
| `Final_Project_Documents.docx` | Proposal, check-in, and final report sections |
| `model_comparison_test.csv` | Final test-set results table (created when Part 7 is run) |

## Notebook Structure
| Part | Content | Author |
| --- | --- | --- |
| 1 | Dataset preparation and exploration | Sanah Menon |
| 2–3 | Rule-based classifier and evaluation | Sanah Menon |
| 4–5 | TF-IDF + Logistic Regression, feature inspection | Bingqiao Qian |
| 6 | DistilBERT fine-tuning, validation results, qualitative probes | Xueyi Tang |
| 7 | Final test comparison, per-class results, runtime/cost, error analysis | All (code: Xueyi Tang) |

## How to Run
1. Open the notebook in Google Colab. A GPU runtime (Runtime → Change runtime type → T4 GPU) is recommended for Part 6; on a CPU-only runtime DistilBERT fine-tuning took about 4.3 hours.
2. Run all cells from top to bottom. Part 6 reuses variables from Parts 1–5 (`train_df`, `val_df`, `test_df`, `emotion_labels`, `predict_emotion`, `best_model`).
3. Part 6 downloads `distilbert-base-uncased` from Hugging Face.

## Results (test set, 2,000 examples)
| Model | Accuracy | Macro-F1 | Training time | Inference time | ms / example |
| --- | --- | --- | --- | --- | --- |
| Rule / lexicon | 39.70% | 0.2972 | none | 0.05 s | 0.024 |
| TF-IDF + Logistic Regression | 88.50% | 0.8412 | 12.0 s | 0.04 s | 0.022 |
| DistilBERT | 93.00% | 0.8820 | 15,432 s (about 4.3 h) | 200.9 s | 100.4 |

All timings were measured on the same CPU-only Colab runtime. The write-up is in `Final_Project_Documents.docx`.

## DistilBERT Hyperparameters
| Setting | Value |
| --- | --- |
| Pretrained model | `distilbert-base-uncased` |
| Max sequence length | 128 (dynamic padding per batch) |
| Batch size (train / eval) | 32 / 64 |
| Epochs | 3 (best epoch chosen by validation macro-F1) |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01 |
| Scheduler | Linear decay, 10% warmup |
| Gradient clipping | 1.0 |
| Loss | Cross-entropy (class weights optional via `USE_CLASS_WEIGHTS`) |
| Random seed | 42 |

## Evaluation Protocol
- All model/hyperparameter choices use the **validation** set only.
- The **test** set is used once, in Part 7, for the final comparison.
- Metrics: accuracy, macro-F1, per-class precision/recall/F1, confusion matrices, training time, inference time, error analysis.

## Team Members
- Sanah Menon
- Bingqiao Qian
- Xueyi Tang
