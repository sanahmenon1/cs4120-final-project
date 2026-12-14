# CS4120 Final Project: Emotion Detection in Text

Northeastern University | Fall 2026  
Group 12

## Project Overview

This project investigates emotion detection in text by comparing three distinct natural language processing approaches:

1. **Rule/Lexicon-Based Classification** – Uses the NRC Emotion Lexicon and custom keyword mappings to identify emotions.
2. **TF-IDF + Logistic Regression** – Uses statistical features and supervised learning to classify text.
3. **DistilBERT** – Fine-tunes a pretrained transformer model to capture contextual relationships between words.

The goal is to evaluate the tradeoffs between predictive performance, computational cost, interpretability, and the ability to classify indirect emotional language.

## Dataset

We use the [dair-ai/emotion dataset](https://huggingface.co/datasets/dair-ai/emotion) from Hugging Face with the `split` configuration.

| Dataset Split | Number of Examples |
| --- | ---: |
| Training | 16,000 |
| Validation | 2,000 |
| Testing | 2,000 |
| Total | 20,000 |

The dataset contains six emotion categories:

- Sadness
- Joy
- Love
- Anger
- Fear
- Surprise

The dataset does not contain explicit sarcasm labels. Sarcasm and indirect language are examined through qualitative examples and keyword-defined subsets involving negation and contrast.

The dataset is downloaded automatically when the notebook is executed. No manual dataset download is required.

## Repository Contents

| File | Description |
| --- | --- |
| `CS4120_Group12_Final_Project.ipynb` | Complete implementation of all three models, dataset exploration, evaluation, and error analysis. |
| `requirements.txt` | Python dependencies required to run the project. |
| `README.md` | Project overview, installation instructions, methodology, and results. |

## Dependencies

The project uses the following Python packages:

- datasets
- pandas
- numpy
- matplotlib
- seaborn
- nltk
- scikit-learn
- nrclex
- textblob
- torch
- transformers

All dependencies are listed in `requirements.txt`.

## How to Run

### Option 1: Google Colab (Recommended)

1. Download `CS4120_Group12_Final_Project.ipynb` from this repository.
2. Open [Google Colab](https://colab.research.google.com/).
3. Select File → Upload notebook and upload the downloaded notebook.
4. For faster DistilBERT training, select Runtime → Change runtime type → GPU, if available.
5. Select Runtime → Run all to execute the notebook from beginning to end.

The notebook includes package installation commands and automatically downloads the dataset and pretrained DistilBERT model.

Run all cells in order, as later sections depend on variables and models created in earlier sections.

### Option 2: Local Execution

Clone the repository:

```bash
git clone https://github.com/sanahmenon1/cs4120-final-project.git
cd cs4120-final-project
```

Install the required dependencies and Jupyter Notebook:

```bash
python -m pip install -r requirements.txt
python -m pip install notebook
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `CS4120_Group12_Final_Project.ipynb` and run all cells sequentially.

An internet connection is required to download the dataset and pretrained model.

## Notebook Structure

| Part | Description | Contributor |
| --- | --- | --- |
| 1 | Dataset preparation and exploration | Sanah Menon |
| 2 | Rule-based classifier implementation | Sanah Menon |
| 3 | Rule-based classifier evaluation | Sanah Menon |
| 4 | TF-IDF and Logistic Regression implementation and evaluation | Bingqiao Qian |
| 5 | Feature inspection and model interpretation | Bingqiao Qian |
| 6 | DistilBERT fine-tuning, validation, and qualitative analysis | Xueyi Tang |
| 7 | Final test comparison, computational cost, and error analysis | All members (implementation by Xueyi Tang) |

## Methodology

### Rule-Based Classifier

The rule-based classifier uses the NRC Emotion Lexicon and 14 custom keyword mappings. Each matching token contributes to an emotion score, and the emotion with the highest score is selected. If no matching words are found, the classifier returns `unknown`.

### TF-IDF + Logistic Regression

Eight configurations were evaluated using different combinations of n-gram ranges, regularization strengths, and class weights. The final configuration was selected using validation macro-F1.

| Parameter | Selected Value |
| --- | --- |
| N-gram range | Unigrams |
| Regularization parameter (C) | 4.0 |
| Class weights | Balanced |
| Maximum features | 50,000 |
| Minimum document frequency | 2 |
| Maximum iterations | 2,000 |

### DistilBERT

A pretrained DistilBERT model was fine-tuned for six-class emotion classification.

| Hyperparameter | Value |
| --- | --- |
| Pretrained model | distilbert-base-uncased |
| Maximum sequence length | 128 |
| Training batch size | 32 |
| Evaluation batch size | 64 |
| Epochs | 3 |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Learning rate schedule | Linear decay with 10% warmup |
| Gradient clipping | 1.0 |
| Loss function | Cross-entropy |
| Random seed | 42 |

The checkpoint with the highest validation macro-F1 was selected for final evaluation.

## Evaluation Metrics

The three approaches are compared using:

- Accuracy
- Macro-F1 score
- Per-class precision, recall, and F1 score
- Confusion matrices
- Training and inference time
- Interpretability
- Qualitative error analysis
- Performance on negation and contrast subsets

All three approaches use the same dataset splits. Model selection and hyperparameter decisions were made using the validation set. The held-out test set was reserved for the final comparison.

## Results

### Validation and Test Performance

| Model | Validation Accuracy | Validation Macro-F1 | Test Accuracy | Test Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Rule-Based | 39.85% | 0.3130 | 39.70% | 0.2972 |
| TF-IDF + Logistic Regression | 90.05% | 0.8801 | 88.50% | 0.8412 |
| DistilBERT | 94.25% | 0.9173 | 93.00% | 0.8820 |

### Computational Cost

| Model | Training Time | Test Inference Time | Inference per Example |
| --- | ---: | ---: | ---: |
| Rule-Based | N/A | 0.05 s | 0.024 ms |
| TF-IDF + Logistic Regression | 12.0 s | 0.04 s | 0.022 ms |
| DistilBERT | 15,432 s (4.3 hours) | 200.9 s | 100.4 ms |

All reported timings were measured using the same CPU-only Google Colab runtime. Execution times may vary depending on hardware and runtime availability.

## Expected Outputs

Running the complete notebook generates:

- Dataset statistics and class distribution visualizations
- Classification reports and confusion matrices
- Logistic regression hyperparameter comparisons
- DistilBERT training and validation results
- Per-class performance comparisons
- Computational cost comparisons
- Qualitative and quantitative error analysis
- `model_comparison_test.csv`, generated during Part 7

## Key Findings

DistilBERT achieved the highest test accuracy and macro-F1, while TF-IDF with Logistic Regression provided a strong alternative with substantially lower computational costs. The rule-based classifier offered the greatest transparency but struggled with ambiguous language and words outside its lexicon.

All three approaches faced challenges with less frequent emotions and indirect emotional expressions, particularly sarcasm.

## Team Members

- Sanah Menon
- Bingqiao Qian
- Xueyi Tang
