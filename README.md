# Enhancing Text Sentiment Classification Through RoBERTa-Based NLP Models

---

## Research Paper

**Paper Title:** Enhancing Text Sentiment Classification Through RoBERTa-Based NLP Models *[Paper Title — to be confirmed if official camera-ready title differs]*

**Conference:** NLPIR 2026

**Status:** Accepted

**Authors:**

* **Anurag Singh — First Author**
* **Devesh Singh — Second Author**

This repository contains the official implementation/code associated with the research paper.


---

## Abstract

This study presents a fine-tuned RoBERTa-based deep learning approach for multi-class sentiment classification of social media text. Leveraging the pre-trained `cardiffnlp/twitter-roberta-base-sentiment` model, we develop an end-to-end natural language processing (NLP) pipeline that classifies user-generated YouTube comments into three sentiment categories: **negative**, **neutral**, and **positive**. The proposed system incorporates a domain-specific text preprocessing pipeline, balanced class weighting to handle label imbalance, label smoothing regularization, and a linear learning rate schedule with warmup. Experimental results on a dataset of 18,170 YouTube comments demonstrate that the fine-tuned model achieves an overall accuracy of **90%**, a weighted F1-score of **0.90**, and a macro F1-score of **0.88**, validating the effectiveness of transfer learning with transformer-based architectures for social media sentiment analysis.

**Keywords:** Sentiment Analysis, Natural Language Processing, RoBERTa, Transfer Learning, Text Classification, Transformer Models, Social Media Analysis

---

## 1. Introduction

### 1.1 Background

Sentiment analysis, also referred to as opinion mining, is a fundamental task in Natural Language Processing (NLP) that involves the computational identification and categorization of subjective information expressed in text. With the exponential growth of user-generated content on social media platforms such as YouTube, Twitter, and Reddit, automated sentiment classification has become critical for applications ranging from brand monitoring and market research to public opinion analysis and customer feedback processing.

Traditional machine learning approaches to sentiment analysis—including Naive Bayes, Support Vector Machines (SVMs), and Logistic Regression—rely heavily on hand-crafted features such as bag-of-words representations, TF-IDF vectors, and sentiment lexicons. While effective for well-structured text, these methods struggle with the informal, noisy, and context-dependent nature of social media language, which frequently includes slang, abbreviations, misspellings, emojis, hashtags, and sarcasm.

### 1.2 Motivation

The advent of transformer-based language models, particularly BERT (Bidirectional Encoder Representations from Transformers) and its variants, has revolutionized NLP by enabling context-aware text representations through self-attention mechanisms. RoBERTa (Robustly Optimized BERT Approach), introduced by Liu et al. (2019), improves upon BERT through optimized pre-training procedures, including dynamic masking, larger batch sizes, and training on a significantly larger corpus.

This study employs the **Twitter-RoBERTa** variant (`cardiffnlp/twitter-roberta-base-sentiment`), which has been further pre-trained on approximately 58 million tweets, making it particularly well-suited for social media text analysis. By fine-tuning this domain-adapted model on YouTube comments, we investigate the effectiveness of transfer learning for cross-platform sentiment classification.

### 1.3 Objectives

The primary objectives of this research are:

1. To develop a robust text preprocessing pipeline tailored for social media content.
2. To fine-tune the Twitter-RoBERTa pre-trained model for three-class sentiment classification.
3. To evaluate the model's performance using comprehensive classification metrics.
4. To demonstrate the effectiveness of transfer learning with transformer architectures for sentiment analysis on user-generated social media text.

### 1.4 Contributions

The key contributions of this work include:

- An end-to-end sentiment classification pipeline with reproducible preprocessing, training, and evaluation stages.
- Empirical analysis demonstrating 90% accuracy on YouTube comment sentiment classification using a fine-tuned Twitter-RoBERTa model.
- Effective handling of class imbalance through balanced cross-entropy loss with label smoothing.
- A comprehensive evaluation framework with per-class metrics, confusion matrix analysis, and visualization tools.

---

## 2. Related Work

### 2.1 Traditional Approaches

Early sentiment analysis systems relied on lexicon-based methods using sentiment dictionaries such as SentiWordNet, VADER, and TextBlob. While interpretable and computationally efficient, these approaches fail to capture contextual nuances and struggle with domain-specific expressions.

Machine learning approaches, including SVMs with TF-IDF features and ensemble methods, improved upon lexicon-based systems but required extensive feature engineering and domain expertise.

### 2.2 Deep Learning Approaches

The introduction of word embeddings (Word2Vec, GloVe) and recurrent neural networks (LSTMs, GRUs) marked a significant advancement, enabling models to learn distributed representations and sequential dependencies in text. However, RNNs suffer from vanishing gradient problems and limited parallelization.

### 2.3 Transformer-Based Models

The transformer architecture, introduced by Vaswani et al. (2017), addressed the limitations of RNNs through self-attention mechanisms that capture long-range dependencies efficiently. BERT (Devlin et al., 2019) demonstrated the power of bidirectional pre-training, achieving state-of-the-art results across numerous NLP benchmarks.

RoBERTa (Liu et al., 2019) improved upon BERT by:
- Removing the next sentence prediction (NSP) objective
- Training with dynamic masking patterns
- Using larger mini-batches and more training data
- Training for longer durations

The `cardiffnlp/twitter-roberta-base-sentiment` model (Barbieri et al., 2020) extends RoBERTa through continued pre-training on 58M tweets, making it domain-adapted for social media text understanding.

---

## 3. Methodology

### 3.1 System Architecture

The proposed system follows a modular pipeline architecture:

```
Raw Text → Preprocessing → Tokenization → RoBERTa Encoder → Classification Head → Sentiment Label
```

The architecture comprises five main components:
1. **Text Preprocessing Module** — Cleans and normalizes raw social media text
2. **Tokenization Module** — Converts text to token IDs using RoBERTa's BPE tokenizer
3. **Feature Extraction** — RoBERTa encoder produces contextualized embeddings
4. **Classification Head** — Linear layer maps embeddings to sentiment logits
5. **Training & Optimization** — Fine-tuning with balanced loss and regularization

### 3.2 Dataset

#### 3.2.1 Dataset Description

The dataset consists of YouTube comments collected and annotated for sentiment analysis. Each entry comprises a comment text and its corresponding sentiment label.

| Property | Value |
|---|---|
| **Source** | YouTube Comments |
| **Total Samples** | 18,408 (raw) → 18,170 (after preprocessing) |
| **Number of Classes** | 3 |
| **Format** | CSV (Comment, Sentiment) |

#### 3.2.2 Class Distribution

The dataset exhibits a natural class imbalance typical of social media sentiment data:

| Sentiment Class | Label Encoding | Count | Percentage |
|---|---|---|---|
| Negative | 0 | 2,336 | 12.9% |
| Neutral | 1 | 4,450 | 24.5% |
| Positive | 2 | 11,384 | 62.6% |

The positive class dominates the dataset, with approximately 4.9× more positive samples than negative samples. This imbalance is addressed through balanced class weighting in the loss function (Section 3.6).

#### 3.2.3 Dataset Split

The dataset is divided into training and validation sets using stratified sampling to preserve class proportions:

| Split | Proportion | Samples |
|---|---|---|
| Training | 88% | 15,989 |
| Validation | 12% | 2,181 |

Stratification is performed on the sentiment labels with `random_state=42` for reproducibility.

### 3.3 Text Preprocessing Pipeline

Social media text contains significant noise including URLs, user mentions, hashtags, and special characters that can interfere with model learning. We implement an 8-step preprocessing pipeline:

| Step | Operation | Implementation |
|---|---|---|
| 1 | Type conversion | `str(text)` |
| 2 | Case normalization | `text.lower()` |
| 3 | URL removal | Regex: `http\S+\|https\S+\|www\.\S+` |
| 4 | Mention removal | Regex: `@\w+` |
| 5 | Hashtag removal | Regex: `#\w+` |
| 6 | Special character removal | Keep: `a-zA-Z0-9\s.,!?'` |
| 7 | Whitespace normalization | `' '.join(text.split())` |
| 8 | Whitespace stripping | `text.strip()` |

After preprocessing, 238 rows are removed (44 null comments + 194 empty-after-cleaning), reducing the dataset from 18,408 to 18,170 samples.

**Example:**

| Stage | Text |
|---|---|
| **Raw** | `@user Check out https://example.com #awesome product!!! 😍 It's GREAT!!!` |
| **Cleaned** | `check out product!!! it's great!!!` |

### 3.4 Tokenization

Text is tokenized using the RoBERTa Byte-Pair Encoding (BPE) tokenizer from the `cardiffnlp/twitter-roberta-base-sentiment` checkpoint:

| Parameter | Value |
|---|---|
| **Tokenizer** | RoBERTa BPE (AutoTokenizer) |
| **Max Sequence Length** | 256 tokens |
| **Padding** | `max_length` (pad to 256) |
| **Truncation** | Enabled |
| **Return Format** | PyTorch tensors |

The max length of 256 tokens accommodates the varying lengths of YouTube comments while balancing computational cost and information retention.

### 3.5 Model Architecture

The model uses the `cardiffnlp/twitter-roberta-base-sentiment` pre-trained checkpoint, which consists of:

| Component | Details |
|---|---|
| **Architecture** | RoBERTa-base |
| **Pre-training Data** | 58M tweets |
| **Hidden Size** | 768 |
| **Attention Heads** | 12 |
| **Transformer Layers** | 12 |
| **Total Parameters** | ~125M |
| **Classification Head** | Linear (768 → 3) |
| **Output** | 3-class logits (negative, neutral, positive) |

The classification head is a single linear layer that maps the `[CLS]` token's 768-dimensional representation to 3 sentiment logits.

### 3.6 Loss Function

To address class imbalance, we employ **weighted cross-entropy loss** with **label smoothing**:

```
L = -Σᵢ wᵢ · ŷᵢ · log(softmax(zᵢ))
```

Where:
- `wᵢ` = balanced class weights computed via `sklearn.utils.class_weight.compute_class_weight('balanced')`
- `ŷᵢ` = smoothed one-hot labels with `label_smoothing = 0.05`

Balanced class weights are inversely proportional to class frequencies:

```
wᵢ = n_samples / (n_classes × n_samples_per_classᵢ)
```

Label smoothing prevents the model from becoming overconfident by redistributing 5% of the probability mass uniformly across non-target classes.

### 3.7 Optimization

| Hyperparameter | Value |
|---|---|
| **Optimizer** | AdamW |
| **Learning Rate** | 1.5 × 10⁻⁵ |
| **Weight Decay** | 0.01 |
| **β₁, β₂** | 0.9, 0.999 |
| **ε** | 1 × 10⁻⁸ |
| **Gradient Clipping** | Max norm = 1.0 |

#### Learning Rate Schedule

A **linear warmup with linear decay** schedule is used:

- **Warmup Phase**: Learning rate increases linearly from 0 to 1.5 × 10⁻⁵ over the first 10% of total training steps.
- **Decay Phase**: Learning rate decreases linearly to 0 over the remaining 90% of steps.

```
Total steps    = 1,000 batches × 4 epochs = 4,000 steps
Warmup steps   = 0.1 × 4,000 = 400 steps
```

### 3.8 Training Procedure

| Parameter | Value |
|---|---|
| **Epochs** | 4 |
| **Training Batch Size** | 16 |
| **Validation Batch Size** | 32 |
| **Training Batches/Epoch** | 1,000 |
| **Validation Batches/Epoch** | 69 |
| **Device** | NVIDIA GeForce RTX 3050 Laptop GPU (4.3 GB VRAM) |

The training loop per epoch:
1. Set model to training mode
2. For each batch: zero gradients → forward pass → compute loss → backward pass → clip gradients → optimizer step → scheduler step
3. Evaluate on validation set
4. Save checkpoint if weighted F1 improves (best model selection)

### 3.9 Reproducibility

All experiments are conducted with fixed random seeds for full reproducibility:

```python
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
numpy.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
train_test_split(..., random_state=42)
```

---

## 4. Experimental Results

### 4.1 Overall Performance

The fine-tuned Twitter-RoBERTa model achieves the following performance on the validation set (n = 2,181):

| Metric | Score |
|---|---|
| **Accuracy** | 0.90 (90%) |
| **Weighted Precision** | 0.90 |
| **Weighted Recall** | 0.90 |
| **Weighted F1-Score** | 0.90 |
| **Macro F1-Score** | 0.88 |

The close alignment between weighted and macro F1-scores (0.90 vs. 0.88) indicates consistent performance across all classes despite the inherent class imbalance.

### 4.2 Per-Class Performance

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **Negative** | 0.90 | 0.88 | 0.89 | 280 |
| **Neutral** | 0.78 | 0.85 | 0.81 | 534 |
| **Positive** | 0.95 | 0.92 | 0.94 | 1,367 |

**Key observations:**

- **Positive class (F1 = 0.94):** The model achieves the highest performance for positive sentiment, benefiting from the largest training sample size (62.6% of data). The high precision (0.95) indicates very few false positives.

- **Negative class (F1 = 0.89):** Despite being the minority class (12.9% of data), negative sentiment is classified with strong performance, demonstrating the effectiveness of balanced class weighting.

- **Neutral class (F1 = 0.81):** The neutral class presents the greatest challenge, which is consistent with prior literature — neutral sentiment is inherently more ambiguous and often exhibits linguistic overlap with both positive and negative expressions. The lower precision (0.78) suggests some positive and negative samples are misclassified as neutral.

### 4.3 Confusion Matrix Analysis

The confusion matrix reveals the following error patterns:

| | Predicted Negative | Predicted Neutral | Predicted Positive |
|---|---|---|---|
| **Actual Negative** | **246** | 26 | 8 |
| **Actual Neutral** | 15 | **454** | 65 |
| **Actual Positive** | 12 | 101 | **1254** |

**Error analysis:**

- The most common misclassification is positive → neutral (101 instances), suggesting boundary ambiguity between mildly positive and neutral expressions.
- Negative → neutral misclassifications (26 instances) represent cases where negative sentiment is expressed subtly.
- Cross-polarity errors (negative ↔ positive) are minimal (8 + 12 = 20 total), indicating the model reliably distinguishes opposing sentiments.

### 4.4 Visualizations

The following visualizations are generated for analysis:

1. **Confusion Matrix Heatmap** (`outputs/confusion_matrix.png`) — Detailed class-wise prediction distribution
2. **Class Distribution Plot** (`outputs/class_distribution.png`) — Dataset sentiment balance visualization
3. **Per-Class Accuracy Plot** (`outputs/per_class_accuracy.png`) — Individual class accuracy comparison
4. **Precision/Recall/F1 Chart** (`outputs/precision_recall_f1.png`) — Comprehensive per-class metric comparison

---

## 5. Discussion

### 5.1 Effectiveness of Transfer Learning

The results demonstrate that fine-tuning a domain-adapted pre-trained model (Twitter-RoBERTa) for YouTube comment sentiment analysis achieves strong performance with only 4 epochs of training. The model's ability to achieve 90% accuracy with a relatively small dataset (15,989 training samples) highlights the value of transfer learning — the pre-trained model's understanding of social media language transfers effectively across platforms.

### 5.2 Impact of Class Imbalance Handling

The combination of balanced class weights and label smoothing proves effective in mitigating the 4.9:1 class imbalance ratio. The minority class (negative) achieves 0.89 F1-score, demonstrating that the weighted loss function successfully prevents the model from developing a bias toward the majority class.

### 5.3 Neutral Class Challenges

The neutral class consistently underperforms relative to the positive and negative classes. This is attributable to:

1. **Semantic ambiguity:** Neutral statements often contain factual observations that may carry subtle positive or negative connotations.
2. **Annotation subjectivity:** The boundary between neutral and mildly positive/negative sentiment is inherently subjective.
3. **Linguistic overlap:** Neutral comments may use vocabulary that overlaps significantly with positive or negative contexts.

### 5.4 Limitations

1. **Single dataset evaluation:** Results are reported on a single YouTube comments dataset; generalizability to other platforms and domains requires further investigation.
2. **Fixed hyperparameters:** No hyperparameter search was conducted; the reported hyperparameters are based on established best practices for transformer fine-tuning.
3. **No cross-validation:** A single train/validation split is used; k-fold cross-validation would provide more robust performance estimates.
4. **Language scope:** The model is evaluated only on English-language comments.
5. **No comparison baselines:** Direct comparison with traditional ML baselines and other transformer variants would strengthen the evaluation.

---

## 6. Conclusion

This study demonstrates the effectiveness of fine-tuning the Twitter-RoBERTa pre-trained language model for sentiment classification of social media text. The proposed pipeline — encompassing domain-specific preprocessing, balanced loss optimization, and transfer learning — achieves 90% accuracy and 0.90 weighted F1-score on YouTube comment sentiment classification across three sentiment classes.

Key findings include:
- Transfer learning from Twitter-pretrained models generalizes well to YouTube comment analysis.
- Balanced class weighting effectively mitigates natural class imbalance in social media datasets.
- The neutral sentiment class remains the most challenging to classify, consistent with prior literature.

### 6.1 Future Work

Potential extensions of this research include:

1. **Multi-platform evaluation:** Testing on Twitter, Reddit, and product review datasets to assess cross-domain generalizability.
2. **Aspect-based sentiment analysis:** Extending from document-level to aspect-level classification.
3. **Multimodal analysis:** Incorporating video and audio features alongside text for YouTube content.
4. **Data augmentation:** Employing techniques such as back-translation and synonym replacement to expand minority class samples.
5. **Model comparison:** Benchmarking against BERT, XLNet, DeBERTa, and recent large language models.
6. **Explainability:** Integrating attention visualization and SHAP analysis for model interpretability.

---

## 7. Implementation Details

### 7.1 Project Structure

```
thesis_project/
├── configs/
│   └── config.py              # Centralized hyperparameters (dataclass)
├── preprocessing/
│   └── cleaner.py             # 8-step text preprocessing pipeline
├── models/
│   └── roberta_model.py       # Model, tokenizer, dataset, dataloaders
├── training/
│   └── trainer.py             # Training loop with checkpointing
├── evaluation/
│   └── evaluator.py           # Metrics, reports, visualizations
├── outputs/
│   ├── best_roberta.pt        # Best model checkpoint (~499 MB)
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── class_distribution.png
│   ├── per_class_accuracy.png
│   └── precision_recall_f1.png
├── data/
│   └── YoutubeCommentsDataSet.csv
├── main.py                    # Full pipeline orchestrator
├── train.py                   # Training-only entry point
├── evaluate.py                # Evaluation-only entry point
├── inference.py               # Single-text inference CLI
├── generate_plots.py          # Visualization generator
├── requirements.txt           # Dependencies
└── README.md                  # This document
```

### 7.2 Environment & Hardware

| Component | Specification |
|---|---|
| **Operating System** | Windows |
| **Python** | 3.10.10 |
| **PyTorch** | 2.7.1+cu118 |
| **Transformers** | 5.9.0 |
| **scikit-learn** | 1.7.2 |
| **GPU** | NVIDIA GeForce RTX 3050 Laptop GPU |
| **VRAM** | 4.3 GB |
| **CUDA** | 11.8 |

### 7.3 Dependencies

```
torch>=2.0.0
transformers>=4.30.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
tqdm>=4.65.0
```

### 7.4 Usage

#### Full Pipeline (Train + Evaluate + Visualize)
```bash
python main.py
```

#### Training Only
```bash
python train.py
```

#### Evaluation Only (requires trained checkpoint)
```bash
python evaluate.py
```

#### Inference on Custom Text
```bash
python inference.py "This product is absolutely amazing!"
```

#### Generate Visualizations
```bash
python generate_plots.py
```

---

## 8. References

1. Barbieri, F., Camacho-Collados, J., Neves, L., & Espinosa-Anke, L. (2020). TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification. *Findings of EMNLP 2020*.

2. Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL-HLT 2019*.

3. Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. *arXiv:1907.11692*.

4. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *NeurIPS 2017*.

5. Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. *ICLR 2019*.

6. Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., ... & Rush, A. M. (2020). Transformers: State-of-the-Art Natural Language Processing. *EMNLP 2020: System Demonstrations*.

---

*This project was developed as part of the thesis: "Enhancing Text Sentiment Classification Through RoBERTa-Based NLP Models."*
