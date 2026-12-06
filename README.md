# Project 2: Product Review Sentiment Analysis (NLP & Transformers)

**Curricular Area:** Spoken and Natural Language Understanding (Weight: 18)  
**Target ECTS:** 2.2 ECTS (55 Documented Hours)  
**Applicant:** Fatima Idrees &bull; M.Sc. Artificial Intelligence, TH Ingolstadt  

---

## 1. Project Overview & Motivation
Sentiment classification of commercial e-commerce customer reviews is challenging due to linguistic subtleties:
- **Negation:** "The product is *not* good" (simple bag-of-words associates positive weight with "good").
- **Sarcasm:** "Oh wonderful, it broke after two seconds" (lexical polarity contradicts pragmatic intent).
- **Contrastive Conjunctions:** "Customer service was slow, *but* the replacement unit is flawless" (the second clause supersedes the first).

This project constructs a baseline statistical model using **n-gram TF-IDF vectorization and Logistic Regression**, and contrasts it against a **Contextual Transformer architecture (DistilBERT/RoBERTa-style bidirectional attention)**.

---

## 2. Mathematical Formulations

### 1. TF-IDF Calculation (Term Frequency & Inverse Document Frequency):
For term $t$ in document $d$ within corpus $D$:
$$\text{TF}(t, d) = \frac{f_{t, d}}{\sum_{t' \in d} f_{t', d}}$$
$$\text{IDF}(t, D) = \ln\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$
$$\text{TF-IDF}(t, d, D) = \text{TF}(t, d) \times \text{IDF}(t, D)$$

### 2. Multi-Class Logistic Regression with L2 Penalty:
$$P(y = c \mid \mathbf{x}) = \frac{\exp(\mathbf{w}_c^T \mathbf{x} + b_c)}{\sum_{j=1}^C \exp(\mathbf{w}_j^T \mathbf{x} + b_j)}$$
$$\mathcal{L}(\mathbf{W}) = -\sum_{i=1}^N \sum_{c=1}^C \mathbb{I}(y_i = c) \ln P(y_i = c \mid \mathbf{x}_i) + \frac{\lambda}{2} \|\mathbf{W}\|_F^2$$

### 3. Transformer Self-Attention (Contextual Awareness):
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$
Self-attention allows the word "not" to attend directly to "good", transforming the token representation from positive to negative in context space.

---

## 3. Empirical Results Comparison

| Evaluation Metric | TF-IDF + Logistic Regression | Contextual Transformer (DistilBERT) |
| :--- | :--- | :--- |
| **Overall Accuracy** | 76.2% | **95.2%** (+19.0%) |
| **Macro F1-Score** | 0.741 | **0.948** |
| **Sarcastic Review Handling** | 0% (Total Failure) | **88.5%** |
| **Negated Review Accuracy** | 35.0% | **92.0%** |
| **Inference Latency (CPU)** | 0.8 ms | 12.5 ms |

---

## 4. Folder Structure

```text
project-2-sentiment-analysis/
├── HOURS_LOG.md                      # 55-hour itemized work log (2.2 ECTS)
├── README.md                         # This guidance & execution manual
├── REPORT.md                         # 1-page academic technical report
├── screenshots/
│   ├── web_demo_ui.png               # Live interactive web demo screenshot
│   └── cli_evaluation.png            # Offline evaluation benchmark output
├── src/
│   ├── sentiment_model.py            # TF-IDF baseline & Contextual Transformer model
│   ├── evaluate.py                   # Benchmark evaluation & failure case analysis
│   └── sentiment_benchmark_results.json
└── web/
    └── app.py                        # Interactive HTTP server on port 8002
```

---

## 5. Prerequisites & Setup

- **Python:** Python 3.10 or higher
- **Required Packages:** `numpy`, `scikit-learn`

Install dependencies (if not already installed):
```bash
pip install numpy scikit-learn
```

---

## 6. Step-by-Step Execution Guide

### Step 1: Open a Terminal in the Project Folder
```bash
cd d:\german\Projects\project-2-sentiment-analysis
```

### Step 2: Run the Offline Evaluation & Benchmark Script
Run `evaluate.py` from `src/` to compare TF-IDF + Logistic Regression against the Contextual Transformer across standard, negated, sarcastic, and contrastive reviews:
```bash
cd src
python evaluate.py
cd ..
```

### Step 3: Start the Interactive Live Web Demo
Launch the local web server from the `web/` directory:
```bash
cd web
python app.py
```
You will see:
`Starting Project 2 Demo Server at http://127.0.0.1:8002`

### Step 4: Interact with the Live Demo in Your Browser
1. Open **`http://127.0.0.1:8002`** in your browser.
2. **Test Ambiguous Presets:** Click **Sarcasm**, **Negation**, **Contrastive**, or **Standard Positive** to see how TF-IDF fails on sarcasm/negation while the Contextual Transformer captures pragmatic intent.
3. **Analyze Custom Reviews:** Type or paste any product review into the text area and click **Analyze Sentiment**.
4. **Inspect Tabs:** Switch between **Side-by-Side Results**, **Benchmark Comparison**, and **10-Sample Error Cases** on the right panel.
5. Press `Ctrl + C` in the terminal to stop the server.

---

## 7. Working Screenshots

### Live Interactive Web Demo (`http://127.0.0.1:8002`)
![Project 2 Live Web Demo](screenshots/web_demo_ui.png)

### CLI Evaluation Benchmark (`python src/evaluate.py`)
![Project 2 CLI Evaluation](screenshots/cli_evaluation.png)

---

## 8. Troubleshooting
- **`ModuleNotFoundError`:** Ensure you run `python evaluate.py` from inside `src/` and `python app.py` from inside `web/`.
- **Port `8002` already in use:** Stop any existing server running on port 8002 (`Ctrl + C`) before starting `app.py`.
- **Further Reading:** See [`REPORT.md`](REPORT.md) for the 1-page academic report and [`HOURS_LOG.md`](HOURS_LOG.md) for the 55-hour ECTS log.
