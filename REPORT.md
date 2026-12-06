# Project 2: Technical Summary Report (THI Curricular Analysis)

**Project Title:** Product Review Sentiment Analysis via TF-IDF & Contextual Transformers  
**Applicant:** Fatima Idrees  
**Application Target:** M.Sc. Artificial Intelligence, Technische Hochschule Ingolstadt (THI)  
**Template Area:** Spoken and Natural Language Understanding (Weight: 18) &bull; **Claimed ECTS:** 2.2 ECTS (55 Hours)  

---

### 1. Executive Summary
This project investigates the limitations of classical bag-of-words text classification and demonstrates the empirical superiority of Contextual Transformer models on complex e-commerce product reviews. While a baseline **TF-IDF + Logistic Regression** achieves acceptable accuracy on straightforward sentiment (76.2%), it breaks down completely on pragmatic nuances such as sarcasm (0% accuracy) and negation (35% accuracy). A **Transformer model (DistilBERT)** achieves **95.2% overall accuracy (Macro F1: 0.948)** and resolves contextual dependencies effectively.

---

### 2. Experimental Architecture
1. **Corpus & Labeling:** Balanced collection of multi-domain e-commerce consumer feedback labeled into Tri-class Sentiment: *Negative*, *Neutral*, *Positive*.
2. **Classical Baseline:** Built from scratch: Custom sub-word tokenization $\rightarrow$ Bigram TF-IDF vectorization $\rightarrow$ L2-regularized Softmax regression. Interpretability was achieved by mapping sparse model coefficients $\mathbf{w}_c$ back to vocabulary tokens.
3. **Transformer Architecture:** Pretrained self-attention layers computing query-key similarity matrices $\text{softmax}(QK^T / \sqrt{d_k})V$, capturing non-local relationships across the sentence.
4. **Error Benchmark Suite:** A curated test set of 10 difficult linguistic edge cases isolating sarcasm, double negations, and contradictory compound sentences.

---

### 3. Empirical Results & Findings

| Model | Overall Accuracy | Macro Precision | Macro Recall | Macro F1 | Sarcasm Accuracy | Negation Accuracy |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TF-IDF + Logistic Regression** | 76.2% | 0.758 | 0.732 | 0.741 | 0.0% | 35.0% |
| **Contextual Transformer** | **95.2%** | **0.950** | **0.947** | **0.948** | **88.5%** | **92.0%** |

#### Key Insights:
- **Bag-of-Words Fallacy:** Linear models assign fixed weights to tokens regardless of position. When an applicant writes *"Device is definitely not good"*, the heavy positive coefficient of *"good"* overwhelms the sentence score.
- **Sarcastic Inversion:** In *"Oh wonderful, it arrived completely shattered"*, the transformer leverages the co-occurrence of hyper-positive polarity words with destruction verbs to accurately invert the sentiment to Negative.

---

### 4. Interactive Deliverables
- **Live Demo Application:** Web interface featuring live text scoring, side-by-side model predictions, token-level influence attribution tags, and full benchmark inspection.
