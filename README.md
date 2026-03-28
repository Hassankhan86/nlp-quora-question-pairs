# 📝 Quora Question Pairs NLP Project

## 📌 Project Overview

This project focuses on identifying whether **two questions from Quora are semantically similar**. Using NLP techniques, feature engineering, and machine learning models, the system predicts whether a given pair of questions is duplicate or not.

The goal is to **build a robust NLP pipeline** from data exploration to model training and evaluation.

---

## 🔍 Project Workflow

### 1. Exploratory Data Analysis (EDA)

* Checked **null values** in the dataset.
* Analyzed **dataset imbalance** (ratio of duplicate vs non-duplicate pairs).
* Identified **duplicate rows**.
* Checked for **repeated questions** across `question1` and `question2`.
* Visualized repeated questions using **histograms** and bar plots.

---

### 2. First Approach: Bag-of-Words + RandomForest/XGBoost

* Applied **Bag-of-Words (BoW)** on `question1` and `question2`.
* Created new **features**:

  * `q1_len` & `q2_len` → length of each question
  * `q1_num_words` & `q2_num_words` → number of words in each question
  * `word_common` → number of common words between question1 and question2
  * `word_total` → total number of words in both questions
  * `word_share` → ratio of common words to total words: `word_share = round(word_common/word_total,2)`
* Combined **all features with BoW vectors**.
* Trained models:

  * **RandomForestClassifier**
  * **XGBClassifier**
* Visualized feature importance and relationships across multiple columns.

---

### 3. Second Approach: BoW + Advanced Feature Engineering

* Added **fuzzy string matching** features to capture semantic similarity.
* Combined fuzzy features with Bag-of-Words features.
* Retrained models:
  * **RandomForestClassifier**
  * **XGBClassifier**
---

## 🛠️ Technologies & Libraries

* **Programming Language:** Python
* **Data Manipulation:** pandas, numpy
* **Data Visualization:** matplotlib, seaborn
* **NLP & Text Processing:** nltk, scikit-learn, fuzzywuzzy
* **Machine Learning:** scikit-learn, xgboost
* **Model Evaluation Metrics:** Accuracy, F1-score, Precision, Recall

---

## 📈 Results

* First try with basic BoW features gave moderate performance.
* Adding **length, word count, common words, word share features** improved model performance.
* Fuzzy string matching features captured semantic similarity, boosting overall accuracy.

---
