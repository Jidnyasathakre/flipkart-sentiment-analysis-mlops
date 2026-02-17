# Flipkart Sentiment Analysis – MLOps Project

An end-to-end **Sentiment Analysis MLOps project** that classifies Flipkart product reviews as **Positive** or **Negative** using Natural Language Processing and Machine Learning.
The project is deployed as a **Streamlit web application** and structured following production-level ML practices.

---

## Project Overview

This project builds a complete machine learning pipeline that:

* Processes Flipkart product reviews
* Performs text preprocessing and feature engineering
* Trains a sentiment classification model
* Saves model artifacts
* Deploys a real-time prediction interface using Streamlit

The system uses **TF-IDF Vectorization** and **Logistic Regression** for classification.

---

## Objective

To analyze customer reviews and classify them as:

* **Positive (1)** → Rating ≥ 4
* **Negative (0)** → Rating < 4

This helps businesses:

* Measure customer satisfaction
* Identify negative feedback patterns
* Improve product quality and service

---

## Project Structure

```
FLIPKART_SENTIMENT_MLOPS/
│
├── app/
│   └── app.py                  # Streamlit web application
│
├── data/
│   └── data.csv                # Dataset file
│
├── model/
│   ├── sentiment_model.pkl     # Trained ML model
│   └── tfidf.pkl               # TF-IDF vectorizer
│
├── notebooks/
│   └── eda.ipynb               # Exploratory Data Analysis
│
├── src/
│   ├── preprocessing.py        # Text cleaning functions
│   ├── feature_engineering.py  # TF-IDF transformation
│   └── train.py                # Model training pipeline
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Project Workflow

### 1️. Data Loading

* Load dataset using Pandas
* Automatically detect review and rating columns

### 2️. Data Preprocessing

* Lowercasing
* Removing special characters
* Removing stopwords
* Text normalization using NLTK

### 3️. Feature Engineering

* Convert text to numerical vectors using **TF-IDF**

### 4️. Model Training

* Train **Logistic Regression** model
* Split data into training and testing sets

### 5️. Model Evaluation

* Evaluation metric: **F1 Score**

### 6️. Model Persistence

* Save trained model using **Joblib**
* Save TF-IDF vectorizer

### 7️. Deployment

* Build Streamlit web app for real-time predictions

---

## Model & Techniques

* **Text Cleaning:** Regular Expressions + NLTK
* **Vectorization:** TF-IDF
* **Model:** Logistic Regression
* **Evaluation Metric:** F1 Score
* **Model Storage:** Joblib

---

## 🛠 Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* NLTK
* Streamlit
* Joblib

---

## How to Run Locally

### Step 1: Clone Repository

### Step 1: Clone Repository

git clone https://github.com/Jidnyasathakre/flipkart-sentiment-analysis-mlops.git
cd flipkart-sentiment-analysis-mlops


### Step 2: Create Virtual Environment

```bash
python -m venv venv
```

### Step 3: Activate Environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / Mac**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Train the Model (Optional)

```bash
python src/train.py
```

### Step 6: Run Streamlit App

```bash
streamlit run app/app.py
```

### Step 7: Open in Browser

```
http://localhost:8501
```

---

## 🌐 Deployment on AWS EC2

1. Launch Ubuntu EC2 instance
2. Install Python and dependencies
3. Upload project files
4. Open port **8501** in Security Group
5. Run:

```bash
streamlit run app/app.py --server.port 8501 --server.address 0.0.0.0
```

Access using:

```
http://54.206.57.115:8501
```

---

## Features

* Modular ML pipeline structure
* Automatic dataset column detection
* Real-time sentiment prediction
* Clean Streamlit UI
* F1-score based evaluation
* Saved model artifacts for reuse
* MLOps-ready project structure

---

## Future Enhancements

* Pain-point extraction from negative reviews
* WordCloud visualization
* BERT-based sentiment classifier
* Docker containerization
* CI/CD pipeline integration
* Database integration
* Auto-start on server reboot

---

## Author & Contact

**Jidnyasa Thakre**  
Machine Learning Enthusiast | NLP | MLOps  

Email: jidnyasathakre3@gmail.com  
GitHub: https://github.com/Jidnyasathakre  
LinkedIn: https://www.linkedin.com/in/jidnyasathakre/

---
