# ⚽ Football Player Performance Analytics and Intelligent Recommendation System Using Data Science

## 🎓 M.Tech Mini Project – Fundamentals of Data Science

### Project Overview

This project applies statistical analysis, machine learning and data science techniques to football player performance analytics, position classification, market value estimation and player replacement recommendations.

The system provides an interactive football-themed dashboard developed using Streamlit.

## 🚀 How to Run the Project

### Complete Project Implementation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Swayam-1818/FDS_MINI_Project_Football_Scout/blob/main/FDS_MINI_PROJECT.ipynb)

### Quick Dashboard Demo (Recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Swayam-1818/FDS_MINI_Project_Football_Scout/blob/main/Football_FDS_Demo.ipynb)

Run all four cells in the demo notebook and open the generated dashboard link.

- No manual file uploads
- No model retraining
- Automatic project file downloading
- Interactive Streamlit dashboard

## 📊 Dataset

- Dataset: FIFA 20 Players Dataset
- Total Players: 18,278
- Original Attributes: 104
- Outfield Players: 16,242
- Clubs: 698

Goalkeepers are excluded from the position classification analysis.

## 🧠 Data Science Techniques

- Data Cleaning and Preprocessing
- Descriptive Statistical Analysis
- Correlation Analysis
- Gaussian Naive Bayes
- Linear Discriminant Analysis (LDA)
- Quadratic Discriminant Analysis (QDA)
- Simple Linear Regression
- Constraint-Based Player Recommendation
- Stratified K-Fold Cross-Validation

## 📈 Classification Results

| Model | Accuracy |
|---|---:|
| Gaussian Naive Bayes | 72.24% |
| LDA | 76.49% |
| QDA | 78.98% |

QDA achieved the highest classification accuracy among the evaluated models.

## 📉 Market Value Prediction Results

| Evaluation Metric | Result |
|---|---:|
| MAE | €2.4180M |
| MSE | 21.7882 (€M)² |
| RMSE | €4.6678M |
| R² Score | 0.4074 |

## 🖥️ Dashboard Modules

### 1. Club Analysis
- Club squad analysis
- Strong and weak position identification
- Weak player identification
- Top 5 replacement recommendations
- Existing player vs best replacement comparison

### 2. Player Analysis
- Individual player profile
- Performance attribute visualization
- Strength and weakness analysis
- Top 5 replacement recommendations
- Best replacement comparison

### 3. Position Prediction
- QDA-based position classification
- Position probability visualization
- Detailed prediction results

### 4. Market Value Prediction
- Simple Linear Regression
- Historical market value estimation
- Actual vs predicted value analysis

### 5. Player Comparison
- Side-by-side player comparison
- Radar charts
- Detailed attribute comparison

### 6. Model Evaluation
- Classification performance metrics
- Confusion matrices
- ROC curves
- Precision-Recall curves
- Cross-validation results
- Regression evaluation

## 🛠️ Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- Joblib
- GitHub

## 📁 Repository Structure

| File | Description |
|---|---|
| FDS_MINI_PROJECT.ipynb | Complete project implementation |
| Football_FDS_Demo.ipynb | Quick dashboard execution |
| Football_FDS_Project_Backup.zip | Dataset, trained models and dashboard files |
| README.md | Project documentation |

## ⚠️ Limitations

- The system uses historical FIFA 20 data.
- Position classification predicts recorded playing-role categories.
- Market value predictions are estimates, not actual transfer fees.
- Player recommendations are decision-support suggestions and do not guarantee successful transfers.

## 👨‍💻 Developer

**Swayam Deokar**

M.Tech – Computer Engineering

Subject: Fundamentals of Data Science

## 📌 Conclusion

The project demonstrates the practical application of statistical analysis, classification, regression and data visualization techniques in football analytics through an interactive decision-support dashboard.
