# Loan Approval Prediction

This project predicts loan approval status using **Logistic Regression** and **Decision Tree Classifier**.  
The dataset contains categorical and numerical features, and the target is binary (approved or not approved).  
The pipeline includes preprocessing, encoding, scaling, and handling class imbalance using **SMOTE**.

---

## 📂 Dataset
- **File**: `loan_approval_dataset.csv`
- **Features**: A mix of categorical and numerical columns describing applicant details.
- **Target**: Loan Approval Status (binary: approved / not approved).

---

## ⚙️ Workflow
1. **Data Cleaning**  
   - Removed missing values (`dropna()`).

2. **Feature & Target Split**  
   - Features: All columns except the last.  
   - Target: Last column.

3. **Encoding & Preprocessing**  
   - Categorical features → One-Hot Encoding.  
   - Numerical features → Passed through without changes.  
   - Combined using `ColumnTransformer`.

4. **Scaling**  
   - Applied `StandardScaler` to normalize features.

5. **Handling Imbalanced Data**  
   - Used **SMOTE** to oversample the minority class.

6. **Model Training**  
   - Logistic Regression (max_iter=10000).  
   - Decision Tree Classifier (default parameters).

7. **Evaluation Metrics**  
   - Precision  
   - Recall  
   - F1-score  

---

## 📊 Results

### Without Handling Imbalanced Data
| Model                  | Precision | Recall  | F1-score |
|------------------------|-----------|---------|----------|
| Logistic Regression    | 0.8905    | 0.9039  | 0.8972   |
| Decision Tree          | 0.9472    | 0.9700  | 0.9585   |

### After Handling Imbalanced Data (SMOTE)
| Model                  | Precision | Recall  | F1-score |
|------------------------|-----------|---------|----------|
| Logistic Regression    | 0.9250    | 0.9476  | 0.9362   |
| Decision Tree          | 0.9777    | 0.9850  | 0.9813   |

---

## 📌 Observations
- Applying **SMOTE** improved performance for both models across all metrics.
- Decision Tree consistently outperformed Logistic Regression in this dataset.
- Recall improvements indicate better detection of positive cases after handling imbalance.

---

## 🚀 Installing Dependencies
```bash
pip install pandas numpy scikit-learn imbalanced-learn
