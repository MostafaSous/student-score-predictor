# Student Performance Predictor

Linear regression model built from scratch (no sklearn for the model itself) that predicts a student's performance index from five input features.

## Dataset
`data/Student_Performance.csv` — 10,000 student records.

## Features
| Feature | Range |
|---------|-------|
| Hours Studied | 0–9 |
| Previous Scores | 40–99 |
| Extracurricular Activities | Yes / No |
| Sleep Hours | 4–9 |
| Sample Question Papers Practiced | 0–9 |

**Target:** Performance Index (0–100)

## What's Implemented
- Manual train/test split
- Linear regression via the normal equation (no sklearn for fitting)
- MSE and R² evaluation
- Correlation heatmap
- Actual vs Predicted scatter plot
- Residual plot
- Regression line for the most correlated feature
- Interactive prediction: enter values in the terminal to get a predicted score

## Setup
```bash
pip install pandas numpy matplotlib seaborn
python Model.py
```

## Results
The model achieves a strong R² score — Previous Scores is the most predictive feature.
