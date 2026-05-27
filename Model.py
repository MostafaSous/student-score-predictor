import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

FEATURES = ['Hours Studied', 'Previous Scores', 'Extracurricular Activities',
            'Sleep Hours', 'Sample Question Papers Practiced']
TARGET = 'Performance Index'



def train_test_split(X, y, test_size=0.2, random_state=42):
    np.random.seed(random_state)
    indices = np.random.permutation(len(X))
    split = int(len(X) * (1 - test_size))
    train_idx, test_idx = indices[:split], indices[split:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def linear_regression_fit(X, y):
    X_b = np.column_stack([np.ones(len(X)), X])
    weights = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
    return weights


def linear_regression_predict(X, weights):
    X_b = np.column_stack([np.ones(len(X)), X])
    return X_b @ weights


def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot



def load_data(path, sample=10000):

    df = pd.read_csv(path).sample(sample, random_state=42)
    df['Extracurricular Activities'] = df['Extracurricular Activities'].map({'Yes': 1, 'No': 0})
    print(df.head())
    print(f'Shape: {df.shape}')
    print(df.isnull().sum())
    return df


def plot_heatmap(df):
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm')
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.show()


def split_data(df):
    X = df[FEATURES].values
    y = df[TARGET].values
    return train_test_split(X, y, test_size=0.2, random_state=42)


def train_model(X_train, y_train):
    weights = linear_regression_fit(X_train, y_train)
    intercept = weights[0]
    coefs     = weights[1:]
    for feat, coef in zip(FEATURES, coefs):
        print(f'  {feat}: {coef:.4f}')
    print(f'Intercept: {intercept:.4f}')
    return weights


def evaluate(weights, X_test, y_test):
    y_pred = linear_regression_predict(X_test, weights)
    print(f'MSE: {mse(y_test, y_pred):.4f}')
    print(f'R²:  {r2(y_test, y_pred):.4f}')
    return y_pred


def plot_actual_vs_predicted(y_test, y_pred):
    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, y_pred, alpha=0.5, s=20, color='steelblue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linewidth=2)
    plt.xlabel('Actual'); plt.ylabel('Predicted')
    plt.title('Actual vs Predicted')
    plt.tight_layout(); plt.show()


def plot_residuals(y_test, y_pred):
    residuals = y_test - y_pred
    plt.figure(figsize=(6, 4))
    plt.scatter(y_pred, residuals, alpha=0.5, s=20, color='darkorange')
    plt.axhline(0, color='red', linewidth=1.5, linestyle='--')
    plt.xlabel('Predicted'); plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.tight_layout(); plt.show()


def plot_regression_line(df, X_train, X_test, y_train, y_test):
    top_idx  = df[FEATURES].corrwith(df[TARGET]).abs().argmax()
    top_feat = FEATURES[top_idx]
    feat_idx = FEATURES.index(top_feat)

    w = linear_regression_fit(X_train[:, feat_idx:feat_idx+1], y_train)
    xs = np.sort(X_test[:, feat_idx])
    ys = w[0] + w[1] * xs

    plt.figure(figsize=(6, 4))
    plt.scatter(X_test[:, feat_idx], y_test, alpha=0.3, s=15, color='steelblue', label='Data')
    plt.plot(xs, ys, color='red', linewidth=2, label='Fit')
    plt.xlabel(top_feat); plt.ylabel(TARGET)
    plt.title(f'{top_feat} vs {TARGET}')
    plt.legend(); plt.tight_layout(); plt.show()


def predict_score(weights):
    print('\n--- Predict a Student Score ---')
    hours  = float(input('Hours Studied (0-9): '))
    prev   = float(input('Previous Scores (40-99): '))
    extra  = 1 if input('Extracurricular? (yes/no): ').strip().lower() == 'yes' else 0
    sleep  = float(input('Sleep Hours (4-9): '))
    papers = float(input('Papers Practiced (0-9): '))

    x_new = np.array([[hours, prev, extra, sleep, papers]])
    score = linear_regression_predict(x_new, weights)[0]
    print(f'\nPredicted Performance Index: {max(0, min(100, score)):.2f} / 100')


def main():
    df = load_data('data/Student_Performance.csv')
    plot_heatmap(df)

    X_train, X_test, y_train, y_test = split_data(df)

    weights = train_model(X_train, y_train)
    y_pred  = evaluate(weights, X_test, y_test)

    plot_actual_vs_predicted(y_test, y_pred)
    plot_residuals(y_test, y_pred)
    plot_regression_line(df, X_train, X_test, y_train, y_test)

    predict_score(weights)


if __name__ == '__main__':
    main()
