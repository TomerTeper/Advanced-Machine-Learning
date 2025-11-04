# Exercise 2 – Boosting  
### Machine Learning from Data (Course 3945, 2025B)  

---

## Project Overview
This project implements the **AdaBoost** algorithm from scratch and compares it with several other ensemble models, including **Scikit-Learn’s AdaBoost**, **Gradient Boosting**, and **Random Forest**.  
The goal is to understand boosting mechanics, explore hyperparameter effects, and evaluate model robustness under varying data noise and separability conditions.

---

## Key Topics Covered
- Boosting and ensemble learning fundamentals  
- AdaBoost algorithm derivation and implementation  
- Exponential loss and sample reweighting  
- Weak learners vs strong learners  
- Binary classification with decision stumps  
- Comparison with scikit-learn AdaBoost  
- Sensitivity to noise and class separability  
- Hyperparameter tuning and overfitting analysis  
- Visualization of decision boundaries and confusion matrices  
- Experimental datasets for robustness testing  

---

## Algorithm Description

### AdaBoost Overview
AdaBoost (Adaptive Boosting) combines multiple **weak learners** into a single **strong classifier**. Each weak learner focuses more on the samples that were misclassified by previous ones, gradually improving the ensemble performance.

The strong learner is:
\[
F(x) = \sum_{t=1}^T \alpha_t h_t(x)
\]

where:
- \( h_t(x) \) - weak learner at iteration *t*  
- \( \alpha_t \) - learner weight (importance)  
- \( w_i^{(t)} = e^{-y_i F_{t-1}(x_i)} \) - sample weight  

The algorithm minimizes the **exponential loss**:
\[
J(F) = \mathbb{E}[e^{-yF(x)}]
\]

### Algorithm Steps
1. Initialize uniform sample weights \( w_i = \frac{1}{N} \).  
2. For each iteration *t = 1...T*:  
   - Train weak learner \( h_t(x) \) using weighted samples.  
   - Compute weighted error \( \epsilon_t = \sum_i w_i \mathbb{I}(h_t(x_i) \neq y_i) \).  
   - Compute learner weight \( \alpha_t = \frac{1}{2} \ln \frac{1 - \epsilon_t}{\epsilon_t} \).  
   - Update sample weights:
     \[
     w_i \leftarrow w_i \cdot e^{-\alpha_t y_i h_t(x_i)}
     \]
   - Normalize weights.  
3. Final prediction:
   \[
   \hat{y} = \text{sign}\left(\sum_t \alpha_t h_t(x)\right)
   \]

---

## Implementation Details

### Class: `AdaBoostCustom`
A fully functional AdaBoost implementation following the pseudocode from class.

#### Core Methods
- `fit(X, y)`: sequentially trains weak learners, computes weights, and applies early stopping.
- `predict(X)`: returns sign of weighted sum of weak learner predictions.
- `H(X)`: computes the ensemble score.
- `Z(X, y)`: calculates the exponential loss.

#### Features
- Uses **Decision Stumps** (`DecisionTreeClassifier(max_depth=1)`) as weak learners.  
- Supports **early stopping** when a weak learner performs worse than random or achieves perfect separation.  
- Mimics scikit-learn’s estimator interface (`estimators_`, `alphas`).  

#### Key Hyperparameter
| Parameter | Description |
|------------|-------------|
| `T` | Number of weak learners (iterations) |

---

## Dataset

### 🔹 Primary Dataset: Iris
- The **Iris dataset** is used with **two classes** (Setosa vs Versicolor).  
- Converted to binary labels \(\{ -1, 1\}\) to align with AdaBoost’s binary requirement.  
- Features: Sepal length, Sepal width, Petal length, Petal width.  

**Why Iris?**
- Simple, clean, and separable dataset ideal for visualizing boosting performance.  
- Allows comparison of feature pairs via decision boundaries.

---

## Experiments & Results

### Model Comparison
| Model | Type | Train Accuracy | Test Accuracy |
|--------|------|----------------|----------------|
| Custom AdaBoost | From Scratch | ≈ 1.00 | ≈ 1.00 |
| Sklearn AdaBoost | Library | ≈ 1.00 | ≈ 1.00 |

Both models achieve perfect performance on Iris, confirming correct implementation.

### Feature Pair Analysis
- Decision boundaries plotted for all feature pairs (0–1, 0–2, 0–3, 1–2, etc.).  
- Best performance found for **(Sepal vs Petal)** combinations.  
- Visualized via scatter plots (train: dots, test: stars) and confusion matrices.

---

## Experimental Datasets

Four synthetic datasets were generated using `make_classification()` to test robustness:

| Dataset | Description | Parameters |
|----------|--------------|-------------|
| OK | Baseline (well-separated, minimal noise) | `class_sep=1, flip_y=0.01` |
| Low Separation | Harder classification | `class_sep=0.2` |
| Noisy | High noise, random labels | `flip_y=0.3` |
| Unshuffled | Sequentially ordered data | `shuffle=False` |

### Observations
- **OK dataset:** high train/test accuracy  
- **Low separation:** more overlap → lower accuracy  
- **Noisy dataset:** overfitting evident (high train, low test)  
- **Unshuffled dataset:** unstable convergence  

---

## Effect of Number of Weak Learners (T)

By varying \(T \in \{2, 5, 10, 20, 50, 100, 200, 400\}\):

- Low T → underfitting (both train/test low)  
- Optimal T ≈ 10–50 → balanced performance  
- Very high T → overfitting (train ↑, test ↓)  

This highlights that **AdaBoost is not immune to overfitting**, despite using weak learners.

---

## Comparison with Other Models

| Model | Strengths | Weaknesses |
|--------|------------|------------|
| **Random Forest** | Robust to noise, low overfitting, parallelizable | Less adaptive weighting |
| **Gradient Boosting** | Strong learner, better fit on clean data | Prone to overfitting on noisy data |
| **AdaBoost** | Simple, interpretable, strong on clean data | Sequential, sensitive to noise |

### Model Configuration
- **Random Forest:** 200 trees, max depth = 3, max features = √(features)  
- **Gradient Boosting:** 100 trees, depth = 3, learning rate = 0.05  

**Findings:**  
- Gradient Boosting tends to overfit more quickly.  
- Random Forest achieves better generalization on noisy datasets.  
- AdaBoost provides consistent results when noise is moderate.

---

## Libraries Used
- `numpy`, `pandas`, `matplotlib`, `seaborn`
- `sklearn` (datasets, model_selection, metrics, ensemble, tree)
- `tqdm` for progress tracking

---

## Key Takeaways
- Boosting iteratively reduces bias by reweighting samples.  
- The number of learners (T) critically balances bias and variance.  
- Overfitting can occur when boosting continues too long or on noisy data.  
- Random Forests are more robust; Gradient Boosting is more sensitive.  
- AdaBoost remains an excellent, interpretable baseline for binary classification.
