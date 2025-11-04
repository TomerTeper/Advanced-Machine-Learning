# Exercise 1 - t-SNE  
### Machine Learning from Data (Course 3945, 2025B)  

---

## Project Overview
This project implements **t-distributed Stochastic Neighbor Embedding (t-SNE)** from scratch using **NumPy**, and compares it with the `scikit-learn` implementation.  
The main goal is to perform **non-linear dimensionality reduction** for visualization and explore how hyperparameters affect local and global structure preservation on the **MNIST dataset**.

---

## Key Topics Covered
- Non-linear dimensionality reduction  
- t-SNE algorithm and KL-divergence minimization  
- Pairwise similarity computation and perplexity search  
- Gaussian vs. t-distribution in high/low dimensions  
- Gradient descent optimization and early stopping  
- Visualization of high-dimensional data in 2D  
- Effect of hyperparameters (perplexity, learning rate, iterations)  
- Comparison between custom and scikit-learn t-SNE implementations  
- Transforming new data points using weighted nearest neighbors  
- Performance evaluation using precision, recall, and confusion matrix  

---

## Algorithm Description

t-SNE reduces data from a high-dimensional space (ℝ^h) to a low-dimensional one (typically ℝ² or ℝ³) while preserving local neighborhood structures.

### Key Steps:
1. **Compute pairwise similarities (P) in high-dimensional space** using Gaussian kernels.
2. **Compute similarities (Q) in low-dimensional space** using a Student-t distribution.
3. **Minimize KL-divergence** between P and Q via gradient descent:
   \[
   C = \sum_{i,j} p_{ij} \log \frac{p_{ij}}{q_{ij}}
   \]
4. Update embeddings iteratively to minimize **C**.

### Characteristics:
- Preserves **local neighborhoods**, not global geometry.
- Ideal for **visualizing clusters**, not for numerical downstream tasks.
- The heavy-tailed **T-distribution** prevents point collapse.
- Symmetric version improves stability and interpretability.

---

## Implementation Details

### Class: `CustomTSNE`
A custom class implementing both **fit_transform** and **transform** functionality.

#### Key Methods:
- `fit_transform(X)`:  
  Performs t-SNE embedding with full O(n²) exact similarity computation.
- `calc_pij(X_dists)`:  
  Performs **binary search** over σᵢ to match the target **perplexity**, in a fully **vectorized** manner.
- `transform(X_original, Y_original, X_new)`:  
  Estimates 2D coordinates for unseen samples using **weighted nearest neighbors** in the original space.

#### Custom Parameters:
| Parameter | Description |
|------------|-------------|
| `perplexity` | Controls effective number of neighbors |
| `n_components` | Target dimensionality (default: 2) |
| `n_iter` | Gradient descent iterations |
| `learning_rate` | Step size for optimization |
| `n_iter_without_progress` | Early stopping threshold |
| `min_sigma`, `max_sigma` | Search bounds for local σᵢ |
| `transform_n_neighbors` | #neighbors for transforming new points |

---

## Dataset

- **Dataset:** MNIST (10,000 images, digits 0–9)
- **Subset Used:** 1,000 samples (for computational efficiency)
- **Split:** 80% training / 20% testing
- **Normalization:**
  - Option 1: `MinMaxScaler` (preferred)
  - Option 2: `StandardScaler` (tested for comparison)

**Rationale:**  
MNIST is a well-known dataset for dimensionality reduction experiments. Its structure allows clear visualization of cluster separation by digit class.

---

## Experiments & Results

### Hyperparameter Exploration
Several configurations were tested:

| Perplexity | Learning Rate | Iterations | Notes |
|-------------|----------------|-------------|-------|
| 15 | 50 | 1000 | Scattered, underfitting |
| 30 | 100 | 1000 | Reasonable grouping |
| 50 | 200 | 1000 | **Best performance** |
| 100 | 200 | 1000 | Dense but overlapping clusters |

**Optimal configuration:**  
- Perplexity = 50  
- Learning Rate = 200  
- Iterations = 1000  

### Visual Results
- Both **Custom t-SNE** and **scikit-learn t-SNE** produce clear, well-separated clusters for digits.  
- Custom implementation achieves comparable **KL-divergence** values but slower runtime (O(n²) vs O(n log n) for Barnes-Hut).

### KL Divergence
Loss decreases rapidly at early stages, converging smoothly:
- Early iterations: rapid KL drop  
- Later iterations: slower convergence  
- Early stopping used for stability

---

## Transformation of New Samples

To map **unseen test samples**, the `transform` method:
1. Finds the **n nearest training samples** in the input space.
2. Computes a **weighted average** of their 2D coordinates (weights = 1/i).
3. Produces a smooth embedding aligned with nearby training clusters.

**Evaluation Metrics:**
- **Confusion matrix** between actual test digits and most common neighbor digits.  
- **Precision/Recall** metrics to quantify consistency.

**Findings:**
- Most test digits are mapped close to their correct digit clusters.
- Errors mainly occur for visually similar digits (e.g., 3 & 5, 4 & 9).

---

## Comparison with Scikit-Learn

| Aspect | Custom Implementation | sklearn.manifold.TSNE |
|---------|-----------------------|------------------------|
| Time Complexity | O(N²) | O(N log N) (Barnes–Hut) |
| Vectorization | Full NumPy vectorization | Optimized C++ backend |
| Early Stopping | Supported | Built-in |
| Transform New Data | Implemented manually | Not available |
| Flexibility | Full control of hyperparameters | Limited customization |

---

## Performance Summary

| Metric | Value |
|--------|--------|
| Precision (avg) | ~0.93 |
| Recall (avg) | ~0.92 |
| Visual Separation | Clear digit clusters |
| Best Hyperparameters | Perplexity=50, LR=200, Iter=1000 |

---

## Libraries Used
- `numpy`, `scipy`, `pandas`
- `matplotlib`, `seaborn`
- `sklearn.manifold.TSNE`
- `tensorflow_datasets`
- `tqdm`, `IPython.display`

---

## Key Takeaways
- t-SNE effectively preserves **local** data structure and forms interpretable 2D clusters.
- Perplexity has the largest impact on visual quality.
- Custom implementation is accurate but not computationally scalable.
- Transformation strategy enables **consistent visualization** of new data.
