# Machine Learning from Data - Project Summaries  
### Reichman University (RUNI) - 2025B  

---

## Exercise 1 – t-SNE: Dimensionality Reduction and Visualization
**Goal:**  
Implemented **t-distributed Stochastic Neighbor Embedding (t-SNE)** from scratch using NumPy to visualize high-dimensional data (MNIST digits) in 2D.  

**Highlights:**  
- Built custom `CustomTSNE` class with vectorized KL-divergence minimization.  
- Explored effects of perplexity, learning rate, and iterations.  
- Compared custom results to `sklearn.manifold.TSNE`.  
- Added a transformation method for new unseen samples.  

**Key Results:**  
- Achieved clear digit clustering and comparable results to sklearn t-SNE.  
- Optimal hyperparameters: *perplexity = 50*, *learning rate = 200*, *iterations = 1000*.  

📄 [Read Full Project](./HW1_98/README.md)

---

## Exercise 2 – Boosting: Building a Strong Classifier from Weak Learners
**Goal:**  
Implemented **AdaBoost** from scratch and compared it to Scikit-learn’s AdaBoost, Gradient Boosting, and Random Forest.  

**Highlights:**  
- Trained sequential weak learners (decision stumps).  
- Derived the exponential loss formulation.  
- Explored overfitting and robustness using synthetic datasets.  
- Visualized decision boundaries and confusion matrices.  

**Key Results:**  
- Custom AdaBoost achieved perfect accuracy on Iris dataset.  
- Gradient Boosting showed faster overfitting on noisy data.  
- Demonstrated tradeoff between model complexity and generalization.  

📄 [Read Full Project](./HW2_100/README.md)

---

## Final Project – Kaggle Competition: Store Revenue Forecasting (🥈 2nd Place)
**Goal:**  
Forecast daily store revenues using **gradient boosting ensembles** for the [RUNI Advanced Machine Learning Competition 2025](https://www.kaggle.com/competitions/advanced-machine-learning-competition-2025-runi/leaderboard?tab=public).  

**Highlights:**  
- Developed a **LightGBM + XGBoost + CatBoost** ensemble.  
- Created advanced **time-series features** (lags, rolling means, cyclic encodings, holiday distances).  
- Implemented recursive forecasting for multi-step predictions.  
- Included business rule corrections (e.g., no sales on Christmas).  

**Achievement:**  
**2nd place** on Kaggle public leaderboard.  

📄 [Read Full Project](./Final_Project_second_place/README.md)

---

## Summary of Key Skills Demonstrated
- Python, NumPy, Pandas, Scikit-learn, LightGBM, XGBoost, CatBoost  
- Ensemble learning and optimization  
- Time-series forecasting and feature engineering  
- Model interpretability and evaluation  
- Reproducible ML pipelines and documentation  
