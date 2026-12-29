# <p align="center">TensorTonic Solutions</p>

<p align="center">
  <img src="assets/608876472_122211523328350683_6649949182120606657_n.jpg" alt="TensorTonic banner" width="720" height="720" />
</p>

<p align="center">
  <b>from-scratch ML / DL / AI implementations</b><br>
  <sub>building intuition, one gradient at a time</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ML-From%20Scratch-8A2BE2?style=for-the-badge" />
  <img src="https://img.shields.io/badge/DL-Internals-FF4D6D?style=for-the-badge" />
  <img src="https://img.shields.io/badge/NLP-CV-Metrics?style=for-the-badge&color=00C2FF" />
  <img src="https://img.shields.io/badge/NumPy-Only-111827?style=for-the-badge&logo=numpy" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/aura-maximum-f5c2e7?style=flat-square" />
  <img src="https://img.shields.io/badge/debugging-gradients-89dceb?style=flat-square" />
  <img src="https://img.shields.io/badge/weeb-core-f9e2af?style=flat-square" />
</p>

---

## About

This repository contains my personal solutions to problems from [TensorTonic](https://tensortonic.com).

TensorTonic is a platform focused on implementing core Machine Learning and Deep Learning algorithms from scratch.  
This repo is my running archive of those solutions.

---

## Why this repo exists

A lot of people can call the library.

I want to understand the machinery.

So this repository is focused on:
- implementing ML and DL fundamentals manually
- building intuition for optimization, probability, and model behavior
- understanding what actually happens under the hood
- turning theory into code

---

## What I work on here

Topics include:
- Machine Learning
- Deep Learning
- Neural Networks
- Transformers
- NLP
- Computer Vision
- Recommender Systems
- Optimization
- Metrics & Evaluation
- Data Processing
- MLOps

---

## Philosophy

- less black box
- more first principles
- more implementation
- more intuition
- more pain
- more aura

---

## Tech stack

Mostly:
- Python
- NumPy

No heavy abstraction if the point is to understand the algorithm.

---

## Vibe check

<p align="center">
  <img src="assets/558537376_776575328585927_638396142575861389_n.jpg" alt="aura farming" width="500" />
</p>

<p align="center">
  <i>debugging gradients with maximum aura</i>
</p>

---

## Notes

- These are educational implementations
- Focus is on correctness, clarity, and fundamentals
- Solutions are synchronized from TensorTonic

---

## Disclaimer

Readme made by: @Acceleratorer.

Uoc gi accel

This repository contains my own solutions to TensorTonic problems for learning and reference purposes.

Support the original platform here:  
[TensorTonic](https://tensortonic.com)

<!-- tensortonic:start -->
# Izukia's TensorTonic Solutions

Verified machine learning implementations completed on [TensorTonic](https://www.tensortonic.com/?utm_source=github&utm_medium=community&utm_campaign=solutions).

<p align="center">
  <img src="https://www.tensortonic.com/api/badge/izukia.svg" alt="TensorTonic Verified Solutions" width="100%" />
</p>

| Problem | Description |
|---|---|
| [Implement AdaDelta Update Step](https://www.tensortonic.com/problems/adadelta-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a vectorized AdaDelta update in NumPy using running gradient and parameter-update averages without a manual learning rate. |
| [AdaGrad Optimizer](https://www.tensortonic.com/problems/adagrad-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a vectorized AdaGrad update in NumPy with accumulated squared gradients and adaptive per-parameter learning rates. |
| [Implement Adam Optimizer Step](https://www.tensortonic.com/problems/adam-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one vectorized Adam optimizer step in NumPy with first and second moments, bias correction, and elementwise parameter updates. |
| [Implement AdamW (Decoupled Weight Decay)](https://www.tensortonic.com/problems/adamw-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one AdamW optimizer step in NumPy with first and second moments plus decoupled weight decay. |
| [Anchor Box Generation](https://www.tensortonic.com/problems/anchor-box-generation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Generate object-detection anchor boxes across a feature grid for every scale and aspect-ratio combination. |
| [Autocorrelation](https://www.tensortonic.com/problems/autocorrelation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute normalized time-series autocorrelation across a requested range of lags, including constant-series handling. |
| [Baseline Predictor](https://www.tensortonic.com/problems/baseline-predictor?utm_source=github&utm_medium=community&utm_campaign=solutions) | Predict collaborative-filtering ratings from the global mean plus user and item rating biases. |
| [Batch Shuffling & Mini-Batch Generator](https://www.tensortonic.com/problems/batch-generator?utm_source=github&utm_medium=community&utm_campaign=solutions) | Create shuffled mini-batches from NumPy feature and target arrays with reproducible ordering and final-batch handling. |
| [Batch Normalization (Forward)](https://www.tensortonic.com/problems/batch-normalization?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the batch-normalization forward pass in NumPy using feature-wise statistics, scale, shift, and numerical stability. |
| [Bernoulli Probability Mass Function & Moments](https://www.tensortonic.com/problems/bernoulli-pmf?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the Bernoulli probability mass function, expected value, and variance for a valid success probability. |
| [Binomial Probability Mass Function](https://www.tensortonic.com/problems/binomial-pmf-cdf?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute binomial probability mass and cumulative probabilities from trial count, success probability, and outcome. |
| [BLEU Score](https://www.tensortonic.com/problems/bleu-score?utm_source=github&utm_medium=community&utm_campaign=solutions) | Calculate a BLEU translation score from candidate and reference tokens using clipped n-gram precision and brevity penalty. |
| [Implement BM25 Ranking Score](https://www.tensortonic.com/problems/bm25?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement BM25 document ranking with term frequency saturation, inverse document frequency, and length normalization. |
| [Implement Causal Masking for Attention](https://www.tensortonic.com/problems/causal-masking?utm_source=github&utm_medium=community&utm_campaign=solutions) | Create a causal attention mask that blocks each token from attending to future positions in a sequence. |
| [Chi-Square Test](https://www.tensortonic.com/problems/chi2-independence?utm_source=github&utm_medium=community&utm_campaign=solutions) | Run a chi-square independence test on a contingency table using expected counts and the chi-square statistic. |
| [Color to Grayscale](https://www.tensortonic.com/problems/color-to-grayscale?utm_source=github&utm_medium=community&utm_campaign=solutions) | Convert an RGB image to grayscale using weighted color channels while preserving its spatial dimensions. |
| [Advantage Computation](https://www.tensortonic.com/problems/compute-advantage?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute reinforcement-learning advantages by subtracting value estimates from observed returns at each timestep. |
| [Compute Confusion Matrix with Normalization](https://www.tensortonic.com/problems/confusion-matrix-norm?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build a multiclass confusion matrix and optionally normalize counts by true-class rows or predicted-class columns. |
| [Implement Contrastive Loss (Siamese)](https://www.tensortonic.com/problems/contrastive-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement Siamese-network contrastive loss using pair labels, embedding distances, and a separation margin. |
| [Cosine Annealing LR Scheduler](https://www.tensortonic.com/problems/cosine-annealing-lr?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute a cosine-annealed learning rate between configured maximum and minimum values across training steps. |
| [Implement Cosine Similarity](https://www.tensortonic.com/problems/cosine-similarity?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement cosine similarity from scratch with NumPy. Covers dot products, Euclidean norms and zero-vector handling, with tests in the browser. |
| [Compute Covariance Matrix](https://www.tensortonic.com/problems/covariance-matrix?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute a sample covariance matrix from centered observations, preserving feature-to-feature relationships. |
| [Implement Dice Loss](https://www.tensortonic.com/problems/dice-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute Dice loss for segmentation predictions using overlap, total mass, and a numerical smoothing term. |
| [Implement Dot Product](https://www.tensortonic.com/problems/dot-product?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the dot product of equal-length numeric vectors by summing element-wise products without library shortcuts. |
| [Implement Dropout (Training Mode)](https://www.tensortonic.com/problems/dropout-training?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement training-mode dropout in NumPy with random masking and inverted scaling of retained activations. |
| [Calculate Eigenvalues of a Matrix](https://www.tensortonic.com/problems/eigenvalues?utm_source=github&utm_medium=community&utm_campaign=solutions) | Calculate the eigenvalues of a square matrix and return them in the format required by the numerical contract. |
| [ELU Activation](https://www.tensortonic.com/problems/elu-activation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply the ELU activation element-wise, retaining positive inputs and exponentially transforming negative values. |
| [Compute Entropy for a Node](https://www.tensortonic.com/problems/entropy-node?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute decision-tree node entropy from class labels using empirical class probabilities and base-two logarithms. |
| [Implement Euclidean Distance](https://www.tensortonic.com/problems/euclidean-distance?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute Euclidean distance between equal-length NumPy vectors as the square root of summed squared differences. |
| [Expected Value (Discrete Distribution)](https://www.tensortonic.com/problems/expected-value-discrete?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the expected value of a discrete distribution from matched outcomes and normalized probabilities. |
| [Gaussian Naive Bayes](https://www.tensortonic.com/problems/gaussian-naive-bayes?utm_source=github&utm_medium=community&utm_campaign=solutions) | Fit Gaussian Naive Bayes class statistics and predict labels from priors and feature likelihoods. |
| [Implement Global Average Pooling](https://www.tensortonic.com/problems/global-avg-pooling?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply global average pooling to spatial feature maps by averaging each channel across its height and width. |
| [Implement Gradient Descent for a 1D Quadratic](https://www.tensortonic.com/problems/gradient-descent-quadratic?utm_source=github&utm_medium=community&utm_campaign=solutions) | Optimize a one-dimensional quadratic with iterative gradient descent and return the parameter trajectory. |
| [Build a Mini GRU Cell (Forward Pass)](https://www.tensortonic.com/problems/gru-cell-forward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a GRU cell forward pass with reset, update, and candidate gates for one sequence timestep. |
| [He Initialization](https://www.tensortonic.com/problems/he-initialization?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement He weight initialization from scratch in NumPy. See the formula, why fan-in scaling matters, and test your code in the browser. |
| [Apply 4×4 Homogeneous Transform](https://www.tensortonic.com/problems/homogeneous-transform?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply a 4x4 homogeneous transformation matrix to 3D points using rotation, translation, and homogeneous coordinates. |
| [Impute Missing Values (mean/median)](https://www.tensortonic.com/problems/impute-missing?utm_source=github&utm_medium=community&utm_campaign=solutions) | Impute missing numeric values column-wise with either the mean or median while leaving observed values unchanged. |
| [Implement InfoNCE Loss](https://www.tensortonic.com/problems/info-nce-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute InfoNCE contrastive loss from query and key embeddings using temperature-scaled similarities. |
| [Jaccard Similarity](https://www.tensortonic.com/problems/jaccard-similarity?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute Jaccard similarity between two collections as intersection size divided by union size. |
| [K-Fold Split (Indices Only)](https://www.tensortonic.com/problems/kfold-split?utm_source=github&utm_medium=community&utm_campaign=solutions) | Generate deterministic K-fold train and validation index splits that use every sample exactly once for validation. |
| [Eigendecomposition](https://www.tensortonic.com/problems/la-eigendecomposition?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute eigenvalues and aligned eigenvectors for a square NumPy matrix and verify the decomposition relationship. |
| [Gram-Schmidt Orthogonalization](https://www.tensortonic.com/problems/la-gram-schmidt?utm_source=github&utm_medium=community&utm_campaign=solutions) | Given k linearly independent vectors in R^n, the Gram-Schmidt process builds an orthonormal basis that spans exactly the same space. |
| [Matrix Determinant](https://www.tensortonic.com/problems/la-matrix-determinant?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the determinant of a square NumPy matrix as a scalar measure of invertibility and volume scaling. |
| [Matrix Multiply](https://www.tensortonic.com/problems/la-matrix-multiply?utm_source=github&utm_medium=community&utm_campaign=solutions) | Multiply compatible NumPy matrices and preserve the dtype produced by NumPy type-promotion rules. |
| [Matrix-Vector Multiply](https://www.tensortonic.com/problems/la-matrix-vector-multiply?utm_source=github&utm_medium=community&utm_campaign=solutions) | Multiply a NumPy matrix by a compatible vector, producing one row-wise dot product per output element. |
| [Orthogonal Projection Matrix](https://www.tensortonic.com/problems/la-orthogonal-projection?utm_source=github&utm_medium=community&utm_campaign=solutions) | Construct the orthogonal projection matrix onto the column space of a full-column-rank matrix. |
| [Outer Product](https://www.tensortonic.com/problems/la-outer-product?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the NumPy outer product of two vectors as a matrix containing every pairwise element multiplication. |
| [Solve Linear System](https://www.tensortonic.com/problems/la-solve-linear-system?utm_source=github&utm_medium=community&utm_campaign=solutions) | Solve an invertible square linear system for the unique vector satisfying the matrix equation. |
| [SVD Components](https://www.tensortonic.com/problems/la-svd-components?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute singular values and aligned singular vectors for a possibly rank-deficient matrix using NumPy. |
| [Vector Norms](https://www.tensortonic.com/problems/la-vector-norms?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute L1, L2, and infinity norms for a one-dimensional NumPy vector and return them in a float64 array. |
| [Vector Projection](https://www.tensortonic.com/problems/la-vector-projection?utm_source=github&utm_medium=community&utm_campaign=solutions) | The vector projection of u onto v is the component of u that lies exactly along the direction of v. |
| [L-BFGS Two-Loop Recursion](https://www.tensortonic.com/problems/lbfgs-two-loop?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the L-BFGS two-loop recursion to transform a gradient using stored correction-vector history. |
| [Implement Leaky ReLU (with α)](https://www.tensortonic.com/problems/leaky-relu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply Leaky ReLU element-wise with a configurable negative slope while retaining positive inputs. |
| [Linear Layer Forward](https://www.tensortonic.com/problems/linear-layer-forward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a dense linear layer forward pass by multiplying inputs by weights and adding a bias vector. |
| [Learning Rate Scheduler (Linear Decay)](https://www.tensortonic.com/problems/linear-lr-scheduler?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute a linearly decaying learning rate across training steps between configured start and end values. |
| [Linear Regression Closed Form](https://www.tensortonic.com/problems/linear-regression-closed-form?utm_source=github&utm_medium=community&utm_campaign=solutions) | Fit linear regression with the closed-form normal equation and return coefficients for the supplied design matrix. |
| [Logistic Regression Training Loop](https://www.tensortonic.com/problems/logistic-regression-training?utm_source=github&utm_medium=community&utm_campaign=solutions) | Train binary logistic regression in NumPy using sigmoid probabilities, gradient descent, and learned weight and bias parameters. |
| [Implement Manhattan Distance](https://www.tensortonic.com/problems/manhattan-distance?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute Manhattan distance between equal-length vectors by summing absolute coordinate differences. |
| [Matrix Inverse](https://www.tensortonic.com/problems/matrix-inverse?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute a square matrix inverse in NumPy while returning no result for invalid, non-square, or singular inputs. |
| [Implement Matrix Normalization](https://www.tensortonic.com/problems/matrix-normalization?utm_source=github&utm_medium=community&utm_campaign=solutions) | Normalize a NumPy matrix using the specified axis and norm while safely handling zero-magnitude slices. |
| [Matrix Trace](https://www.tensortonic.com/problems/matrix-trace?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the trace of a square matrix by summing its main diagonal entries without changing the input. |
| [Matrix Transpose](https://www.tensortonic.com/problems/matrix-transpose?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement matrix transpose in NumPy without built-in transpose helpers, preserving rectangular shapes and the original input. |
| [Compute Mean Average Precision (mAP)](https://www.tensortonic.com/problems/mean-average-precision?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute mean average precision across ranked retrieval results from per-query relevance labels. |
| [Mean, Median, Mode](https://www.tensortonic.com/problems/mean-median-mode?utm_source=github&utm_medium=community&utm_campaign=solutions) | Calculate the mean, median, and deterministic mode of a numeric collection, including tied frequencies. |
| [Mean Squared Error (MSE)](https://www.tensortonic.com/problems/mean-squared-error?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute mean squared error between predictions and targets by averaging their squared element-wise differences. |
| [Implement Micro-F1](https://www.tensortonic.com/problems/metrics-f1-micro?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute multiclass micro-F1 by aggregating true positives, false positives, and false negatives across labels. |
| [Monitoring Metrics Selection](https://www.tensortonic.com/problems/monitoring-metrics-selection?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the required monitoring metrics for classification, regression, or ranking prediction results. |
| [Implement Nadam (Nesterov + Adam)](https://www.tensortonic.com/problems/nadam-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one Nadam optimizer step in NumPy by combining Adam moments with Nesterov momentum. |
| [Pad Sequences](https://www.tensortonic.com/problems/pad-sequences?utm_source=github&utm_medium=community&utm_campaign=solutions) | Pad or truncate variable-length token ID sequences in NumPy with configurable maximum length and padding values. |
| [Column Selection](https://www.tensortonic.com/problems/pandas-column-selection?utm_source=github&utm_medium=community&utm_campaign=solutions) | Select a named pandas column and return its values in row order along with the length of the list. |
| [Data Types Overview](https://www.tensortonic.com/problems/pandas-data-types?utm_source=github&utm_medium=community&utm_campaign=solutions) | Report each pandas column’s inferred data type, the number of columns of each type and the total column count. |
| [Head and Tail Operations](https://www.tensortonic.com/problems/pandas-head-tail?utm_source=github&utm_medium=community&utm_campaign=solutions) | Return the first and last n rows of a pandas DataFrame as two dictionaries of column lists. Keep the original row order even when the selections overlap. |
| [Inspect DataFrame Shape](https://www.tensortonic.com/problems/pandas-inspect-shape?utm_source=github&utm_medium=community&utm_campaign=solutions) | Create a DataFrame and return its structural properties: row count, column count, column names, data types, and total number of values. |
| [Select by Position with iloc](https://www.tensortonic.com/problems/pandas-loc-iloc?utm_source=github&utm_medium=community&utm_campaign=solutions) | Create a DataFrame and use positional indexing to extract: the single element, the full row, and the full column. |
| [Create DataFrame from Dict](https://www.tensortonic.com/problems/pandas-read-csv?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build a pandas DataFrame and return its column lists, shape and ordered column names. |
| [PCA Projection](https://www.tensortonic.com/problems/pca-projection?utm_source=github&utm_medium=community&utm_campaign=solutions) | Project centered observations onto supplied principal components to produce lower-dimensional features. |
| [Compute Pearson Correlation Matrix](https://www.tensortonic.com/problems/pearson-correlation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the Pearson correlation matrix between numeric features using centered covariance and standard deviations. |
| [Percentiles / Quantiles](https://www.tensortonic.com/problems/percentiles?utm_source=github&utm_medium=community&utm_campaign=solutions) | Calculate requested percentiles from numeric data using the interpolation rule specified by the problem. |
| [Poisson Probability Mass Function & Cumulative Distribution Function](https://www.tensortonic.com/problems/poisson-pmf-cdf?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute Poisson probability mass and cumulative probabilities for a nonnegative event count and rate. |
| [Implement Positional Encoding (sin/cos)](https://www.tensortonic.com/problems/positional-encoding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Generate sinusoidal Transformer positional encodings across sequence positions and embedding dimensions, with the formula and tests in the browser. |
| [Precision and Recall at K](https://www.tensortonic.com/problems/precision-recall-at-k?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute precision@K and recall@K for recommendation systems by comparing ranked predictions with relevant items, with tests in the browser. |
| [Implement ReLU Activation](https://www.tensortonic.com/problems/relu-activation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply the ReLU activation element-wise by replacing negative values with zero and preserving nonnegative inputs. |
| [Retraining Trigger Design](https://www.tensortonic.com/problems/retraining-trigger-design?utm_source=github&utm_medium=community&utm_campaign=solutions) | Evaluate production monitoring signals and decide whether they satisfy the configured model-retraining policy. |
| [Ridge Regression](https://www.tensortonic.com/problems/ridge-regression?utm_source=github&utm_medium=community&utm_campaign=solutions) | Fit ridge regression with L2 regularization using the closed-form solution required by the problem. |
| [Actor-Critic (A2C) Loss with Entropy](https://www.tensortonic.com/problems/rl-actor-critic-a2c-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) | Advantage Actor-Critic (A2C) jointly trains a policy and a value function with a single composite loss. |
| [Bellman Expectation Equation](https://www.tensortonic.com/problems/rl-bellman-expectation-equation?utm_source=github&utm_medium=community&utm_campaign=solutions) | The Bellman expectation equation is the cornerstone of policy evaluation in reinforcement learning. |
| [Discounted Returns](https://www.tensortonic.com/problems/rl-discounted-returns?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute reverse-time discounted returns from a reward sequence using a configurable discount factor and terminal bootstrap. |
| [Generalized Advantage Estimation (GAE)](https://www.tensortonic.com/problems/rl-generalized-advantage-estimation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute generalized advantage estimates by recursively combining rewards, value predictions, discounts, and GAE decay. |
| [PPO Clipped Surrogate Objective](https://www.tensortonic.com/problems/rl-ppo-clipped-surrogate?utm_source=github&utm_medium=community&utm_campaign=solutions) | Proximal Policy Optimization (PPO) optimizes a clipped surrogate objective that limits how far the new policy may drift from the data-collecting policy. |
| [REINFORCE Loss](https://www.tensortonic.com/problems/rl-reinforce-gradient?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the scalar REINFORCE loss from action log-probabilities and discounted returns. |
| [REINFORCE with Baseline](https://www.tensortonic.com/problems/rl-reinforce-with-baseline?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement REINFORCE with Baseline, and return the scalar loss as a Python float, rounded to 4 decimals. |
| [RMSProp Optimizer (Single Update Step)](https://www.tensortonic.com/problems/rmsprop-optimizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one RMSProp update in NumPy using an exponential squared-gradient average and adaptive scaling. |
| [RNN Step Backward (Vanilla RNN)](https://www.tensortonic.com/problems/rnn-step-backward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Backpropagate through one vanilla RNN timestep to compute input, hidden-state, weight, and bias gradients. |
| [RNN Step Forward (Tanh Cell)](https://www.tensortonic.com/problems/rnn-step-forward?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one vanilla RNN timestep with affine input and recurrent transforms followed by tanh activation. |
| [Robust Scaling](https://www.tensortonic.com/problems/robust-scaling?utm_source=github&utm_medium=community&utm_campaign=solutions) | Scale numeric features with the median and interquartile range, robust to outliers, with constant-spread handling and tests in the browser. |
| [Compute ROC Curve from Scores](https://www.tensortonic.com/problems/roc-curve?utm_source=github&utm_medium=community&utm_campaign=solutions) | Construct ROC curve thresholds with corresponding true-positive and false-positive rates from binary scores. |
| [ROI Pooling](https://www.tensortonic.com/problems/roi-pooling?utm_source=github&utm_medium=community&utm_campaign=solutions) | Pool variable-size regions of interest into fixed spatial output grids using per-bin maximum values. |
| [Sample Variance & Standard Deviation](https://www.tensortonic.com/problems/sample-var-std?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute sample variance and standard deviation with Bessel's correction from a numeric collection. |
| [SARSA Update](https://www.tensortonic.com/problems/sarsa-update?utm_source=github&utm_medium=community&utm_campaign=solutions) | Perform one on-policy SARSA action-value update from the observed reward and next selected action. |
| [Implement Sigmoid in NumPy](https://www.tensortonic.com/problems/sigmoid-numpy?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a vectorized sigmoid activation in NumPy for scalars, lists, vectors, and matrices, including large positive and negative inputs. |
| [Implement Softmax Function](https://www.tensortonic.com/problems/softmax-function?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement numerically stable softmax by shifting logits before exponentiation and normalizing probabilities. |
| [Basic SELECT](https://www.tensortonic.com/problems/sql-basic-select?utm_source=github&utm_medium=community&utm_campaign=solutions) | Write a SQL SELECT query that aliases product names and calculates inventory value from unit price and stock quantity. |
| [CASE Statements](https://www.tensortonic.com/problems/sql-case-statements?utm_source=github&utm_medium=community&utm_campaign=solutions) | Classify user activity and platform type with SQL CASE expressions using session counts and mobile platform values. |
| [Conditional Aggregation](https://www.tensortonic.com/problems/sql-conditional-aggregation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Summarize support tickets by department with conditional SQL counts for open, in-progress, and closed statuses. |
| [COUNT, SUM, AVG](https://www.tensortonic.com/problems/sql-count-sum-avg?utm_source=github&utm_medium=community&utm_campaign=solutions) | Aggregate sales by category with SQL COUNT, SUM, and AVG while handling NULL discounts and deterministic ordering. |
| [Cross Join](https://www.tensortonic.com/problems/sql-cross-join?utm_source=github&utm_medium=community&utm_campaign=solutions) | Generate every segment and metric combination with a SQL CROSS JOIN for a complete reporting grid. |
| [DISTINCT Values](https://www.tensortonic.com/problems/sql-distinct-values?utm_source=github&utm_medium=community&utm_campaign=solutions) | Return each customer and their distinct product count with SQL aggregation and deterministic sorting. |
| [GROUP BY](https://www.tensortonic.com/problems/sql-group-by?utm_source=github&utm_medium=community&utm_campaign=solutions) | Group orders by customer in SQL to calculate total order count and spending, ordered by highest spend. |
| [HAVING Clause](https://www.tensortonic.com/problems/sql-having-clause?utm_source=github&utm_medium=community&utm_campaign=solutions) | Use SQL GROUP BY and HAVING to find customers with at least two orders and summarize their total spending. |
| [INNER JOIN](https://www.tensortonic.com/problems/sql-inner-join?utm_source=github&utm_medium=community&utm_campaign=solutions) | Join employees to matching departments with SQL INNER JOIN and return employee name, salary, and department. |
| [LIMIT and OFFSET](https://www.tensortonic.com/problems/sql-limit-offset?utm_source=github&utm_medium=community&utm_campaign=solutions) | Use SQL ORDER BY, LIMIT, and OFFSET to return the second through fourth highest-revenue sales with tie-breaking. |
| [NULL Handling](https://www.tensortonic.com/problems/sql-null-handling?utm_source=github&utm_medium=community&utm_campaign=solutions) | Handle SQL NULL values with COALESCE and conditional status logic while filtering customers without phone numbers. |
| [ORDER BY](https://www.tensortonic.com/problems/sql-order-by?utm_source=github&utm_medium=community&utm_campaign=solutions) | Sort student exam results in SQL by descending score and ascending name for deterministic ties. |
| [WHERE Clauses](https://www.tensortonic.com/problems/sql-where-clauses?utm_source=github&utm_medium=community&utm_campaign=solutions) | Filter employees by department and salary with SQL WHERE conditions, returning only qualifying names and salaries. |
| [Stratified Train/Test Split](https://www.tensortonic.com/problems/stratified-split?utm_source=github&utm_medium=community&utm_campaign=solutions) | Split indices into train and test sets while approximately preserving the class distribution of each label. |
| [Implement Swish Activation](https://www.tensortonic.com/problems/swish-activation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Apply the Swish activation element-wise in NumPy by multiplying each input by its sigmoid, computed without overflow. |
| [One-Sample t-Test](https://www.tensortonic.com/problems/t-test-one-sample?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute a one-sample t-statistic in NumPy using the sample mean, Bessel-corrected deviation, and hypothesized mean. |
| [Implement Tanh Activation](https://www.tensortonic.com/problems/tanh-activation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the hyperbolic tangent activation element-wise with outputs bounded between minus one and one. |
| [Implement TF-IDF Vectorizer](https://www.tensortonic.com/problems/tfidf-vectorizer?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build TF-IDF document vectors from token counts and inverse document frequency across a text corpus. |
| [Top-K Recommendations](https://www.tensortonic.com/problems/top-k-recommendations?utm_source=github&utm_medium=community&utm_campaign=solutions) | Return each user's highest-scoring unseen items with deterministic ranking and a configurable result limit. |
| [Value Iteration Step](https://www.tensortonic.com/problems/value-iteration-step?utm_source=github&utm_medium=community&utm_campaign=solutions) | Perform one Bellman optimality update across states and actions for a tabular Markov decision process. |
| [Compute 3D Vector Norm](https://www.tensortonic.com/problems/vector-norm-3d?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the Euclidean norm of a 3D vector from the square root of summed squared coordinates. |
| [Implement Wasserstein Critic Loss](https://www.tensortonic.com/problems/wasserstein-critic-loss?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the WGAN critic loss as the difference between mean fake and real critic scores, with the formula and tests in the browser. |
| [Word Count Dictionary](https://www.tensortonic.com/problems/word-count-dict?utm_source=github&utm_medium=community&utm_campaign=solutions) | Count token occurrences in text and return a dictionary mapping each distinct word to its frequency. |
| [Data Augmentation](https://www.tensortonic.com/research/alexnet/alexnet-augmentation?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement AlexNet image augmentation operations for deterministic crops, horizontal flips, and intensity changes. |
| [AlexNet Convolution Layer](https://www.tensortonic.com/research/alexnet/alexnet-conv-layers?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement an AlexNet convolutional layer with learned filters, bias, stride, padding, and multi-channel outputs. |
| [Dropout Regularization](https://www.tensortonic.com/research/alexnet/alexnet-dropout?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement inverted dropout for AlexNet with seeded masks and training-versus-inference behavior. |
| [Local Response Normalization](https://www.tensortonic.com/research/alexnet/alexnet-lrn?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement AlexNet local response normalization across neighboring channels using the paper's scaling equation. |
| [Overlapping Max Pooling](https://www.tensortonic.com/research/alexnet/alexnet-pooling?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement AlexNet overlapping max pooling with a 3x3 window and stride two across spatial dimensions. |
| [ReLU Activation Function](https://www.tensortonic.com/research/alexnet/alexnet-relu?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement AlexNet's elementwise ReLU activation, preserving positive values while setting negative values to zero. |
| [Candidate Hidden State](https://www.tensortonic.com/research/gru/gru-candidate?utm_source=github&utm_medium=community&utm_campaign=solutions) | Compute the GRU candidate hidden state from the current input and the reset-gated previous hidden state. |
| [Complete GRU Cell](https://www.tensortonic.com/research/gru/gru-cell?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build a complete GRU cell with reset and update gates, candidate computation, and the final hidden-state update. |
| [Complete GRU Network](https://www.tensortonic.com/research/gru/gru-full-network?utm_source=github&utm_medium=community&utm_campaign=solutions) | Assemble a GRU sequence forward pass that recurrently updates and returns hidden states across time steps. |
| [Hidden State Update](https://www.tensortonic.com/research/gru/gru-hidden-update?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the GRU hidden-state interpolation between the previous state and candidate using the update gate. |
| [Reset Gate](https://www.tensortonic.com/research/gru/gru-reset-gate?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a GRU reset gate that controls how much of the previous hidden state contributes to the candidate state. |
| [Update Gate](https://www.tensortonic.com/research/gru/gru-update-gate?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a GRU update gate that balances retained hidden memory against the new candidate representation. |
| [Complete LSTM Cell](https://www.tensortonic.com/research/lstm/lstm-cell?utm_source=github&utm_medium=community&utm_campaign=solutions) | Build a complete LSTM cell with forget, input, candidate, cell-state, output, and hidden-state calculations. |
| [Cell State Update](https://www.tensortonic.com/research/lstm/lstm-cell-state?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the LSTM cell-state update by combining retained memory with input-gated candidate information. |
| [Forget Gate](https://www.tensortonic.com/research/lstm/lstm-forget-gate?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement an LSTM forget gate by combining the previous hidden state and current input with a sigmoid projection. |
| [Complete LSTM Network](https://www.tensortonic.com/research/lstm/lstm-full-network?utm_source=github&utm_medium=community&utm_campaign=solutions) | Assemble an LSTM sequence forward pass that carries hidden and cell states across every time step. |
| [Input Gate](https://www.tensortonic.com/research/lstm/lstm-input-gate?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the LSTM input gate and candidate activation that control new information written to the cell state. |
| [Output Gate](https://www.tensortonic.com/research/lstm/lstm-output-gate?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement the LSTM output gate and expose the current hidden state from the updated cell memory. |
| [Backpropagation Through Time](https://www.tensortonic.com/research/rnn/rnn-bptt?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement one backpropagation-through-time step using the tanh derivative and hidden-to-hidden weight gradients. |
| [RNN Cell](https://www.tensortonic.com/research/rnn/rnn-cell?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement an Elman RNN cell that combines the current input and previous hidden state before applying tanh. |
| [Forward Through Sequence](https://www.tensortonic.com/research/rnn/rnn-forward-sequence?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement a vanilla RNN forward pass that updates and returns hidden states across every sequence time step. |
| [Complete Vanilla RNN](https://www.tensortonic.com/research/rnn/rnn-full-network?utm_source=github&utm_medium=community&utm_campaign=solutions) | Assemble a vanilla RNN that processes sequences into recurrent hidden states and per-time-step output logits. |
| [Hidden State](https://www.tensortonic.com/research/rnn/rnn-hidden-state?utm_source=github&utm_medium=community&utm_campaign=solutions) | Initialize a vanilla RNN hidden state as a floating-point zero matrix for the requested batch and hidden dimensions. |
| [Vanishing Gradients](https://www.tensortonic.com/research/rnn/rnn-vanishing-gradients?utm_source=github&utm_medium=community&utm_campaign=solutions) | Simulate vanishing or exploding RNN gradients by repeatedly applying the hidden matrix's spectral norm. |
| [U-Net Encoder Block](https://www.tensortonic.com/research/unet/unet-encoder-block?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement U-Net encoder shape transformations for two unpadded 3x3 convolutions, a skip output, and 2x2 pooling. |
| [Patch Embedding](https://www.tensortonic.com/research/vit/vit-patch-embedding?utm_source=github&utm_medium=community&utm_campaign=solutions) | Implement Vision Transformer patch embeddings by splitting images into fixed patches and linearly projecting each patch. |

View my verified ML profile: [TensorTonic profile](https://www.tensortonic.com/profile/izukia?utm_source=github&utm_medium=community&utm_campaign=solutions)
<!-- tensortonic:end -->
