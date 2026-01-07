## Overview

This project presents a **Bayesian framework for adaptive online estimation of Kalman filters** applied to linear models in signal-processing tasks. The temporal evolution of the unknown parameters is modeled using a **vector autoregressive process driven by Gaussian noise**. Several covariance configurations are implemented — including **standard matrix-covariance Kalman filtering, scalar covariance, and fixed-variance variants** — in order to analyze how structural assumptions affect estimation accuracy, convergence speed, and numerical stability.

The comparative study is based on simulations for **acoustic impulse-response identification**, a representative problem in linear system estimation. The experiments reproduce a variety of noisy environments and low signal-to-noise ratios to evaluate the filters in realistic conditions.

Particular attention is given to **adaptive strategies for real-time hyperparameter estimation**, such as:
- temporal smoothing of covariance estimates,  
- online **maximum likelihood estimation (MLE)**,  
- and alternative stochastic-gradient approaches used as benchmarks.

The results demonstrate that the proposed Bayesian framework **generalizes classical techniques in an advantageous way**, providing **greater robustness and superior adaptability** across diverse experimental scenarios and application contexts.

---

## Keywords

Kalman Filter; Linear Models; System Identification; Bayesian Filtering; Signal Processing; Adaptive Estimation.
