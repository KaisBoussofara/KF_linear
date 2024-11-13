import numpy as np
import tqdm


def kalman_filter(X, y, beta, h_true, eps, v_0):
    """
    Kalman filter for AR(1) process with impulse response and Gaussian noise.
    X: Input matrix of AR(1) process frames
    y: Noisy desired output
    beta: Noise variance (from Gaussian noise)
    eps_in: Process noise variance
    v_0: Initial variance
    h_true: True signal for error calculation
    """
    n_samples, n_features = X.shape
    mu = np.zeros(n_features)  # Initialize weights (mean estimate)
    V = np.eye(n_features) * v_0  # Initialize covariance matrix

    if len(np.array(eps).shape) == 0:
        eps = np.ones(n_samples) * eps  # Process noise

    loss = np.zeros(n_samples)
    error_list = np.zeros(n_samples)

    # @jax.jit
    # def update_t(x, mu, V, beta, h_true, y_t):
    #     # Perform matrix operations using JAX
    #     omega_t = x.T @ V @ x
    #     z_t = x @ mu  # Predicted observation
    #
    #     # Compute the first and second derivatives
    #     g_value = g_t(z_t, y_t, beta)
    #     h_value = h_t(beta)
    #
    #     # Update mean and covariance
    #     mu_new = mu - (V @ x) * g_value / (1 + h_value * omega_t)
    #     V_new = V - (V @ jnp.outer(x, x) @ V) * h_value / (1 + h_value * omega_t)
    #
    #     # Calculate loss and instantaneous error
    #     loss_t = ((y_t - z_t) ** 2) / (2 * beta)
    #     error_t = instantaneous_error(mu_new, h_true)
    #
    #     # Return updated values and metrics
    #     return mu_new, V_new, loss_t, error_t
    # Kalman Filter Iterations
    for t in tqdm.trange(n_samples):
        x = X[t, :]  # Current input vector (AR(1) frame)
        V = V + eps[t] * np.eye(n_features)  # Update Covariance
        # mu,V,loss,error_list=update_t(x,mu, V,beta,h_true,y)
        omega_t = x.T @ V @ x
        z_t = x @ mu  # Predicted observation

        # Update mean and covariance based on derivatives
        g_value = g_t(z_t, y[t], beta)  # First derivative
        h_value = h_t(beta)  # Second derivative
        # h_value = 0
        # mu = mu - (V @ x) * g_value / (1 + h_value * omega_t)
        V = V - (V @ x[:, None] @ x[None, :] @ V) * h_value / (1 + h_value * omega_t)

        # Calculate loss
        loss[t] = ((y[t] - z_t) ** 2) / (2 * beta)

        # Calculate instantaneous error
        error_list[t] = instantaneous_error(mu, h_true)

    return mu, V, loss, error_list
def Vector_Kalman_filter(X, y, beta, h_true, eps, v_0):
    """
    Vector KF for AR(1) process with impulse response and Gaussian noise.
    X: Input matrix of AR(1) process frames
    y: Noisy desired output
    beta: Noise variance (from Gaussian noise)
    h_true: True signal for error calculation
    eps: epsilon initalization
    v_0: Initial variance
    """
    n_samples, n_features = X.shape    # Initial mean (state estimate)
    v = np.full(n_features, v_0)  # Initialize variances in vector v
    eps = np.ones(n_samples) * eps
    mu = np.zeros(n_features)  # Initialize weights (mean estimate)
    if len(np.array(eps).shape) == 0:
        eps = np.ones(n_samples) * eps  # Process noise

    loss = np.zeros(n_samples)
    error_list = np.zeros(n_samples)

    # Kalman Filter Iterations
    for t in tqdm.trange(n_samples):
        x = X[t, :]  # Current input vector (AR(1) frame)
        v = v + eps[t]
        omega_t = x @ (v * x) # Update Covariance

        # Compute omega_t (Eq 38)
        z_t = x @ mu  # Predicted observation

        # Update mean and covariance based on derivatives
        g_value = g_t(z_t, y[t], beta)  # First derivative
        h_value = h_t(beta)  # Second derivative
        # h_value = 0
        update = (v * x) * g_value / (1 + h_value * omega_t)
        mu = mu - update
        v = v * (1 - (v * x ** 2) * h_value / (1 + h_value * omega_t))

        # Calculate loss
        loss[t] = ((y[t] - z_t) ** 2) / (2 * beta)

        # Calculate instantaneous error
        error_list[t] = instantaneous_error(mu, h_true)

    return mu, loss, error_list




def stochastic_gradient(X, y, beta, h_true, lr):
    """
    Stochastic Gradient Descent (SGD) for AR(1) process with impulse response and Gaussian noise.
    X: Input matrix of AR(1) process frames
    y: Noisy desired output
    beta: Noise variance (from Gaussian noise)
    h_true: True signal for error calculation
    lr: Learning rate for SGD
    """
    n_samples, n_features = X.shape
    weights = np.zeros(n_features)  # Initialize weights

    loss = np.zeros(n_samples)
    error_list = np.zeros(n_samples)

    # SGD Iterations
    for t in tqdm.trange(n_samples):
        x = X[t, :]  # Current input vector (AR(1) frame)
        z_t = x @ weights  # Predicted observation

        # Update weights based on gradient
        g_value = g_t(z_t, y[t], beta)  # First derivative (gradient)
        dw = g_value * x
        weights -= lr * dw  # SGD weight update

        # Calculate loss (optional, not used in your initial code)
        loss[t] = ((y[t] - z_t) ** 2)

        # Calculate instantaneous error (for tracking misalignment)
        error_list[t] = instantaneous_error(weights, h_true)

    return weights,loss, error_list

def simplified_Kalman_filter(X, y, beta, h_true, eps, v_0):
    """
    Simplified Kalman Filter matching the provided equations.
    X: Input matrix of AR(1) process frames
    y: Noisy desired output
    beta: Noise variance (from Gaussian noise)
    h_true: True signal for error calculation
    eps: Epsilon noise added to variance
    v_0: Initial variance
    M: Normalization constant from Eq. 46
    """
    n_samples, n_features = X.shape

    # Initialization
    v = np.full(n_features, v_0)  # Variance vector
    mu = np.zeros(n_features)  # State (weight) vector
    eps = np.ones(n_samples) * eps  # Process noise
    M=n_features
    loss = np.zeros(n_samples)
    error_list = np.zeros(n_samples)

    # Kalman Filter Iterations
    for t in tqdm.trange(n_samples):
        x = X[t, :]  # Current input vector (AR(1) frame)

        # Step 1: Update variance (Eq. 43)
        v_bar = v + eps[t]

        # Step 2: Compute omega_t (Eq. 44)
        omega_t = np.dot(x, x) * np.mean(v_bar)

        # Step 3: Predicted output
        z_t = np.dot(x, mu)  # Prediction of observation

        # Calculate gradient and second derivative
        g_value = g_t(z_t, y[t], beta)  # Gradient (first derivative)
        h_value = h_t(beta)  # Second derivative (constant)

        # Step 4: Update weights (Eq. 45)
        update = (v_bar * x) * g_value / (1 + h_value * omega_t)
        mu = mu - update

        # Step 5: Scale variance (Eq. 46)
        v = v_bar * (1 - (omega_t * h_value) / (M * (1 + h_value * omega_t)))

        # Calculate loss
        loss[t] = ((y[t] - z_t) ** 2) / (2 * beta)

        # Calculate instantaneous error
        error_list[t] = instantaneous_error(mu, h_true)

    return mu, loss, error_list