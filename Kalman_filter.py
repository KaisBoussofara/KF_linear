import os
import pathlib

import librosa as rosa
import matplotlib.pyplot as plt
import numpy.random as rnd
import pandas as pd
import plotly.graph_objects as go
import rir_generator as rir
import scipy.signal as sig
import torch


output_dir = "figures"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)


def get_signal(N, amp=1, alpha=0.9):
    """
    Generate an AR(1) process.
    """
    b = [1, 0]
    a = [1, -alpha]
    x = amp * rnd.randn(N)
    y = sig.lfilter(b, a, x)
    return y


# Generate noise with desired SNR
def get_noise(SNR, s, seed=None):
    if seed is not None:
        rng = rnd.default_rng(seed)
    else:
        rng = rnd
    P_signal = np.var(s)
    P_noise = P_signal / 10 ** (SNR / 10)
    noise = np.sqrt(P_noise) * rng.normal(size=s.size)
    return noise, P_noise


# Load the room impulse response (RIR)
def load_filter(L=600, rir_options=None):
    """
    Generate the impulse response (RIR) using rir-generator.
    """
    if rir_options is None:
        rir_options = dict(
            c=340,  # Sound velocity (m/s)
            fs=8e3,  # Sample frequency (samples/s)
            r=[2, 1.5, 1],  # Receiver position(s) [x y z] (m)
            s=[2, 3.5, 2],  # Source position [x y z] (m)
            L=[5, 4, 6],  # Room dimensions [x y z] (m)
            reverberation_time=0.225,  # Reverberation time (s)
        )
    h = rir.generate(nsample=L, **rir_options).ravel()
    return h


# Generate input signal, convolve with impulse response, add noise
def generate_signals(w, L, N, SNR, alpha=0.9, seed=None, return_noise=False):
    """
    Generate the input signal and the noisy desired signal.
    """
    x = get_signal(N, alpha=alpha)
    s = sig.convolve(w, x, mode='full')[:N]  # Convolution with the impulse response h

    e, v_e = get_noise(SNR, s, seed=seed)  # Generate noise
    d = s + e  # Add noise to the convolved signal

    return x, d, v_e  # Return input signal, noisy output, clean output, and noise


def get_frames(x, L):
    N = x.size
    if N < L:
        xx = np.pad(x, (0, L - N), mode='constant')
    else:
        xx = x.copy()

    x_pad = np.pad(xx, (L - 1, 0), mode='constant')
    X = rosa.util.frame(x_pad, frame_length=L, hop_length=1)[::-1, :]

    return X


# Plot AR(1) signal and impulse response
def plot_signals(x, h, N, output_dir):
    fig, ax = plt.subplots(2, 1, figsize=(10, 10))

    # Plot AR(1) signal
    ax[0].plot(x[:N], label='AR(1) Signal')
    ax[0].set_title("AR(1) Signal")
    ax[0].set_xlabel("Samples")
    ax[0].set_ylabel("Amplitude")
    ax[0].grid(True)

    # Plot impulse response
    ax[1].plot(h, label='Impulse Response (h)', color='green')
    ax[1].set_title("Impulse Response (h)")
    ax[1].set_xlabel("Samples")
    ax[1].set_ylabel("Amplitude")
    ax[1].grid(True)

    # # Plot clean output (convolution result)
    # ax[2].plot(s[:N], label='Convolved Signal (s)', color='orange')
    # ax[2].set_title("Convolved Signal (s)")
    # ax[2].set_xlabel("Samples")
    # ax[2].set_ylabel("Amplitude")
    # ax[2].grid(True)
    #
    # # Plot noisy output
    # ax[3].plot(d[:N], label='Noisy Signal (d)', color='red')
    # ax[3].set_title("Noisy Signal (d)")
    # ax[3].set_xlabel("Samples")
    # ax[3].set_ylabel("Amplitude")
    # ax[3].grid(True)

    plt.tight_layout()

    # Save figure to 'figures' directory
    output_file = os.path.join(output_dir, "ar_signal_impulse_response.png")
    plt.savefig(output_file)

    plt.show()

# First derivative g_t and second derivative h_t from the log-likelihood
def g_t(z_t, y_t, beta):
    return (z_t - y_t) / beta


def h_t(beta):
    return 1 / beta


def instantaneous_error(theta_t, h):
    numerator = np.linalg.norm(theta_t - h) **2
    denominator = np.linalg.norm(h) **2

    # e_t = 20 * np.log10(numerator / denominator)
    m_t = (numerator / denominator)

    return m_t

def plot_instantaneous_error(error_list):
    plt.figure(figsize=(10, 5))
    plt.plot(10 * np.log10(error_list), color='orange')
    plt.title("Instantaneous Error over Time")
    plt.xlabel("Sample Index")
    plt.ylabel("Instantaneous Error (dB)")
    plt.grid(True)
    plt.show()

# Kalman filter for System Identification with impulse response and Gaussian noise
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
        # mu,V,loss,error_list=update_t(x,mu, V,beta,h_true,y[t])
        omega_t = x.T @ V @ x
        z_t = x @ mu  # Predicted observation

        # Update mean and covariance based on derivatives
        g_value = g_t(z_t, y[t], beta)  # First derivative
        h_value = h_t(beta)  # Second derivative
        # h_value = 0
        # mu = mu - (V @ x) * g_value / (1 + h_value * omega_t)
        # V = V - (V @ x[:, None] @ x[None, :] @ V) * h_value / (1 + h_value * omega_t)
        denom = 1 + h_value * omega_t  # Pre-compute common term

        # Update mean and covariance
        Vx = V @ x
        mu -= Vx * g_value / denom
        V -= np.outer(Vx, Vx) * h_value / denom

        # Calculate loss
        loss[t] = ((y[t] - z_t) ** 2) / (2 * beta)

        # Calculate instantaneous error
        error_list[t] = instantaneous_error(mu, h_true)

    return mu, V, loss, error_list
# def Vector_Kalman_filter(X, y, beta, h_true, eps, v_0):
#     """
#     Vector KF for AR(1) process with impulse response and Gaussian noise.
#     X: Input matrix of AR(1) process frames
#     y: Noisy desired output
#     beta: Noise variance (from Gaussian noise)
#     h_true: True signal for error calculation
#     eps: epsilon initalization
#     v_0: Initial variance
#     """
#     n_samples, n_features = X.shape    # Initial mean (state estimate)
#     v = np.full(n_features, v_0)  # Initialize variances in vector v
#     eps = np.ones(n_samples) * eps
#     mu = np.zeros(n_features)  # Initialize weights (mean estimate)
#     if len(np.array(eps).shape) == 0:
#         eps = np.ones(n_samples) * eps  # Process noise
#
#     loss = np.zeros(n_samples)
#     error_list = np.zeros(n_samples)
#
#     # Kalman Filter Iterations
#     for t in tqdm.trange(n_samples):
#         x = X[t, :]  # Current input vector (AR(1) frame)
#         v = v + eps[t]
#         omega_t = x @ (v * x) # Update Covariance
#
#         # Compute omega_t (Eq 38)
#         z_t = x @ mu  # Predicted observation
#
#         # Update mean and covariance based on derivatives
#         g_value = g_t(z_t, y[t], beta)  # First derivative
#         h_value = h_t(beta)  # Second derivative
#         # h_value = 0
#         update = (v * x) * g_value / (1 + h_value * omega_t)
#         mu = mu - update
#         v = v * (1 - (v * x ** 2) * h_value / (1 + h_value * omega_t))
#
#         # Calculate loss
#         loss[t] = ((y[t] - z_t) ** 2) / (2 * beta)
#
#         # Calculate instantaneous error
#         error_list[t] = instantaneous_error(mu, h_true)
#
#     return mu, loss, error_list

def Vector_Kalman_filter(X, y, beta, h_true, eps, v_0):
    """
    Vector KF for AR(1) process with impulse response and Gaussian noise.
    X: Input matrix of AR(1) process frames
    y: Noisy desired output
    beta: Noise variance (from Gaussian noise)
    h_true: True signal for error calculation
    eps: epsilon initialization
    v_0: Initial variance
    """
    n_samples, n_features = X.shape
    v = np.full(n_features, v_0)  # Initialize variance vector v with v_0 for each feature
    eps_vec = np.ones(n_features) * eps  # Process noise as a vector for each feature
    mu = np.zeros(n_features)  # Initialize weights (mean estimate)

    loss = np.zeros(n_samples)
    error_list = np.zeros(n_samples)

    for t in tqdm.trange(n_samples):
        x = X[t, :]  # Current input vector

        v = v + eps_vec  # Add process noise to each element of v


        omega_t = np.dot(v, x ** 2)  # Dot product between v and element-wise square of x

        # 3. Predicted observation
        z_t = np.dot(x, mu)

        # 4. Get g_t and h_t for the derivatives
        g_value = g_t(z_t, y[t], beta)  # First derivative of the loss w.r.t z_t
        h_value = h_t(beta)  # Second derivative of the loss

        # 5. Update mean (w_t)
        update = (v * x) * (g_value / (1 + h_value * omega_t))
        mu = mu - update

        # 6. Update variance (v_t)
        v = v - (v * x ** 2) * (h_value / (1 + h_value * omega_t))


        # 7. Calculate loss
        loss[t] = ((y[t] - z_t) ** 2) / (2 * beta)

        # 8. Calculate instantaneous error
        error_list[t] = instantaneous_error(mu, h_true)

    return mu, loss, error_list

# def simplified_Kalman_filter(X, y, beta, h_true, eps, v_0):
#     """
#     Simplified Kalman Filter matching the provided equations.
#     X: Input matrix of AR(1) process frames
#     y: Noisy desired output
#     beta: Noise variance (from Gaussian noise)
#     h_true: True signal for error calculation
#     eps: Epsilon noise added to variance
#     v_0: Initial variance
#     M: Normalization constant from Eq. 46
#     """
#     n_samples, n_features = X.shape
#
#     # Initialization
#     v = np.full(n_features, v_0)  # Variance vector
#     mu = np.zeros(n_features)  # State (weight) vector
#     eps = np.ones(n_samples) * eps  # Process noise
#     M=n_features
#     loss = np.zeros(n_samples)
#     error_list = np.zeros(n_samples)
#
#     # Kalman Filter Iterations
#     for t in tqdm.trange(n_samples):
#         x = X[t, :]  # Current input vector (AR(1) frame)
#
#         # Step 1: Update variance (Eq. 43)
#         v_bar = v + eps[t]
#
#         # Step 2: Compute omega_t (Eq. 44)
#         omega_t = np.dot(x, x) * np.mean(v_bar)
#
#         # Step 3: Predicted output
#         z_t = np.dot(x, mu)  # Prediction of observation
#
#         # Calculate gradient and second derivative
#         g_value = g_t(z_t, y[t], beta)  # Gradient (first derivative)
#         h_value = h_t(beta)  # Second derivative (constant)
#
#         # Step 4: Update weights (Eq. 45)
#         update = (v_bar * x) * g_value / (1 + h_value * omega_t)
#         mu = mu - update
#
#         # Step 5: Scale variance (Eq. 46)
#         v = v_bar * (1 - (omega_t * h_value) / (M * (1 + h_value * omega_t)))
#
#         # Calculate loss
#         loss[t] = ((y[t] - z_t) ** 2) / (2 * beta)
#
#         # Calculate instantaneous error
#         error_list[t] = instantaneous_error(mu, h_true)
#
#     return mu, loss, error_list

def simplified_Kalman_filter(X, y, beta, h_true, eps, v_0):
    """
    Simplified Kalman Filter matching the provided equations.
    X: Input matrix of AR(1) process frames
    y: Noisy desired output
    beta: Noise variance (from Gaussian noise)
    h_true: True signal for error calculation
    eps: Epsilon noise added to variance (scalar)
    v_0: Initial variance
    M: Normalization constant from Eq. 46
    """
    n_samples, n_features = X.shape

    # Initialization
    v = v_0  # Initial variance scalar
    mu = np.zeros(n_features)  # State (weight) vector
    M = n_features  # Normalization constant

    loss = np.zeros(n_samples)
    error_list = np.zeros(n_samples)

    # Kalman Filter Iterations
    for t in tqdm.trange(n_samples):
        x = X[t, :]

        # Step 1: Update variance
        v_bar = v + eps  # Add scalar epsilon to the previous variance

        # Step 2: Compute omega_t
        omega_t = np.dot(x, x) * v_bar

        # Step 3: Predicted output
        z_t = np.dot(x, mu)  # Prediction of observation

        # Calculate gradient and second derivative
        g_value = g_t(z_t, y[t], beta)  # Gradient (first derivative)
        h_value = h_t(beta)  # Second derivative (constant)

        # Step 4: Update weights
        update = v_bar * x * g_value / (1 + h_value * omega_t)
        mu = mu - update

        # Step 5: Scale variance
        v = v_bar * (1 - (omega_t * h_value) / (M * (1 + h_value * omega_t)))

        # Calculate loss
        loss[t] = ((y[t] - z_t) ** 2) / (2 * beta)

        # Calculate instantaneous error
        error_list[t] = instantaneous_error(mu, h_true)

    return mu, loss, error_list

import numpy as np
import tqdm

def fSKF_Kalman_filter(X, y, beta, h_true, v_bar):
    """
    Simplified Fixed-Variance Kalman Filter (fSKF) algorithm.
    X: Input matrix
    y: Noisy desired output
    beta: Noise variance (from Gaussian noise)
    h_true: True signal for error calculation
    v_bar: Fixed variance (constant)
    """
    n_samples, n_features = X.shape

    # Initialization
    mu = np.zeros(n_features)  # State (weight) vector

    loss = np.zeros(n_samples)
    error_list = np.zeros(n_samples)

    # fSKF Kalman Filter Iterations
    for t in tqdm.trange(n_samples):
        x = X[t, :]  # Current input vector

        # Step 1: Predicted output
        z_t = np.dot(x, mu)  # Prediction of observation

        # Calculate gradient and second derivative
        g_value = g_t(z_t, y[t], beta)  # Gradient (first derivative)
        h_value = h_t(beta)  # Second derivative (constant)

        # Calculate omega
        omega = np.dot(x, x) * v_bar

        # Step 2: Update mean
        update = v_bar * x * g_value / (1 + h_value * omega)
        mu = mu - update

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

        loss[t] = ((y[t] - z_t) ** 2)

        # Calculate instantaneous error (for tracking misalignment)
        error_list[t] = instantaneous_error(weights, h_true)

    return weights,loss, error_list

def test_kalman_multiple_realizations(SNR_values, n_realizations, h_true, L, N, alpha):
    all_errors = []

    for SNR in SNR_values:
        print(f"Running tests with SNR = {SNR} db")
        errors_for_snr = []

        for realization in range(n_realizations):
            print(f"  Realization {realization + 1}/{n_realizations}")

            # Generate synthetic signals
            x, d, v_e = generate_signals(h_true, L, N, SNR, alpha=alpha)

            X = get_frames(x, L).T
            mu, V, loss, error_list = kalman_filter(X, d, v_e,h_true,eps=1e-04, v_0=1e-02)
            errors_for_snr.append(error_list)

        # Compute the average instantaneous error over realizations
        avg_error = np.mean(errors_for_snr, axis=0)
        all_errors.append(avg_error)

    return all_errors


def test_kalman_with_different_params(X, y, beta, param_sets):
    results = []

    for params in param_sets:
        eps, v_0 = params
        print(f"Testing Kalman filter with eps={eps} and v_0={v_0}")

        # Run the Kalman filter with the given parameters
        mu, V, loss, error_list = kalman_filter(X, y, beta, eps, v_0)

        # Store the results
        results.append({
            'eps': eps,
            'v_0': v_0,
            'loss': loss,
            'error': error_list
        })

    return results


# Plot the loss for each set of parameters
def plot_loss_for_params(X, y, beta,eps_values,v_0_values):
    fig = go.Figure()

    # Loop through different eps and v_0 values and plot the corresponding Kalman filter loss
    for eps_in in eps_values:
        for v_0 in v_0_values:
            try:
                # Call your Kalman filter testing function (replace with actual function)
                mu, V, loss, error_list = kalman_filter(X, y,beta,h_true,eps_in, v_0)

                # Debugging print statement to verify variable types and values
                print(f"Testing eps={eps_in}, v_0={v_0}, final loss={loss[-1]}")

                # Add a trace to the figure for each (eps, v_0) combination
                fig.add_trace(go.Scatter(
                    y=(loss),
                    mode='lines',
                    name=f'KF Loss (eps={eps_in:.0e}, v_0={v_0:.0e})',
                    hovertemplate=f'eps_in={eps_in:.0e}<br>v_0={v_0:.0e}<br>Loss={loss[-1]:.4f}<extra></extra>'
                ))

            except Exception as e:
                print(f"Error with eps_in={eps_in}, v_0={v_0}")
                print(e)

    # Update the layout of the figure (titles, axes labels, etc.)
    fig.update_layout(
        title='Kalman Filter Loss per Iteration for Different Parameter Combinations',
        xaxis_title='Iteration',
        yaxis_title='Loss',
        legend_title='Parameter Sets'
    )
    # Display the interactive plot
    fig.show()
def Adam_optimzer(X, y,variance,h_true, lr=9e-14, beta1=9e-10,
                                    beta2=0.0009, epsilon=1e-8):
    torch.manual_seed(3407)

    n_samples, n_features = X.shape
    weights = np.zeros(n_features)

    m = np.zeros(n_features)  # First moment vector
    v_hat = np.zeros(n_features)  # Second moment vector
    t = 0  # Initialize timestep
    loss = np.zeros(n_samples)
    error_list = np.zeros(n_samples)
    loss_history = []  # To store the loss values

    for i in range(n_samples):
        i = i % n_samples  # Cycle through the dataset

        x = X.iloc[i, :] if isinstance(X, pd.DataFrame) else X[i, :]  # Use iloc for pandas
        # y_i = y[i]

        # Calculate prediction
        z = np.dot(x, weights)

        # Calculate gradient of the loss function
        gradient = g_t(z, y[i], variance) * x

        # Update biased first moment estimate
        m = beta1 * m + (1 - beta1) * gradient
        # Update biased second raw moment estimate
        v_hat = beta2 * v_hat + (1 - beta2) * (gradient ** 2)

        # Compute bias-corrected first moment estimate
        m_hat = m / (1 - beta1 ** (t + 1))
        # Compute bias-corrected second raw moment estimate
        v_corrected = v_hat / (1 - beta2 ** (t + 1))

        # Update weights
        weights -= lr * m_hat / (np.sqrt(v_corrected) + epsilon)

        # Calculate the loss (assuming binary cross-entropy)
        loss[i] = ((y[i] - z) ** 2) / (2 * variance)

        # Calculate instantaneous error
        error_list[i] = misalignment(weights, h_true)

    return weights, loss, error_list


def test_kalman_multiple_realizations_for_different_sizes(SNR, realization_sizes, h_true, L, N, alpha):
    all_errors = []

    for n_realizations in realization_sizes:
        print(f"Running tests with {n_realizations} realizations and SNR = {SNR} dB")
        errors_for_realization = []

        for realization in range(n_realizations):
            print(f"  Realization {realization + 1}/{n_realizations}")

            # Generate synthetic signals
            x, d, v_e = generate_signals(h_true, L, N, SNR, alpha=alpha)

            X = get_frames(x, L).T
            mu, V, loss, error_list = kalman_filter(X, d, v_e,h_true, eps=1e-04, v_0=1e-02)
            errors_for_realization.append(error_list)

        # Compute the average instantaneous error over realizations
        avg_error = np.mean(errors_for_realization, axis=0)
        all_errors.append(avg_error)

    return all_errors

def plot_mean_error_over_realizations(realization_sizes,       all_errors):
    plt.figure(figsize=(10, 6))

    for i, n_realizations in enumerate(realization_sizes):
        plt.plot(all_errors[i], label=f'{n_realizations} realizations')

    plt.title("Mean Instantaneous Error over Time for Different Number of Realizations")
    plt.xlabel("Sample Index")
    plt.ylabel("Mean Instantaneous Error (dB)")
    plt.grid(True)
    plt.legend()
    plt.show()


def misalignment(mu, h_true):
    return np.linalg.norm(mu - h_true) ** 2 / np.linalg.norm(h_true) ** 2


# Algorithmes à tester avec ajustement des paramètres pour atteindre -20 dB
def adjust_parameters_to_target(SNR, h_true, L, N, alpha, n_realizations,beta, target_misalignment=-20,):
    best_params = {}

    # Fixer les paramètres initiaux à tester pour chaque algorithme
    param_grid_kalman = {'epsilon': [1e-9, 1e-3], 'v_0': [1e-2, 1e-9 ]}
    param_grid_sg = {'mu': np.logspace(-4, 0, 2)}  # Step size grid for SG
    # param_grid_adam = {'lr': np.logspace(-4, 0, 10), 'beta1': [0.9], 'beta2': [0.999]}

    # Kalman Filter (KF)
    for epsilon in param_grid_kalman['epsilon']:
        for v_0 in param_grid_kalman['v_0']:
            avg_misalignment = []
            for realization in range(n_realizations):
                x, d_noisy, eta_t = generate_signals(h_true, L, N, SNR, alpha)
                X = get_frames(x, L).T
                mu, V, loss , misalignment_list = kalman_filter(X, d_noisy, beta, h_true, epsilon,v_0)
                avg_misalignment.append(misalignment_list)
            avg_misalignment = np.mean(avg_misalignment, axis=0)
            if avg_misalignment[-1] <= 10 ** (target_misalignment / 10):
                best_params['KF'] = {'v_0': v_0, 'epsilon': epsilon}
                break

    # Stochastic Gradient (SG)
    for mu in param_grid_sg['mu']:
        avg_misalignment = []
        for realization in range(n_realizations):
            x, d_noisy, eta_t = generate_signals(h_true, L, N, SNR, alpha)
            X = get_frames(x, L).T
            mu_est, misalignment_list = stochastic_gradient(X, d_noisy,beta, h_true)
            avg_misalignment.append(misalignment_list)
        avg_misalignment = np.mean(avg_misalignment, axis=0)
        if avg_misalignment[-1] <= 10 ** (target_misalignment / 10):
            best_params['SG'] = {'mu': mu}
            break

    return best_params


# Exemple d'appel pour ajuster les paramètres


# Comparer les vitesses de convergence
# def plot_convergence(SNR, best_params, h_true, L, N, alpha,beta, n_realizations):
#     algorithms = ['KF', 'SG', 'Adam']
#     misalignments = {}
#
#     for alg in algorithms:
#         if alg == 'KF':
#             epsilon = best_params['KF']['epsilon']
#             v_0 = best_params['KF']['v_0']
#         elif alg == 'SG':
#             mu = best_params['SG']['mu']
#
#         avg_misalignment = []
#         for realization in range(n_realizations):
#             x, d_noisy, eta_t = generate_signals(h_true, L, N, SNR, alpha)
#             X = get_frames(x, L).T
#             if alg == 'KF':
#                 mu_est, V, Loss,  misalignment_list = Vector_Kalman_filter(X, d_noisy,beta,h_true,epsilon, v_0)
#             elif alg == 'SG':
#                 mu_est, V, misalignment_list = stochastic_gradient(X, d_noisy,beta, h_true, mu)
#             avg_misalignment.append(misalignment_list)
#
#         misalignments[alg] = np.mean(avg_misalignment, axis=0)
#
#     plt.figure(figsize=(10, 6))
#     for alg in misalignments:
#         plt.plot(10 * np.log10(misalignments[alg]), label=f'{alg}')
#
#     plt.axhline(-20, color='r', linestyle='--', label='Target Misalignment (-20 dB)')
#     plt.xlabel('Time Steps')
#     plt.ylabel('Misalignment (dB)')
#     plt.title('Convergence Speed Comparison')
#     plt.legend()
#     plt.grid(True)
#     plt.show()


# Afficher la convergence

def save_fig(fig, name, path=None, formats=None, dpi=600, close=False, usetex=True, **kwargs):
    # Set default path if not provided
    if path is None:
        path = 'figures'
    path = pathlib.Path(path)
    path.mkdir(parents=True, exist_ok=True)  # Ensure the directory exists

    # Default formats to save if not specified
    if formats is None:
        formats = ['pdf', 'eps', 'pgf', 'png']

    # Optional LaTeX rendering setup
    if usetex:
        plt.rcParams['text.usetex'] = True

    # Format the figure (if needed) with custom kwargs
    # fig = format_figure(fig, **kwargs)

    # Save the figure in all specified formats
    for fmt in formats:
        save_path = path / f"{name}.{fmt}"
        fig.savefig(save_path, format=fmt, dpi=dpi, transparent=True)
        print(f"Figure saved at {save_path}")

    # Close the figure if specified
    if close:
        plt.close(fig)
def plot_mean_error_over_time(SNR_values, all_errors):
    plt.figure(figsize=(10, 6))

    for i, SNR in enumerate(SNR_values):
        plt.plot(all_errors[i], label=f'N = {SNR_values} dB')

    plt.title("Mean Instantaneous Error over Time for Different SNRs")
    plt.xlabel("Sample Index")
    plt.ylabel("Mean Instantaneous Error (dB)")
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_all_params(SNR, param_grids, h_true, L, N, alpha, n_realizations,beta):
    misalignment_list = []
    misalignments = {}
    avg_misalignment=[]

    # Tester tous les paramètres de chaque algorithme
    for alg, param_grid in param_grids.items():
        misalignments[alg] = []

        for params in param_grid:
            avg_misalignment = []
            for realization in range(n_realizations):
                # Générer des signaux et bruit avec Laplace
                x, d_noisy, eta_t = generate_signals(h_true, L, N, SNR, alpha)
                X = get_frames(x, L).T

                if alg == 'KF':
                    v_0 = params['v_0']
                    epsilon = params['epsilon']
                    # mu_est,loss, V,  misalignment_list = kalman_filter(X, d_noisy,beta, h_true, epsilon, v_0)
                    # mu_est, loss, misalignment_list = simplified_Kalman_filter(X, d_noisy,beta, h_true, epsilon, v_0)
                if alg == 'SKF':
                    v_0 = params['v_0']
                    epsilon = params['epsilon']
                    # mu_est,loss, V,  misalignment_list = kalman_filter(X, d_noisy,beta, h_true, epsilon, v_0)
                    # mu_est, loss, misalignment_list = simplified_Kalman_filter(X, d_noisy,beta, h_true, epsilon, v_0)
                elif alg == 'SGD':
                    mu = params['mu']
                    mu_est,loss, misalignment_list = stochastic_gradient(X, d_noisy,beta,h_true,mu)

                avg_misalignment.append(misalignment_list)

            # Moyenne sur les réalisations
            avg_misalignment = np.mean(avg_misalignment, axis=0)
            misalignments[alg].append((params, avg_misalignment))

    # Tracer les courbes de misalignment pour tous les paramètres de chaque algorithme
    plt.figure(figsize=(10, 6))

    for alg, results in misalignments.items():
        for params, misalignment in results:
            label = f"{alg}: {params}"
            plt.plot(10 * np.log10(misalignment), label=label, alpha=0.7)

    plt.axhline(-15, color='r', linestyle='-', label='Target Misalignment (-15 dB)')
    plt.xlim(0, 100000)
    plt.xlabel('Time Steps')
    plt.ylabel('Misalignment (dB)')
    plt.title('Misalignment for Different Algorithm Parameters')
    plt.legend(fontsize='small')
    plt.grid(True)
    fig = plt.gcf()  # Get the current figure
    save_fig(fig, 'SGD_best', path=output_dir, formats=['pdf', 'png'], dpi=600)

    plt.show()
def set_size(width, fraction=1):
    """Set figure dimensions to avoid scaling in LaTeX.

    Parameters
    ----------
    width: float
            Document textwidth or columnwidth in pts
    fraction: float, optional
            Fraction of the width which you wish the figure to occupy

    Returns
    -------
    fig_dim: tuple
            Dimensions of figure in inches
    """
    # Width of figure (in pts)
    fig_width_pt = width * fraction

    # Convert from pt to inches
    inches_per_pt = 1 / 72.27

    # Golden ratio to set aesthetic figure height
    # https://disq.us/p/2940ij3
    golden_ratio = (5**.5 - 1) / 2

    # Figure width in inches
    fig_width_in = fig_width_pt * inches_per_pt
    # Figure height in inches
    fig_height_in = fig_width_in * golden_ratio

    fig_dim = (fig_width_in, fig_height_in)

    return fig_dim
def grid_search_params(SNR, param_grids, h_true, L, N, alpha, n_realizations,beta):
    misalignment_list = []
    misalignments = {}
    avg_misalignment=[]

    # Tester tous les paramètres de chaque algorithme
    for alg, param_grid in param_grids.items():
        misalignments[alg] = []

        for params in param_grid:
            avg_misalignment = []
            for realization in range(n_realizations):
                # Générer des signaux et bruit avec Laplace
                x, d_noisy, eta_t = generate_signals(h_true, L, N, SNR, alpha)
                X = get_frames(x, L).T

                if alg == 'KF':
                    v_0 = params['v_0']
                    epsilon = params['epsilon']
                    # mu_est,loss, V,  misalignment_list = kalman_filter(X, d_noisy,beta, h_true, epsilon, v_0)
                    # mu_est, loss, misalignment_list = simplified_Kalman_filter(X, d_noisy,beta, h_true, epsilon, v_0)
                if alg == 'SKF':
                    v_0 = params['v_0']
                    epsilon = params['epsilon']
                    # mu_est,loss, V,  misalignment_list = kalman_filter(X, d_noisy,beta, h_true, epsilon, v_0)
                    mu_est, loss, misalignment_list = simplified_Kalman_filter(X, d_noisy,beta, h_true, epsilon, v_0)
                if alg == 'fKF' :
                    v_bar = params['v_bar']
                    # mu, loss, misalignment_list = fSKF_Kalman_filter(X, d, v_e, h_true, v_bar)
                elif alg == 'SGD':
                    mu = params['mu']
                    # mu_est,loss, misalignment_list = stochastic_gradient(X, d_noisy,beta,h_true,mu)

                avg_misalignment.append(misalignment_list)

            # Moyenne sur les réalisations
            avg_misalignment = np.mean(avg_misalignment, axis=0)
            misalignments[alg].append((params, avg_misalignment))

    # Tracer les courbes de misalignment pour tous les paramètres de chaque algorithme
    # plt.figure(figsize=(6, 4))
    plt.figure(figsize=(14,8))
    # plt.figure(figsize=(12,8))

    for alg, results in misalignments.items():
        for params, misalignment in results:
            label = f"{alg}: {params}"
            plt.plot(10 * np.log10(misalignment), label=label, alpha=0.7)

    plt.axhline(-15, color='r', linestyle='-', label='Erreur instantanée cible (-15 dB)')
    # plt.xlim(0, 100000)
    plt.xlabel("Indice d'échantillon",fontsize='xx-large')
    plt.ylabel('Erreur instantanée (dB)',fontsize='xx-large')
    plt.title("Erreur instantanée pour différents paramètres d'algorithmes",fontsize='xx-large')
    plt.legend(fontsize='xx-large')
    plt.grid(True)
    fig = plt.gcf()  # Get the current figure
    save_fig(fig, 'SKF_diff_params2', path=output_dir, formats=['pdf'], dpi=600,bbox_inches='tight')

    plt.show()
def test_kalman_multiple_realizations(snr_values, n_realizations, h_true, L, N, alpha):
    all_errors = []

    for SNR in snr_values:
        print(f"Running tests with SNR = {SNR} dB")
        errors_for_snr = []

        for realization in range(n_realizations):
            print(f"  Realization {realization + 1}/{n_realizations}")

            # Generate synthetic signals
            x, d, v_e = generate_signals(h_true, L, N, SNR, alpha=alpha)

            X = get_frames(x, L).T
            mu, V, loss, error_list = kalman_filter(X, d, v_e,h_true,eps=0.29e-10, v_0=1e-6)
            errors_for_snr.append(error_list)

        # Compute the average instantaneous error over realizations
        avg_error = np.mean(errors_for_snr, axis=0)
        all_errors.append(avg_error)

    return all_errors

def test_SKF_multiple_realizations(snr_values, n_realizations, h_true, L, N, alpha):
    all_errors = []

    for SNR in snr_values:
        print(f"Running tests with SNR = {SNR} dB")
        errors_for_snr = []

        for realization in range(n_realizations):
            print(f"  Realization {realization + 1}/{n_realizations}")

            # Generate synthetic signals
            x, d, v_e = generate_signals(h_true, L, N, SNR, alpha=alpha)

            X = get_frames(x, L).T
            mu, loss, error_list = simplified_Kalman_filter(X, d,v_e,h_true,eps=2.4e-10, v_0=8e-6)
            # mu, loss, error_list = fSKF_Kalman_filter(X, d,v_e,h_true,v_bar=0.4e-6)
            errors_for_snr.append(error_list)

        # Compute the average instantaneous error over realizations
        avg_error = np.mean(errors_for_snr, axis=0)
        all_errors.append(avg_error)

    return all_errors

def test_fKF_multiple_realizations(snr_values, n_realizations, h_true, L, N, alpha):
    all_errors = []

    for SNR in snr_values:
        print(f"Running tests with SNR = {SNR} dB")
        errors_for_snr = []

        for realization in range(n_realizations):
            print(f"  Realization {realization + 1}/{n_realizations}")

            # Generate synthetic signals
            x, d, v_e = generate_signals(h_true, L, N, SNR, alpha=alpha)

            X = get_frames(x, L).T
            # mu, loss, error_list = simplified_Kalman_filter(X, d,v_e,h_true,eps=2.4e-10, v_0=1e-6)
            mu, loss, error_list = fSKF_Kalman_filter(X, d,v_e,h_true,v_bar=0.35e-6)
            errors_for_snr.append(error_list)

        # Compute the average instantaneous error over realizations
        avg_error = np.mean(errors_for_snr, axis=0)
        all_errors.append(avg_error)

    return all_errors
def test_SGD_multiple_realizations(snr_values, n_realizations, h_true, L, N, alpha):
    all_errors = []

    for SNR in snr_values:
        print(f"Running tests with SNR = {SNR} dB")
        errors_for_snr = []

        for realization in range(n_realizations):
            print(f"  Realization {realization + 1}/{n_realizations}")

            # Generate synthetic signals
            x, d, v_e = generate_signals(h_true, L, N, SNR, alpha=alpha)

            X = get_frames(x, L).T
            mu, loss, error_list = stochastic_gradient(X, d, v_e,h_true,lr=2.48e-7)
            errors_for_snr.append(error_list)

        # Compute the average instantaneous error over realizations
        avg_error = np.mean(errors_for_snr, axis=0)
        all_errors.append(avg_error)

    return all_errors


def plot_mean_errorKF_over_time(snr_values, SKF_errors,fSKF_errors,SGD_errors):
    plt.figure(figsize=(10, 6))
    # Plot errors for Kalman Filter
    for i, SNR in enumerate(snr_values):
        plt.plot(10 * np.log10(SKF_errors[i]), label=f'SKF', linestyle='-', color='b', marker='o', markersize='7',
                 markevery=(0.2, 0.4))
    # # Plot errors for SGD
    for i, SNR in enumerate(snr_values):
        plt.plot(10 * np.log10(fSKF_errors[i]), label=f'fSKF', linestyle='-', color='darkred', marker='*',
                 markersize='7',
                 markevery=(0.2,0.9))
    for i, SNR in enumerate(snr_values):
        # Plot SGD errors for the specific SNR value
        plt.plot(10 * np.log10(SGD_errors[i]), label=f'SGD ', linestyle='-', color='teal')

    # Title and labels
    plt.title(f"Erreur instantanée moyenne pour le rapport signal/bruit (SNR) = {SNR} dB", fontsize='xx-large')
    plt.xlabel("Indice d'échantillon", fontsize='xx-large')
    plt.ylabel(r"Erreur instantanée : $\bar{m}_t$ [dB]", fontsize='xx-large')

    # Grid, legend, and layout
    plt.grid(True)
    plt.legend(loc='best', fontsize='xx-large')
    plt.tight_layout()
    # fig = plt.gcf()  # Get the current figure
    # save_fig(fig, 'Convergence', path=output_dir, formats=['pdf'], dpi=600, bbox_inches='tight')
    # Show the plot for the current SNR
    plt.show()






def plot_mean_error_over_time(snr_values,KF_errors,vKF_errors, SGD_errors,fSKF_errors):
    # Create a separate figure for each SNR value
    for i, SNR in enumerate(snr_values):
        plt.figure(figsize=(10,6))

        # Plot Kalman Filter errors for the specific SNR value
        plt.plot(10 * np.log10(KF_errors[i]), label=f'KF', linestyle='-',color = 'b')

        plt.plot(10 * np.log10(vKF_errors[i]), label=f'SKF', linestyle='-',color='#95B46A')

        plt.plot(10 * np.log10(fSKF_errors[i]), label=f'fSKF', linestyle='-',color='#FCD581',marker='*',markersize='10',markevery=(0.2,0.4))


        # Plot SGD errors for the specific SNR value
        plt.plot(10 * np.log10(SGD_errors[i]), label=f'SGD ', linestyle='-', color = '#FF1053',marker='o',markersize='8',markevery = (0.3
                                                                                                                            ,0.6))

        # Title and labels
        # plt.title(f"Erreur instantanée moyenne pour le rapport signal/bruit (SNR) = {SNR} dB", fontsize='xx-large')
        plt.xlabel("Indice d'échantillon", fontsize='xx-large')
        plt.ylabel(r"Erreur instantanée : $\bar{m}_t$ [dB]", fontsize='xx-large')

        # Grid, legend, and layout
        plt.grid(True)
        plt.legend(loc='best', fontsize='22')
        plt.tight_layout()
        fig = plt.gcf()  # Get the current figure
        save_fig(fig, 'Convergence1', path=output_dir, formats=['pdf'], dpi=600,bbox_inches='tight')
        # Show the plot for the current SNR
        plt.show()

def test_fSKF_multiple_realizations(snr_values, n_realizations, h_true, L, N, alpha, v_bar_values):
    all_errors_per_v_bar = {}

    for v_bar in v_bar_values:
        print(f"Testing with v_bar = {v_bar}")
        all_errors = []

        for SNR in snr_values:
            print(f"  Running tests with SNR = {SNR} dB")
            errors_for_snr = []

            for realization in range(n_realizations):
                print(f"    Realization {realization + 1}/{n_realizations}")

                # Generate synthetic signals
                x, d, v_e = generate_signals(h_true, L, N, SNR, alpha=alpha)

                X = get_frames(x, L).T

                # Use the fSKF Kalman filter with the current v_bar
                mu, loss, error_list = fSKF_Kalman_filter(X, d, v_e, h_true, v_bar)
                errors_for_snr.append(error_list)

            # Compute the average instantaneous error over realizations for the current SNR
            avg_error = np.mean(errors_for_snr, axis=0)
            all_errors.append(avg_error)

        # Store the errors for each v_bar value
        all_errors_per_v_bar[v_bar] = all_errors

    return all_errors_per_v_bar


def plot_mean_errorKF_over_time_v_bar(snr_values, errors_dict):
    plt.figure(figsize=(14, 8))

    # Plot errors for each v_bar value in dB
    for v_bar, errors in errors_dict.items():
        # Calculate the mean error across SNR values and convert to dB
        avg_errors_across_snr = np.mean(errors, axis=0)
        avg_errors_db = 10 * np.log10(avg_errors_across_snr)

        # Plot each v_bar's error in dB
        plt.plot(avg_errors_db, label=f'fSKF - v_bar = {v_bar:.1e}', linestyle='-')
    plt.axhline(-15, color='r', linestyle='-', label='Erreur instantanée cible (-15 dB)')
    # plt.xlim(0, 100000)
    plt.xlabel("Indice d'échantillon",fontsize='xx-large')
    plt.ylabel('Erreur instantanée (dB)',fontsize='xx-large')
    plt.title("Erreur instantanée pour différents paramètres d'algorithmes",fontsize='xx-large')
    plt.legend(fontsize='xx-large')
    plt.grid(True)
    fig = plt.gcf()  # Get the current figure
    save_fig(fig, 'fKF_diff_params', path=output_dir, formats=['pdf'], dpi=600,bbox_inches='tight')

    plt.show()
def plot_best_params(SNR, param_grids, h_true, L, N, alpha, n_realizations,beta):
    misalignment_list = []
    misalignments = {}
    avg_misalignment=[]

    # Tester tous les paramètres de chaque algorithme
    for alg, param_grid in param_grids.items():
        misalignments[alg] = []

        for params in param_grid:
            avg_misalignment = []
            for realization in range(n_realizations):
                # Générer des signaux et bruit
                x, d_noisy, eta_t = generate_signals(h_true, L, N, SNR, alpha)
                X = get_frames(x, L).T

                if alg == 'KF':
                    v_0 = params['v_0']
                    epsilon = params['epsilon']
                    # mu_est,loss, V,  misalignment_list = kalman_filter(X, d_noisy,beta, h_true, 0.29e-10, 1e-6)
                    # mu_est, loss, misalignment_list = simplified_Kalman_filter(X, d_noisy,beta, h_true, epsilon, v_0)
                if alg == 'SKF':
                    v_0 = params['v_0']
                    epsilon = params['epsilon']
                    # mu_est,loss, V,  misalignment_list = kalman_filter(X, d_noisy,beta, h_true, epsilon, v_0)
                    mu_est, loss, misalignment_list = simplified_Kalman_filter(X, d_noisy,beta, h_true, 2.4e-10, 1e-6)
                elif alg == 'SG':
                    mu = params['mu']
                    mu_est,loss, misalignment_list = stochastic_gradient(X, d_noisy,beta,h_true,2.5e-7)

                avg_misalignment.append(misalignment_list)

            # Moyenne sur les réalisations
            avg_misalignment = np.mean(avg_misalignment, axis=0)
            misalignments[alg].append((params, avg_misalignment))

    # Tracer les courbes de misalignment pour tous les paramètres de chaque algorithme
    plt.figure(figsize=(12, 8))

    for alg, results in misalignments.items():
        for params, misalignment in results:
            label = f"{alg}: {params}"
            plt.plot((misalignment), label=label, alpha=0.7)

    plt.axhline(-15, color='r', linestyle='-', label='Target Misalignment (-15 dB)')
    plt.xlabel('Time Steps')
    plt.ylabel('Misalignment (dB)')
    plt.title('Misalignment for Different Algorithm Parameters')
    plt.legend(fontsize='small')
    plt.grid(True)
    plt.show()

# Main experiment
SNR = 5  # Fixer le SNR à 5 dB
n_realizations = 1 # Nombre de réalisations pour moyennage
L = 600  # Impulse response length
N = 100000  # Number of samples in AR(1) signal
# SNR = 20  # Signal-to-noise ratio in dB
alpha = 0.92  # AR(1) process coefficient
sample_sizes = [600, 1000, 2000, 3000]  # Different numbers of samples N
SNR_values = [5]# Different SNR levels in dB
realization_sizes = [10, 20, 30]  # Different numbers of realizations
# Load the impulse response
rir_options = dict(
    c=340,  # Sound velocity (m/s)
    fs=8e3,  # Sample frequency (samples/s)
    r=[2, 1.5, 1],  # Receiver position(s) [x y z] (m)
    s=[2, 3.5, 2],  # Source position [x y z] (m)
    L=[5, 4, 6],  # Room dimensions [x y z] (m)
    reverberation_time=0.225,  # Reverberation time (s)
)
v_bar_values = [0.4e-6, 1e-6, 0.24e-6, 5e-6]
# Exemple de grilles de paramètres pour chaque algorithme
param_grids = {
    'SKF': [{'v_0': v0, 'epsilon': eps} for v0 in [ 0.000008] for eps in [1e-9,5e-10,2.4e-10,1e-10]],
    # 'SKF': [{'v_0': v0, 'epsilon': eps} for v0 in [0.000008] for eps in [2.4e-10]],

    # 'KF': [{'v_0': v0, 'epsilon': eps} for v0 in [ 0.000001] for eps in [1e-11,0.29e-10,0.5e-10,1e-10]],
    # 'KF': [{'v_0': v0, 'epsilon': eps} for v0 in [0.000001] for eps in [0.29e-10]],
    # 'SGD': [{'mu': mu} for mu in [1.7e-7,2.5e-7,5e-7,4e-7]],  # Step size grid
    # 'SGD': [{'mu': mu} for mu in [2.5e-7]],  # Step size grid
    # 'fKF': [{'v_bar': v_bar} for v_bar in [0.4e-6,1e-6,0.1e-6,5e-6]],  # Step size grid

    # 'fKF': [{'v_bar': v_bar} for v_bar in [0.4e-6],
    # 'Adam': [{'lr': lr, 'beta1': 0.9, 'beta2': 0.999} for lr in np.logspace(-4, 0, 10)]
}


h_true = load_filter(L, rir_options)  # True impulse response

# Generate AR(1) signal and noisy output
x, d, v_e = generate_signals(h_true, L, N, SNR, alpha=alpha)

X = get_frames(x, L).T

# # Apply the Kalman filter
mu, V, loss, error = kalman_filter(X, d, v_e, eps=0.001, v_0=0.01)

# plot_signals(x,h_true,N,"figures")
# grid_search_params(SNR, param_grids, h_true, L=600, N=100000, alpha=0.9, n_realizations=1,beta=v_e)

# mu, loss, error_list = stochastic_gradient(X, d, v_e, h_true, lr=2.5e-8)


KF_errors = test_kalman_multiple_realizations(SNR_values,n_realizations,h_true,L,100000,alpha)
SKF_errors = test_SKF_multiple_realizations(SNR_values,n_realizations,h_true,L,N,alpha)
SGD_errors = test_SGD_multiple_realizations(SNR_values,n_realizations,h_true,L,N,alpha)
fSKF_errors = test_fKF_multiple_realizations(SNR_values,n_realizations,h_true,L,N,alpha)

plot_mean_error_over_time(SNR_values,KF_errors,SKF_errors,SGD_errors,fSKF_errors)
# plot_mean_errorKF_over_time(SNR_values,SKF_errors,fSKF_errors,SGD_errors)
#
# VKF_errors= test_SkF_multiple_realizations(SNR_values,n_realizations,h_true,L,N,alpha)
# plot_mean_errorKF_over_time(SNR_values,SKF_errors)
# plot_all_params(SNR, param_grids, h_true, =600, N=100000, alpha=0.9, n_realizations=2,beta=v_e)
# errors = test_fSKF_multiple_realizations(SNR_values, 1, h_true, L, N, alpha, v_bar_values)
#
# # Plot the results
# plot_mean_errorKF_over_time_v_bar(SNR_values,errors)