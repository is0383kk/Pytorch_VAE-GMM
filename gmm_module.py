"""
Gaussian Mixture Model (GMM) module for the VAE-GMM mutual learning system.

This module provides GMM implementation with Gibbs sampling for clustering
VAE latent variables and estimating parameters for the VAE prior distribution.
"""

from dataclasses import dataclass
from typing import Tuple, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import dirichlet, wishart

from tool import calc_acc


@dataclass
class GMMConfig:
    """Configuration class for GMM hyperparameters."""

    # Prior hyperparameters
    beta: float = 1.0  # Precision parameter for mean prior
    nu_factor: float = 1.0  # Degrees of freedom factor (nu = dim * nu_factor)
    w_scale: float = 0.55  # Scale factor for precision matrix prior
    alpha: float = 0.3  # Dirichlet concentration parameter

    # Training parameters
    log_interval: int = 20  # Logging interval during training

    # Numerical stability
    eps: float = 1e-7  # Small epsilon for numerical stability


def initialize_gmm_parameters(
    num_data: int,
    data_dim: int,
    num_clusters: int,
    config: GMMConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Initialize GMM parameters by sampling from priors.

    Args:
        num_data: Number of data points
        data_dim: Dimensionality of data
        num_clusters: Number of clusters (K)
        config: GMM configuration

    Returns:
        Tuple of (mu, lambda, pi, prior_parameters)
    """
    # Prior parameters
    m_d = np.zeros(data_dim)  # Prior mean
    w_dd = np.identity(data_dim) * config.w_scale  # Prior precision matrix scale
    nu = int(data_dim * config.nu_factor)  # Degrees of freedom
    alpha_k = np.full(num_clusters, config.alpha)  # Dirichlet parameters

    # Initialize cluster parameters by sampling from priors
    mu_kd = np.empty((num_clusters, data_dim))
    lambda_kdd = np.empty((num_clusters, data_dim, data_dim))

    for k in range(num_clusters):
        # Sample precision matrix from Wishart distribution
        lambda_kdd[k] = wishart.rvs(df=nu, scale=w_dd, size=1)

        # Sample mean from Normal-Wishart prior
        cov = np.linalg.inv(config.beta * lambda_kdd[k])
        mu_kd[k] = np.random.multivariate_normal(mean=m_d, cov=cov).flatten()

    # Sample mixing coefficients from Dirichlet distribution
    pi_k = dirichlet.rvs(alpha=alpha_k, size=1).flatten()

    # Store prior parameters for later use
    prior_params = {
        'm_d': m_d,
        'w_dd': w_dd,
        'nu': nu,
        'alpha_k': alpha_k
    }

    return mu_kd, lambda_kdd, pi_k, prior_params


def compute_responsibilities(
    x_d: np.ndarray,
    mu_kd: np.ndarray,
    lambda_kdd: np.ndarray,
    pi_k: np.ndarray,
    config: GMMConfig
) -> np.ndarray:
    """
    Compute responsibilities (posterior probabilities) for each data point.

    Args:
        x_d: Data points [num_data, data_dim]
        mu_kd: Cluster means [num_clusters, data_dim]
        lambda_kdd: Cluster precision matrices [num_clusters, data_dim, data_dim]
        pi_k: Mixing coefficients [num_clusters]
        config: GMM configuration

    Returns:
        Responsibilities [num_data, num_clusters]
    """
    num_data, num_clusters = len(x_d), len(mu_kd)
    eta_dk = np.zeros((num_data, num_clusters))

    for k in range(num_clusters):
        # Compute quadratic form for each data point
        diff = x_d - mu_kd[k]  # [num_data, data_dim]
        quadratic_form = np.sum(diff @ lambda_kdd[k] * diff, axis=1)

        # Log probability components
        log_prob = -0.5 * quadratic_form
        log_prob += 0.5 * np.log(np.linalg.det(lambda_kdd[k]) + config.eps)
        log_prob += np.log(pi_k[k] + config.eps)

        eta_dk[:, k] = np.exp(log_prob)

    # Normalize to get responsibilities
    eta_dk /= np.sum(eta_dk, axis=1, keepdims=True)
    return eta_dk


def sample_cluster_assignments(eta_dk: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """
    Sample cluster assignments from responsibilities.

    Args:
        eta_dk: Responsibilities [num_data, num_clusters]

    Returns:
        Tuple of (assignment_matrix, predicted_labels)
    """
    num_data, num_clusters = eta_dk.shape
    z_dk = np.zeros((num_data, num_clusters))
    pred_labels = []

    for d in range(num_data):
        # Sample from multinomial distribution
        assignment = np.random.multinomial(n=1, pvals=eta_dk[d], size=1).flatten()
        z_dk[d] = assignment
        pred_labels.append(np.argmax(assignment))

    return z_dk, pred_labels


def update_gmm_parameters(
    x_d: np.ndarray,
    z_dk: np.ndarray,
    prior_params: dict,
    config: GMMConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Update GMM parameters using Gibbs sampling.

    Args:
        x_d: Data points [num_data, data_dim]
        z_dk: Cluster assignments [num_data, num_clusters]
        prior_params: Dictionary containing prior parameters
        config: GMM configuration

    Returns:
        Tuple of (updated_mu, updated_lambda, updated_pi)
    """
    num_data, data_dim = x_d.shape
    num_clusters = z_dk.shape[1]

    # Extract prior parameters
    m_d = prior_params['m_d']
    w_dd = prior_params['w_dd']
    nu = prior_params['nu']
    alpha_k = prior_params['alpha_k']

    # Initialize parameter arrays
    mu_kd = np.empty((num_clusters, data_dim))
    lambda_kdd = np.empty((num_clusters, data_dim, data_dim))

    for k in range(num_clusters):
        # Posterior parameters for Normal-Wishart
        cluster_size = np.sum(z_dk[:, k])
        beta_hat = cluster_size + config.beta

        # Posterior mean
        weighted_sum = np.sum(z_dk[:, k][:, np.newaxis] * x_d, axis=0)
        m_hat = (weighted_sum + config.beta * m_d) / beta_hat

        # Posterior scale matrix for Wishart
        centered_data = x_d - m_hat  # [num_data, data_dim]
        weighted_scatter = (z_dk[:, k][:, np.newaxis, np.newaxis] *
                          centered_data[:, :, np.newaxis] @
                          centered_data[:, np.newaxis, :]).sum(axis=0)

        prior_term = config.beta * np.outer(m_d - m_hat, m_d - m_hat)
        w_hat = np.linalg.inv(np.linalg.inv(w_dd) + weighted_scatter + prior_term)

        nu_hat = cluster_size + nu

        # Sample precision matrix from Wishart
        lambda_kdd[k] = wishart.rvs(df=nu_hat, scale=w_hat, size=1)

        # Sample mean from multivariate normal
        cov = np.linalg.inv(beta_hat * lambda_kdd[k])
        mu_kd[k] = np.random.multivariate_normal(mean=m_hat, cov=cov).flatten()

    # Update mixing coefficients
    alpha_hat = np.sum(z_dk, axis=0) + alpha_k
    pi_k = dirichlet.rvs(alpha=alpha_hat, size=1).flatten()

    return mu_kd, lambda_kdd, pi_k


def compute_data_parameters(
    mu_kd: np.ndarray,
    lambda_kdd: np.ndarray,
    pred_labels: List[int]
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute mean and variance for each data point based on cluster assignments.

    Args:
        mu_kd: Cluster means [num_clusters, data_dim]
        lambda_kdd: Cluster precision matrices [num_clusters, data_dim, data_dim]
        pred_labels: Predicted cluster labels for each data point

    Returns:
        Tuple of (data_means, data_variances)
    """
    num_data = len(pred_labels)
    data_dim = mu_kd.shape[1]

    mu_d = np.zeros((num_data, data_dim))
    var_d = np.zeros((num_data, data_dim))

    for d in range(num_data):
        cluster_idx = pred_labels[d]
        mu_d[d] = mu_kd[cluster_idx]
        # Extract diagonal of inverse precision matrix (variances)
        var_d[d] = np.diag(np.linalg.inv(lambda_kdd[cluster_idx]))

    return mu_d, var_d


def save_gmm_parameters(
    mu_kd: np.ndarray,
    lambda_kdd: np.ndarray,
    pi_k: np.ndarray,
    iteration: int,
    model_dir: str
) -> None:
    """Save GMM parameters to files."""
    np.save(f"{model_dir}/npy/mu_{iteration}.npy", mu_kd)
    np.save(f"{model_dir}/npy/lambda_{iteration}.npy", lambda_kdd)
    np.save(f"{model_dir}/npy/pi_{iteration}.npy", pi_k)


def plot_accuracy_curve(
    accuracy_history: np.ndarray,
    iteration: int,
    num_clusters: int,
    model_dir: str
) -> None:
    """
    Plot and save accuracy curve during GMM training.

    Args:
        accuracy_history: Accuracy values over epochs
        iteration: Current iteration number
        num_clusters: Number of clusters
        model_dir: Directory to save plot
    """
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(accuracy_history)), accuracy_history,
             marker='o', markersize=3, linewidth=2, color='blue')
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Clustering Accuracy", fontsize=12)
    plt.title(f"GMM Training Progress - Iteration {iteration} (K={num_clusters})",
              fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)

    # Add max accuracy annotation
    max_acc = np.max(accuracy_history)
    max_epoch = np.argmax(accuracy_history)
    plt.annotate(f'Max: {max_acc:.3f}',
                xy=(max_epoch, max_acc),
                xytext=(max_epoch + len(accuracy_history) * 0.1, max_acc + 0.05),
                arrowprops=dict(arrowstyle='->', color='red', alpha=0.7),
                fontsize=10, color='red')

    plt.tight_layout()
    plt.savefig(f"{model_dir}/graph/acc_{iteration}.png", dpi=150, bbox_inches='tight')
    plt.close()


def train(
    iteration: int,
    x_d: np.ndarray,
    label: np.ndarray,
    K: int,
    epoch: int = 100,
    model_dir: str = "vae_gmm"
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """
    Train GMM using Gibbs sampling for clustering VAE latent variables.

    Args:
        iteration: Current mutual learning iteration
        x_d: Latent variables from VAE [num_data, latent_dim]
        label: Ground truth labels for accuracy calculation
        K: Number of clusters
        epoch: Number of training epochs
        model_dir: Directory to save results

    Returns:
        Tuple of (data_means, data_variances, max_accuracy)
    """
    print(f"GMM Training Start - Iteration {iteration}")

    # Data dimensions
    num_data, data_dim = x_d.shape
    config = GMMConfig()

    # Initialize parameters
    mu_kd, lambda_kdd, pi_k, prior_params = initialize_gmm_parameters(
        num_data, data_dim, K, config
    )

    # Training loop
    accuracy_history = np.zeros(epoch)
    max_accuracy = 0.0
    pred_labels = []

    for epoch_idx in range(epoch):
        # E-step: Compute responsibilities
        eta_dk = compute_responsibilities(x_d, mu_kd, lambda_kdd, pi_k, config)

        # Sample cluster assignments
        z_dk, pred_labels = sample_cluster_assignments(eta_dk)

        # M-step: Update parameters using Gibbs sampling
        mu_kd, lambda_kdd, pi_k = update_gmm_parameters(
            x_d, z_dk, prior_params, config
        )

        # Calculate and store accuracy
        accuracy = calc_acc(pred_labels, label)[0]
        accuracy_history[epoch_idx] = np.round(accuracy, 3)
        max_accuracy = max(max_accuracy, accuracy_history[epoch_idx])

        # Log progress
        if (epoch_idx == 0 or (epoch_idx + 1) % config.log_interval == 0 or
            epoch_idx == epoch - 1):
            print(f"====> Epoch: {epoch_idx + 1}/{epoch}, "
                  f"Accuracy: {accuracy_history[epoch_idx]:.3f}, "
                  f"Max Accuracy: {max_accuracy:.3f}")

    # Compute final data parameters
    mu_d, var_d = compute_data_parameters(mu_kd, lambda_kdd, pred_labels)

    # Save results
    save_gmm_parameters(mu_kd, lambda_kdd, pi_k, iteration, model_dir)
    plot_accuracy_curve(accuracy_history, iteration, K, model_dir)

    print(f"GMM training completed. Final accuracy: {accuracy_history[-1]:.3f}")

    return torch.from_numpy(mu_d), torch.from_numpy(var_d), max_accuracy
