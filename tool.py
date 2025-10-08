"""
Visualization and utility tools for the VAE-GMM mutual learning system.

This module provides comprehensive visualization capabilities, sampling functions,
parameter loading utilities, and accuracy calculation for evaluating the performance
of the VAE-GMM mutual learning system.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import multivariate_normal
from sklearn.manifold import TSNE


@dataclass
class VisualizationConfig:
    """Configuration class for visualization parameters."""

    # Figure dimensions
    figure_size_2d: Tuple[int, int] = (12, 9)
    figure_size_latent: Tuple[int, int] = (10, 10)

    # Grid resolution for contour plots
    grid_resolution: int = 900

    # Visualization parameters
    marker_size: int = 100
    scatter_size: int = 100
    alpha: float = 0.5
    font_size_title: int = 20
    font_size_labels: int = 17

    # Colors for different clusters/classes
    colors: List[str] = None

    # Dimensionality reduction
    use_tsne: bool = True  # If False, could use PCA
    tsne_perplexity: float = 30.0
    random_state: int = 0

    # File format
    dpi: int = 150
    file_format: str = "png"

    def __post_init__(self):
        if self.colors is None:
            self.colors = [
                "red", "green", "blue", "orange", "purple",
                "yellow", "black", "cyan", "#a65628", "#f781bf"
            ]


@dataclass
class SamplingConfig:
    """Configuration class for sampling parameters."""

    # Manual sampling parameters
    manual_sigma: float = 0.1  # Standard deviation for manual sampling

    # Default latent dimension
    default_latent_dim: int = 12

    # Default number of clusters
    default_num_clusters: int = 10


def load_gmm_parameters(iteration: int, model_dir: str = "./vae_gmm") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load GMM parameters from saved files.

    Args:
        iteration: Iteration number to load
        model_dir: Directory containing saved parameters

    Returns:
        Tuple of (means, precision_matrices, mixing_coefficients)
    """
    mu_path = f"{model_dir}/npy/mu_{iteration}.npy"
    lambda_path = f"{model_dir}/npy/lambda_{iteration}.npy"
    pi_path = f"{model_dir}/npy/pi_{iteration}.npy"

    mu_gmm = np.load(mu_path)
    lambda_gmm = np.load(lambda_path)
    pi_gmm = np.load(pi_path)

    return mu_gmm, lambda_gmm, pi_gmm


def sample_from_gmm_cluster(
    cluster_mean: np.ndarray,
    cluster_precision: np.ndarray,
    sample_num: int,
    config: SamplingConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample from a specific GMM cluster using two different methods.

    Args:
        cluster_mean: Mean vector of the cluster
        cluster_precision: Precision matrix of the cluster
        sample_num: Number of samples to generate
        config: Sampling configuration

    Returns:
        Tuple of (manual_samples, gmm_samples)
        - manual_samples: Samples using fixed covariance
        - gmm_samples: Samples using estimated covariance from GMM
    """
    latent_dim = len(cluster_mean)

    # Manual sampling with fixed small covariance
    manual_cov = config.manual_sigma * np.identity(latent_dim, dtype=float)
    manual_samples = np.random.multivariate_normal(
        mean=cluster_mean,
        cov=manual_cov,
        size=sample_num
    )

    # GMM-based sampling using estimated covariance
    gmm_cov = np.linalg.inv(cluster_precision)
    gmm_samples = np.random.multivariate_normal(
        mean=cluster_mean,
        cov=gmm_cov,
        size=sample_num
    )

    return manual_samples, gmm_samples


def sample(
    iteration: int,
    x_dim: int,
    mu_gmm: np.ndarray,
    lambda_gmm: np.ndarray,
    sample_num: int,
    sample_k: int,
    model_dir: str = "./vae_gmm"
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample random variables for VAE decoder input from GMM posterior.

    Args:
        iteration: Current iteration (for compatibility)
        x_dim: Latent space dimensionality
        mu_gmm: GMM means [num_clusters, latent_dim]
        lambda_gmm: GMM precision matrices [num_clusters, latent_dim, latent_dim]
        sample_num: Number of samples to generate
        sample_k: Cluster index to sample from
        model_dir: Model directory (for compatibility)

    Returns:
        Tuple of (manual_samples, gmm_samples)
    """
    config = SamplingConfig()

    return sample_from_gmm_cluster(
        cluster_mean=mu_gmm[sample_k],
        cluster_precision=lambda_gmm[sample_k],
        sample_num=sample_num,
        config=config
    )


def create_2d_grid(
    means_2d: np.ndarray,
    precisions_2d: np.ndarray,
    config: VisualizationConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create a 2D grid for contour plotting.

    Args:
        means_2d: 2D cluster means [num_clusters, 2]
        precisions_2d: 2D precision matrices [num_clusters, 2, 2]
        config: Visualization configuration

    Returns:
        Tuple of (x1_grid, x2_grid, grid_points)
    """
    # Calculate grid bounds based on cluster parameters
    std_factor = 3.0  # Number of standard deviations to include

    x1_std = np.sqrt(1.0 / precisions_2d[:, 0, 0])
    x2_std = np.sqrt(1.0 / precisions_2d[:, 1, 1])

    x1_min = np.min(means_2d[:, 0] - std_factor * x1_std)
    x1_max = np.max(means_2d[:, 0] + std_factor * x1_std)
    x2_min = np.min(means_2d[:, 1] - std_factor * x2_std)
    x2_max = np.max(means_2d[:, 1] + std_factor * x2_std)

    # Create grid
    x1_line = np.linspace(x1_min, x1_max, config.grid_resolution)
    x2_line = np.linspace(x2_min, x2_max, config.grid_resolution)
    x1_grid, x2_grid = np.meshgrid(x1_line, x2_line)

    # Grid points for density evaluation
    grid_points = np.stack([x1_grid.flatten(), x2_grid.flatten()], axis=1)

    return x1_grid, x2_grid, grid_points


def compute_2d_density(
    grid_points: np.ndarray,
    cluster_mean_2d: np.ndarray,
    cluster_cov_2d: np.ndarray,
    mixing_coeff: float
) -> np.ndarray:
    """
    Compute 2D density for a single cluster.

    Args:
        grid_points: Grid points for evaluation [num_points, 2]
        cluster_mean_2d: 2D cluster mean [2]
        cluster_cov_2d: 2D cluster covariance [2, 2]
        mixing_coeff: Mixing coefficient for this cluster

    Returns:
        Density values at grid points
    """
    density = multivariate_normal.pdf(
        x=grid_points,
        mean=cluster_mean_2d,
        cov=cluster_cov_2d
    )
    return density * mixing_coeff


def visualize_gmm(
    iteration: int,
    decode_k: int,
    sample_num: int,
    model_dir: str = "./vae_gmm"
) -> None:
    """
    Visualize GMM clusters and samples in 2D space.

    Args:
        iteration: Current iteration number
        decode_k: Cluster index to visualize
        sample_num: Number of samples to generate
        model_dir: Directory containing model files
    """
    config = VisualizationConfig()
    sampling_config = SamplingConfig()

    # Load GMM parameters
    mu_gmm, lambda_gmm, pi_gmm = load_gmm_parameters(iteration, model_dir)

    # Generate samples from specified cluster
    manual_samples, gmm_samples = sample(
        iteration=iteration,
        x_dim=sampling_config.default_latent_dim,
        mu_gmm=mu_gmm,
        lambda_gmm=lambda_gmm,
        sample_num=sample_num,
        sample_k=decode_k,
        model_dir=model_dir
    )

    # Extract 2D projections for visualization
    num_clusters = len(mu_gmm)
    means_2d = mu_gmm[:, :2]  # First 2 dimensions
    precisions_2d = lambda_gmm[:, :2, :2]  # First 2x2 block

    # Create visualization grid
    x1_grid, x2_grid, grid_points = create_2d_grid(means_2d, precisions_2d, config)

    # Compute density for the selected cluster
    cluster_cov_2d = np.linalg.inv(precisions_2d[decode_k])
    density = compute_2d_density(
        grid_points, means_2d[decode_k], cluster_cov_2d, pi_gmm[decode_k]
    )

    # Create the plot
    plt.figure(figsize=config.figure_size_2d)

    # Plot samples
    plt.scatter(
        manual_samples[:, 0], manual_samples[:, 1],
        label=f"Cluster {decode_k + 1} samples",
        s=config.scatter_size, alpha=0.7
    )

    # Plot cluster centers
    plt.scatter(
        means_2d[:, 0], means_2d[:, 1],
        color="red", s=config.marker_size, marker="x",
        label="Cluster centers", linewidths=3
    )

    # Plot density contours
    density_reshaped = density.reshape(x1_grid.shape)
    contours = plt.contour(
        x1_grid, x2_grid, density_reshaped,
        alpha=config.alpha, linestyles="dashed"
    )

    # Formatting
    plt.suptitle("Gaussian Mixture Model Visualization", fontsize=config.font_size_title)
    plt.title(f"Samples: {sample_num}, Cluster: {decode_k + 1}", fontsize=14)
    plt.xlabel("Latent Dimension 1", fontsize=12)
    plt.ylabel("Latent Dimension 2", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.colorbar(contours, label="Density")

    # Save the plot
    output_path = f"{model_dir}/graph/gaussian_I{iteration}_k{decode_k}.{config.file_format}"
    plt.savefig(output_path, dpi=config.dpi, bbox_inches='tight')
    plt.close()

    print(f"GMM visualization saved to: {output_path}")


def visualize_latent_space(
    iteration: int,
    latent_vars: np.ndarray,
    labels: np.ndarray,
    save_dir: str,
    config: Optional[VisualizationConfig] = None
) -> None:
    """
    Visualize VAE latent space using dimensionality reduction.

    Args:
        iteration: Current iteration number
        latent_vars: Latent variables [num_samples, latent_dim]
        labels: Ground truth labels [num_samples]
        save_dir: Directory to save visualization
        config: Visualization configuration
    """
    if config is None:
        config = VisualizationConfig()

    # Apply dimensionality reduction
    if config.use_tsne:
        reducer = TSNE(
            n_components=2,
            random_state=config.random_state,
            perplexity=min(config.tsne_perplexity, len(latent_vars) - 1)
        )
        points_2d = reducer.fit_transform(latent_vars)
    else:
        # Could implement PCA here if needed
        raise NotImplementedError("PCA option not implemented yet")

    # Create the plot
    plt.figure(figsize=config.figure_size_latent)

    # Plot each class with different colors and number markers
    unique_labels = np.unique(labels)
    for label in unique_labels:
        mask = labels == label
        plt.scatter(
            points_2d[mask, 0], points_2d[mask, 1],
            c=config.colors[label % len(config.colors)],
            s=config.scatter_size,
            marker=f"${label}$",
            label=f"Class {label}",
            alpha=0.7
        )

    # Formatting
    plt.title("VAE Latent Space Visualization", fontsize=config.font_size_title)
    plt.xlabel("t-SNE Component 1", fontsize=12)
    plt.ylabel("t-SNE Component 2", fontsize=12)
    plt.tick_params(labelsize=12)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)

    # Save the plot
    output_path = f"{save_dir}/graph/latent_space_{iteration}.{config.file_format}"
    plt.savefig(output_path, dpi=config.dpi, bbox_inches='tight')
    plt.close()

    print(f"Latent space visualization saved to: {output_path}")


def visualize_ls(iteration: int, z: np.ndarray, labels: np.ndarray, save_dir: str) -> None:
    """
    Legacy function for latent space visualization (maintained for compatibility).

    Args:
        iteration: Current iteration number
        z: Latent variables
        labels: Ground truth labels
        save_dir: Directory to save visualization
    """
    visualize_latent_space(iteration, z, labels, save_dir)


def get_param(iteration: int, model_dir: str = "./vae_gmm") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Legacy function for loading GMM parameters (maintained for compatibility).

    Args:
        iteration: Iteration number to load
        model_dir: Directory containing saved parameters

    Returns:
        Tuple of (means, precision_matrices, mixing_coefficients)
    """
    return load_gmm_parameters(iteration, model_dir)


def compute_clustering_accuracy_hungarian(
    predicted_labels: np.ndarray,
    true_labels: np.ndarray
) -> Tuple[float, np.ndarray]:
    """
    Compute clustering accuracy using Hungarian algorithm approximation.

    This function finds the best permutation of cluster labels to maximize
    accuracy against ground truth labels.

    Args:
        predicted_labels: Predicted cluster assignments
        true_labels: Ground truth labels

    Returns:
        Tuple of (best_accuracy, best_permuted_labels)
    """
    num_clusters = int(np.max(predicted_labels)) + 1
    num_samples = len(predicted_labels)

    best_accuracy = 0.0
    best_labels = predicted_labels.copy()

    # Try all possible permutations (brute force for small K)
    # For larger K, this should use the Hungarian algorithm
    if num_clusters <= 10:  # Brute force feasible for small number of clusters
        from itertools import permutations

        for perm in permutations(range(num_clusters)):
            # Create permutation mapping
            permuted_labels = np.zeros_like(predicted_labels)
            for original_label, new_label in enumerate(perm):
                mask = predicted_labels == original_label
                permuted_labels[mask] = new_label

            # Calculate accuracy
            accuracy = np.sum(permuted_labels == true_labels) / num_samples

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_labels = permuted_labels.copy()
    else:
        # For larger number of clusters, use the original iterative approach
        best_accuracy, best_labels = calc_acc(predicted_labels, true_labels)

    return best_accuracy, best_labels


def calc_acc(results: np.ndarray, correct: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Calculate clustering accuracy by finding optimal label permutation.

    This function iteratively tries swapping pairs of cluster labels to find
    the permutation that maximizes accuracy against ground truth.

    Args:
        results: Predicted cluster labels
        correct: Ground truth labels

    Returns:
        Tuple of (maximum_accuracy, optimal_labels)
    """
    num_clusters = int(np.max(results)) + 1
    num_samples = len(results)
    max_accuracy = 0.0
    current_labels = results.copy()

    # Iteratively improve by swapping labels
    improved = True
    max_iterations = 100  # Prevent infinite loops
    iteration_count = 0

    while improved and iteration_count < max_iterations:
        improved = False
        iteration_count += 1

        # Try all pairs of cluster labels
        for i in range(num_clusters):
            for j in range(i + 1, num_clusters):
                # Create temporary result with swapped labels
                temp_result = current_labels.copy()

                # Swap labels i and j
                mask_i = current_labels == i
                mask_j = current_labels == j
                temp_result[mask_i] = j
                temp_result[mask_j] = i

                # Calculate accuracy
                accuracy = np.sum(temp_result == correct) / num_samples

                # Update if improved
                if accuracy > max_accuracy:
                    max_accuracy = accuracy
                    current_labels = temp_result.copy()
                    improved = True

    return max_accuracy, current_labels