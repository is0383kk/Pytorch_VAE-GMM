"""
PyTorch implementation of mutual learning between VAE and GMM models.

This module orchestrates training, handles data loading and directory setup
for the VAE-GMM mutual learning system on MNIST dataset.
"""

import argparse
import os
from dataclasses import dataclass
from typing import Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

import gmm_module
import vae_module
from tool import visualize_gmm


@dataclass
class Config:
    """Configuration class for VAE-GMM training parameters."""

    # Training parameters
    vae_iter: int = 100
    gmm_iter: int = 100
    mutual_iterations: int = 2

    # Hardware settings
    use_cuda: bool = True
    seed: int = 1

    # Data parameters
    data_dir: str = "./../data"
    train_fraction: float = 1 / 6  # Use 1/6 of MNIST training set (10,000 samples)
    batch_size: int = 10  # Small batch size for GMM training stability

    # Model parameters
    num_clusters: int = 10  # K=10 for MNIST digit classes

    # Directory paths
    model_dir: str = "./model"
    debug_dir: str = "./model/debug"

    @property
    def graph_dir(self) -> str:
        """Directory for saving graphs and visualizations."""
        return os.path.join(self.debug_dir, "graph")

    @property
    def pth_dir(self) -> str:
        """Directory for saving VAE model states (.pth files)."""
        return os.path.join(self.debug_dir, "pth")

    @property
    def npy_dir(self) -> str:
        """Directory for saving GMM parameters (.npy files)."""
        return os.path.join(self.debug_dir, "npy")

    @property
    def recon_dir(self) -> str:
        """Directory for saving reconstructed images."""
        return os.path.join(self.debug_dir, "recon")


def setup_directories(config: Config) -> None:
    """Create necessary directories for model outputs."""
    directories = [
        config.model_dir,
        config.debug_dir,
        config.graph_dir,
        config.pth_dir,
        config.npy_dir,
        config.recon_dir,
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def setup_device_and_seed(config: Config) -> torch.device:
    """Setup device and random seed for reproducible results."""
    torch.manual_seed(config.seed)

    if config.use_cuda and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA device: {torch.cuda.get_device_name()}")
    else:
        device = torch.device("cpu")
        print("Using CPU device")

    return device


def create_data_loaders(config: Config) -> Tuple[DataLoader, DataLoader, int]:
    """
    Create training and full dataset loaders for MNIST.

    Returns:
        Tuple of (train_loader, all_loader, train_size)
    """
    # Load MNIST dataset
    trainval_dataset = datasets.MNIST(
        config.data_dir, train=True, transform=transforms.ToTensor(), download=True
    )

    # Calculate dataset sizes
    n_samples = len(trainval_dataset)
    train_size = int(n_samples * config.train_fraction)

    # Create subsets
    train_indices = list(range(train_size))
    train_dataset = Subset(trainval_dataset, train_indices)

    # Data loader settings
    kwargs = {"num_workers": 1, "pin_memory": True} if config.use_cuda else {}

    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=False, **kwargs
    )

    # All data loader for sending latent variables to GMM
    all_loader = DataLoader(
        train_dataset, batch_size=train_size, shuffle=False, **kwargs
    )

    print(
        f"Dataset info: {train_size} samples, "
        f"VAE iterations: {config.vae_iter}, "
        f"GMM iterations: {config.gmm_iter}"
    )

    return train_loader, all_loader, train_size


def train_model(
    config: Config,
    train_loader: DataLoader,
    all_loader: DataLoader,
    device: torch.device,
) -> None:
    """
    Main training loop for VAE-GMM mutual learning.

    Args:
        config: Configuration object with training parameters
        train_loader: DataLoader for training batches
        all_loader: DataLoader for all data (used for GMM training)
    """
    print("Starting VAE-GMM mutual learning training...")

    # Initialize GMM parameters for first iteration
    gmm_mu = None
    gmm_var = None

    for iteration in range(config.mutual_iterations):
        print(f"---------- Mutual Learning Iteration: {iteration + 1} ----------")

        # VAE Training Phase
        print("Training VAE...")
        x_d, label, loss_list = vae_module.train(
            iteration=iteration,
            gmm_mu=gmm_mu,  # GMM mean parameters (None for first iteration)
            gmm_var=gmm_var,  # GMM variance parameters (None for first iteration)
            epoch=config.vae_iter,
            train_loader=train_loader,
            all_loader=all_loader,
            model_dir=config.debug_dir,
            device=device,
        )

        # GMM Training Phase
        print("Training GMM...")
        gmm_mu, gmm_var, max_acc = gmm_module.train(
            iteration=iteration,
            x_d=x_d,  # Latent variables from VAE
            model_dir=config.debug_dir,
            label=label,  # MNIST labels for accuracy calculation
            K=config.num_clusters,
            epoch=config.gmm_iter,
        )

        # Visualize latent space
        print("Plotting latent space...")
        vae_module.plot_latent(
            iteration=iteration,
            all_loader=all_loader,
            model_dir=config.debug_dir,
            device=device,
        )

        print(f"Iteration {iteration + 1} completed. Max accuracy: {max_acc:.4f}")


def plot_dist(iteration: int, decode_k: int, sample_num: int, model_dir: str) -> None:
    """
    Visualize Gaussian distributions from GMM parameters.

    Args:
        iteration: Which iteration's model to load
        decode_k: Cluster number of Gaussian distribution
        sample_num: Number of samples for the random variable
        model_dir: Directory containing the model files
    """
    visualize_gmm(
        iteration=iteration,
        decode_k=decode_k,
        sample_num=sample_num,
        model_dir=model_dir,
    )


def parse_arguments() -> Config:
    """Parse command line arguments and return configuration."""
    parser = argparse.ArgumentParser(description="VAE-GMM MNIST Mutual Learning")
    parser.add_argument(
        "--vae-iter",
        type=int,
        default=100,
        help="Number of VAE training iterations (default: 100)",
    )
    parser.add_argument(
        "--gmm-iter",
        type=int,
        default=100,
        help="Number of GMM training iterations (default: 100)",
    )
    parser.add_argument(
        "--no-cuda", action="store_true", default=False, help="Disable CUDA training"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed for reproducibility (default: 1)",
    )

    args = parser.parse_args()

    # Create config from arguments
    config = Config(
        vae_iter=args.vae_iter,
        gmm_iter=args.gmm_iter,
        use_cuda=not args.no_cuda,
        seed=args.seed,
    )

    return config


def main() -> None:
    """Main function to orchestrate the VAE-GMM training process."""
    # Parse arguments and setup configuration
    config = parse_arguments()

    # Setup environment
    setup_directories(config)
    device = setup_device_and_seed(config)

    # Create data loaders
    train_loader, all_loader, train_size = create_data_loaders(config)

    # Train the VAE-GMM model
    train_model(config, train_loader, all_loader, device)

    # Reconstruct images from trained model
    print("\nGenerating reconstructed images...")
    vae_module.decode(
        iteration=1,  # Use model from iteration 1
        decode_k=1,  # Use cluster 1 for reconstruction
        sample_num=16,  # Generate 16 samples
        model_dir=config.debug_dir,
        device=device,
    )

    print("Training and reconstruction completed!")

    # Optional: Visualize distributions (uncomment to use)
    # print("Visualizing Gaussian distributions...")
    # plot_dist(
    #     iteration=0,
    #     decode_k=1,
    #     sample_num=16,
    #     model_dir=config.debug_dir
    # )


if __name__ == "__main__":
    main()
