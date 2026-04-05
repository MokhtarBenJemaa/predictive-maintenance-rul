import torch
from torch.utils.data import Dataset

class CMAPSSDataset(Dataset):
    def __init__(self, features, targets):
        """
        Args:
            features (numpy.ndarray): The input sequences of shape (num_samples, sequence_length, num_features).
            targets (numpy.ndarray): The target RUL values of shape (num_samples,).
        """
        # Convert numpy arrays to PyTorch tensors so they can be fed into the deep learning model
        self.features = torch.tensor(features, dtype=torch.float32)
        # Add an extra dimension to targets to match PyTorch's expected output shape: (num_samples, 1)
        self.targets = torch.tensor(targets, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return len(self.features)

    def __getitem__(self, idx):
        """Fetches one specific sample (sequence) and its corresponding target (RUL)."""
        return self.features[idx], self.targets[idx]
