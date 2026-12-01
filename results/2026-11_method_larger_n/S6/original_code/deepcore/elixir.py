# load cxr embedding dataset
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, Subset
import glob
import os

class H5FolderDataset(Dataset):
    """
    Dataset that loads embeddings from individual H5 files in a folder.
    """
    def __init__(self, folder_path, label, permuted=False, permutation_seed=None):
        super().__init__()
        self.folder_path = folder_path
        self.label = label
        self.permuted = permuted

        # List all .h5 files
        self.files = sorted(glob.glob(os.path.join(folder_path, "*.h5")))
        if len(self.files) == 0:
            raise RuntimeError(f"No .h5 files found in {folder_path}")

        # Load labels once for class metadata
        labels = []
        for fpath in self.files:
            with h5py.File(fpath, "r") as hf:
                lbl = hf[label][()]
                if isinstance(lbl, bytes):
                    lbl = lbl.decode("utf-8")
                labels.append(lbl)

        self.labels = np.array(labels)
        self.targets = self.labels.copy()
        self.classes = [str(c) for c in sorted(np.unique(self.labels))]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.wnids = self.classes.copy()
        self.wnid_to_idx = self.class_to_idx.copy()
        self.imgs = [(os.path.basename(f), self.class_to_idx[str(lbl)]) for f, lbl in zip(self.files, self.labels)]

        # Permutation
        if permuted:
            np.random.seed(permutation_seed)
            # We don't know embedding size yet; will apply permutation in __getitem__
            self.permutation = None
        else:
            self.permutation = None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fpath = self.files[idx]
        with h5py.File(fpath, "r") as hf:
            emb = hf["embedding"][()]
            lbl = hf[self.label][()]
            if isinstance(lbl, bytes):
                lbl = lbl.decode("utf-8")

        # Flatten to 1D
        emb = np.ravel(emb).astype(np.float32)

        # Apply permutation if needed
        if self.permutation is None and self.permuted:
            self.permutation = np.random.permutation(len(emb))
        if self.permutation is not None:
            emb = emb[self.permutation]

        x = torch.tensor(emb, dtype=torch.float32)
        y = torch.tensor(self.class_to_idx[str(lbl)], dtype=torch.long)
        return x, y


def copy_dataset_attributes(full_dataset, subset):
    """
    Copy MNIST/ImageFolder-like attributes from the full dataset to a Subset.
    """
    subset.classes = getattr(full_dataset, "classes", None)
    subset.class_to_idx = getattr(full_dataset, "class_to_idx", None)
    subset.wnids = getattr(full_dataset, "wnids", None)
    subset.wnid_to_idx = getattr(full_dataset, "wnid_to_idx", None)
    subset.targets = np.asarray([full_dataset.targets[i] for i in subset.indices])
    subset.imgs = [full_dataset.imgs[i] for i in subset.indices]


def ELIXIR(
    folder_path,
    label,
    test_split=0.2,
    permuted=False,
    permutation_seed=None,
):
    """
    Loads embeddings from individual H5 files in a folder and splits into train/test at runtime.
    Returns:
        channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test
    """
    # Full dataset
    full_dataset = H5FolderDataset(
        folder_path,
        label,
        permuted=permuted,
        permutation_seed=permutation_seed,
    )

    num_classes = len(full_dataset.classes)
    class_names = full_dataset.classes
    channel = 1
    im_size = (1, full_dataset[0][0].shape[0])  # flattened embedding size
    mean, std = None, None

    # Train/test split
    N = len(full_dataset)
    indices = np.arange(N)
    np.random.shuffle(indices)
    split = int(N * (1 - test_split))
    train_idx = indices[:split]
    test_idx = indices[split:]

    dst_train = Subset(full_dataset, train_idx)
    dst_test = Subset(full_dataset, test_idx)

    copy_dataset_attributes(full_dataset, dst_train)
    copy_dataset_attributes(full_dataset, dst_test)

    return channel, im_size, num_classes, class_names, mean, std, dst_train, dst_test
