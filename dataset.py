cat << 'EOF' > dataset.py
import torch
from torch.utils.data import Dataset

class CustomDroneDataset(Dataset):
    def __init__(self, num_samples=16):
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return {
            "image": torch.randn(3, 224, 224),
            "state": torch.randn(6),
            "tokens": torch.randint(0, 1000, (10,)),
            "attention_mask": torch.ones(10, dtype=torch.long),
            "action": torch.randn(4)
        }
EOF
