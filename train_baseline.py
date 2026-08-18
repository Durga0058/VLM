cat << 'EOF' > train_baseline.py
import torch
from torch.utils.data import DataLoader
from dataset import CustomDroneDataset

def train_baseline(drone_policy, epochs=2, lr=1e-4):
    dataloader = DataLoader(CustomDroneDataset(num_samples=8), batch_size=2)
    optimizer = torch.optim.AdamW(drone_policy.parameters(), lr=lr)

    for epoch in range(epochs):
        for batch in dataloader:
            optimizer.zero_grad()
            drone_policy.reset()
            observation = {
                "observation.images.top": batch["image"],
                "observation.state": batch["state"],
                "observation.language.tokens": batch["tokens"],
                "observation.language.attention_mask": batch["attention_mask"],
            }
            target_action = batch["action"]
            pred_action = drone_policy.select_action(observation)
            loss = torch.nn.functional.mse_loss(pred_action, target_action)
            loss.backward()
            optimizer.step()
            print(f"Epoch {epoch+1} | MSE Loss: {loss.item():.4f}")
EOF
