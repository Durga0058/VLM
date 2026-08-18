cat << 'EOF' > train_baseline.py
import torch
from torch.utils.data import DataLoader
from dataset import CustomDroneDataset

def train_baseline(drone_policy, epochs=2, lr=1e-4):
    """
    Phase 1: Direct action regression fine-tuning baseline.
    """
    dataloader = DataLoader(CustomDroneDataset(num_samples=8), batch_size=2)
    optimizer = torch.optim.AdamW(drone_policy.parameters(), lr=lr)

    print("Starting Baseline Fine-Tuning on Custom Drone Action Space...")
    for epoch in range(epochs):
        total_loss = 0.0
        for step, batch in enumerate(dataloader):
            optimizer.zero_grad()
            
            if hasattr(drone_policy, 'reset'):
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
            total_loss += loss.item()

            print(f"Epoch [{epoch+1}/{epochs}] | Step [{step+1}] | MSE Loss: {loss.item():.4f}")

    print(f"\nFine-Tuning Completed! Avg Loss: {total_loss / len(dataloader):.4f}")

if __name__ == "__main__":
    print("train_baseline.py loaded successfully.")
EOF
