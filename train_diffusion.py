import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import CustomDroneDataset

class DiffusionActionHead(nn.Module):
    """
    Score-based denoising head conditioned on VLM embeddings.
    """
    def __init__(self, action_dim=4, vlm_embed_dim=2048, hidden_dim=512):
        super().__init__()
        self.time_embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.action_proj = nn.Linear(action_dim, hidden_dim)
        self.vlm_proj = nn.Linear(vlm_embed_dim, hidden_dim)

        self.denoiser = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, noisy_action, timestep, vlm_context):
        t_feat = self.time_embed(timestep.unsqueeze(-1).float())
        a_feat = self.action_proj(noisy_action)
        v_feat = self.vlm_proj(vlm_context.mean(dim=1))

        combined = torch.cat([a_feat, t_feat, v_feat], dim=-1)
        return self.denoiser(combined)


def train_diffusion(diffusion_head, epochs=2, lr=1e-4):
    """
    Diffusion training loop: Adds noise to target action and predicts it conditioned on VLM context.
    """
    dataloader = DataLoader(CustomDroneDataset(num_samples=8), batch_size=2)
    optimizer = torch.optim.AdamW(diffusion_head.parameters(), lr=lr)

    print("🚀 Starting VLM + Diffusion Head Fine-Tuning...")
    for epoch in range(epochs):
        total_loss = 0.0
        for step, batch in enumerate(dataloader):
            optimizer.zero_grad()
            
            target_action = batch["action"]
            batch_size = target_action.shape[0]

            noise = torch.randn_like(target_action)
            timesteps = torch.randint(0, 100, (batch_size,))

            noisy_action = target_action + noise * (timesteps.unsqueeze(-1) / 100.0)
            vlm_context = torch.randn(batch_size, 10, 2048) 

            pred_noise = diffusion_head(noisy_action, timesteps, vlm_context)
            loss = torch.nn.functional.mse_loss(pred_noise, noise)

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            print(f"Epoch [{epoch+1}/{epochs}] | Step [{step+1}] | Denoising Loss: {loss.item():.4f}")

    print(f"\n✅ Diffusion Training Completed! Avg Loss: {total_loss / len(dataloader):.4f}")

if __name__ == "__main__":
    head = DiffusionActionHead()
    train_diffusion(head)
    