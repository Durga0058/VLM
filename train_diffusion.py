cat << 'EOF' > train_diffusion.py
import torch
import torch.nn as nn

class DiffusionActionHead(nn.Module):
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
EOF
