cat << 'EOF' > README.md
# 🛸 VLM Drone Control

**VLM Drone Control** is a modular open-source library designed for fine-tuning Vision-Language Models (VLMs) on continuous robotic action spaces. It supports both **Direct Action Regression** and **Conditioned Diffusion Action Heads**.

VLM Drone Control offers three core components:
* **Baseline Fine-Tuning Pipeline**: Direct action regression minimizing MSE loss on continuous control vectors.
* **Diffusion Denoising Head**: Score-based diffusion policy conditioned on VLM multi-modal context embeddings.
* **Robotics Data Pipeline**: Standardized dataset loader handling visual feeds, low-level state telemetry, and natural language instructions.

---

## Installation

We recommend installing VLM Drone Control in a virtual environment (`venv` or `conda`).

With `pip`:

```bash
pip install -r requirements.txt
Quickstart
1. Direct Action Regression (Baseline)
Generating direct action vectors from visual and text prompts:

Python
import torch
from dataset import CustomDroneDataset
from train_baseline import train_baseline

# Initialize dataset loader
dataset = CustomDroneDataset(num_samples=16)

# Execute baseline fine-tuning
# train_baseline(drone_policy, epochs=2, lr=1e-4)
2. Conditioned Diffusion Action Head
Training an iterative score-based denoising head conditioned on VLM context:

Python
import torch
from train_diffusion import DiffusionActionHead

# Instantiate Conditioned Denoising Head
diffusion_head = DiffusionActionHead(
    action_dim=4, 
    vlm_embed_dim=2048, 
    hidden_dim=512
)

# Denoising pass: Predict noise conditioned on VLM embeddings
# pred_noise = diffusion_head(noisy_action, timestep, vlm_context)
Digging into the Architecture
Observation Payload Structure
Multi-modal observation payloads are formatted to match real-time robotic policy inference wrappers:

Python
observation = {
    "observation.images.top": image_tensor,          # RGB Camera feed (3, 224, 224)
    "observation.state": state_tensor,              # Robot state telemetry (6,)
    "observation.language.tokens": language_tokens, # Instruction tokens
    "observation.language.attention_mask": mask,   # Attention mask
}
Diffusion Training Mechanics
Plaintext
[ Image + Text ] ──► [ VLM Backbone ] ──► Context Embedding (Zvlm)
                                                 │
[ Noisy Action At ] ──► [ Diffusion Head ] ◄─────┘
                              │
                              ▼
                     [ Predicted Noise ε_θ ] ──► Compute MSE Loss
                     