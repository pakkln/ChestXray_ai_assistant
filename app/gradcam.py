import torch 
import torch.nn.functional as F

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def generate_gradcam(model, input_tensor, class_idx):

    model.eval()

    model_device = next(model.parameters()).device

    input_tensor = input_tensor.detach().to(model_device)
    input_tensor.requires_grad_(True)

    features = {}
    target_layer = model.layer4[-1]

    def capture_hook(module, inputs, output):
        features["activation"] = output

    handle = target_layer.register_forward_hook(capture_hook)

    try:
        with torch.enable_grad():

            logits = model(input_tensor)
            activations = features["activation"]

            class_logit = logits[0,class_idx]
            

            gradients = torch.autograd.grad(
                outputs=class_logit,
                inputs=activations
            )[0]

    finally:
        handle.remove()

    weights = gradients.mean(dim=[2,3],keepdim=True)
    weighted_activations = activations.detach() * weights

    cam = weighted_activations.sum(dim=1)
    
    cam = torch.relu(cam)
    
    cam = cam / cam.max().clamp_min(1e-8) #normalize

    cam = F.interpolate( #resize
        cam.unsqueeze(1),
        size=input_tensor.shape[-2:],
        mode="bilinear",
        align_corners=False
    )

    cam = cam.squeeze(0).squeeze(0)

    scores = torch.sigmoid(logits).detach().cpu().numpy()[0]

    return scores, cam.detach().cpu().numpy()


def create_overlay(image: Image.Image, cam: np.ndarray):
    original = image.convert("RGB").resize((128, 128))

    original_array = (
        np.asarray(original, dtype=np.float32) / 255.0
    )

    heatmap_rgb = plt.get_cmap("jet")(cam)[..., :3]

    alpha = (0.5 * cam)[..., None]

    overlay = (
        (1 - alpha) * original_array
        + alpha * heatmap_rgb
    )

    overlay_uint8 = (
        np.clip(overlay, 0, 1) * 255
    ).astype(np.uint8)

    return Image.fromarray(overlay_uint8).resize(
    (512, 512),
    resample=Image.Resampling.BILINEAR
)
