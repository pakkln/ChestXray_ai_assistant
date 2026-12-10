import torch
from PIL import Image

from app.preprocessing import preprocess_image
from app.labels import CLASS_NAMES

def predict_image(model,image:Image.Image):
    tensor = preprocess_image(image)
    device = next(model.parameters()).device

    tensor = tensor.to(device)

    with torch.inference_mode():

        logits = model(tensor)
        scores = torch.sigmoid(logits)
        scores = scores.squeeze(0).tolist()

    return{
        name:float(score)
        for name, score in zip(CLASS_NAMES,scores)
    }
