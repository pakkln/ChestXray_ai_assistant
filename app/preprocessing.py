from PIL import Image
from torchvision import transforms

IMAGE_SIZE = 128

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

preprocess_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    ),
])


def preprocess_image(image: Image.Image):
    if not isinstance(image, Image.Image):
        raise TypeError("Expected PIL image")

    image = image.convert("L").convert("RGB")

    tensor = preprocess_transform(image)
    tensor = tensor.unsqueeze(0)

    return tensor
