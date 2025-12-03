from PIL import Image
import torch
import torchvision.transforms as transforms
import torch.nn.functional as F

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28,28)),
    transforms.ToTensor(),
])

def preprocess_image(image: Image.Image):
    tensor = transform(image)
    return tensor.unsqueeze(0)

def predict_single(model, tensor, device):
    model.eval()
    with torch.no_grad():
        tensor = tensor.to(device)
        output = model(tensor)
        probs = F.softmax(output, dim=1)
        top_prob, top_class = torch.max(probs, dim=1)

    return top_class.item(), top_prob.item()

LABELS = {
    0: "T-shirt/Top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle Boot"
}
