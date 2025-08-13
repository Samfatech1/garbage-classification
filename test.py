import torch
from model import GarbageCNN
from utils import get_data_loaders

train_dir = "data/train"
test_dir = "data/test"
batch_size = 32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_, test_loader, num_classes = get_data_loaders(train_dir, test_dir, batch_size)
model = GarbageCNN(num_classes).to(device)
model.load_state_dict(torch.load("models/garbage_cnn.pth"))
model.eval()

correct = 0
total = 0
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0) 
        correct += (predicted == labels).sum().item()

print(f"Accuracy: {100 * correct / total:.2f}%")
