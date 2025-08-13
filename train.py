import torch
import torch.nn as nn
import torch.optim as optim
from model import GarbageCNN
from utils import get_data_loaders

train_dir = "data/train"
test_dir = "data/test"
batch_size = 32
epochs = 5
learning_rate = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_loader, test_loader, num_classes = get_data_loaders(train_dir, test_dir, batch_size)
model = GarbageCNN(num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(train_loader):.4f}")
torch.save(model.state_dict(), "models/garbage_cnn.pth")
print("Model saved to models/garbage_cnn.pth")
