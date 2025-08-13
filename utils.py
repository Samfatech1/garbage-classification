import torch
from torchvision import datasets, transforms

def get_data_loaders(train_dir, test_dir, batch_size=32):
    transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor()
                ])

    train_dataset = datasets.ImageFolder(train_dir, transform=transform)
    test_dataset = datasets.ImageFolder(test_dir, transform=transform)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, len(train_dataset.classes)
