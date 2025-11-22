"""
Level 1 - Centralized Learning for MNIST Classification
CNN model for handwritten digit classification using PyTorch
Target: ≥98% accuracy on test data
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time


class MNISTCNN(nn.Module):
    """
    Convolutional Neural Network for MNIST classification
    Architecture:
    - 2 Convolutional blocks (Conv -> ReLU -> MaxPool)
    - 1 Fully connected hidden layer
    - Softmax output layer (10 classes)
    """
    def __init__(self):
        super(MNISTCNN, self).__init__()

        # First convolutional block
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Second convolutional block
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Fully connected layers
        # After 2 pooling layers: 28x28 -> 14x14 -> 7x7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        # First conv block
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        # Second conv block
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        # Flatten
        x = x.view(x.size(0), -1)

        # Fully connected layers
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.fc2(x)

        return x


def get_data_loaders(batch_size=64):
    """
    Load MNIST dataset with proper normalization
    Normalization values: mean=0.1307, std=0.3081
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Download and load training data
    train_dataset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    # Download and load test data
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, test_loader


def train_epoch(model, device, train_loader, criterion, optimizer, epoch):
    """
    Train the model for one epoch
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        # Zero the gradients
        optimizer.zero_grad()

        # Forward pass
        output = model(data)
        loss = criterion(output, target)

        # Backward pass and optimize
        loss.backward()
        optimizer.step()

        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(output.data, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()

        # Print progress every 100 batches
        if (batch_idx + 1) % 100 == 0:
            print(f'Epoch [{epoch}], Batch [{batch_idx + 1}/{len(train_loader)}], '
                  f'Loss: {loss.item():.4f}, '
                  f'Accuracy: {100 * correct / total:.2f}%')

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc


def evaluate(model, device, test_loader, criterion):
    """
    Evaluate the model on test data
    """
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)

            # Forward pass
            output = model(data)
            loss = criterion(output, target)

            # Statistics
            test_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()

    test_loss /= len(test_loader)
    test_acc = 100 * correct / total

    return test_loss, test_acc


def main():
    """
    Main training function
    """
    # Hyperparameters from proposal
    BATCH_SIZE = 64
    EPOCHS = 10
    LEARNING_RATE = 0.001

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load data
    print('\nLoading MNIST dataset...')
    train_loader, test_loader = get_data_loaders(BATCH_SIZE)
    print(f'Training samples: {len(train_loader.dataset)}')
    print(f'Test samples: {len(test_loader.dataset)}')

    # Initialize model
    print('\nInitializing CNN model...')
    model = MNISTCNN().to(device)
    print(f'Model parameters: {sum(p.numel() for p in model.parameters())}')

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training loop
    print('\nStarting training...\n')
    print('=' * 70)

    best_acc = 0.0
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        # Train
        train_loss, train_acc = train_epoch(
            model, device, train_loader, criterion, optimizer, epoch
        )

        # Evaluate
        test_loss, test_acc = evaluate(model, device, test_loader, criterion)

        # Print epoch summary
        print('=' * 70)
        print(f'Epoch [{epoch}/{EPOCHS}] Summary:')
        print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'  Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%')
        print('=' * 70)

        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), 'mnist_cnn_best.pth')
            print(f'  New best model saved! Accuracy: {best_acc:.2f}%')

        print()

    # Training complete
    elapsed_time = time.time() - start_time
    print('\n' + '=' * 70)
    print('Training completed!')
    print(f'Total time: {elapsed_time:.2f} seconds')
    print(f'Best test accuracy: {best_acc:.2f}%')

    # Check if target accuracy achieved
    if best_acc >= 98.0:
        print('\nTarget accuracy (≥98%) achieved!')
    else:
        print(f'\nTarget accuracy (≥98%) not achieved. Best: {best_acc:.2f}%')

    print('=' * 70)

    # Save final model
    torch.save(model.state_dict(), 'mnist_cnn_final.pth')
    print('\nFinal model saved as: mnist_cnn_final.pth')
    print('Best model saved as: mnist_cnn_best.pth')


if __name__ == '__main__':
    main()
