"""
Level 2 - Federated Learning for MNIST Classification
Implementation of FedAvg algorithm with 10 clients
Target: Achieve competitive accuracy with centralized learning
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
import copy
import os
import time


class MNISTCNN(nn.Module):
    """
    Same CNN architecture from Level 1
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
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        x = x.view(x.size(0), -1)

        x = self.fc1(x)
        x = self.relu3(x)
        x = self.fc2(x)

        return x


def partition_data_iid(dataset, num_clients):
    """
    Partition MNIST dataset into IID subsets for federated learning

    Args:
        dataset: MNIST dataset
        num_clients: Number of clients (10)

    Returns:
        dict: Client ID -> list of data indices
    """
    num_items = len(dataset)
    items_per_client = num_items // num_clients
    client_dict = {}

    # Shuffle indices for IID distribution
    all_indices = np.arange(num_items)
    np.random.shuffle(all_indices)

    for client_id in range(num_clients):
        start_idx = client_id * items_per_client
        end_idx = start_idx + items_per_client
        client_dict[client_id] = all_indices[start_idx:end_idx].tolist()

    return client_dict


class FederatedClient:
    """
    Federated Learning Client
    - Trains locally on partitioned data
    - Runs 2 local epochs per communication round
    """
    def __init__(self, client_id, dataset, indices, batch_size=64, learning_rate=0.001, device='cpu'):
        self.client_id = client_id
        self.device = device
        self.batch_size = batch_size
        self.learning_rate = learning_rate

        # Create client's local dataset
        self.dataset = Subset(dataset, indices)
        self.data_loader = DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=True
        )

        # Model will be received from server
        self.model = None
        self.optimizer = None
        self.criterion = nn.CrossEntropyLoss()

    def set_model(self, global_model):
        """
        Receive global model from server
        """
        self.model = copy.deepcopy(global_model).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

    def train_local(self, local_epochs=2):
        """
        Train locally for specified number of epochs

        Args:
            local_epochs: Number of local training epochs (default: 2)

        Returns:
            dict: Training statistics and updated model parameters
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for epoch in range(local_epochs):
            epoch_loss = 0.0

            for batch_idx, (data, target) in enumerate(self.data_loader):
                data, target = data.to(self.device), target.to(self.device)

                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

            total_loss += epoch_loss / len(self.data_loader)

        avg_loss = total_loss / local_epochs
        accuracy = 100 * correct / total

        return {
            'client_id': self.client_id,
            'loss': avg_loss,
            'accuracy': accuracy,
            'data_size': len(self.dataset),
            'model_parameters': copy.deepcopy(self.model.state_dict())
        }

    def get_data_size(self):
        """Return size of client's local dataset"""
        return len(self.dataset)


class FederatedServer:
    """
    Federated Learning Server
    - Manages global model
    - Performs FedAvg aggregation (weighted averaging)
    - Broadcasts global model to clients
    """
    def __init__(self, model, device='cpu'):
        self.global_model = model.to(device)
        self.device = device
        self.round_history = []

    def aggregate_fedavg(self, client_updates):
        """
        FedAvg: Weighted average of client model parameters
        Weights are proportional to client data size

        Args:
            client_updates: List of client training results

        Returns:
            None (updates global model in place)
        """
        # Calculate total data size across all clients
        total_data_size = sum(update['data_size'] for update in client_updates)

        # Initialize aggregated parameters
        global_state_dict = self.global_model.state_dict()
        aggregated_state_dict = {}

        # Weighted averaging
        for key in global_state_dict.keys():
            aggregated_state_dict[key] = torch.zeros_like(global_state_dict[key])

            for update in client_updates:
                client_params = update['model_parameters']
                weight = update['data_size'] / total_data_size
                aggregated_state_dict[key] += weight * client_params[key]

        # Update global model
        self.global_model.load_state_dict(aggregated_state_dict)

    def get_global_model(self):
        """Return copy of global model for distribution to clients"""
        return copy.deepcopy(self.global_model)

    def evaluate_global_model(self, test_loader):
        """
        Evaluate global model on test set

        Args:
            test_loader: Test data loader

        Returns:
            tuple: (test_loss, test_accuracy)
        """
        self.global_model.eval()
        criterion = nn.CrossEntropyLoss()
        test_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)

                output = self.global_model(data)
                loss = criterion(output, target)

                test_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

        test_loss /= len(test_loader)
        test_acc = 100 * correct / total

        return test_loss, test_acc

    def save_global_model(self, filepath):
        """Save global model using torch.save (secure serialization)"""
        torch.save(self.global_model.state_dict(), filepath)

    def load_global_model(self, filepath):
        """Load global model using torch.load (secure deserialization)"""
        self.global_model.load_state_dict(torch.load(filepath))


def get_data_loaders(batch_size=64):
    """Load MNIST dataset with normalization"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(
        root='./data',
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_dataset, test_loader


def main():
    """
    Main Federated Learning Training Loop
    """
    # Hyperparameters
    NUM_CLIENTS = 10
    NUM_ROUNDS = 10
    LOCAL_EPOCHS = 2
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('='*70)
    print('Federated Learning for MNIST Classification')
    print('='*70)
    print(f'Device: {device}')
    print(f'Number of clients: {NUM_CLIENTS}')
    print(f'Communication rounds: {NUM_ROUNDS}')
    print(f'Local epochs per round: {LOCAL_EPOCHS}')
    print(f'Batch size: {BATCH_SIZE}')
    print('='*70)

    # Load data
    print('\nLoading MNIST dataset...')
    train_dataset, test_loader = get_data_loaders(BATCH_SIZE)
    print(f'Total training samples: {len(train_dataset)}')
    print(f'Total test samples: {len(test_loader.dataset)}')

    # Partition data for clients (IID)
    print(f'\nPartitioning data into {NUM_CLIENTS} IID subsets...')
    client_data_dict = partition_data_iid(train_dataset, NUM_CLIENTS)

    for client_id, indices in client_data_dict.items():
        print(f'  Client {client_id}: {len(indices)} samples')

    # Initialize server with global model
    print('\nInitializing Federated Server...')
    global_model = MNISTCNN()
    server = FederatedServer(global_model, device)
    print(f'Global model parameters: {sum(p.numel() for p in global_model.parameters())}')

    # Initialize clients
    print(f'\nInitializing {NUM_CLIENTS} clients...')
    clients = []
    for client_id in range(NUM_CLIENTS):
        client = FederatedClient(
            client_id=client_id,
            dataset=train_dataset,
            indices=client_data_dict[client_id],
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            device=device
        )
        clients.append(client)
    print(f'All {NUM_CLIENTS} clients initialized')

    # Federated training loop
    print('\n' + '='*70)
    print('Starting Federated Training')
    print('='*70)

    start_time = time.time()

    for round_num in range(1, NUM_ROUNDS + 1):
        print(f'\n{"="*70}')
        print(f'Communication Round {round_num}/{NUM_ROUNDS}')
        print(f'{"="*70}')

        # 1. Server broadcasts global model to all clients
        print(f'\n[Round {round_num}] Broadcasting global model to clients...')
        global_model_copy = server.get_global_model()

        # 2. Each client performs local training
        print(f'[Round {round_num}] Clients performing local training...')
        client_updates = []

        for client in clients:
            # Client receives global model
            client.set_model(global_model_copy)

            # Client trains locally
            update = client.train_local(local_epochs=LOCAL_EPOCHS)
            client_updates.append(update)

            print(f'  Client {client.client_id}: Loss={update["loss"]:.4f}, '
                  f'Acc={update["accuracy"]:.2f}%, Samples={update["data_size"]}')

        # 3. Clients send model updates to server (secure parameter exchange)
        print(f'\n[Round {round_num}] Clients sending updates to server...')
        # In practice, this would involve serialization with torch.save/load
        # For simulation, we directly pass the parameters

        # 4. Server aggregates updates using FedAvg
        print(f'[Round {round_num}] Server aggregating updates (FedAvg)...')
        server.aggregate_fedavg(client_updates)

        # 5. Evaluate global model
        print(f'[Round {round_num}] Evaluating global model...')
        test_loss, test_acc = server.evaluate_global_model(test_loader)

        # Calculate average client metrics
        avg_client_loss = np.mean([u['loss'] for u in client_updates])
        avg_client_acc = np.mean([u['accuracy'] for u in client_updates])

        print(f'\n{"="*70}')
        print(f'Round {round_num} Results:')
        print(f'{"="*70}')
        print(f'  Avg Client Loss: {avg_client_loss:.4f}')
        print(f'  Avg Client Accuracy: {avg_client_acc:.2f}%')
        print(f'  Global Test Loss: {test_loss:.4f}')
        print(f'  Global Test Accuracy: {test_acc:.2f}%')
        print(f'{"="*70}')

        # Save checkpoint
        if round_num % 5 == 0 or round_num == NUM_ROUNDS:
            checkpoint_path = f'federated_model_round_{round_num}.pth'
            server.save_global_model(checkpoint_path)
            print(f'\nCheckpoint saved: {checkpoint_path}')

    # Training complete
    elapsed_time = time.time() - start_time
    print('\n' + '='*70)
    print('Federated Training Completed!')
    print('='*70)
    print(f'Total time: {elapsed_time:.2f} seconds')
    print(f'Final global test accuracy: {test_acc:.2f}%')
    print('='*70)

    # Save final model
    server.save_global_model('federated_model_final.pth')
    print('\nFinal model saved as: federated_model_final.pth')

    # Compare with centralized learning target
    print('\nComparison with Level 1 (Centralized Learning):')
    print(f'  Centralized target: ≥98%')
    print(f'  Federated achieved: {test_acc:.2f}%')
    if test_acc >= 98.0:
        print('  Status: Federated learning matched centralized performance!')
    else:
        print('  Status: Performance gap exists (consider more rounds)')


if __name__ == '__main__':
    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    main()
