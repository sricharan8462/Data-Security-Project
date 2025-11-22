"""
Level 3 - Robust Federated Learning with Attack Detection
Implementation of defense mechanisms against malicious clients
Target: ≥95% accuracy after 10 rounds despite attacks
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
import copy
import time
from collections import defaultdict


class MNISTCNN(nn.Module):
    """Same CNN architecture from previous levels"""
    def __init__(self):
        super(MNISTCNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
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
    """Partition MNIST dataset into IID subsets"""
    num_items = len(dataset)
    items_per_client = num_items // num_clients
    client_dict = {}
    all_indices = np.arange(num_items)
    np.random.shuffle(all_indices)

    for client_id in range(num_clients):
        start_idx = client_id * items_per_client
        end_idx = start_idx + items_per_client
        client_dict[client_id] = all_indices[start_idx:end_idx].tolist()

    return client_dict


def flatten_model_params(state_dict):
    """
    Flatten model parameters into a 1D tensor for distance computation

    Args:
        state_dict: Model state dictionary

    Returns:
        torch.Tensor: Flattened parameters
    """
    params = []
    for key in sorted(state_dict.keys()):
        params.append(state_dict[key].flatten())
    return torch.cat(params)


def compute_euclidean_distance(params1, params2):
    """
    Compute Euclidean distance between two parameter sets

    Args:
        params1, params2: Model state dictionaries or flattened tensors

    Returns:
        float: Euclidean distance
    """
    if isinstance(params1, dict):
        params1 = flatten_model_params(params1)
    if isinstance(params2, dict):
        params2 = flatten_model_params(params2)

    return torch.norm(params1 - params2, p=2).item()


def compute_cosine_similarity(params1, params2):
    """
    Compute cosine similarity between two parameter sets

    Args:
        params1, params2: Model state dictionaries or flattened tensors

    Returns:
        float: Cosine similarity (-1 to 1)
    """
    if isinstance(params1, dict):
        params1 = flatten_model_params(params1)
    if isinstance(params2, dict):
        params2 = flatten_model_params(params2)

    cos_sim = torch.nn.functional.cosine_similarity(
        params1.unsqueeze(0), params2.unsqueeze(0)
    ).item()

    return cos_sim


def compute_median_params(client_updates):
    """
    Compute element-wise median of client parameters

    Args:
        client_updates: List of client update dictionaries

    Returns:
        dict: Median parameters
    """
    # Get all parameter keys
    keys = client_updates[0]['model_parameters'].keys()
    median_params = {}

    for key in keys:
        # Stack all client parameters for this key
        stacked = torch.stack([
            update['model_parameters'][key]
            for update in client_updates
        ])
        # Compute median
        median_params[key] = torch.median(stacked, dim=0)[0]

    return median_params


class RobustFederatedClient:
    """
    Enhanced Federated Client with malicious behavior simulation
    """
    def __init__(self, client_id, dataset, indices, batch_size=64,
                 learning_rate=0.001, device='cpu', is_malicious=False,
                 attack_type='random'):
        self.client_id = client_id
        self.device = device
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.is_malicious = is_malicious
        self.attack_type = attack_type  # 'random' or 'scaled'

        # Create local dataset
        self.dataset = Subset(dataset, indices)
        self.data_loader = DataLoader(
            self.dataset, batch_size=batch_size, shuffle=True
        )

        self.model = None
        self.optimizer = None
        self.criterion = nn.CrossEntropyLoss()

    def set_model(self, global_model):
        """Receive global model from server"""
        self.model = copy.deepcopy(global_model).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

    def train_local(self, local_epochs=2):
        """
        Train locally and return updates
        If malicious, corrupt the model parameters
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        # Normal training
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

        # Get model parameters
        model_params = copy.deepcopy(self.model.state_dict())

        # If malicious, corrupt the parameters
        if self.is_malicious:
            model_params = self._corrupt_parameters(model_params)

        return {
            'client_id': self.client_id,
            'loss': avg_loss,
            'accuracy': accuracy,
            'data_size': len(self.dataset),
            'model_parameters': model_params,
            'is_malicious': self.is_malicious
        }

    def _corrupt_parameters(self, params):
        """
        Corrupt model parameters based on attack type

        Args:
            params: Original model parameters

        Returns:
            dict: Corrupted parameters
        """
        corrupted_params = {}

        if self.attack_type == 'random':
            # Random noise attack: Replace with random values
            for key, value in params.items():
                corrupted_params[key] = torch.randn_like(value)

        elif self.attack_type == 'scaled':
            # Scaled attack: Multiply parameters by large factor
            scale_factor = 10.0
            for key, value in params.items():
                corrupted_params[key] = value * scale_factor

        return corrupted_params

    def get_data_size(self):
        """Return size of local dataset"""
        return len(self.dataset)

    def turn_malicious(self, attack_type='random'):
        """Turn client malicious during training"""
        self.is_malicious = True
        self.attack_type = attack_type
        print(f'  >>> Client {self.client_id} turned MALICIOUS ({attack_type} attack)')


class RobustFederatedServer:
    """
    Robust Federated Server with Attack Detection and Mitigation
    """
    def __init__(self, model, device='cpu', detection_threshold_factor=2.0,
                 malicious_weight_factor=0.1, use_trimmed_mean=True):
        self.global_model = model.to(device)
        self.device = device
        self.detection_threshold_factor = detection_threshold_factor  # T = mean + factor * std
        self.malicious_weight_factor = malicious_weight_factor  # α = 0.1
        self.use_trimmed_mean = use_trimmed_mean

        # Attack detection history
        self.detected_malicious_clients = set()
        self.detection_history = defaultdict(list)
        self.round_history = []

    def detect_malicious_clients(self, client_updates):
        """
        Detect malicious clients using distance-based anomaly detection

        Args:
            client_updates: List of client update dictionaries

        Returns:
            list: IDs of detected malicious clients
        """
        if len(client_updates) < 3:
            return []

        # Compute median of all client parameters
        median_params = compute_median_params(client_updates)

        # Compute distances and similarities for each client
        distances = []
        similarities = []

        for update in client_updates:
            client_params = update['model_parameters']

            # Euclidean distance to median
            distance = compute_euclidean_distance(client_params, median_params)
            distances.append(distance)

            # Cosine similarity to median
            similarity = compute_cosine_similarity(client_params, median_params)
            similarities.append(similarity)

        # Compute detection threshold: mean + 2*std
        distances_array = np.array(distances)
        mean_distance = np.mean(distances_array)
        std_distance = np.std(distances_array)
        threshold = mean_distance + self.detection_threshold_factor * std_distance

        # Detect outliers
        detected_malicious = []
        for i, (update, distance, similarity) in enumerate(zip(client_updates, distances, similarities)):
            client_id = update['client_id']

            # Detection criteria: distance > threshold
            if distance > threshold:
                detected_malicious.append(client_id)
                self.detected_malicious_clients.add(client_id)

            # Store detection metrics
            self.detection_history[client_id].append({
                'distance': distance,
                'similarity': similarity,
                'threshold': threshold,
                'detected': distance > threshold
            })

        return detected_malicious

    def aggregate_robust(self, client_updates, aggregation_method='weighted_fedavg'):
        """
        Robust aggregation with attack mitigation

        Args:
            client_updates: List of client updates
            aggregation_method: 'weighted_fedavg', 'exclude_malicious', or 'trimmed_mean'

        Returns:
            None (updates global model in place)
        """
        # Detect malicious clients
        detected_malicious = self.detect_malicious_clients(client_updates)

        if aggregation_method == 'weighted_fedavg':
            # FedAvg with reduced weight for malicious clients
            self._aggregate_weighted_fedavg(client_updates, detected_malicious)

        elif aggregation_method == 'exclude_malicious':
            # Exclude detected malicious clients completely
            self._aggregate_exclude_malicious(client_updates, detected_malicious)

        elif aggregation_method == 'trimmed_mean':
            # Trimmed mean aggregation (ignore top/bottom 10%)
            self._aggregate_trimmed_mean(client_updates)

        return detected_malicious

    def _aggregate_weighted_fedavg(self, client_updates, detected_malicious):
        """
        FedAvg with reduced weight for detected malicious clients
        """
        total_data_size = sum(update['data_size'] for update in client_updates)
        global_state_dict = self.global_model.state_dict()
        aggregated_state_dict = {}

        # Initialize
        for key in global_state_dict.keys():
            aggregated_state_dict[key] = torch.zeros_like(global_state_dict[key])

        # Weighted averaging
        for update in client_updates:
            client_id = update['client_id']
            client_params = update['model_parameters']
            base_weight = update['data_size'] / total_data_size

            # Reduce weight if malicious
            if client_id in detected_malicious:
                weight = base_weight * self.malicious_weight_factor
            else:
                weight = base_weight

            for key in aggregated_state_dict.keys():
                aggregated_state_dict[key] += weight * client_params[key]

        # Normalize if malicious clients had reduced weight
        if detected_malicious:
            total_weight = 0
            for update in client_updates:
                client_id = update['client_id']
                base_weight = update['data_size'] / total_data_size
                if client_id in detected_malicious:
                    total_weight += base_weight * self.malicious_weight_factor
                else:
                    total_weight += base_weight

            for key in aggregated_state_dict.keys():
                aggregated_state_dict[key] /= total_weight

        self.global_model.load_state_dict(aggregated_state_dict)

    def _aggregate_exclude_malicious(self, client_updates, detected_malicious):
        """
        Exclude detected malicious clients from aggregation
        """
        # Filter out malicious clients
        benign_updates = [
            u for u in client_updates
            if u['client_id'] not in detected_malicious
        ]

        if not benign_updates:
            print("WARNING: All clients detected as malicious! Using all updates.")
            benign_updates = client_updates

        # Standard FedAvg on benign clients
        total_data_size = sum(u['data_size'] for u in benign_updates)
        global_state_dict = self.global_model.state_dict()
        aggregated_state_dict = {}

        for key in global_state_dict.keys():
            aggregated_state_dict[key] = torch.zeros_like(global_state_dict[key])

        for update in benign_updates:
            weight = update['data_size'] / total_data_size
            for key in aggregated_state_dict.keys():
                aggregated_state_dict[key] += weight * update['model_parameters'][key]

        self.global_model.load_state_dict(aggregated_state_dict)

    def _aggregate_trimmed_mean(self, client_updates):
        """
        Trimmed Mean aggregation: ignore top and bottom 10% per layer
        """
        global_state_dict = self.global_model.state_dict()
        aggregated_state_dict = {}
        trim_ratio = 0.1

        for key in global_state_dict.keys():
            # Stack all client parameters for this layer
            stacked = torch.stack([
                update['model_parameters'][key]
                for update in client_updates
            ])

            # Compute trimmed mean
            num_clients = len(client_updates)
            num_trim = int(num_clients * trim_ratio)

            if num_trim > 0:
                # Sort along client dimension
                sorted_params, _ = torch.sort(stacked, dim=0)
                # Remove top and bottom
                trimmed = sorted_params[num_trim:-num_trim]
                # Compute mean
                aggregated_state_dict[key] = torch.mean(trimmed, dim=0)
            else:
                # If too few clients, just use mean
                aggregated_state_dict[key] = torch.mean(stacked, dim=0)

        self.global_model.load_state_dict(aggregated_state_dict)

    def get_global_model(self):
        """Return copy of global model"""
        return copy.deepcopy(self.global_model)

    def evaluate_global_model(self, test_loader):
        """Evaluate global model on test set"""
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
        """Save global model"""
        torch.save(self.global_model.state_dict(), filepath)

    def print_detection_summary(self):
        """Print summary of attack detection"""
        print(f'\n{"="*70}')
        print('Attack Detection Summary:')
        print(f'{"="*70}')
        print(f'Total malicious clients detected: {len(self.detected_malicious_clients)}')
        if self.detected_malicious_clients:
            print(f'Detected client IDs: {sorted(list(self.detected_malicious_clients))}')
        print(f'{"="*70}')


def get_data_loaders(batch_size=64):
    """Load MNIST dataset"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_dataset, test_loader


def main():
    """Main Robust Federated Learning Training"""
    # Hyperparameters
    NUM_CLIENTS = 10
    NUM_ROUNDS = 10
    LOCAL_EPOCHS = 2
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001
    MALICIOUS_CLIENT_ID = 0  # Client to turn malicious
    ATTACK_START_ROUND = 5   # Round when attack starts
    ATTACK_TYPE = 'random'    # 'random' or 'scaled'
    AGGREGATION_METHOD = 'weighted_fedavg'  # 'weighted_fedavg', 'exclude_malicious', 'trimmed_mean'

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print('='*70)
    print('Robust Federated Learning with Attack Detection')
    print('='*70)
    print(f'Device: {device}')
    print(f'Number of clients: {NUM_CLIENTS}')
    print(f'Communication rounds: {NUM_ROUNDS}')
    print(f'Local epochs per round: {LOCAL_EPOCHS}')
    print(f'Malicious client: Client {MALICIOUS_CLIENT_ID}')
    print(f'Attack starts at: Round {ATTACK_START_ROUND}')
    print(f'Attack type: {ATTACK_TYPE}')
    print(f'Aggregation method: {AGGREGATION_METHOD}')
    print(f'Target accuracy: ≥95%')
    print('='*70)

    # Load data
    print('\nLoading MNIST dataset...')
    train_dataset, test_loader = get_data_loaders(BATCH_SIZE)

    # Partition data
    print(f'Partitioning data into {NUM_CLIENTS} IID subsets...')
    client_data_dict = partition_data_iid(train_dataset, NUM_CLIENTS)

    # Initialize server
    print('\nInitializing Robust Federated Server...')
    global_model = MNISTCNN()
    server = RobustFederatedServer(
        global_model,
        device,
        detection_threshold_factor=2.0,
        malicious_weight_factor=0.1,
        use_trimmed_mean=True
    )

    # Initialize clients
    print(f'Initializing {NUM_CLIENTS} clients...')
    clients = []
    for client_id in range(NUM_CLIENTS):
        client = RobustFederatedClient(
            client_id=client_id,
            dataset=train_dataset,
            indices=client_data_dict[client_id],
            batch_size=BATCH_SIZE,
            learning_rate=LEARNING_RATE,
            device=device,
            is_malicious=False,
            attack_type=ATTACK_TYPE
        )
        clients.append(client)

    # Federated training loop
    print('\n' + '='*70)
    print('Starting Robust Federated Training')
    print('='*70)

    start_time = time.time()

    for round_num in range(1, NUM_ROUNDS + 1):
        print(f'\n{"="*70}')
        print(f'Communication Round {round_num}/{NUM_ROUNDS}')
        print(f'{"="*70}')

        # Turn client malicious at specified round
        if round_num == ATTACK_START_ROUND:
            clients[MALICIOUS_CLIENT_ID].turn_malicious(attack_type=ATTACK_TYPE)

        # Broadcast global model
        print(f'\n[Round {round_num}] Broadcasting global model to clients...')
        global_model_copy = server.get_global_model()

        # Client local training
        print(f'[Round {round_num}] Clients performing local training...')
        client_updates = []

        for client in clients:
            client.set_model(global_model_copy)
            update = client.train_local(local_epochs=LOCAL_EPOCHS)
            client_updates.append(update)

            status = " [MALICIOUS]" if update['is_malicious'] else ""
            print(f'  Client {client.client_id}: Loss={update["loss"]:.4f}, '
                  f'Acc={update["accuracy"]:.2f}%{status}')

        # Server aggregation with attack detection
        print(f'\n[Round {round_num}] Server detecting attacks and aggregating...')
        detected = server.aggregate_robust(client_updates, aggregation_method=AGGREGATION_METHOD)

        if detected:
            print(f'  ⚠️  ATTACK DETECTED! Malicious clients: {detected}')
        else:
            print(f'  ✓ No attacks detected')

        # Evaluate global model
        print(f'[Round {round_num}] Evaluating global model...')
        test_loss, test_acc = server.evaluate_global_model(test_loader)

        # Statistics
        avg_client_loss = np.mean([u['loss'] for u in client_updates])
        avg_client_acc = np.mean([u['accuracy'] for u in client_updates])

        print(f'\n{"="*70}')
        print(f'Round {round_num} Results:')
        print(f'{"="*70}')
        print(f'  Avg Client Loss: {avg_client_loss:.4f}')
        print(f'  Avg Client Accuracy: {avg_client_acc:.2f}%')
        print(f'  Global Test Loss: {test_loss:.4f}')
        print(f'  Global Test Accuracy: {test_acc:.2f}%')
        print(f'  Detected Malicious: {len(detected)} clients')
        print(f'{"="*70}')

        # Save checkpoint
        if round_num % 5 == 0 or round_num == NUM_ROUNDS:
            checkpoint_path = f'robust_federated_model_round_{round_num}.pth'
            server.save_global_model(checkpoint_path)
            print(f'\nCheckpoint saved: {checkpoint_path}')

    # Training complete
    elapsed_time = time.time() - start_time

    print('\n' + '='*70)
    print('Robust Federated Training Completed!')
    print('='*70)
    print(f'Total time: {elapsed_time:.2f} seconds')
    print(f'Final global test accuracy: {test_acc:.2f}%')

    # Detection summary
    server.print_detection_summary()

    # Check target
    print(f'\nTarget Evaluation:')
    print(f'  Target: ≥95% accuracy')
    print(f'  Achieved: {test_acc:.2f}%')
    if test_acc >= 95.0:
        print(f'  Status: ✓ TARGET ACHIEVED!')
    else:
        print(f'  Status: ✗ Target not met')
    print('='*70)

    # Save final model
    server.save_global_model('robust_federated_model_final.pth')
    print('\nFinal model saved as: robust_federated_model_final.pth')


if __name__ == '__main__':
    # Set random seed
    torch.manual_seed(42)
    np.random.seed(42)

    main()
