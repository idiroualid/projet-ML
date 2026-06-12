import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

# Chargement des données d'entraînement
with open("dataset_images_train", 'rb') as f:
    dataset = pickle.load(f, encoding='bytes')

X = dataset["data"]
y = dataset["target"]

# Division en ensemble d'entraînement et de validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=90)

# Normalisation
mean_train, std_train = X_train.mean(axis=0), X_train.std(axis=0)
X_train = (X_train - mean_train) / std_train
X_val = (X_val - mean_train) / std_train

# Chargement des données de test
with open("data_images_test", 'rb') as f:
    test_dataset = pickle.load(f, encoding='bytes')
X_test = test_dataset["data"]
X_test = (X_test - mean_train) / std_train

# Conversion en tenseurs PyTorch
X_train_tensor = torch.tensor(X_train).float()
y_train_tensor = torch.tensor(y_train).long().squeeze()
X_val_tensor = torch.tensor(X_val).float()
y_val_tensor = torch.tensor(y_val).long().squeeze()
X_test_tensor = torch.tensor(X_test).float()

# Création des DataLoaders
train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=64, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val_tensor, y_val_tensor), batch_size=64)

# Définition du modèle de régression logistique
class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LogisticRegressionModel, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear(x)

input_dim = X_train.shape[1]
output_dim = len(np.unique(y_train))
model = LogisticRegressionModel(input_dim, output_dim)

# Fonction de perte et optimiseur
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.1)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

# Entraînement du modèle avec régularisation L2
l2_lambda = 0.001
num_epochs = 50

for epoch in range(num_epochs):
    model.train()
    for batch_features, batch_labels in train_loader:
        optimizer.zero_grad()
        logits = model(batch_features)
        loss = loss_fn(logits, batch_labels)
        l2_penalty = l2_lambda * torch.sum(model.linear.weight ** 2)
        total_loss = loss + l2_penalty
        total_loss.backward()
        optimizer.step()
    scheduler.step()

    # Validation
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for batch_features, batch_labels in val_loader:
            logits = model(batch_features)
            _, predictions = torch.max(logits, dim=1)
            total += batch_labels.size(0)
            correct += (predictions == batch_labels).sum().item()
        val_accuracy = 100 * correct / total
        print(f"Epoch {epoch+1}, Loss: {total_loss.item():.4f}, Validation Accuracy: {val_accuracy:.2f}%")

# Prédictions sur les données de test
model.eval()
with torch.no_grad():
    test_logits = model(X_test_tensor)
    _, test_predictions = torch.max(test_logits, dim=1)
    np.savetxt("images_test_predictions.csv", test_predictions.numpy(), fmt='%d')
