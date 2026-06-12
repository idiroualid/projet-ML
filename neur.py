import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Reproductibilité
torch.manual_seed(42)
np.random.seed(42)

# Choix de l'appareil : GPU si disponible
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Appareil utilisé : {device}")

# Chargement du dataset
with open("dataset_images_train", 'rb') as f:
    data_dict = pickle.load(f, encoding='bytes')

X = data_dict["data"]
y = data_dict["target"]

# Split train/validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalisation
mean, std = X_train.mean(axis=0), X_train.std(axis=0)
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std

# Chargement des données test
with open("data_images_test", 'rb') as f:
    test_dict = pickle.load(f, encoding='bytes')

X_test = test_dict["data"]
X_test = (X_test - mean) / std

# Conversion en tenseurs
X_train_tensor = torch.tensor(X_train).float()
y_train_tensor = torch.tensor(y_train).long()
X_val_tensor = torch.tensor(X_val).float()
y_val_tensor = torch.tensor(y_val).long()
X_test_tensor = torch.tensor(X_test).float()

# DataLoaders
train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=64, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val_tensor, y_val_tensor), batch_size=64, shuffle=False)

# Modèle de réseau de neurones
class MLP(nn.Module):
    def __init__(self, input_dim, num_classes):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)

# Initialisation
input_dim = X_train.shape[1]
num_classes = len(np.unique(y_train))
model = MLP(input_dim, num_classes).to(device)

# Fonction de perte et optimiseur
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5, verbose=True)

# Entraînement avec patience pour early stopping
num_epochs = 100
early_stopping_patience = 10
best_val_loss = float('inf')
epochs_no_improve = 0

history = {"val_loss": [], "val_acc": []}

for epoch in range(num_epochs):
    model.train()
    for features, labels in train_loader:
        features, labels = features.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    # Validation
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for features, labels in val_loader:
            features, labels = features.to(device), labels.to(device)
            outputs = model(features)
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    val_loss = total_loss / len(val_loader)
    val_acc = 100 * correct / total
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    print(f"Epoch {epoch+1} | Validation Loss: {val_loss:.4f} | Accuracy: {val_acc:.2f}%")

    scheduler.step(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_model.pth")
        epochs_no_improve = 0
    else:
        epochs_no_improve += 1
        print(f"Aucune amélioration ({epochs_no_improve}/{early_stopping_patience})")

        if epochs_no_improve >= early_stopping_patience:
            print("Early stopping activé.")
            break

# Chargement du meilleur modèle
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

# Prédictions sur les données test
X_test_tensor = X_test_tensor.to(device)
with torch.no_grad():
    outputs = model(X_test_tensor)
    _, predicted = torch.max(outputs, 1)

# Export des prédictions
np.savetxt("images_test_predictions.csv", predicted.cpu().numpy(), fmt='%i')
print("Prédictions enregistrées dans images_test_predictions.csv")

# (Optionnel) Tracer les courbes
plt.plot(history["val_loss"], label="Loss")
plt.plot(history["val_acc"], label="Accuracy")
plt.title("Validation Loss & Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Valeur")
plt.legend()
plt.grid(True)
plt.show()
