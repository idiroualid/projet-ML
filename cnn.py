import pickle
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from PIL import Image

########################################
# 1. Fonctions de chargement et reshape


def load_pickle_data(filename):
    """Charge un fichier pickle contenant un dictionnaire avec les données."""
    with open(filename, 'rb') as f:
        data_dict = pickle.load(f, encoding='bytes')
    X = np.array(data_dict["data"])      # (N, 3072)
    y = data_dict.get("target", None)    # (N,) ou None si c'est le test
    if y is not None:
        y = np.array(y)
    return X, y

def reshape_images(X):
    N = X.shape[0]
    X_reshaped = X.reshape(N, 3, 32, 32)
    return X_reshaped

########################################
# 2. Dataset PyTorch
########################################

class ImageDataset(Dataset):
    def __init__(self, images, labels=None, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
        
    def __len__(self):
        return self.images.shape[0]
    
    def __getitem__(self, idx):
        # Convertir (3,32,32) en image PIL pour appliquer les transforms
        # On suppose que self.images est déjà en [3, 32, 32] (canaux, H, W)
        img_array = self.images[idx].transpose(1,2,0)
        img = Image.fromarray(img_array.astype('uint8'), mode='RGB')

        if self.transform:
            img = self.transform(img)

        if self.labels is not None:
            label = int(self.labels[idx])
            return img, label
        else:
            return img


# 3. Transformations de base

# On applique une augmentation légère pour le training
train_augmentation = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()  # convertit [0..255] → float [0..1]
])

# Pour la validation et le test, pas d'augmentation
test_augmentation = transforms.Compose([
    transforms.ToTensor()
])

# 4. Calcul du mean / std sur le training


def compute_mean_std(dataset):
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    mean = 0.0
    std = 0.0
    nb_samples = 0
    for data, _ in loader:
        batch_samples = data.size(0)
        # data shape: (batch, 3, 32, 32)
        data = data.view(batch_samples, data.size(1), -1)
        mean += data.mean(2).sum(0)
        std += data.std(2).sum(0)
        nb_samples += batch_samples
    mean /= nb_samples
    std /= nb_samples
    return mean, std

########################################
# 5. Modèle CNN amélioré
########################################

class BetterCNN(nn.Module):
    def __init__(self, num_classes=10):
        super(BetterCNN, self).__init__()
        # Augmentation du nb de canaux
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(128)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3   = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.5)

        # On termine par 2 couches fully-connected
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)  # (64,16,16)

        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)  # (128,8,8)

        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)  # (256,4,4)

        x = x.view(x.size(0), -1)  # flatten
        x = self.dropout(x)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)

        x = self.fc2(x)
        return x


# 6. Boucle d'entraînement + validation


def train_model(model, train_loader, valid_loader, device, num_epochs=80, patience=15):
    """
    num_epochs augmenté à 80 par défaut,
    patience=15 pour laisser + de temps avant l'early stopping.
    """
    criterion = nn.CrossEntropyLoss()
    # On ajoute un léger weight_decay pour de la régularisation L2
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    # Scheduler qui baisse le LR si la val_loss stagne
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5, verbose=True
    )
    
    best_val_loss = float('inf')
    best_model_path = "best_model.pth"
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix(loss=loss.item(), acc=100.0 * correct / total)
            
        epoch_loss = running_loss / total
        epoch_acc  = 100.0 * correct / total
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in valid_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_loss / val_total
        val_acc  = 100.0 * val_correct / val_total
        scheduler.step(val_loss)

        print(f"[Epoch {epoch+1}/{num_epochs}] "
              f"TrainLoss={epoch_loss:.4f} Acc={epoch_acc:.2f}% | "
              f"ValLoss={val_loss:.4f} Acc={val_acc:.2f}%")

        # Early Stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print("Early stopping activé.")
                break

    # Charger le meilleur modèle
    model.load_state_dict(torch.load(best_model_path))
    return model


# 7. Prédiction sur le test


def predict_test(model, test_loader, device):
    model.eval()
    predictions = []
    with torch.no_grad():
        for inputs in tqdm(test_loader, desc="Prédiction sur le test"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            predictions.extend(predicted.cpu().numpy())
    return np.array(predictions)


# 8. Script global


# Sélection du device (GPU si dispo)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Utilisation du device :", device)

# 8.1 Chargement des données d'entraînement
train_file = "dataset_images_train"
X_train_raw, y_train = load_pickle_data(train_file)
X_train_images = reshape_images(X_train_raw)  # shape (N, 3, 32, 32)

# 8.2 Dataset temporaire pour calculer mean/std
temp_dataset = ImageDataset(X_train_images, y_train, transform=test_augmentation)
mean, std = compute_mean_std(temp_dataset)
print("Mean par canal:", mean.tolist())
print("Std par canal :", std.tolist())

# 8.3 Création des transformations finales (avec normalisation)
train_transform_norm = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean.tolist(), std.tolist())
])
test_transform_norm = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean.tolist(), std.tolist())
])

# 8.4 Création du dataset complet
full_dataset = ImageDataset(X_train_images, y_train, transform=train_transform_norm)
total_size = len(full_dataset)
val_size = int(0.2 * total_size)
train_size = total_size - val_size

# 8.5 Division Train/Validation (80/20)
train_dataset, valid_dataset = random_split(full_dataset, [train_size, val_size])

# 8.6 DataLoaders
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
valid_loader = DataLoader(valid_dataset, batch_size=128, shuffle=False, num_workers=2)

# 8.7 Initialisation + Entraînement du CNN
model = BetterCNN(num_classes=10).to(device)
model = train_model(model, train_loader, valid_loader, device, num_epochs=120, patience=15)

# 8.8 Chargement du test
test_file = "data_images_test"
X_test_raw, _ = load_pickle_data(test_file)
X_test_images = reshape_images(X_test_raw)
test_dataset = ImageDataset(X_test_images, transform=test_transform_norm)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)

# 8.9 Prédictions finales
predictions = predict_test(model, test_loader, device)

# 8.10 Sauvegarde des prédictions CSV
output_csv = "images_test_predictions.csv"
np.savetxt(output_csv, predictions, fmt='%d')
print(f"Prédictions sauvegardées dans {output_csv}")
