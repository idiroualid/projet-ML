import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import pandas as pd
from sklearn.preprocessing import StandardScaler

###############################################################################
# 1) CHARGEMENT DU DATASET D'ENTRAÎNEMENT
###############################################################################
with open("dataset_images_train", "rb") as fo:
    d = pickle.load(fo, encoding='bytes')

# On suppose que le dictionnaire contient "data" et "target"
data = d["data"]               # forme (N, 3072)
labels = np.array(d["target"]) # forme (N,)

print("Nombre total d'images :", data.shape[0])  # Normalement 20000

###############################################################################
# 2) VISUALISATIONS INITIALES (facultatif)
###############################################################################

# 3.1 Affichage de la première image
img0 = data[0].reshape(3, 32, 32).transpose((1,2,0))
plt.imshow(img0.astype('uint8'))
plt.axis("off")
plt.title(f"Première image (label={labels[0]})")
plt.show()

# 3.2 Une fonction qui affiche 10 images d'une classe donnée
def show_images_for_class(class_num, n_images=10):
    indices = np.where(labels == class_num)[0]
    selected = indices[:n_images]
    plt.figure(figsize=(12,2))
    for i, idx in enumerate(selected):
        img = data[idx].reshape(3,32,32).transpose((1,2,0))
        plt.subplot(1, n_images, i+1)
        plt.imshow(img.astype('uint8'))
        plt.axis("off")
    plt.suptitle(f"Exemples de la classe {class_num}")
    plt.show()
# Exemple d'utilisation
show_images_for_class(0)

# 3.3 Affichage de la projection TSNE (sur 3000 images) pour illustration
nb_images_plot = 3000
X_sample = data[:nb_images_plot]
y_sample = labels[:nb_images_plot]

tsne = TSNE(n_components=2, random_state=42)
X_tsne = tsne.fit_transform(X_sample)

plt.figure(figsize=(8,6))
for class_num in range(10):
    pts = X_tsne[y_sample == class_num]
    plt.scatter(pts[:,0], pts[:,1], label=f"Classe {class_num}", alpha=0.7)
plt.legend()
plt.title("Projection TSNE de 3000 images")
plt.show()

# 3) SÉPARATION D'UN SOUS-ENSEMBLE + TRAIN/VALIDATION
#    On réduit la taille des données pour des tests rapides
# On garde 50% des données totales dans X_entrainment_small
# puis on sépare en 80% (train) / 20% (val)
X_small, _, y_small, _ = train_test_split(
    data, labels,
    test_size=0.8,   # on garde 20%
    random_state=42,
    stratify=labels
)
print("Taille du sous-ensemble X_small :", X_small.shape)

X_train_knn, X_val_knn, y_train_knn, y_val_knn = train_test_split(
    X_small, y_small,
    test_size=0.2,   # 80% train, 20% val
    random_state=42,
    stratify=y_small
)
print("Taille X_train_knn :", X_train_knn.shape)
print("Taille X_val_knn   :", X_val_knn.shape)

###############################################################################
# 4) STANDARDISATION
###############################################################################
scaler = StandardScaler()
scaler.fit(X_train_knn)

print("Taille de l'ensemble d'entraînement :", X_train_knn.shape)
print("Taille de l'ensemble de validation  :", X_val_knn.shape)

###############################################################################
# 4) NORMALISATION (centrer-réduire) : mean / std sur l'ensemble d'entraînement

mean = X_train_knn.mean(axis=0)
std  = X_train_knn.std(axis=0) + 1e-10  # pour éviter division par 0

X_entrainment = (X_train_knn - mean) / std
X_validation  = (X_val_knn  - mean) / std

###############################################################################
# 5) FONCTIONS KNN (DISTANCE EUCLIDIENNE & VOTE MAJORITAIRE)

def neighbors(X_train, y_label, x_test, k):
    """Retourne les k plus proches voisins (leurs labels) de x_test."""
    # Distances euclidiennes (version vectorisée avec np.linalg.norm)
    distances = np.linalg.norm(X_train - x_test, axis=1)
    # Indices triés des plus proches
    indices_tries = np.argsort(distances)
    plus_proche = y_label[indices_tries][:k]
    return plus_proche

def prediction(voisins):
    """Retourne le label le plus fréquent parmi les voisins."""
    values, counts = np.unique(voisins, return_counts=True)
    return values[np.argmax(counts)]

def evaluation(X_train, Y_train, X_valid, Y_valid, k):
    """Calcule la précision sur le jeu de validation pour un k donné."""
    correct = 0
    for i in tqdm(range(X_valid.shape[0]), desc=f"Éval k={k}", leave=False):
        voisins_k = neighbors(X_train, Y_train, X_valid[i], k)
        pred_label = prediction(voisins_k)
        if pred_label == Y_valid[i]:
            correct += 1
    return correct / X_valid.shape[0]

###############################################################################
# 6) BOUCLE SUR k=1..20 POUR TROUVER LE MEILLEUR k

k_values = range(1, 21)
accuracies = []

print("Recherche du meilleur k (1 à 20) ...")
for k in k_values:
    acc_k = evaluation(X_entrainment, y_train_knn, X_validation, y_val_knn, k)
    accuracies.append(acc_k)
    print(f"k={k}, Accuracy={acc_k:.4f}")

best_index = np.argmax(accuracies)
best_k     = list(k_values)[best_index]
best_acc   = accuracies[best_index]
print(f"\nMeilleur k trouvé = {best_k} avec précision={best_acc:.4f}")

###############################################################################
# 7) PRÉDICTION SUR LES DONNÉES DE TEST ET GÉNÉRATION DU CSV

# On charge les 10000 images de test
with open("data_images_test", 'rb') as fo:
    TEST = pickle.load(fo, encoding='bytes')
X_test = TEST["data"]

# On applique la même normalisation (mean, std) sur X_test
X_test = (X_test - mean) / std

# On applique le kNN avec best_k
results = np.zeros((X_test.shape[0]))

print("\nPrédiction sur les données de test...")
for i in tqdm(range(X_test.shape[0])):
    voisins_k = neighbors(X_entrainment, y_train_knn, X_test[i], best_k)
    results[i] = prediction(voisins_k)

df_results = pd.DataFrame(results)
df_results.to_csv("images_test_predictions.csv", index=False, header=False)
print("Fichier 'images_test_predictions.csv' généré avec succès !")
