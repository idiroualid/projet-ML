import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


###############################################################################
# 1) CHARGEMENT DU DATASET D'ENTRAÎNEMENT
###############################################################################
with open("dataset_images_train", "rb") as fo:
    d = pickle.load(fo, encoding='bytes')

data = d["data"]               # forme (N, 3072)
labels = np.array(d["target"]) # forme (N,)

print("Nombre total d'images :", data.shape[0])  # Normalement 20000

###############################################################################
# 2) AFFICHAGE D'UNE IMAGE, FONCTION ET TSNE (idem code initial)
###############################################################################
img0 = data[0].reshape(3, 32, 32).transpose((1, 2, 0))
plt.imshow(img0.astype('uint8'))
plt.axis("off")
plt.title(f"Première image (label={labels[0]})")
plt.show()

def show_images_for_class(class_num, n_images=10):
    indices = np.where(labels == class_num)[0]
    selected = indices[:n_images]
    plt.figure(figsize=(12, 2))
    for i, idx in enumerate(selected):
        img = data[idx].reshape(3, 32, 32).transpose((1, 2, 0))
        plt.subplot(1, n_images, i + 1)
        plt.imshow(img.astype('uint8'))
        plt.axis("off")
    plt.suptitle(f"Exemples de la classe {class_num}")
    plt.show()

# show_images_for_class(0)

nb_images_plot = 3000
X_sample = data[:nb_images_plot]
y_sample = labels[:nb_images_plot]
from sklearn.manifold import TSNE
tsne = TSNE(n_components=2, random_state=42)
X_tsne = tsne.fit_transform(X_sample)
plt.figure(figsize=(8, 6))
for class_num in range(10):
    pts = X_tsne[y_sample == class_num]
    plt.scatter(pts[:, 0], pts[:, 1], label=f"Classe {class_num}", alpha=0.7)
plt.legend()
plt.title("Projection TSNE de 3000 images")
plt.show()

###############################################################################
# 3) CRÉATION D'UN SOUS-ENSEMBLE POUR TESTER LE KNN (pour accélérer le calcul)
###############################################################################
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
X_train_knn_scaled = scaler.transform(X_train_knn)
X_val_knn_scaled   = scaler.transform(X_val_knn)

###############################################################################
# 5) KNN "COSINE + VOTE EXPONENCIEL" (SAME CODE)
###############################################################################
class KNNClassifierCosineExp2:
    """
    KNN "from scratch" utilisant la distance cosinus, avec vote pondéré par:
      poids = exp(- (distance^2) / sigma)
    Après PCA, les vecteurs sont normalisés à l'unité.
    La distance est calculée par : distance = 1 - dot_product.
    """
    def __init__(self, k=5, sigma=0.1):
        self.k = k
        self.sigma = sigma
        self.X_train = None
        self.y_train = None

    def fit(self, X, y):
        # Normalisation des vecteurs d'entraînement
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-10
        self.X_train = X / norms
        self.y_train = y

    def predict(self, X_test):
        y_pred = []
        norms_test = np.linalg.norm(X_test, axis=1, keepdims=True) + 1e-10
        X_test_norm = X_test / norms_test
        
        for x in X_test_norm:
            dot_products = np.dot(self.X_train, x)
            cos_dist = 1 - dot_products  # distance cosinus
            knn_idx = np.argsort(cos_dist)[:self.k]
            knn_labels = self.y_train[knn_idx]
            knn_distances = cos_dist[knn_idx]

            # Poids exponentiels
            weights = np.exp(- (knn_distances**2) / self.sigma)

            vote_dict = {}
            for label, weight in zip(knn_labels, weights):
                vote_dict[label] = vote_dict.get(label, 0) + weight

            # Label qui a la somme de poids la plus élevée
            best_label = max(vote_dict, key=vote_dict.get)
            y_pred.append(best_label)

        return np.array(y_pred)

###############################################################################
# 6) BOUCLE K=1..20, AFFICHE L'ACCURACY POUR CHAQUE K
###############################################################################
best_dim = 200
best_sigma = 0.2

k_range = range(1, 21)
accuracy_per_k = []

pca_final = PCA(n_components=best_dim, whiten=True, random_state=42)
pca_final.fit(X_train_knn_scaled)
X_train_pca_final = pca_final.transform(X_train_knn_scaled)
X_val_pca_final   = pca_final.transform(X_val_knn_scaled)

print("Évaluation de k=1 à 20 ...")
for k in k_range:
    knn_temp = KNNClassifierCosineExp2(k=k, sigma=best_sigma)
    knn_temp.fit(X_train_pca_final, y_train_knn)
    y_val_pred_temp = knn_temp.predict(X_val_pca_final)
    acc_temp = np.mean(y_val_pred_temp == y_val_knn)
    accuracy_per_k.append(acc_temp)
    print(f"k = {k} => Accuracy = {acc_temp:.4f}")

best_index = np.argmax(accuracy_per_k)
best_k_value = list(k_range)[best_index]
best_acc = accuracy_per_k[best_index]

# Courbe
plt.figure()
plt.plot(list(k_range), accuracy_per_k, marker='o')
plt.title(f"KNN CosineExp2, PCA={best_dim}, sigma={best_sigma}")
plt.xlabel("k")
plt.ylabel("Précision")
plt.grid(True)
plt.annotate(f"Best: k={best_k_value}, acc={best_acc:.4f}",
             xy=(best_k_value, best_acc),
             xytext=(best_k_value+0.2, best_acc+0.01),
             arrowprops=dict(facecolor='black', shrink=0.05))
plt.show()

print(f"\nMeilleur k trouvé = {best_k_value} avec précision = {best_acc:.4f}")
print(f"Meilleur sigma = {best_sigma}")

###############################################################################
# 7) APPLICATION SUR LE TEST
###############################################################################
with open("data_images_test",'rb') as fo:
    TEST = pickle.load(fo,encoding='bytes')

X_test = TEST["data"]

# (Optionnel) On peut repasser un PCA + normalisation
# ou on peut entraîner un nouveau KNN si vous le souhaitez
# Ci-dessous on fait un KNN final avec best_k_value
Knn_final = KNNClassifierCosineExp2(k=best_k_value, sigma=best_sigma)

# On réentraine sur le jeu ENTIER (train + val) ou juste train, au choix
# ICI, on va juste combiner X_train_knn_scaled + X_val_knn_scaled
X_full_knn_scaled = np.concatenate([X_train_knn_scaled, X_val_knn_scaled], axis=0)
y_full_knn = np.concatenate([y_train_knn, y_val_knn], axis=0)

# PCA sur X_full_knn_scaled
pca_final_2 = PCA(n_components=best_dim, whiten=True, random_state=42)
pca_final_2.fit(X_full_knn_scaled)
X_full_pca = pca_final_2.transform(X_full_knn_scaled)

# Fit final
Knn_final.fit(X_full_pca, y_full_knn)

# Transformation du test
X_test_scaled = scaler.transform(X_test)
X_test_pca    = pca_final_2.transform(X_test_scaled)

prediction_final = Knn_final.predict(X_test_pca)

df = pd.DataFrame(prediction_final.astype(np.float64))
df.to_csv("images_test_predictions.csv", index=False, header=False, float_format="%.18e")

print("\nFichier 'images_test_predictions.csv' généré avec succès !")
