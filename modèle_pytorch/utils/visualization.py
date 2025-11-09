import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix, classification_report
import io
from PIL import Image
import cv2
from pathlib import Path


def plot_to_tensor(figure):
    """
    Convertit un objet figure matplotlib en un tensor PyTorch.
    
    Args:
        figure (matplotlib.figure.Figure): Figure à convertir
        
    Returns:
        torch.Tensor: Tensor de la figure
    """
    buf = io.BytesIO()
    figure.savefig(buf, format='png')
    buf.seek(0)
    image = Image.open(buf)
    image = np.array(image)
    image = image[:, :, :3]  # Ignorer le canal alpha
    image = image.transpose(2, 0, 1)  # Convertir (H, W, C) en (C, H, W)
    image = torch.from_numpy(image)
    buf.close()
    plt.close(figure)
    return image


def plot_confusion_matrix(y_true, y_pred, class_names):
    """
    Crée et retourne une matrice de confusion sous forme de figure.
    
    Args:
        y_true: Labels réels
        y_pred: Labels prédits par le modèle
        class_names: Noms des classes
        
    Returns:
        matplotlib.figure.Figure: Figure de la matrice de confusion
    """
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title('Matrice de Confusion')
    ax.set_xlabel('Prédictions')
    ax.set_ylabel('Réalité')
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    return fig


def plot_metrics_history(history):
    """
    Crée et retourne une figure des métriques (loss, accuracy) par epoch.
    
    Args:
        history: Dictionnaire d'historique d'entraînement
        
    Returns:
        matplotlib.figure.Figure: Figure des courbes de loss et accuracy
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot loss
    ax1.set_title('Loss')
    ax1.plot(history['loss'], label='Train')
    ax1.plot(history['val_loss'], label='Validation')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # Plot accuracy
    ax2.set_title('Accuracy')
    ax2.plot(history['accuracy'], label='Train')
    ax2.plot(history['val_accuracy'], label='Validation')
    ax2.set_ylabel('Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.legend()
    
    plt.tight_layout()
    return fig


def visualize_video_sample(video_tensor, label=None, predicted=None, sample_frames=5):
    """
    Visualise un échantillon vidéo et retourne une figure.
    
    Args:
        video_tensor: Tensor de la vidéo (T, C, H, W)
        label: Label réel (optionnel)
        predicted: Label prédit (optionnel)
        sample_frames: Nombre de frames à afficher
        
    Returns:
        matplotlib.figure.Figure: Figure avec les frames de la vidéo
    """
    # S'assurer que video_tensor est sur CPU et convertir en numpy
    video = video_tensor.cpu().numpy()
    
    # Si la vidéo est au format (T, C, H, W)
    if video.ndim == 4 and video.shape[1] == 3:
        video = np.transpose(video, (0, 2, 3, 1))  # (T, C, H, W) -> (T, H, W, C)
    
    num_frames = video.shape[0]
    indices = np.linspace(0, num_frames - 1, sample_frames, dtype=int)
    
    fig, axes = plt.subplots(1, sample_frames, figsize=(15, 3))
    
    if sample_frames == 1:
        axes = [axes]
        
    for i, idx in enumerate(indices):
        # Normaliser pour l'affichage si nécessaire
        frame = video[idx]
        if frame.max() <= 1:
            frame = (frame * 255).astype(np.uint8)
        
        axes[i].imshow(frame)
        axes[i].set_title(f"Frame {idx}")
        axes[i].axis('off')
    
    if label is not None and predicted is not None:
        plt.suptitle(f"Label: {label}, Predicted: {predicted}")
    elif label is not None:
        plt.suptitle(f"Label: {label}")
    elif predicted is not None:
        plt.suptitle(f"Predicted: {predicted}")
        
    plt.tight_layout()
    return fig


def save_classification_report(y_true, y_pred, class_names, save_path):
    """
    Génère et sauvegarde un rapport de classification.
    
    Args:
        y_true: Labels réels
        y_pred: Labels prédits
        class_names: Noms des classes
        save_path: Chemin où sauvegarder le rapport
    """
    report = classification_report(y_true, y_pred, target_names=class_names)
    with open(save_path, 'w') as f:
        f.write(report)