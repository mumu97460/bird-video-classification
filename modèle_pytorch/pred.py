#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import yaml
import torch
import numpy as np
import argparse
import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import torchvision.transforms as transforms
import time

# Importations locales
from data.dataset import format_frames, frames_from_video_file, get_data_loaders
from models.video_classifier import get_model
from utils.visualization import visualize_video_sample

def load_config(config_path):
    """Charge la configuration à partir d'un fichier YAML."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def load_model(model, checkpoint_path, device):
    """Charge les poids d'un modèle à partir d'un checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model

def preprocess_video(video_path, n_frames=10, height=224, width=224, frame_step=15):
    """
    Prétraite une vidéo pour l'inférence.
    
    Args:
        video_path: Chemin vers la vidéo
        n_frames: Nombre de frames à extraire
        height: Hauteur des frames
        width: Largeur des frames
        frame_step: Pas entre les frames
        
    Returns:
        Tensor vidéo prétraité prêt pour l'inférence
    """
    # Extraire les frames de la vidéo
    frames = frames_from_video_file(video_path, n_frames, (height, width), frame_step)
    
    # Transformer en tenseur
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Appliquer les transformations à chaque frame
    video_transformed = []
    for frame in frames:
        frame_tensor = transform(frame)
        video_transformed.append(frame_tensor)
    
    video_tensor = torch.stack(video_transformed)
    
    # Ajouter une dimension batch
    video_tensor = video_tensor.unsqueeze(0)  # Shape: [1, T, C, H, W]
    
    return video_tensor, frames

def predict_video(model, video_path, config, device):
    """
    Fait une prédiction sur une vidéo.
    
    Args:
        model: Modèle à utiliser
        video_path: Chemin vers la vidéo
        config: Configuration du modèle
        device: Dispositif à utiliser (CPU/GPU)
        
    Returns:
        Classe prédite, probabilités, frames extraites
    """
    # Définir les paramètres
    n_frames = config['data']['n_frames']
    height = config['model']['height']
    width = config['model']['width']
    
    # Prétraiter la vidéo
    video_tensor, frames = preprocess_video(video_path, n_frames, height, width)
    
    # Passer au bon device
    video_tensor = video_tensor.to(device)
    
    # Mettre le modèle en mode évaluation
    model.eval()
    
    # Inférence avec no_grad pour économiser de la mémoire
    with torch.no_grad():
        start_time = time.time()
        outputs = model(video_tensor)
        inference_time = time.time() - start_time
        
        # Appliquer softmax pour obtenir les probabilités
        probas = torch.nn.functional.softmax(outputs, dim=1)[0]
        
        # Obtenir la classe prédite avec son indice
        pred_class = torch.argmax(probas).item()
        
    return pred_class, probas.cpu().numpy(), frames, inference_time

def visualize_prediction(frames, pred_class, probas, class_names, output_path=None):
    """
    Visualise la prédiction et les frames de la vidéo.
    
    Args:
        frames: Les frames extraites de la vidéo
        pred_class: Indice de la classe prédite
        probas: Probabilités pour chaque classe
        class_names: Noms des classes
        output_path: Chemin où sauvegarder la visualisation (optionnel)
    """
    # Convertir frames en array numpy pour la visualisation
    frames_np = np.array(frames)
    
    # Préparer les données pour la visualisation
    pred_name = class_names[pred_class]
    confidence = probas[pred_class]
    
    # Créer une figure avec deux sous-graphiques
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={'width_ratios': [2, 1]})
    
    # Sous-graphique 1: Quelques frames de la vidéo
    num_frames = len(frames)
    num_samples = min(5, num_frames)  # Afficher au maximum 5 frames
    indices = np.linspace(0, num_frames - 1, num_samples, dtype=int)
    
    # Créer un tableau de sous-graphiques pour les frames
    for i, idx in enumerate(indices):
        if i == 0:
            ax1.imshow(frames[idx])
            ax1.set_title(f"Frame {idx}")
            ax1.axis('off')
        else:
            # Ajouter d'autres sous-graphiques pour les frames suivantes
            ax_sub = fig.add_subplot(1, num_samples + 1, i + 1)  # +1 parce qu'on a déjà utilisé un emplacement
            ax_sub.imshow(frames[idx])
            ax_sub.set_title(f"Frame {idx}")
            ax_sub.axis('off')
    
    # Sous-graphique 2: Probabilités par classe (top-5)
    top_indices = np.argsort(probas)[-5:][::-1]
    top_probas = [probas[i] for i in top_indices]
    top_names = [class_names[i] for i in top_indices]
    
    # Créer le graphique à barres horizontales
    bars = ax2.barh(range(len(top_indices)), top_probas, color='skyblue')
    ax2.set_yticks(range(len(top_indices)))
    ax2.set_yticklabels(top_names)
    ax2.set_xlim([0, 1])
    ax2.set_xlabel('Probabilité')
    ax2.set_title('Top 5 Prédictions')
    
    # Ajouter les valeurs à la fin des barres
    for i, (bar, prob) in enumerate(zip(bars, top_probas)):
        ax2.text(prob + 0.01, bar.get_y() + bar.get_height()/2, f'{prob:.2f}', va='center')
    
    # Mettre en évidence la classe prédite
    highlighted_idx = top_names.index(pred_name) if pred_name in top_names else -1
    if highlighted_idx >= 0:
        bars[highlighted_idx].set_color('forestgreen')
    
    # Titre global
    fig.suptitle(f"Prédiction: {pred_name} (confiance: {confidence:.2f})", fontsize=16)
    
    plt.tight_layout()
    
    # Sauvegarder si un chemin est fourni
    if output_path:
        plt.savefig(output_path)
        print(f"Visualisation sauvegardée dans {output_path}")
    
    plt.show()

def main(video_path, model_path, config_path, dataset_path=None, output_path=None, no_display=False):
    """
    Fonction principale pour la prédiction.
    
    Args:
        video_path: Chemin vers la vidéo à analyser
        model_path: Chemin vers le modèle à utiliser
        config_path: Chemin vers le fichier de configuration
        dataset_path: Chemin vers le dataset (pour obtenir les noms de classes)
        output_path: Chemin où sauvegarder la visualisation
        no_display: Si True, n'affiche pas la visualisation
    """
    # Charger la configuration
    print(f"Chargement de la configuration depuis {config_path}...")
    config = load_config(config_path)
    
    # Utiliser le chemin du dataset fourni en argument s'il existe
    if dataset_path:
        print(f"Utilisation du dataset spécifié: {dataset_path}")
        config['data']['dataset_path'] = dataset_path
    else:
        # Vérifier si le chemin dans la config est absolu
        dataset_path_from_config = Path(config['data']['dataset_path'])
        if not dataset_path_from_config.is_absolute():
            # Essayer de chercher à la racine du projet
            project_root = Path(__file__).parent.parent
            stratified_dataset_20250504 = project_root / "stratified_bird_dataset_2025-05-04"
            stratified_dataset_20250505 = project_root / "stratified_bird_dataset_2025-05-05"
            
            if stratified_dataset_20250504.exists():
                dataset_path = str(stratified_dataset_20250504)
                print(f"Dataset trouvé à: {dataset_path}")
                config['data']['dataset_path'] = dataset_path
            elif stratified_dataset_20250505.exists():
                dataset_path = str(stratified_dataset_20250505)
                print(f"Dataset trouvé à: {dataset_path}")
                config['data']['dataset_path'] = dataset_path
            else:
                # Essayer le chemin relatif par rapport au répertoire du script
                if (Path(__file__).parent / dataset_path_from_config).exists():
                    dataset_path = str(Path(__file__).parent / dataset_path_from_config)
                    config['data']['dataset_path'] = dataset_path
                else:
                    print(f"Utilisation du dataset à partir de la config: {config['data']['dataset_path']}")
    
    # Vérifier l'existence du chemin du dataset
    if not Path(config['data']['dataset_path']).exists():
        print(f"ATTENTION: Le chemin du dataset '{config['data']['dataset_path']}' n'existe pas.")
        print("Essayer de fournir explicitement le chemin avec l'option --dataset.")
    else:
        print(f"Chemin du dataset à utiliser: {config['data']['dataset_path']}")
    
    # Déterminer le device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Utilisation du dispositif: {device}")
    
    # Charger le modèle
    print(f"Chargement du modèle depuis {model_path}...")
    model = get_model(config).to(device)
    model = load_model(model, model_path, device)
    
    # Vérifier l'existence du fichier vidéo
    if not os.path.exists(video_path):
        print(f"ERREUR: Le fichier vidéo {video_path} n'existe pas.")
        return
    
    # --------- IMPORTANT : Utiliser exactement la même méthode que compare_models.py et eval.py ---------
    # Charger les noms des classes en utilisant get_data_loaders
    try:
        print("Chargement des class_names via get_data_loaders...")
        _, _, _, class_names = get_data_loaders(config)
        print(f"Classes chargées: {len(class_names)} espèces d'oiseaux")
        print(f"Ordre des classes: {class_names}")
    except Exception as e:
        print(f"ERREUR lors du chargement des noms de classes: {str(e)}")
        return
    
    # Faire la prédiction
    print(f"Analyse de la vidéo {video_path}...")
    pred_class, probas, frames, inference_time = predict_video(model, video_path, config, device)
    
    # Afficher les résultats
    pred_name = class_names[pred_class]
    confidence = probas[pred_class]
    
    # Calculer et afficher le temps d'inférence
    print(f"Temps d'inférence: {inference_time:.3f} secondes")
    
    # Afficher la prédiction principale et les top-5 prédictions
    print(f"\nPrédiction: {pred_name} (confiance: {confidence:.2%})")
    print("\nTop 5 prédictions:")
    
    top_indices = np.argsort(probas)[-5:][::-1]
    for i, idx in enumerate(top_indices):
        print(f"{i+1}. {class_names[idx]} - {probas[idx]:.2%}")
    
    # Enregistrer les résultats dans un fichier texte si un chemin de sortie est fourni
    if output_path:
        # Créer le répertoire parent si nécessaire
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Créer le nom de fichier pour les résultats texte en se basant sur le chemin de sortie
        result_file = output_file.with_suffix('.txt')
        with open(result_file, 'w') as f:
            f.write(f"Prédiction pour: {video_path}\n")
            f.write(f"Temps d'inférence: {inference_time:.3f} secondes\n\n")
            f.write(f"Prédiction principale: {pred_name} (confiance: {confidence:.2%})\n\n")
            f.write("Top 5 prédictions:\n")
            for i, idx in enumerate(top_indices):
                f.write(f"{i+1}. {class_names[idx]} - {probas[idx]:.2%}\n")
        print(f"Résultats sauvegardés dans {result_file}")
    
    # Visualiser si demandé
    if not no_display or output_path:
        visualize_prediction(frames, pred_class, probas, class_names, output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prediction avec un modèle de classification vidéo 3D CNN")
    parser.add_argument("--video", type=str, required=True,
                        help="Chemin vers la vidéo à analyser")
    parser.add_argument("--model", type=str, required=True,
                        help="Chemin vers le fichier du modèle")
    parser.add_argument("--config", type=str, default="./config/config.yaml",
                        help="Chemin vers le fichier de configuration")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Chemin vers le dataset (pour obtenir les noms de classes)")
    parser.add_argument("--output", type=str, default=None,
                        help="Chemin où sauvegarder la visualisation")
    parser.add_argument("--no-display", action="store_true",
                        help="Ne pas afficher la visualisation")
    
    args = parser.parse_args()
    
    main(args.video, args.model, args.config, args.dataset, args.output, args.no_display)