import os
import yaml
import torch
import torch.nn as nn
import numpy as np
import argparse
from tqdm import tqdm
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

# Importations locales
from data.dataset import get_data_loaders
from models.video_classifier import get_model
from utils.logger import Logger
from utils.visualization import plot_confusion_matrix, save_classification_report


def load_config(config_path):
    """Charge la configuration à partir d'un fichier YAML."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_model(model, checkpoint_path, device):
    """
    Charge les poids d'un modèle à partir d'un checkpoint.
    
    Args:
        model: Modèle PyTorch
        checkpoint_path: Chemin vers le fichier de sauvegarde
        device: Dispositif où charger le modèle
        
    Returns:
        Le modèle chargé
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model


def evaluate(model, test_loader, criterion, device):
    """
    Évalue le modèle sur l'ensemble de test.
    
    Args:
        model: Modèle PyTorch à évaluer
        test_loader: DataLoader pour les données de test
        criterion: Fonction de perte
        device: Dispositif où effectuer les calculs (CPU/GPU)
        
    Returns:
        test_loss: Perte moyenne sur le test
        test_acc: Précision moyenne sur le test
        all_labels: Liste des labels réels
        all_preds: Liste des prédictions
        all_probs: Liste des probabilités pour chaque classe
    """
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        progress_bar = tqdm(test_loader, desc="Évaluation")
        
        for videos, labels in progress_bar:
            videos, labels = videos.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(videos)
            loss = criterion(outputs, labels)
            
            # Calculer les probabilités avec softmax
            probs = torch.nn.functional.softmax(outputs, dim=1)
            
            # Statistiques
            test_loss += loss.item() * videos.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Stocker les labels et prédictions
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            # Mise à jour de la barre de progression
            progress_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.4f}")
    
    # Calcul des moyennes
    test_loss /= len(test_loader.dataset)
    test_acc = correct / total
    
    return test_loss, test_acc, np.array(all_labels), np.array(all_preds), np.array(all_probs)


def main(config_path, model_path):
    """
    Fonction principale d'évaluation.
    
    Args:
        config_path: Chemin vers le fichier de configuration
        model_path: Chemin vers le fichier du modèle
    """
    # Charger la configuration
    config = load_config(config_path)
    
    # Ajuster le chemin du dataset pour qu'il soit absolu depuis la racine du projet
    # Le dataset est situé dans la racine du projet, pas dans modèle_pytorch
    project_root = Path("/home/poidsplume/pao_poids_plume_2025/pao_poids_plume")
    
    # Vérifier si l'un des dossiers de dataset stratifié existe
    stratified_dataset_20250504 = project_root / "stratified_bird_dataset_2025-05-04"
    stratified_dataset_20250505 = project_root / "stratified_bird_dataset_2025-05-05"
    
    if stratified_dataset_20250504.exists():
        print(f"Using dataset: {stratified_dataset_20250504}")
        config['data']['dataset_path'] = str(stratified_dataset_20250504)
    elif stratified_dataset_20250505.exists():
        print(f"Using dataset: {stratified_dataset_20250505}")
        config['data']['dataset_path'] = str(stratified_dataset_20250505)
    else:
        # Si les dossiers spécifiques n'existent pas, utiliser le chemin fourni dans la config
        if not Path(config['data']['dataset_path']).is_absolute():
            dataset_path = project_root / config['data']['dataset_path']
            config['data']['dataset_path'] = str(dataset_path)
    
    # Créer un sous-dossier pour les résultats d'évaluation
    eval_dir = Path('./logs/evaluation')
    eval_dir.mkdir(parents=True, exist_ok=True)
    
    # Déterminer le device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Charger les données
    print("Loading data...")
    print(f"Dataset path: {config['data']['dataset_path']}")
    train_loader, val_loader, test_loader, class_names = get_data_loaders(config)
    print(f"Classes: {class_names}")
    
    # Créer et charger le modèle
    print("Loading model...")
    model = get_model(config).to(device)
    model = load_model(model, model_path, device)
    model.eval()
    
    # Fonction de perte
    criterion = nn.CrossEntropyLoss()
    
    # Évaluer sur l'ensemble de test
    print("Evaluating on test set...")
    test_loss, test_acc, test_labels, test_preds, test_probs = evaluate(model, test_loader, criterion, device)
    
    # Afficher les résultats globaux
    print(f"\nTest Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")
    
    # Créer et sauvegarder la matrice de confusion
    print("Generating confusion matrix...")
    cm_fig = plot_confusion_matrix(test_labels, test_preds, class_names)
    cm_fig.savefig(eval_dir / "confusion_matrix.png")
    
    # Créer et sauvegarder le rapport de classification
    print("Generating classification report...")
    report = classification_report(test_labels, test_preds, target_names=class_names, output_dict=True)
    save_classification_report(test_labels, test_preds, class_names, eval_dir / "classification_report.txt")
    
    # Sauvegarder les résultats détaillés en JSON
    import json
    
    # Convertir le rapport de sklearn en format sauvegardable
    for key in report:
        if isinstance(report[key], np.ndarray):
            report[key] = report[key].tolist()
        elif isinstance(report[key], dict):
            for nested_key in report[key]:
                if isinstance(report[key][nested_key], np.ndarray):
                    report[key][nested_key] = report[key][nested_key].tolist()
    
    results = {
        'test_loss': test_loss,
        'test_accuracy': test_acc,
        'classification_report': report
    }
    
    with open(eval_dir / "evaluation_results.json", 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"Evaluation complete. Results saved to {eval_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained 3D CNN video classifier")
    parser.add_argument("--config", type=str, default="./config/config.yaml", 
                        help="Path to the config file")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to the trained model checkpoint")
    args = parser.parse_args()
    
    main(args.config, args.model)