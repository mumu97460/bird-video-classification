#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import yaml
import torch
import numpy as np
import pandas as pd
import argparse
import json
import datetime
import shutil
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve, f1_score
from sklearn.preprocessing import label_binarize
from itertools import cycle
import random
from torch.utils.data import Subset, DataLoader

# Importations locales
from data.dataset import get_data_loaders, VideoDataset
from models.video_classifier import get_model
from utils.logger import Logger
from utils.visualization import plot_confusion_matrix

# Définir un style cohérent pour les visualisations
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("colorblind")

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

def evaluate(model, test_loader, criterion, device):
    """Évalue le modèle sur l'ensemble de test."""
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

def extract_model_info(checkpoint_path):
    """Extrait les informations du modèle à partir du nom du fichier checkpoint."""
    filename = Path(checkpoint_path).name
    parts = filename.split('_')
    
    # Chercher les paramètres d'intérêt dans le nom du fichier
    model_info = {}
    for part in parts:
        if part.startswith("lr"):
            model_info['learning_rate'] = part[2:]
        elif part.startswith("bs"):
            model_info['batch_size'] = part[2:]
        elif part.startswith("ep"):
            model_info['epochs'] = part[2:]
    
    # Ajouter le nom entier comme identifiant
    model_info['name'] = Path(checkpoint_path).stem
    return model_info

def calculate_metrics(labels, predictions, probabilities, class_names):
    """Calcule les métriques de performance pour un modèle."""
    # Classification report (precision, recall, f1-score)
    report = classification_report(labels, predictions, target_names=class_names, output_dict=True)
    
    # Confusion matrix
    cm = confusion_matrix(labels, predictions)
    
    # Macro F1-score (moyenne des F1-scores pour chaque classe)
    macro_f1 = f1_score(labels, predictions, average='macro')
    
    # Weighted F1-score (pondéré par le nombre d'échantillons dans chaque classe)
    weighted_f1 = f1_score(labels, predictions, average='weighted')
    
    # Accuracy
    accuracy = np.sum(labels == predictions) / len(labels)
    
    # Pour les courbes ROC et precision-recall, nous avons besoin de binariser les étiquettes
    n_classes = len(class_names)
    labels_bin = label_binarize(labels, classes=range(n_classes))
    
    # Métriques par classe
    per_class_metrics = {}
    for i, class_name in enumerate(class_names):
        per_class_metrics[class_name] = {
            'precision': report[class_name]['precision'],
            'recall': report[class_name]['recall'],
            'f1-score': report[class_name]['f1-score'],
            'support': report[class_name]['support']
        }
    
    # Assembler tous les résultats
    metrics = {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'per_class_metrics': per_class_metrics,
        'confusion_matrix': cm.tolist(),  # Convertir en liste pour JSON
        'classification_report': report
    }
    
    return metrics

def plot_class_f1_scores(all_metrics, class_names, save_path):
    """Génère un graphique comparant les F1-scores par classe pour tous les modèles."""
    data = []
    for model_name, metrics in all_metrics.items():
        for class_name in class_names:
            f1 = metrics['per_class_metrics'][class_name]['f1-score']
            data.append({
                'Modèle': model_name,
                'Classe': class_name,
                'F1-Score': f1
            })
    
    df = pd.DataFrame(data)
    
    plt.figure(figsize=(14, 10))
    chart = sns.barplot(x='Classe', y='F1-Score', hue='Modèle', data=df)
    chart.set_xticklabels(chart.get_xticklabels(), rotation=45, horizontalalignment='right')
    plt.title('Comparaison des F1-Scores par classe et par modèle')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_global_metrics(all_metrics, save_path):
    """Génère un graphique comparant les métriques globales (accuracy, macro F1, weighted F1)."""
    data = []
    for model_name, metrics in all_metrics.items():
        data.append({
            'Modèle': model_name,
            'Métrique': 'Accuracy',
            'Valeur': metrics['accuracy']
        })
        data.append({
            'Modèle': model_name,
            'Métrique': 'Macro F1',
            'Valeur': metrics['macro_f1']
        })
        data.append({
            'Modèle': model_name,
            'Métrique': 'Weighted F1',
            'Valeur': metrics['weighted_f1']
        })
    
    df = pd.DataFrame(data)
    
    plt.figure(figsize=(12, 8))
    chart = sns.barplot(x='Modèle', y='Valeur', hue='Métrique', data=df)
    chart.set_xticklabels(chart.get_xticklabels(), rotation=45, horizontalalignment='right')
    plt.title('Comparaison des métriques globales par modèle')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_confusion_matrices(all_results, class_names, output_dir):
    """Génère et sauvegarde les matrices de confusion pour chaque modèle."""
    for model_name, results in all_results.items():
        labels = results['labels']
        predictions = results['predictions']
        
        plt.figure(figsize=(10, 8))
        cm_fig = plot_confusion_matrix(labels, predictions, class_names)
        cm_fig.savefig(output_dir / f"confusion_matrix_{model_name}.png")
        plt.close()

def create_html_report(all_metrics, all_model_info, report_dir):
    """Crée un rapport HTML complet avec toutes les comparaisons."""
    now = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = report_dir / f"rapport_comparaison_modeles_{now}.html"
    
    # Trier les modèles par F1-score pondéré (du meilleur au moins bon)
    sorted_models = sorted(all_metrics.items(), 
                         key=lambda x: x[1]['weighted_f1'], 
                         reverse=True)
    
    # Obtenir le chemin du fichier CSS
    css_file = Path(__file__).parent / "static" / "report_style.css"
    
    # Copier le fichier CSS dans le répertoire de rapport s'il existe
    if css_file.exists():
        # Créer un dossier static dans le répertoire de rapport si nécessaire
        static_dir = report_dir / "static"
        static_dir.mkdir(exist_ok=True)
        
        # Copier le fichier CSS
        shutil.copy(css_file, static_dir / "report_style.css")
        css_path = "static/report_style.css"
    else:
        # Si le fichier CSS n'existe pas, on utilisera des styles en ligne
        css_path = None
        print(f"Attention: Le fichier CSS n'a pas été trouvé à {css_file}. Le rapport utilisera des styles en ligne.")
    
    # Générer des statistiques générales
    best_model_name = sorted_models[0][0]
    best_model_metrics = sorted_models[0][1]
    best_model_info = all_model_info.get(best_model_name, {})
    
    num_models = len(sorted_models)
    avg_accuracy = sum(metrics['accuracy'] for _, metrics in sorted_models) / num_models
    avg_f1 = sum(metrics['weighted_f1'] for _, metrics in sorted_models) / num_models
    
    # Créer le contenu du rapport HTML
    html_content = f"""
    <!DOCTYPE html>
    <html lang="fr">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Rapport de Comparaison des Modèles</title>
        {"<link rel='stylesheet' href='" + css_path + "'>" if css_path else ""}
    </head>
    <body>
        <div class="header-container">
            <h1>Rapport de Comparaison des Modèles de Classification Vidéo</h1>
        </div>
        
        <p class="summary-box">
            <strong>Date du rapport:</strong> {datetime.datetime.now().strftime("%d/%m/%Y %H:%M:%S")}<br>
            <strong>Nombre de modèles évalués:</strong> {num_models}<br>
            <strong>Meilleur modèle:</strong> {best_model_name} 
            <span class="badge badge-secondary">F1: {best_model_metrics['weighted_f1']:.4f}</span>
            <span class="badge badge-primary">Accuracy: {best_model_metrics['accuracy']:.4f}</span>
        </p>
        
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-value">{best_model_metrics['accuracy']:.1%}</div>
                <div class="metric-label">Meilleure Précision</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{best_model_metrics['weighted_f1']:.4f}</div>
                <div class="metric-label">Meilleur F1 pondéré</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{best_model_metrics['macro_f1']:.4f}</div>
                <div class="metric-label">Meilleur F1 macro</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{avg_accuracy:.1%}</div>
                <div class="metric-label">Précision moyenne</div>
            </div>
        </div>
        
        <h2>Résumé des performances</h2>
        <table>
            <tr>
                <th>Rang</th>
                <th>Modèle</th>
                <th>Epoch</th>
                <th>Accuracy</th>
                <th>Macro F1</th>
                <th>Weighted F1</th>
            </tr>
    """
    
    # Ajouter chaque modèle au tableau de résumé
    for i, (model_name, metrics) in enumerate(sorted_models):
        model_info = all_model_info.get(model_name, {})
        row_class = "highlight" if i == 0 else ""
        
        # Tenter d'extraire le numéro d'epoch à partir du nom du modèle
        epoch = model_info.get('epochs', 'N/A')
        if epoch == 'N/A' and 'epoch' in model_name:
            # Essayer d'extraire l'epoch du nom du modèle (format: best_model_epochXX_loss...)
            try:
                parts = model_name.split('_')
                for part in parts:
                    if part.startswith('epoch'):
                        epoch = part[5:]  # Enlever "epoch" pour garder juste le numéro
                        break
            except:
                pass
        
        html_content += f"""
            <tr class="{row_class}">
                <td>{i+1}</td>
                <td>{model_name}</td>
                <td>{epoch}</td>
                <td>{metrics['accuracy']:.4f}</td>
                <td>{metrics['macro_f1']:.4f}</td>
                <td>{metrics['weighted_f1']:.4f}</td>
            </tr>
        """
    
    html_content += """
        </table>
        
        <h2>Visualisations comparatives</h2>
        <div class="metrics-container">
            <div class="metrics-box">
                <h3>Métriques globales</h3>
                <img src="global_metrics_comparison.png" alt="Comparaison des métriques globales">
            </div>
            <div class="metrics-box">
                <h3>F1-Scores par classe</h3>
                <img src="class_f1_comparison.png" alt="Comparaison des F1-Scores par classe">
            </div>
        </div>
        
        <h2>Détails par modèle</h2>
    """
    
    # Ajouter une section pour chaque modèle, en commençant par le meilleur
    for i, (model_name, metrics) in enumerate(sorted_models):
        model_info = all_model_info.get(model_name, {})
        section_class = "model-section best-model" if i == 0 else "model-section"
        
        # Tenter d'extraire le numéro d'epoch à partir du nom du modèle
        epoch = model_info.get('epochs', 'N/A')
        if epoch == 'N/A' and 'epoch' in model_name:
            # Essayer d'extraire l'epoch du nom du modèle (format: best_model_epochXX_loss...)
            try:
                parts = model_name.split('_')
                for part in parts:
                    if part.startswith('epoch'):
                        epoch = part[5:]  # Enlever "epoch" pour garder juste le numéro
                        break
            except:
                pass
        
        html_content += f"""
        <div class="{section_class}">
            <h3>{'🏆 ' if i == 0 else ''}{model_name}</h3>
            <div class="metrics-container">
                <div class="metrics-box">
                    <h4>Informations du modèle</h4>
                    <table>
                        <tr><th>Paramètre</th><th>Valeur</th></tr>
                        <tr><td>Epoch</td><td>{epoch}</td></tr>
                        <tr><td>Accuracy</td><td>{metrics['accuracy']:.4f}</td></tr>
                        <tr><td>Macro F1</td><td>{metrics['macro_f1']:.4f}</td></tr>
                        <tr><td>Weighted F1</td><td>{metrics['weighted_f1']:.4f}</td></tr>
                    </table>
                </div>
                <div class="metrics-box">
                    <h4>Matrice de confusion</h4>
                    <img src="confusion_matrix_{model_name}.png" alt="Matrice de confusion pour {model_name}">
                </div>
            </div>
            
            <h4>Métriques par classe</h4>
            <table>
                <tr>
                    <th>Classe</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1-Score</th>
                    <th>Support</th>
                </tr>
        """
        
        # Ajouter les métriques par classe
        for class_name, class_metrics in metrics['per_class_metrics'].items():
            html_content += f"""
                <tr>
                    <td>{class_name}</td>
                    <td>{class_metrics['precision']:.4f}</td>
                    <td>{class_metrics['recall']:.4f}</td>
                    <td>{class_metrics['f1-score']:.4f}</td>
                    <td>{class_metrics['support']}</td>
                </tr>
            """
        
        html_content += """
            </table>
        </div>
        """
    
    html_content += """
        <footer>
            <p>Ce rapport a été généré automatiquement par le script de comparaison de modèles.</p>
        </footer>
    </body>
    </html>
    """
    
    # Écrire le rapport HTML
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return report_path

def get_fast_data_loaders(config, fast=False, fast_ratio=0.1):
    """
    Crée et retourne les dataloaders pour l'entraînement, la validation et le test.
    Version modifiée qui permet de créer un sous-ensemble de test réduit pour une évaluation rapide.
    
    Args:
        config: Dictionnaire de configuration avec les paramètres d'entraînement.
        fast: Si True, utilise seulement un sous-ensemble du dataset de test.
        fast_ratio: Ratio du dataset de test à utiliser en mode fast (par défaut: 0.1 soit 10%).
        
    Returns:
        train_loader, val_loader, test_loader: DataLoaders pour les ensembles d'entraînement, validation et test.
        class_names: Noms des classes.
    """
    from data.dataset import VideoDataset
    import torch.utils.data as data_utils
    import torchvision.transforms as transforms
    
    data_path = config['data']['dataset_path']
    batch_size = config['data']['batch_size']
    n_frames = config['data']['n_frames']
    num_workers = config['data']['num_workers']
    
    # Transformations de base
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Créer les datasets
    test_dataset = VideoDataset(Path(data_path) / 'test', n_frames, transform=transform, training=False)
    
    # En mode fast, créer un sous-ensemble aléatoire du dataset de test
    if fast:
        dataset_size = len(test_dataset)
        subset_size = max(1, int(dataset_size * fast_ratio))
        indices = random.sample(range(dataset_size), subset_size)
        test_dataset = Subset(test_dataset, indices)
        print(f"Mode FAST activé: utilisation de {subset_size} échantillons sur {dataset_size} ({fast_ratio*100:.1f}%)")
    
    # Créer le dataloader de test
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Pour avoir accès aux noms de classes, on doit créer un dataset train complet
    train_dataset = VideoDataset(Path(data_path) / 'train', n_frames, transform=transform, training=False)
    
    # On retourne seulement le test_loader et les noms de classes
    # Les autres loaders sont None car on n'en a pas besoin pour l'évaluation
    return None, None, test_loader, train_dataset.class_names

def main(models_dir, config_path, output_dir, dataset_path=None, fast=False):
    """
    Fonction principale pour l'évaluation comparative des modèles.
    
    Args:
        models_dir: Chemin vers le répertoire contenant les modèles à évaluer
        config_path: Chemin vers le fichier de configuration
        output_dir: Chemin vers le répertoire où sauvegarder les résultats
        dataset_path: Chemin vers le dataset (écrase celui dans la config si fourni)
        fast: Si True, utilise seulement 10% du dataset de test pour une évaluation rapide
    """
    # Charger la configuration
    print(f"Chargement de la configuration depuis {config_path}...")
    config = load_config(config_path)
    
    # Utiliser le chemin du dataset fourni en argument s'il existe
    if dataset_path:
        print(f"Utilisation du dataset spécifié: {dataset_path}")
        config['data']['dataset_path'] = dataset_path
    else:
        # S'assurer que le chemin du dataset est absolu
        dataset_path_from_config = Path(config['data']['dataset_path'])
        if not dataset_path_from_config.is_absolute():
            # Le chemin est relatif, le rendre absolu par rapport au répertoire courant
            dataset_path_from_config = Path.cwd() / dataset_path_from_config
            config['data']['dataset_path'] = str(dataset_path_from_config)
    
    print(f"Chemin du dataset: {config['data']['dataset_path']}")
    
    # Vérifier que le dataset existe
    if not Path(config['data']['dataset_path']).exists():
        print(f"ERREUR: Le dataset spécifié n'existe pas: {config['data']['dataset_path']}")
        print("Veuillez fournir un chemin de dataset valide avec l'option --dataset")
        return
    
    # Vérifier que le répertoire 'test' existe dans le dataset
    test_dir = Path(config['data']['dataset_path']) / 'test'
    if not test_dir.exists():
        print(f"ERREUR: Le répertoire 'test' n'existe pas dans le dataset: {test_dir}")
        return
    
    # Créer le répertoire de sortie s'il n'existe pas
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Déterminer le device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Charger les données
    print("Chargement des données de test...")
    if fast:
        # En mode fast, utiliser seulement un sous-ensemble des données de test
        _, _, test_loader, class_names = get_fast_data_loaders(config, fast=True)
    else:
        # En mode normal, utiliser toutes les données
        _, _, test_loader, class_names = get_data_loaders(config)
    print(f"Classes: {class_names}")
    
    # Fonction de perte
    criterion = torch.nn.CrossEntropyLoss()
    
    # Trouver tous les fichiers modèle dans le répertoire
    models_path = Path(models_dir)
    model_files = []
    for ext in ['*.pth', '*.pt']:
        model_files.extend(list(models_path.glob(ext)))
    
    # Vérifier qu'il y a des modèles à évaluer
    if not model_files:
        print(f"Aucun modèle trouvé dans {models_dir}")
        return
    
    print(f"Évaluation de {len(model_files)} modèles...")
    
    # Stocker les résultats pour chaque modèle
    all_results = {}
    all_metrics = {}
    all_model_info = {}
    
    # Évaluer chaque modèle
    for model_file in tqdm(model_files, desc="Modèles évalués"):
        model_name = model_file.stem
        print(f"\nÉvaluation du modèle: {model_name}")
        
        # Extraire les informations du modèle
        model_info = extract_model_info(model_file)
        all_model_info[model_name] = model_info
        
        # Charger le modèle
        model = get_model(config).to(device)
        model = load_model(model, model_file, device)
        model.eval()
        
        # Évaluer sur l'ensemble de test
        test_loss, test_acc, labels, predictions, probabilities = evaluate(model, test_loader, criterion, device)
        
        # Calculer les métriques
        metrics = calculate_metrics(labels, predictions, probabilities, class_names)
        
        # Stocker les résultats
        all_results[model_name] = {
            'labels': labels,
            'predictions': predictions,
            'probabilities': probabilities,
            'accuracy': test_acc,
            'loss': test_loss
        }
        all_metrics[model_name] = metrics
        
        print(f"Accuracy: {test_acc:.4f}, Macro F1: {metrics['macro_f1']:.4f}, Weighted F1: {metrics['weighted_f1']:.4f}")
    
    # Générer les visualisations comparatives
    print("\nGénération des visualisations comparatives...")
    plot_global_metrics(all_metrics, output_path / "global_metrics_comparison.png")
    plot_class_f1_scores(all_metrics, class_names, output_path / "class_f1_comparison.png")
    plot_confusion_matrices(all_results, class_names, output_path)
    
    # Générer le rapport HTML
    print("\nGénération du rapport HTML avec styles améliorés...")
    report_path = create_html_report(all_metrics, all_model_info, output_path)
    
    # Sauvegarder toutes les métriques en JSON pour référence future
    with open(output_path / "all_metrics.json", 'w') as f:
        # Convertir les tableaux numpy en listes pour JSON
        json_metrics = {}
        for model_name, metrics in all_metrics.items():
            json_metrics[model_name] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) 
                                       for k, v in metrics.items()}
        json.dump(json_metrics, f, indent=4)
    
    print(f"\nÉvaluation terminée. Rapport sauvegardé dans: {report_path}")
    print(f"Meilleur modèle: {sorted(all_metrics.items(), key=lambda x: x[1]['weighted_f1'], reverse=True)[0][0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évaluer et comparer plusieurs modèles 3D CNN pour la classification vidéo")
    parser.add_argument("--models", type=str, required=True,
                        help="Chemin vers le répertoire contenant les modèles à évaluer")
    parser.add_argument("--config", type=str, default="./config/config.yaml", 
                        help="Chemin vers le fichier de configuration")
    parser.add_argument("--output", type=str, default="./logs/model_comparison",
                        help="Chemin où sauvegarder les résultats de la comparaison")
    parser.add_argument("--dataset", type=str, 
                        help="Chemin vers le dataset (écrase celui dans la config si fourni)")
    parser.add_argument("--fast", action="store_true", 
                        help="Mode rapide: utilise seulement 10% du dataset de test")
    args = parser.parse_args()
    
    main(args.models, args.config, args.output, args.dataset, args.fast)