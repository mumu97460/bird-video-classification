import os
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import argparse
import heapq
import datetime
from tqdm import tqdm
from pathlib import Path
from PIL import Image
import shutil

# For handling PIL ANTIALIAS deprecation
def add_image_safely(writer, tag, img_tensor, step=None, dataformats='CHW'):
    """
    Wrapper around TensorBoard's add_image to handle PIL ANTIALIAS deprecation.
    This prevents the AttributeError: module 'PIL.Image' has no attribute 'ANTIALIAS' error.
    """
    try:
        # Monkey patch PIL.Image to handle ANTIALIAS deprecation
        import torch.utils.tensorboard.summary as summary
        from PIL import Image
        
        # Get the original method
        original_make_image = summary.make_image
        
        def patched_make_image(tensor, rescale=1, rois=None):
            """Replacement for make_image that uses Resampling.LANCZOS instead of ANTIALIAS"""
            if hasattr(Image, 'Resampling'):  # PIL >= 9.0.0
                Image.ANTIALIAS = Image.Resampling.LANCZOS
            elif hasattr(Image, 'LANCZOS'):  # PIL < 9.0.0 but ANTIALIAS deprecated
                Image.ANTIALIAS = Image.LANCZOS
            
            # Call the original function which should now use our patched ANTIALIAS
            return original_make_image(tensor, rescale, rois)
        
        # Replace the function temporarily
        summary.make_image = patched_make_image
        
        # Now try to add the image
        writer.add_image(tag, img_tensor, step, dataformats=dataformats)
        
        # Restore original function
        summary.make_image = original_make_image
    except Exception as e:
        print(f"Error adding image to TensorBoard: {e}")
        try:
            # Fallback to saving the image to disk
            import os
            import matplotlib.pyplot as plt
            
            # Ensure the image directory exists
            os.makedirs(os.path.join(writer.log_dir, "images"), exist_ok=True)
            
            # Save image with a unique name based on tag and step
            img_path = os.path.join(writer.log_dir, "images", f"{tag.replace('/', '_')}_{step}.png")
            
            # Convert tensor to numpy if it's a PyTorch tensor
            if isinstance(img_tensor, torch.Tensor):
                img_data = img_tensor.detach().cpu().numpy()
            else:
                img_data = img_tensor
            
            # Handle different data formats
            if dataformats == 'CHW':
                img_data = np.transpose(img_data, (1, 2, 0))  # CHW -> HWC
            
            plt.figure(figsize=(10, 10))
            plt.imshow(img_data)
            plt.axis('off')
            plt.savefig(img_path)
            plt.close()
            
            print(f"Saved image '{tag}' to {img_path} (TensorBoard visualization failed)")
        except Exception as ex:
            print(f"Warning: Could not add or save image '{tag}' due to error: {ex}")

# Importations locales
from data.dataset import get_data_loaders
from models.video_classifier import get_model
from utils.logger import Logger
from utils.visualization import plot_confusion_matrix, plot_metrics_history, plot_to_tensor, visualize_video_sample


def load_config(config_path):
    """Charge la configuration à partir d'un fichier YAML."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_one_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """
    Entraîne le modèle pendant une époque.
    
    Args:
        model: Modèle PyTorch à entraîner
        train_loader: DataLoader pour les données d'entraînement
        criterion: Fonction de perte
        optimizer: Optimiseur
        device: Dispositif où effectuer les calculs (CPU/GPU)
        epoch: Numéro de l'époque actuelle
        
    Returns:
        avg_loss: Perte moyenne sur l'époque
        avg_acc: Précision moyenne sur l'époque
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    # Utiliser tqdm pour afficher une barre de progression
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
    
    for videos, labels in progress_bar:
        # Déplacer les données sur le device
        videos, labels = videos.to(device), labels.to(device)
        
        # Réinitialisation des gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(videos)
        loss = criterion(outputs, labels)
        
        # Backward pass et optimisation
        loss.backward()
        optimizer.step()
        
        # Statistiques
        total_loss += loss.item() * videos.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Mise à jour de la barre de progression
        progress_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.4f}")
    
    # Calcul des moyennes
    avg_loss = total_loss / len(train_loader.dataset)
    avg_acc = correct / total
    
    return avg_loss, avg_acc


def validate(model, val_loader, criterion, device):
    """
    Valide le modèle sur l'ensemble de validation.
    
    Args:
        model: Modèle PyTorch à valider
        val_loader: DataLoader pour les données de validation
        criterion: Fonction de perte
        device: Dispositif où effectuer les calculs (CPU/GPU)
        
    Returns:
        avg_loss: Perte moyenne sur la validation
        avg_acc: Précision moyenne sur la validation
        all_labels: Liste des labels réels
        all_preds: Liste des prédictions
    """
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []
    
    # Désactiver le calcul de gradients pour la validation
    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc="Validation")
        
        for videos, labels in progress_bar:
            videos, labels = videos.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(videos)
            loss = criterion(outputs, labels)
            
            # Statistiques
            val_loss += loss.item() * videos.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Stocker les labels et prédictions pour la matrice de confusion
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            
            # Mise à jour de la barre de progression
            progress_bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct/total:.4f}")
    
    # Calcul des moyennes
    avg_loss = val_loss / len(val_loader.dataset)
    avg_acc = correct / total
    
    return avg_loss, avg_acc, all_labels, all_preds


def generate_run_name(config):
    """
    Génère un nom de run basé sur les hyperparamètres et la date actuelle.
    
    Args:
        config: Configuration contenant les hyperparamètres
        
    Returns:
        Un nom de run formaté avec les hyperparamètres clés
    """
    # Date actuelle au format YYYYMMDD
    date_str = datetime.datetime.now().strftime("%Y%m%d")
    time_str = datetime.datetime.now().strftime("%H%M%S")
    
    # Extraire les hyperparamètres clés
    lr = config['training']['learning_rate']
    bs = config['data']['batch_size']
    opt = config['training']['optimizer']
    epochs = config['training']['epochs']
    
    # Formater le nom du run avec les hyperparamètres
    run_name = f"3DCNN_lr{lr}_bs{bs}_{opt}_ep{epochs}_{date_str}_{time_str}"
    
    return run_name

def train(config, device):
    """
    Fonction principale d'entraînement.
    
    Args:
        config: Configuration du modèle et de l'entraînement
        device: Dispositif à utiliser (CPU/GPU)
    """
    # Générer un nom de run basé sur les hyperparamètres
    run_name = generate_run_name(config)
    
    # Mettez à jour le nom du run dans la configuration
    config['logging']['run_name'] = run_name
    
    # Initialiser le logger avec la configuration mise à jour
    logger = Logger(config)
    logger.log(f"Starting training on device: {device}")
    
    # Créer une structure de dossiers plus claire pour les modèles
    models_dir = logger.log_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Définir le nombre de meilleurs modèles à sauvegarder
    top_k_models = 3  # Réduit de 5 à 3 pour avoir moins de fichiers
    
    # Charger les données
    logger.log("Loading data...")
    train_loader, val_loader, test_loader, class_names = get_data_loaders(config)
    logger.log(f"Classes: {class_names}")
    
    # Mettre à jour le nombre de classes dans la configuration en fonction des données
    num_classes = len(class_names)
    config['model']['num_classes'] = num_classes
    logger.log(f"Updated num_classes in config to {num_classes} based on dataset")
    
    # Créer le modèle
    logger.log("Creating model...")
    model = get_model(config).to(device)
    
    # Log du graphe du modèle dans TensorBoard
    try:
        # Obtenir un échantillon de données pour la visualisation
        sample_videos, _ = next(iter(train_loader))
        sample_videos = sample_videos.to(device)
        logger.log_model_graph(model, sample_videos)
    except Exception as e:
        logger.log(f"Couldn't log model graph: {e}")
    
    # Définir la fonction de perte et l'optimiseur
    criterion = nn.CrossEntropyLoss()
    
    # Convert learning_rate and weight_decay from string to float if necessary
    lr = float(config['training']['learning_rate'])
    weight_decay = float(config['training']['weight_decay'])
    
    if config['training']['optimizer'].lower() == 'adam':
        optimizer = optim.Adam(model.parameters(), 
                              lr=lr,
                              weight_decay=weight_decay)
    elif config['training']['optimizer'].lower() == 'sgd':
        optimizer = optim.SGD(model.parameters(), 
                             lr=lr,
                             momentum=0.9,
                             weight_decay=weight_decay)
    else:
        logger.log(f"Unknown optimizer: {config['training']['optimizer']}. Using Adam.")
        optimizer = optim.Adam(model.parameters(), 
                              lr=lr,
                              weight_decay=weight_decay)
    
    # Early stopping
    patience = config['training']['patience']
    epochs_no_improve = 0
    best_model_state = None
    best_val_loss = float('inf')
    
    # Structure pour garder trace des top-k modèles (min-heap par défaut, donc on stocke la perte négative)
    # Format: [(negative_val_loss, epoch, state_dict), ...]
    top_models = []
    
    # Historique des métriques
    history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
    
    # Entraînement
    logger.log(f"Starting training for {config['training']['epochs']} epochs...")
    
    for epoch in range(config['training']['epochs']):
        # Entraîner une époque
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        
        # Valider
        val_loss, val_acc, val_labels, val_preds = validate(model, val_loader, criterion, device)
        
        # Mettre à jour l'historique
        history['loss'].append(train_loss)
        history['accuracy'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)
        
        # Logger les métriques
        metrics = {
            'loss': train_loss,
            'accuracy': train_acc,
            'val_loss': val_loss,
            'val_accuracy': val_acc
        }
        logger.log_metrics(metrics, epoch, phase='train')
        
        # Sauvegarder les métriques dans un seul fichier JSON pour éviter la prolifération de fichiers
        if epoch == 0:
            all_metrics = {"epochs": []}
        else:
            all_metrics = logger.load_metrics("all_metrics.json")
        
        epoch_data = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "timestamp": datetime.datetime.now().isoformat()
        }
        all_metrics["epochs"].append(epoch_data)
        logger.save_metrics(all_metrics, "all_metrics.json")
        
        # Afficher les métriques
        logger.log(f"Epoch {epoch+1}/{config['training']['epochs']} - "
                   f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
                   f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Logger la matrice de confusion à chaque époque pour TensorBoard avec un format cohérent
        # pour permettre l'utilisation du slider dans TensorBoard
        confusion_fig = plot_confusion_matrix(val_labels, val_preds, class_names)
        confusion_img = plot_to_tensor(confusion_fig)
        # Utiliser un tag constant et l'époque comme step pour avoir le slider dans TensorBoard
        add_image_safely(logger.writer, 'Confusion Matrix/Validation', confusion_img, epoch)
        
        # Également sauvegarder une version avec l'époque dans le nom pour référence
        confusion_fig.savefig(logger.log_dir / f"confusion_matrix_epoch_{epoch+1}.png")
        
        # Vérifier si c'est le meilleur modèle jusqu'à présent
        is_best = val_loss < best_val_loss
        
        if is_best:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            epochs_no_improve = 0
            
            # Sauvegarder le meilleur modèle avec un nom simple
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'metrics': metrics,
                'val_loss': val_loss,
                'val_accuracy': val_acc
            }
            
            # Sauvegarder dans le dossier models avec un nom clair
            best_model_path = models_dir / f"best_model_epoch{epoch+1}_loss{val_loss:.4f}.pth"
            torch.save(checkpoint, best_model_path)
            
            # Créer aussi un lien symbolique simple 'best_model.pth'
            best_symlink = logger.log_dir / "best_model.pth"
            if best_symlink.exists() and best_symlink.is_file():
                best_symlink.unlink()
            torch.save(checkpoint, best_symlink)
            
            logger.log(f"New best model at epoch {epoch+1} with val_loss: {val_loss:.4f}")
            
            # Mise à jour du tableau des meilleurs modèles pour TensorBoard
            best_models_table = {
                "epoch": epoch + 1,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "file_path": str(best_model_path)
            }
            logger.save_metrics(best_models_table, "best_model_info.json")
        else:
            epochs_no_improve += 1
            
        # Early stopping
        if epochs_no_improve >= patience:
            logger.log(f"Early stopping triggered after {epoch+1} epochs")
            break
    
    # Charger le meilleur modèle pour la suite
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # Créer et sauvegarder les courbes d'apprentissage
    metrics_fig = plot_metrics_history(history)
    metrics_img = plot_to_tensor(metrics_fig)
    add_image_safely(logger.writer, 'Training History', metrics_img)
    metrics_fig.savefig(logger.log_dir / "training_history.png")
    
    # Sauvegarder l'historique complet
    logger.save_metrics(history, "training_history.json")
    
    # Nettoyer les anciens fichiers de métriques par époque qui sont maintenant consolidés
    for file_path in logger.log_dir.glob('epoch_*_metrics.json'):
        file_path.unlink()
    
    # Effectuer une dernière évaluation sur l'ensemble de validation
    logger.log("Final evaluation on validation set...")
    val_loss, val_acc, val_labels, val_preds = validate(model, val_loader, criterion, device)
    
    # Créer un rapport final clair
    final_report = {
        "training_completed": True,
        "total_epochs": epoch + 1,
        "best_epoch": None,
        "best_val_loss": None,
        "best_val_acc": None,
        "final_val_loss": val_loss,
        "final_val_acc": val_acc,
        "best_model_path": None
    }
    
    # Trouver le meilleur modèle sauvegardé
    best_model_files = list(models_dir.glob('best_model_*.pth'))
    if best_model_files:
        # Trier par perte de validation (le fichier contient ce score dans son nom)
        best_model_files.sort(key=lambda x: float(str(x).split('loss')[-1].split('.pth')[0]))
        best_model_file = best_model_files[0]
        
        # Extraire les informations de l'époque
        best_epoch = int(str(best_model_file).split('epoch')[1].split('_')[0])
        best_loss = float(str(best_model_file).split('loss')[-1].split('.pth')[0])
        
        final_report["best_epoch"] = best_epoch
        final_report["best_val_loss"] = best_loss
        final_report["best_model_path"] = str(best_model_file)
        
        # Trouver la précision correspondante dans l'historique
        for epoch_data in all_metrics["epochs"]:
            if epoch_data["epoch"] == best_epoch:
                final_report["best_val_acc"] = epoch_data["val_acc"]
                break
    
    logger.save_metrics(final_report, "training_summary.json")
    
    # Fermer le logger
    logger.log("Training completed!")
    logger.close()
    
    return model, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a 3D CNN video classifier")
    parser.add_argument("--config", type=str, default="./config/config.yaml", 
                        help="Path to the config file")
    args = parser.parse_args()
    
    # Charger la configuration
    config = load_config(args.config)
    
    # Déterminer le device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Lancer l'entraînement
    model, history = train(config, device)