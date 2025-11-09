import os
import json
import torch
import logging
import datetime
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

class Logger:
    def __init__(self, config):
        """
        Initialise le système de journalisation pour l'entraînement.
        
        Args:
            config: Dictionnaire de configuration avec les paramètres de journalisation.
        """
        run_name = config['logging']['run_name']
        timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{run_name}_{timestamp}"
        
        # Créer le dossier de log pour cette exécution
        self.log_dir = Path(config['logging']['save_dir']) / self.run_id
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialiser le writer TensorBoard
        self.tensorboard_dir = Path(config['logging']['tensorboard_dir']) / self.run_id
        self.tensorboard_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(self.tensorboard_dir))
        
        # Configurer le logger Python
        self.logger = logging.getLogger(self.run_id)
        self.logger.setLevel(logging.INFO)
        
        # Handler pour écrire dans un fichier
        file_handler = logging.FileHandler(self.log_dir / "training.log")
        file_handler.setLevel(logging.INFO)
        
        # Handler pour afficher les logs dans la console
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formateur de log
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        # Ajouter les handlers au logger
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        # Sauvegarder la configuration
        self.save_config(config)
        
    def log(self, message):
        """Journalise un message."""
        self.logger.info(message)
        
    def log_metrics(self, metrics, step, phase='train'):
        """
        Journalise les métriques dans TensorBoard.
        
        Args:
            metrics: Dictionnaire des métriques à journaliser.
            step: Étape actuelle (epoch ou iteration).
            phase: Phase d'entraînement ('train', 'val', 'test').
        """
        for metric_name, metric_value in metrics.items():
            self.writer.add_scalar(f"{phase}/{metric_name}", metric_value, step)
            
    def save_metrics(self, metrics, filename):
        """
        Sauvegarde les métriques dans un fichier JSON.
        
        Args:
            metrics: Dictionnaire des métriques à sauvegarder.
            filename: Nom du fichier où sauvegarder les métriques.
        """
        with open(self.log_dir / filename, 'w') as f:
            json.dump(metrics, f, indent=4)
            
    def load_metrics(self, filename):
        """
        Charge les métriques depuis un fichier JSON.
        
        Args:
            filename: Nom du fichier à charger.
            
        Returns:
            Dictionnaire des métriques chargées ou un dictionnaire vide si le fichier n'existe pas.
        """
        metrics_path = self.log_dir / filename
        if metrics_path.exists():
            with open(metrics_path, 'r') as f:
                return json.load(f)
        return {}
            
    def log_model_graph(self, model, sample_input):
        """
        Journalise le graphe du modèle dans TensorBoard.
        
        Args:
            model: Le modèle à journaliser.
            sample_input: Un exemple d'input pour le modèle.
        """
        self.writer.add_graph(model, sample_input)
            
    def save_model(self, model, optimizer, epoch, metrics, filename="model.pth"):
        """
        Sauvegarde un point de contrôle du modèle.
        
        Args:
            model: Le modèle PyTorch à sauvegarder.
            optimizer: L'optimiseur à sauvegarder.
            epoch: L'epoch actuelle.
            metrics: Les métriques de performance.
            filename: Nom du fichier de sauvegarde.
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics
        }
        torch.save(checkpoint, self.log_dir / filename)
        self.log(f"Model saved to {self.log_dir / filename}")
        
    def save_config(self, config):
        """
        Sauvegarde la configuration dans un fichier JSON.
        
        Args:
            config: Dictionnaire de configuration à sauvegarder.
        """
        with open(self.log_dir / "config.json", 'w') as f:
            json.dump(config, f, indent=4)
        self.log("Configuration saved")
        
    def close(self):
        """Ferme le writer TensorBoard."""
        self.writer.close()