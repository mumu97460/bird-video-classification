#!/usr/bin/env python3
import os
import yaml

def load_config(config_path):
    """Charge la configuration à partir d'un fichier YAML."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def update_config(config_path, output_directory, training_batch_size=None):
    """Met à jour le fichier de configuration avec les informations du dataset.
    
    Args:
        config_path: Chemin vers le fichier de configuration YAML
        output_directory: Répertoire contenant le dataset généré
        training_batch_size: Taille du batch pour l'entraînement (optionnel)
    """
    config = load_config(config_path)
    
    # Mettre à jour le chemin du dataset
    config['data']['dataset_path'] = output_directory
    
    # Mettre à jour la taille du batch si spécifiée
    if training_batch_size:
        config['data']['batch_size'] = training_batch_size
    
    # Obtenir le nombre de classes à partir du fichier species_mapping.txt
    species_mapping_path = os.path.join(output_directory, "species_mapping.txt")
    if os.path.exists(species_mapping_path):
        with open(species_mapping_path, 'r') as f:
            num_classes = len(f.readlines())
        config['model']['num_classes'] = num_classes
    
    # Sauvegarder la configuration mise à jour
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Configuration mise à jour dans {config_path}")