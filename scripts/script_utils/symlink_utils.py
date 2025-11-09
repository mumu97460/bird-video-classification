#!/usr/bin/env python3
import os
from pathlib import Path
from tqdm import tqdm
from collections import Counter
from tabulate import tabulate

def create_symlinks(source_video_path, target_path, species_name):
    """Crée un lien symbolique entre le fichier vidéo source et la cible."""
    # Créer le répertoire cible s'il n'existe pas
    target_dir = os.path.dirname(target_path)
    os.makedirs(target_dir, exist_ok=True)
    
    # Créer un lien symbolique
    if not os.path.exists(target_path):
        try:
            os.symlink(source_video_path, target_path)
        except FileExistsError:
            print(f"Le lien symbolique existe déjà: {target_path}")
        except FileNotFoundError:
            print(f"Fichier source introuvable: {source_video_path}")

def create_dataset_symlinks(data, target_dir, dataset_name, videos_directory):
    """Crée des liens symboliques pour un ensemble de données.
    
    Args:
        data: DataFrame contenant les données avec colonnes 'species' et 'local_path'
        target_dir: Répertoire cible où créer les liens
        dataset_name: Nom de l'ensemble de données (pour l'affichage)
        videos_directory: Répertoire racine contenant les vidéos sources
    """
    counter = Counter()
    skipped = 0
    
    print(f"\n=== CRÉATION DES LIENS SYMBOLIQUES POUR {dataset_name.upper()} ===")
    print(f"Nombre total d'échantillons à traiter: {len(data)}")
    
    for _, row in tqdm(data.iterrows(), total=len(data), desc=f"Création des liens pour {dataset_name}"):
        species = row['species']
        local_path = row['local_path']  # chemin relatif dans le format mangeoire/année/mois/jour/heure/XXhXXmXXs.h264
        
        # Extraire les informations du chemin
        parts = local_path.split('/')
        feeder = parts[0]
        year = parts[1]
        month = parts[2]
        day = parts[3]
        hour_dir = parts[4]
        filename = parts[5]
        
        # Remplacer l'extension h264 par mp4 si nécessaire
        if filename.endswith('.h264'):
            filename = filename.replace('.h264', '.mp4')
        
        # Chemin source complet
        source_path = Path(videos_directory) / feeder / year / month / day / hour_dir / filename
        
        if not source_path.exists():
            skipped += 1
            continue
        
        # Créer un nom unique pour le lien symbolique
        unique_id = f"{feeder}_{year}_{month}_{day}_{filename}"
        target_path = target_dir / species / unique_id
        
        # Créer le lien symbolique
        create_symlinks(str(source_path), str(target_path), species)
        counter[species] += 1
    
    # Afficher les résultats sous forme de tableau
    print(f"\nStatistiques de création des liens pour {dataset_name}:")
    print(f"Total des liens créés: {sum(counter.values())}")
    print(f"Fichiers ignorés (introuvables): {skipped}")
    
    # Afficher la répartition par espèce sous forme de tableau
    species_stats = [(species, count) for species, count in sorted(counter.items(), key=lambda x: x[1], reverse=True)]
    if species_stats:
        print("\nRépartition par espèce:")
        print(tabulate(species_stats, headers=["Espèce", "Nombre de vidéos"], tablefmt="grid"))
    
    # Calculer les statistiques supplémentaires sur la répartition
    if counter:
        counts = list(counter.values())
        min_count = min(counts)
        max_count = max(counts)
        avg_count = sum(counts) / len(counts)
        
        print(f"\nStatistiques de répartition pour {dataset_name}:")
        print(f"  Minimum de vidéos par espèce: {min_count}")
        print(f"  Maximum de vidéos par espèce: {max_count}")
        print(f"  Moyenne de vidéos par espèce: {avg_count:.1f}")
        print(f"  Ratio max/min: {max_count/min_count if min_count > 0 else 'N/A':.1f}")