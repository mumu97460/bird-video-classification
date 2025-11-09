#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
from tqdm import tqdm
from tabulate import tabulate

def prepare_dataset_directories(output_directory, eligible_species):
    """Crée la structure des répertoires pour le dataset.
    
    Args:
        output_directory: Répertoire de sortie principal
        eligible_species: Liste des espèces à inclure
        
    Returns:
        tuple: (output_dir, train_dir, val_dir, test_dir)
    """
    output_dir = Path(output_directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Créer les répertoires train/val/test
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    test_dir = output_dir / "test"
    
    for directory in [train_dir, val_dir, test_dir]:
        directory.mkdir(exist_ok=True)
        for species in eligible_species:
            species_dir = directory / species
            species_dir.mkdir(exist_ok=True)
    
    # Sauvegarder le mapping des espèces
    with open(output_dir / "species_mapping.txt", "w") as f:
        for i, species in enumerate(eligible_species):
            f.write(f"{i}: {species}\n")
    
    print(f"\n=== CRÉATION DU DATASET ===")
    print(f"Nombre de classes (espèces): {len(eligible_species)}")
    print(f"Liste des espèces incluses:")
    for i, species in enumerate(eligible_species):
        print(f"  {i}: {species}")
    
    return output_dir, train_dir, val_dir, test_dir

def filter_species_by_counts(df, min_videos_per_species, min_species_count, max_species_count):
    """Filtre les espèces qui ont suffisamment de vidéos.
    
    Args:
        df: DataFrame contenant les données
        min_videos_per_species: Nombre minimum de vidéos par espèce
        min_species_count: Nombre minimum d'espèces à inclure
        max_species_count: Nombre maximum d'espèces à inclure
        
    Returns:
        list: Liste des espèces éligibles
    """
    # Analyser les espèces disponibles et leur nombre de vidéos
    species_counts = df['species'].value_counts()
    print(f"\n=== ANALYSE DES ESPÈCES ===")
    print(f"Nombre total d'espèces: {len(species_counts)}")
    
    # Afficher les 10 espèces les plus fréquentes
    print("\nEspèces les plus fréquentes (Top 10):")
    top_species = species_counts.head(10)
    top_species_data = [(species, count) for species, count in top_species.items()]
    print(tabulate(top_species_data, headers=["Espèce", "Nombre de vidéos"], tablefmt="grid"))
    
    # Filtrer les espèces qui ont au moins min_videos_per_species vidéos
    species_with_enough_videos = species_counts[species_counts >= min_videos_per_species]
    print(f"\nEspèces avec au moins {min_videos_per_species} vidéos: {len(species_with_enough_videos)}/{len(species_counts)}")
    
    # Vérifier si le nombre d'espèces est suffisant
    if len(species_with_enough_videos) < min_species_count:
        print(f"ATTENTION: Seulement {len(species_with_enough_videos)} espèces ont au moins {min_videos_per_species} vidéos "
              f"(minimum requis: {min_species_count})")
        print("Ajustement du seuil minimum de vidéos par espèce pour atteindre le nombre minimum d'espèces...")
        
        # Essayer de réduire progressivement le seuil pour atteindre le nombre minimum d'espèces
        adjusted_min_videos = min_videos_per_species
        while len(species_with_enough_videos) < min_species_count and adjusted_min_videos > 10:
            adjusted_min_videos = int(adjusted_min_videos * 0.9)  # Réduire de 10%
            species_with_enough_videos = species_counts[species_counts >= adjusted_min_videos]
            print(f"  Essai avec {adjusted_min_videos} vidéos minimum: {len(species_with_enough_videos)} espèces qualifiées")
        
        if len(species_with_enough_videos) >= min_species_count:
            print(f"Seuil ajusté à {adjusted_min_videos} vidéos par espèce pour atteindre {len(species_with_enough_videos)} espèces")
        else:
            print(f"Impossible d'atteindre {min_species_count} espèces même avec {adjusted_min_videos} vidéos minimum par espèce")
            print(f"Utilisation des {len(species_with_enough_videos)} espèces disponibles")
    
    # Limiter au nombre maximum d'espèces spécifié
    eligible_species = species_with_enough_videos.head(max_species_count).index.tolist()
    print(f"\nSélection finale: {len(eligible_species)} espèces")
    
    # Afficher les statistiques détaillées pour les espèces sélectionnées
    print("\nStatistiques détaillées des espèces sélectionnées:")
    species_stats = [(i, species, species_counts[species]) 
                   for i, species in enumerate(eligible_species)]
    print(tabulate(species_stats, headers=["ID", "Espèce", "Nombre de vidéos"], tablefmt="grid"))
    
    return eligible_species

def limit_samples_per_species(train_data, eligible_species, max_train_samples_per_species):
    """Limite le nombre d'échantillons d'entraînement par espèce.
    
    Args:
        train_data: DataFrame contenant les données d'entraînement
        eligible_species: Liste des espèces éligibles
        max_train_samples_per_species: Nombre maximum d'échantillons par espèce
        
    Returns:
        DataFrame: Données d'entraînement limitées
    """
    if max_train_samples_per_species <= 0:
        return train_data
        
    limited_train_data = []
    for species in eligible_species:
        species_data = train_data[train_data['species'] == species]
        if len(species_data) > max_train_samples_per_species:
            species_data = species_data.sample(max_train_samples_per_species, random_state=42)
        limited_train_data.append(species_data)
    
    train_data = pd.concat(limited_train_data)
    print(f"Nombre limité d'exemples d'entraînement: {len(train_data)}")
    
    return train_data

def limit_total_samples(train_data, eligible_species, max_train_samples_total):
    """Limite le nombre total d'échantillons d'entraînement.
    
    Args:
        train_data: DataFrame contenant les données d'entraînement
        eligible_species: Liste des espèces éligibles
        max_train_samples_total: Nombre maximum total d'échantillons
        
    Returns:
        DataFrame: Données d'entraînement limitées
    """
    if max_train_samples_total <= 0 or len(train_data) <= max_train_samples_total:
        return train_data
        
    print(f"Limitation du nombre total d'échantillons d'entraînement de {len(train_data)} à {max_train_samples_total}")
    
    # Calcul du ratio de réduction nécessaire
    reduction_ratio = max_train_samples_total / len(train_data)
    
    # Réduire proportionnellement le nombre d'échantillons par espèce
    limited_train_data = []
    species_sample_counts = {}
    
    for species in eligible_species:
        species_df = train_data[train_data['species'] == species]
        # Calculer le nombre d'échantillons à conserver pour cette espèce
        samples_to_keep = max(1, int(len(species_df) * reduction_ratio))
        species_sample_counts[species] = samples_to_keep
        
    # Ajuster si la somme n'atteint pas exactement max_train_samples_total
    total_samples = sum(species_sample_counts.values())
    if total_samples != max_train_samples_total:
        # Ajuster en distribuant la différence proportionnellement
        remaining = max_train_samples_total - total_samples
        species_sorted_by_count = sorted(species_sample_counts.keys(), 
                                        key=lambda s: species_sample_counts[s], 
                                        reverse=True)
        
        # Si nous avons besoin d'ajouter des échantillons
        if remaining > 0:
            for i in range(remaining):
                # Ajouter aux espèces ayant le plus d'échantillons
                species_sample_counts[species_sorted_by_count[i % len(species_sorted_by_count)]] += 1
        # Si nous avons besoin de supprimer des échantillons
        elif remaining < 0:
            for i in range(abs(remaining)):
                # Enlever aux espèces ayant le plus d'échantillons
                species_index = i % len(species_sorted_by_count)
                if species_sample_counts[species_sorted_by_count[species_index]] > 1:
                    species_sample_counts[species_sorted_by_count[species_index]] -= 1
    
    # Appliquer les limites calculées pour chaque espèce
    for species, sample_count in species_sample_counts.items():
        species_df = train_data[train_data['species'] == species]
        if len(species_df) > sample_count:
            species_df = species_df.sample(sample_count, random_state=42)
        limited_train_data.append(species_df)
    
    train_data = pd.concat(limited_train_data)
    print(f"Nombre total limité d'exemples d'entraînement: {len(train_data)}")
    
    return train_data

def adjust_val_test_proportions(train_data, val_data, test_data, max_train_samples_total, train_ratio, val_ratio, test_ratio):
    """Ajuste proportionnellement les ensembles de validation et test en fonction de l'ensemble d'entraînement limité.
    
    Args:
        train_data: DataFrame contenant les données d'entraînement limitées
        val_data: DataFrame contenant les données de validation
        test_data: DataFrame contenant les données de test
        max_train_samples_total: Nombre maximum d'échantillons d'entraînement
        train_ratio: Ratio d'entraînement original
        val_ratio: Ratio de validation original
        test_ratio: Ratio de test original
        
    Returns:
        tuple: (val_data ajusté, test_data ajusté)
    """
    total_ratio = val_ratio + test_ratio
    if total_ratio <= 0:
        return val_data, test_data
        
    # Calculer combien d'échantillons on devrait avoir au total dans val+test
    val_test_size = int(max_train_samples_total * total_ratio / train_ratio)
    
    # Répartir proportionnellement entre val et test
    val_size = int(val_test_size * (val_ratio / total_ratio))
    test_size = val_test_size - val_size
    
    # Si les ensembles de validation et test sont trop grands, les réduire proportionnellement
    current_val_size = len(val_data)
    current_test_size = len(test_data)
    
    if current_val_size > val_size:
        val_data = val_data.sample(val_size, random_state=42)
        print(f"Ensemble de validation réduit à {len(val_data)} échantillons pour maintenir les proportions")
    
    if current_test_size > test_size:
        test_data = test_data.sample(test_size, random_state=42)
        print(f"Ensemble de test réduit à {len(test_data)} échantillons pour maintenir les proportions")
    
    print(f"Nouvelles proportions: {len(train_data)} train ({len(train_data) / (len(train_data) + len(val_data) + len(test_data)):.2%}), "
          f"{len(val_data)} validation ({len(val_data) / (len(train_data) + len(val_data) + len(test_data)):.2%}), "
          f"{len(test_data)} test ({len(test_data) / (len(train_data) + len(val_data) + len(test_data)):.2%})")
    
    return val_data, test_data