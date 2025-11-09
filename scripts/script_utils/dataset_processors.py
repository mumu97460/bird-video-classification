#!/usr/bin/env python3
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from .dataset_utils import (
    filter_species_by_counts,
    prepare_dataset_directories,
    limit_samples_per_species,
    limit_total_samples,
    adjust_val_test_proportions
)

from .symlink_utils import create_dataset_symlinks

def prepare_dataset(args):
    """Prépare un dataset organisé pour l'entraînement à partir des annotations, en utilisant l'année comme critère de séparation.
    
    Args:
        args: Arguments de ligne de commande contenant les paramètres de préparation
    """
    print(f"Chargement des annotations depuis {args.annotations_file}...")
    df = pd.read_csv(args.annotations_file, sep='\t')
    
    # Filtrer les entrées sans oiseau
    df = df[df['species'] != "Pas d'oiseau"]
    
    # Extraire l'année à partir de la colonne 'season'
    df['year'] = df['season'].str.split('-').str[0]
    
    # Filtrer les espèces qui ont suffisamment de vidéos
    eligible_species = filter_species_by_counts(
        df, 
        args.min_videos_per_species, 
        args.min_species_count, 
        args.max_species_count
    )
    
    # Créer la structure des répertoires
    _, train_dir, val_dir, test_dir = prepare_dataset_directories(args.output_directory, eligible_species)
    
    # Filtrer le DataFrame pour ne conserver que les espèces sélectionnées
    filtered_df = df[df['species'].isin(eligible_species)]
    
    # Répartition des données selon les années
    test_year = args.test_year or "2022"  # par défaut 2022
    val_year = args.validation_year or "2021"    # par défaut 2021
    
    print(f"Année pour l'ensemble de test: {test_year}")
    print(f"Année pour l'ensemble de validation: {val_year}")
    
    # Diviser en ensembles d'apprentissage, validation et test
    test_data = filtered_df[filtered_df['year'] == test_year]
    val_data = filtered_df[filtered_df['year'] == val_year]
    train_data = filtered_df[~filtered_df['year'].isin([test_year, val_year])]
    
    print(f"Nombre d'exemples d'entraînement: {len(train_data)}")
    print(f"Nombre d'exemples de validation: {len(val_data)}")
    print(f"Nombre d'exemples de test: {len(test_data)}")
    
    # Limiter le nombre d'échantillons d'entraînement par espèce si spécifié
    train_data = limit_samples_per_species(train_data, eligible_species, args.max_train_samples_per_species)
    
    # Limiter le nombre total d'échantillons d'entraînement si spécifié
    train_data = limit_total_samples(train_data, eligible_species, args.max_train_samples_total)
        
    # Pour la méthode basée sur les années, on ne recalcule pas les proportions de validation et test
    
    # Créer les liens symboliques
    print("Création des liens symboliques...")
    
    # Créer les ensembles de données
    create_dataset_symlinks(train_data, train_dir, "entraînement", args.videos_directory)
    create_dataset_symlinks(val_data, val_dir, "validation", args.videos_directory)
    create_dataset_symlinks(test_data, test_dir, "test", args.videos_directory)

def prepare_stratified_dataset(args):
    """Prépare un dataset stratifié sans utiliser les années comme critère de séparation.
    
    Args:
        args: Arguments de ligne de commande contenant les paramètres de préparation
    """
    print(f"Chargement des annotations depuis {args.annotations_file}...")
    df = pd.read_csv(args.annotations_file, sep='\t')
    
    # Filtrer les entrées sans oiseau
    df = df[df['species'] != "Pas d'oiseau"]
    
    # Filtrer les espèces qui ont suffisamment de vidéos
    eligible_species = filter_species_by_counts(
        df, 
        args.min_videos_per_species, 
        args.min_species_count, 
        args.max_species_count
    )
    
    # Créer la structure des répertoires
    _, train_dir, val_dir, test_dir = prepare_dataset_directories(args.output_directory, eligible_species)
    
    # Filtrer le DataFrame pour ne conserver que les espèces sélectionnées
    filtered_df = df[df['species'].isin(eligible_species)]
    print(f"Nombre total d'exemples filtrés: {len(filtered_df)}")
    
    # Dictionnaire pour stocker les données par espèce
    species_data = {}
    
    # Répartir les données par espèce
    for species in eligible_species:
        species_df = filtered_df[filtered_df['species'] == species]
        species_data[species] = species_df
        print(f"Espèce: {species}, Nombre d'exemples: {len(species_df)}")
    
    # Répartition en ensembles d'apprentissage (70%), validation (15%) et test (15%)
    train_ratio, val_ratio, test_ratio = args.train_split, args.val_split, args.test_split
    
    print(f"Répartition stratifiée: {train_ratio*100:.0f}% entraînement, {val_ratio*100:.0f}% validation, {test_ratio*100:.0f}% test")
    
    # Dictionnaires pour stocker les ensembles de données
    train_data_list, val_data_list, test_data_list = [], [], []
    
    # Pour chaque espèce, diviser les données de façon stratifiée
    for species, species_df in species_data.items():
        # Mélanger les données de manière aléatoire avec une graine fixe pour reproductibilité
        shuffled_df = species_df.sample(frac=1, random_state=42)
        
        # Calculer les indices de séparation
        n_samples = len(shuffled_df)
        train_end = int(n_samples * train_ratio)
        val_end = train_end + int(n_samples * val_ratio)
        
        # Diviser les données
        train_species = shuffled_df.iloc[:train_end]
        val_species = shuffled_df.iloc[train_end:val_end]
        test_species = shuffled_df.iloc[val_end:]
        
        # Ajouter aux listes correspondantes
        train_data_list.append(train_species)
        val_data_list.append(val_species)
        test_data_list.append(test_species)
        
        print(f"Espèce {species}: {len(train_species)} entraînement, {len(val_species)} validation, {len(test_species)} test")
    
    # Concaténer toutes les données
    train_data = pd.concat(train_data_list)
    val_data = pd.concat(val_data_list)
    test_data = pd.concat(test_data_list)
    
    print(f"Nombre total d'exemples d'entraînement: {len(train_data)}")
    print(f"Nombre total d'exemples de validation: {len(val_data)}")
    print(f"Nombre total d'exemples de test: {len(test_data)}")
    
    # Limiter le nombre d'échantillons d'entraînement par espèce si spécifié
    train_data = limit_samples_per_species(train_data, eligible_species, args.max_train_samples_per_species)
    
    # Limiter le nombre total d'échantillons d'entraînement si spécifié
    train_data = limit_total_samples(train_data, eligible_species, args.max_train_samples_total)
    
    # Pour le mode stratifié, recalculer les proportions pour val et test en fonction du train limité
    if args.max_train_samples_total > 0 and len(train_data) <= args.max_train_samples_total:
        val_data, test_data = adjust_val_test_proportions(
            train_data, val_data, test_data,
            args.max_train_samples_total, train_ratio, val_ratio, test_ratio
        )
    
    # Créer les liens symboliques
    print("Création des liens symboliques...")
    
    # Créer les ensembles de données
    create_dataset_symlinks(train_data, train_dir, "entraînement", args.videos_directory)
    create_dataset_symlinks(val_data, val_dir, "validation", args.videos_directory)
    create_dataset_symlinks(test_data, test_dir, "test", args.videos_directory)