#!/usr/bin/env python3
import os
import argparse
from pathlib import Path
from datetime import datetime

# Import des modules utilitaires
from script_utils.config_utils import update_config
from script_utils.dataset_processors import prepare_dataset, prepare_stratified_dataset
from script_utils.dataset_analyzer import generate_dataset_report

def main():
    parser = argparse.ArgumentParser(description="Préparation des données pour l'entraînement du modèle d'identification d'oiseaux")
    parser.add_argument("--annotations-file", type=str, required=True,
                        help="Chemin vers le fichier d'annotations TSV")
    parser.add_argument("--videos-directory", type=str, required=True,
                        help="Répertoire contenant les vidéos MP4 (/media/dd4to/videos/data)")
    parser.add_argument("--output-directory", type=str, default="./bird_dataset",
                        help="Répertoire de sortie pour les liens symboliques")
    parser.add_argument("--add-date", action="store_true",
                        help="Ajouter la date du jour au nom du répertoire de sortie")
    parser.add_argument("--max-species-count", type=int, default=100,
                        help="Nombre maximum d'espèces à inclure")
    parser.add_argument("--min-species-count", type=int, default=10,
                        help="Nombre minimum d'espèces à inclure dans le dataset")
    parser.add_argument("--max-train-samples-per-species", type=int, default=0,
                        help="Nombre maximum de vidéos à prendre par espèce pour l'entraînement (0=pas de limite)")
    parser.add_argument("--max-train-samples-total", type=int, default=0,
                        help="Nombre maximum total d'échantillons dans l'ensemble d'entraînement (0=pas de limite)")
    parser.add_argument("--min-videos-per-species", type=int, default=500,
                        help="Nombre minimum de vidéos requises pour qu'une espèce soit incluse dans le dataset")
    parser.add_argument("--test-year", type=str, default=None,
                        help="Année spécifique à utiliser pour l'ensemble de test")
    parser.add_argument("--validation-year", type=str, default=None,
                        help="Année spécifique à utiliser pour l'ensemble de validation")  
    parser.add_argument("--training-batch-size", type=int, default=8,
                        help="Taille du batch pour l'entraînement")
    parser.add_argument("--config-file", type=str, default="./modèle_pytorch/config/config.yaml",
                        help="Chemin vers le fichier de configuration")
    parser.add_argument("--skip-data-prep", action="store_true",
                        help="Ignorer l'étape de préparation des données")
    parser.add_argument("--stratified", action="store_true",
                        help="Utiliser la préparation de dataset stratifié sans dépendre des années")
    parser.add_argument("--train-split", type=float, default=0.7,
                        help="Pourcentage de l'ensemble d'entraînement (mode stratifié uniquement)")
    parser.add_argument("--val-split", type=float, default=0.15,
                        help="Pourcentage de l'ensemble de validation (mode stratifié uniquement)")
    parser.add_argument("--test-split", type=float, default=0.15,
                        help="Pourcentage de l'ensemble de test (mode stratifié uniquement)")
    
    # Nouvelles options pour le rapport
    parser.add_argument("--generate-report", action="store_true",
                        help="Générer un rapport d'analyse détaillé du dataset")
    parser.add_argument("--report-dir", type=str, default=None,
                        help="Répertoire pour sauvegarder le rapport (par défaut: dossier 'rapport' dans le répertoire de sortie)")
    
    args = parser.parse_args()
    
    # Ajouter la date au répertoire de sortie si demandé
    if args.add_date:
        date_str = datetime.now().strftime("%Y-%m-%d")
        output_dir = Path(args.output_directory)
        # Ajouter la date à la fin du nom du répertoire
        if output_dir.name.endswith("/"):
            new_output_dir = output_dir.parent / f"{output_dir.name.rstrip('/')}_{date_str}"
        else:
            new_output_dir = output_dir.parent / f"{output_dir.name}_{date_str}"
        args.output_directory = str(new_output_dir)
        print(f"Répertoire de sortie avec date: {args.output_directory}")
    
    # Vérifier que les pourcentages de répartition en mode stratifié sont valides
    if args.stratified:
        total_split = args.train_split + args.val_split + args.test_split
        if not 0.99 <= total_split <= 1.01:  # Permettre une légère erreur de virgule flottante
            print(f"ERREUR: Les pourcentages de répartition ({args.train_split}, {args.val_split}, {args.test_split}) "
                  f"doivent totaliser 1.0, mais somment à {total_split}")
            return
    
    # Préparer les données si demandé
    if not args.skip_data_prep:
        if args.stratified:
            prepare_stratified_dataset(args)
        else:
            prepare_dataset(args)
    else:
        print("Étape de préparation des données ignorée.")
    
    # Mettre à jour la configuration
    update_config(args.config_file, args.output_directory, args.training_batch_size)
    
    # Générer le rapport si demandé
    if args.generate_report:
        print("\n=== GÉNÉRATION DU RAPPORT D'ANALYSE ===")
        report_path = generate_dataset_report(
            dataset_path=args.output_directory, 
            annotations_file=args.annotations_file,
            output_dir=args.report_dir
        )
        print(f"Rapport généré et disponible à: {report_path}")
        print(f"Ouvrez ce fichier dans un navigateur pour visualiser le rapport complet.")

if __name__ == "__main__":
    main()