#!/usr/bin/env python3
import os
import argparse
import cv2
import pandas as pd
from tqdm import tqdm
import shutil
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed

# Configuration du logger
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("verify_videos.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def verify_video(video_path):
    """
    Vérifie si une vidéo peut être lue correctement en essayant d'en extraire quelques frames.
    
    Args:
        video_path: Chemin vers le fichier vidéo à vérifier
    
    Returns:
        tuple: (chemin, résultat, message_erreur)
            - True si la vidéo est lisible, False sinon
            - Message d'erreur si la vidéo est corrompue, None sinon
    """
    try:
        # Essayer d'ouvrir la vidéo
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return video_path, False, "Impossible d'ouvrir le fichier vidéo"
        
        # Vérifier s'il y a des frames
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count <= 0:
            cap.release()
            return video_path, False, "Pas de frames dans la vidéo"
        
        # Essayer de lire quelques frames (1, milieu, fin)
        positions_to_check = [0, frame_count // 2, frame_count - 1]
        for pos in positions_to_check:
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ret, frame = cap.read()
            if not ret:
                cap.release()
                return video_path, False, f"Impossible de lire la frame à la position {pos}/{frame_count}"
        
        # Vidéo semble correcte
        cap.release()
        return video_path, True, None
    except Exception as e:
        return video_path, False, str(e)

def find_video_files(directory):
    """
    Recherche tous les fichiers vidéo dans un répertoire et ses sous-répertoires.
    
    Args:
        directory: Répertoire à parcourir
    
    Returns:
        list: Liste des chemins de fichiers vidéo trouvés
    """
    video_files = []
    
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(('.mp4', '.avi', '.mov', '.mkv')):
                video_path = os.path.join(root, file)
                video_files.append(video_path)
    
    return video_files

def verify_videos_in_directory(directory, output_file=None, move_corrupted=None, max_workers=4):
    """
    Vérifie tous les fichiers vidéo dans un répertoire et ses sous-répertoires.
    
    Args:
        directory: Répertoire à parcourir
        output_file: Fichier de sortie pour stocker les résultats
        move_corrupted: Dossier où déplacer les vidéos corrompues
        max_workers: Nombre maximum de processus parallèles
    
    Returns:
        dict: Dictionnaire avec les statistiques (total, corrupted, ok)
    """
    video_files = find_video_files(directory)
    total_videos = len(video_files)
    
    logger.info(f"Vérification de {total_videos} fichiers vidéo dans {directory}")
    
    corrupted_videos = []
    ok_videos = []
    
    # Créer le dossier pour les vidéos corrompues si nécessaire
    if move_corrupted:
        os.makedirs(move_corrupted, exist_ok=True)
    
    # Utiliser le multiprocessing pour accélérer la vérification
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(verify_video, video_path) for video_path in video_files]
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Vérification des vidéos"):
            video_path, is_ok, error_msg = future.result()
            
            if not is_ok:
                corrupted_videos.append((video_path, error_msg))
                logger.warning(f"Vidéo corrompue: {video_path} - Erreur: {error_msg}")
                
                # Déplacer les vidéos corrompues si demandé
                if move_corrupted:
                    # Préserver la structure de répertoires
                    rel_path = os.path.relpath(video_path, directory)
                    dest_path = os.path.join(move_corrupted, rel_path)
                    
                    # Créer les dossiers nécessaires
                    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                    
                    try:
                        shutil.move(video_path, dest_path)
                        logger.info(f"Déplacé: {video_path} -> {dest_path}")
                    except Exception as e:
                        logger.error(f"Erreur lors du déplacement de {video_path}: {e}")
            else:
                ok_videos.append(video_path)
    
    # Créer un rapport
    results = {
        "total": total_videos,
        "corrupted": len(corrupted_videos),
        "ok": len(ok_videos)
    }
    
    logger.info(f"Résumé: Total={total_videos}, OK={len(ok_videos)}, Corrompues={len(corrupted_videos)}")
    
    # Enregistrer les résultats dans un fichier si demandé
    if output_file:
        df = pd.DataFrame(
            corrupted_videos, 
            columns=["path", "error"]
        )
        df.to_csv(output_file, index=False)
        logger.info(f"Liste des vidéos corrompues enregistrée dans {output_file}")
    
    return results

def verify_splits(splits_dir, output_prefix, move_corrupted=None, max_workers=4):
    """
    Vérifie tous les fichiers vidéo dans les splits train, val et test.
    
    Args:
        splits_dir: Dossier contenant les dossiers train, val et test
        output_prefix: Préfixe pour les fichiers de sortie
        move_corrupted: Dossier où déplacer les vidéos corrompues
        max_workers: Nombre maximum de processus parallèles
    """
    # Vérifier chaque split
    splits = ["train", "val", "test"]
    all_results = {}
    
    for split in splits:
        split_dir = os.path.join(splits_dir, split)
        if not os.path.isdir(split_dir):
            logger.warning(f"Le dossier de split {split_dir} n'existe pas, ignoré")
            continue
        
        output_file = f"{output_prefix}_{split}_corrupted.csv" if output_prefix else None
        move_dir = os.path.join(move_corrupted, split) if move_corrupted else None
        
        logger.info(f"Vérification du split '{split}' dans {split_dir}")
        results = verify_videos_in_directory(split_dir, output_file, move_dir, max_workers)
        all_results[split] = results
    
    # Afficher le résumé global
    logger.info("\nRésumé global:")
    total_all = sum(res["total"] for res in all_results.values())
    corrupted_all = sum(res["corrupted"] for res in all_results.values())
    
    for split, res in all_results.items():
        logger.info(f"  - {split}: {res['ok']}/{res['total']} vidéos OK ({res['corrupted']} corrompues)")
    
    logger.info(f"Total: {total_all - corrupted_all}/{total_all} vidéos OK ({corrupted_all} corrompues)")

def main():
    parser = argparse.ArgumentParser(description="Vérifie l'intégrité des fichiers vidéo.")
    parser.add_argument(
        "--splits-dir", 
        type=str, 
        help="Dossier contenant les dossiers train, val et test"
    )
    parser.add_argument(
        "--single-dir",
        type=str,
        help="Vérifier un seul dossier au lieu des splits"
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="corrupted",
        help="Préfixe pour les fichiers CSV de résultats (par défaut: 'corrupted')"
    )
    parser.add_argument(
        "--move-corrupted",
        type=str,
        help="Déplacer les vidéos corrompues vers ce dossier"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Nombre maximum de processus parallèles (par défaut: 4)"
    )
    
    args = parser.parse_args()
    
    if not args.splits_dir and not args.single_dir:
        parser.error("Vous devez spécifier --splits-dir ou --single-dir")
    
    if args.splits_dir:
        verify_splits(args.splits_dir, args.output_prefix, args.move_corrupted, args.max_workers)
    else:
        output_file = f"{args.output_prefix}_corrupted.csv" if args.output_prefix else None
        verify_videos_in_directory(args.single_dir, output_file, args.move_corrupted, args.max_workers)

if __name__ == "__main__":
    main()