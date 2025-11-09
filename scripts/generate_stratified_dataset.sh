#!/bin/bash

# Nom du fichier log
LOGFILE="stratified_dataset_$(date +%Y%m%d_%H%M%S).log"

# Définir le répertoire de rapport
REPORT_DIR="./dataset_reports/$(date +%Y%m%d)"

# Chemin vers le script Python
SCRIPT_DIR="$(dirname "$0")"
PYTHON_SCRIPT="${SCRIPT_DIR}/generate_symlink_splits.py"

# Créer le répertoire de rapport s'il n'existe pas
mkdir -p "$REPORT_DIR"

# Commande avec nohup pour exécuter en fond
nohup python "${PYTHON_SCRIPT}" \
 --annotations-file /media/dd4to/videos/videos_anon_filtered_export_only_annotated_2023-10-03.tsv \
 --videos-directory /media/dd4to/videos/data \
 --output-directory ./stratified_bird_dataset \
 --add-date \
 --max-species-count 500 \
 --min-species-count 10 \
 --min-videos-per-species 500 \
 --max-train-samples-per-species 1000 \
 --training-batch-size 16 \
 --stratified \
 --train-split 0.7 \
 --val-split 0.15 \
 --test-split 0.15 \
 --generate-report \
 --report-dir "$REPORT_DIR" \
 > "$LOGFILE" 2>&1 &

# Message de confirmation
echo "Script lancé avec nohup. Log : $LOGFILE"
echo "Le rapport sera généré dans : $REPORT_DIR"

