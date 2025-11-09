#!/bin/bash

# Script pour lancer un entraînement en arrière-plan avec nohup
# Auteur: GitHub Copilot
# Date: 4 mai 2025

# Obtenir le chemin absolu du répertoire racine du projet
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# Vérifier si un fichier de configuration est fourni
if [ -z "$1" ]; then
    echo "Usage: $0 <chemin_config_yaml> [nom_log_personnalisé]"
    echo "Exemple: $0 ./config/config.yaml my_training"
    exit 1
fi

# Convertir le chemin de configuration en chemin absolu s'il est relatif
if [[ "$1" == ./* ]]; then
    CONFIG_PATH="${PROJECT_ROOT}/${1#./}"
else
    CONFIG_PATH="$1"
fi

LOG_NAME="${2:-training}"  # Utiliser le nom fourni ou "training" par défaut

# Vérifier si le fichier de configuration existe
if [ ! -f "$CONFIG_PATH" ]; then
    echo "Erreur: Le fichier de configuration '$CONFIG_PATH' n'existe pas."
    exit 1
fi

# Déterminer le chemin du répertoire du modèle
if [[ "$CONFIG_PATH" == *"modèle_pytorch/config"* ]]; then
    MODEL_DIR="${PROJECT_ROOT}/modèle_pytorch"
else
    MODEL_DIR="$(dirname "$(dirname "$CONFIG_PATH")")"
fi

# Créer un dossier pour les logs s'il n'existe pas
LOGS_DIR="${PROJECT_ROOT}/logs/nohup_logs"
mkdir -p "$LOGS_DIR"

# Générer un nom de fichier de log unique avec horodatage
TIMESTAMP=$(date +"%Y%m%d-%H%M%S")
LOG_FILE="${LOGS_DIR}/${LOG_NAME}_${TIMESTAMP}.log"

# Informations sur le lancement
echo "----------------------------------------"
echo "Lancement de l'entraînement en arrière-plan"
echo "Configuration: $CONFIG_PATH"
echo "Répertoire du modèle: $MODEL_DIR"
echo "Log: $LOG_FILE"
echo "Date: $(date)"
echo "----------------------------------------"

# Changer de répertoire et lancer l'entraînement
cd "$MODEL_DIR" || { echo "Erreur: Impossible d'accéder au répertoire $MODEL_DIR"; exit 1; }
nohup python train.py --config "$CONFIG_PATH" > "$LOG_FILE" 2>&1 &

# Récupérer le PID du processus en arrière-plan
PID=$!
echo "Entraînement lancé avec PID: $PID"
echo "$PID" > "${LOGS_DIR}/${LOG_NAME}_${TIMESTAMP}.pid"
echo "Pour suivre les logs en temps réel: tail -f $LOG_FILE"
echo "Pour arrêter l'entraînement: kill $PID"