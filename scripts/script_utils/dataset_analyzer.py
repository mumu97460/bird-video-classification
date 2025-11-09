#!/usr/bin/env python3
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter
from datetime import datetime
import random
from PIL import Image
import cv2
from tabulate import tabulate
from sklearn.metrics import confusion_matrix
import matplotlib.ticker as ticker

class DatasetAnalyzer:
    """Classe pour analyser et générer des rapports sur un dataset."""
    
    def __init__(self, dataset_path, annotations_file=None):
        """
        Initialise l'analyseur de dataset.
        
        Args:
            dataset_path: Chemin vers le répertoire du dataset
            annotations_file: Chemin vers le fichier d'annotations (optionnel)
        """
        self.dataset_path = Path(dataset_path)
        self.annotations_file = annotations_file
        self.annotations_df = None
        self.species_list = None
        self.train_dir = self.dataset_path / "train"
        self.val_dir = self.dataset_path / "val"
        self.test_dir = self.dataset_path / "test"
        
        # Lire le mapping des espèces
        self.species_mapping = {}
        mapping_file = self.dataset_path / "species_mapping.txt"
        if mapping_file.exists():
            with open(mapping_file, 'r') as f:
                for line in f:
                    parts = line.strip().split(': ')
                    if len(parts) == 2:
                        idx, species = parts
                        self.species_mapping[int(idx)] = species
            
            # Créer la liste des espèces dans l'ordre du mapping
            self.species_list = [self.species_mapping[i] for i in sorted(self.species_mapping.keys())]
        
        # Si un fichier d'annotations est fourni, le charger
        if annotations_file and os.path.exists(annotations_file):
            self.annotations_df = pd.read_csv(annotations_file, sep='\t')
    
    def count_samples(self):
        """
        Compte le nombre d'échantillons dans chaque partie du dataset.
        
        Returns:
            dict: Dictionnaire avec les comptages par espèce et par split
        """
        results = {
            'train': self._count_directory_samples(self.train_dir),
            'val': self._count_directory_samples(self.val_dir),
            'test': self._count_directory_samples(self.test_dir),
        }
        
        # Calculer les totaux
        all_species = set()
        for split_data in results.values():
            all_species.update(split_data.keys())
        
        totals = Counter()
        for species in all_species:
            for split in ['train', 'val', 'test']:
                if species in results[split]:
                    totals[species] += results[split][species]
        
        results['total'] = dict(totals)
        
        return results
    
    def _count_directory_samples(self, directory):
        """
        Compte le nombre d'échantillons dans un répertoire par espèce.
        
        Args:
            directory: Chemin du répertoire à compter
            
        Returns:
            Counter: Compteur des espèces dans le répertoire
        """
        counts = Counter()
        if not directory.exists():
            return counts
            
        for species_dir in directory.iterdir():
            if species_dir.is_dir():
                species = species_dir.name
                sample_count = len([f for f in species_dir.iterdir() if f.is_file() or f.is_symlink()])
                counts[species] = sample_count
                
        return counts
    
    def plot_distribution(self, output_dir=None):
        """
        Génère un graphique de distribution des espèces dans le dataset.
        
        Args:
            output_dir: Répertoire où sauvegarder les graphiques (optionnel)
            
        Returns:
            Path: Chemin du fichier sauvegardé
        """
        counts = self.count_samples()
        
        # Créer un DataFrame pour faciliter le tracé
        plot_data = []
        for species, total in counts['total'].items():
            train_count = counts['train'].get(species, 0)
            val_count = counts['val'].get(species, 0)
            test_count = counts['test'].get(species, 0)
            
            plot_data.append({
                'species': species,
                'train': train_count,
                'val': val_count,
                'test': test_count,
                'total': total
            })
        
        df = pd.DataFrame(plot_data).sort_values('total', ascending=False)
        
        # Créer le graphique de distribution
        plt.figure(figsize=(14, 8))
        bar_width = 0.8
        
        # Définir des couleurs pour chaque split
        colors = {'train': '#1f77b4', 'val': '#ff7f0e', 'test': '#2ca02c'}
        
        # Préparer les données pour l'empilement
        bottom = np.zeros(len(df))
        
        for split in ['train', 'val', 'test']:
            plt.bar(df['species'], df[split], bar_width, label=split, bottom=bottom, color=colors[split])
            bottom += df[split].values
        
        plt.xlabel('Espèce')
        plt.ylabel('Nombre d\'échantillons')
        plt.title('Distribution des échantillons par espèce et par partie du dataset')
        plt.xticks(rotation=90)
        plt.legend()
        plt.tight_layout()
        
        # Sauvegarder si un répertoire de sortie est spécifié
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / 'distribution_par_espece.png'
            plt.savefig(output_path)
            plt.close()
            return output_path
        else:
            plt.show()
            plt.close()
            return None
    
    def plot_proportions(self, output_dir=None):
        """
        Génère un graphique circulaire montrant la proportion des espèces dans le dataset.
        
        Args:
            output_dir: Répertoire où sauvegarder les graphiques (optionnel)
            
        Returns:
            Path: Chemin du fichier sauvegardé
        """
        counts = self.count_samples()
        
        # Extraire les données pour le graphique
        species = []
        values = []
        
        for species_name, count in sorted(counts['total'].items(), key=lambda x: x[1], reverse=True):
            species.append(species_name)
            values.append(count)
        
        # Combiner les espèces moins fréquentes en "Autres" si elles sont trop nombreuses
        max_display = 10
        if len(species) > max_display:
            other_count = sum(values[max_display:])
            species = species[:max_display] + ['Autres']
            values = values[:max_display] + [other_count]
        
        # Créer le graphique
        plt.figure(figsize=(10, 10))
        patches, texts, autotexts = plt.pie(values, labels=species, autopct='%1.1f%%', startangle=90)
        
        # Améliorer la lisibilité
        for text in texts:
            text.set_fontsize(9)
        for autotext in autotexts:
            autotext.set_fontsize(9)
            autotext.set_color('white')
        
        plt.axis('equal')
        plt.title('Proportion des espèces dans le dataset')
        plt.tight_layout()
        
        # Sauvegarder si un répertoire de sortie est spécifié
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / 'proportions_especes.png'
            plt.savefig(output_path)
            plt.close()
            return output_path
        else:
            plt.show()
            plt.close()
            return None
    
    def plot_split_comparison(self, output_dir=None):
        """
        Génère un graphique comparant la taille des différentes parties du dataset.
        
        Args:
            output_dir: Répertoire où sauvegarder les graphiques (optionnel)
            
        Returns:
            Path: Chemin du fichier sauvegardé
        """
        counts = self.count_samples()
        
        # Calculer les totaux par split
        split_totals = {
            'train': sum(counts['train'].values()),
            'val': sum(counts['val'].values()),
            'test': sum(counts['test'].values())
        }
        
        # Créer le graphique
        plt.figure(figsize=(10, 6))
        
        splits = list(split_totals.keys())
        values = [split_totals[split] for split in splits]
        
        bars = plt.bar(splits, values, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        
        # Ajouter les valeurs numériques au-dessus des barres
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 5,
                    f'{int(height)}',
                    ha='center', va='bottom')
        
        # Ajouter les pourcentages
        total = sum(values)
        for i, bar in enumerate(bars):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height/2,
                    f'{height/total*100:.1f}%',
                    ha='center', va='center', color='white', fontweight='bold')
        
        plt.ylabel('Nombre d\'échantillons')
        plt.title('Comparaison de la taille des parties du dataset')
        plt.tight_layout()
        
        # Sauvegarder si un répertoire de sortie est spécifié
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / 'comparaison_splits.png'
            plt.savefig(output_path)
            plt.close()
            return output_path
        else:
            plt.show()
            plt.close()
            return None
    
    def plot_temporal_distribution(self, output_dir=None):
        """
        Génère un graphique montrant la distribution temporelle des données.
        Cette fonction nécessite un fichier d'annotations.
        
        Args:
            output_dir: Répertoire où sauvegarder les graphiques (optionnel)
            
        Returns:
            Path: Chemin du fichier sauvegardé ou None si pas de données temporelles
        """
        if self.annotations_df is None:
            print("Aucun fichier d'annotations fourni, impossible de générer la distribution temporelle")
            return None
        
        # Vérifier si nous avons des colonnes temporelles
        if 'season' not in self.annotations_df.columns:
            print("Aucune colonne temporelle trouvée dans les annotations")
            return None
        
        # Extraire l'année à partir de la colonne 'season'
        if 'season' in self.annotations_df.columns:
            self.annotations_df['year'] = self.annotations_df['season'].str.split('-').str[0]
        
        # Filtrer uniquement les espèces présentes dans notre dataset
        if self.species_list:
            filtered_df = self.annotations_df[self.annotations_df['species'].isin(self.species_list)]
        else:
            filtered_df = self.annotations_df.copy()
        
        # Agréger par année et espèce
        yearly_counts = filtered_df.groupby(['year', 'species']).size().unstack().fillna(0)
        
        # Créer le graphique
        plt.figure(figsize=(14, 8))
        
        # Tracer les lignes pour chaque espèce
        for species in yearly_counts.columns:
            plt.plot(yearly_counts.index, yearly_counts[species], marker='o', linewidth=2, label=species)
        
        plt.xlabel('Année')
        plt.ylabel('Nombre d\'échantillons')
        plt.title('Distribution temporelle des espèces par année')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        
        # Sauvegarder si un répertoire de sortie est spécifié
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / 'distribution_temporelle.png'
            plt.savefig(output_path)
            plt.close()
            return output_path
        else:
            plt.show()
            plt.close()
            return None
    
    def sample_images(self, n_per_species=2, output_dir=None):
        """
        Échantillonne et affiche quelques images pour chaque espèce.
        
        Args:
            n_per_species: Nombre d'images à échantillonner par espèce
            output_dir: Répertoire où sauvegarder le montage d'images (optionnel)
            
        Returns:
            Path: Chemin du fichier sauvegardé ou None si l'extraction échoue
        """
        # On peut essayer d'extraire des images des vidéos pour visualisation
        print("Extraction d'images d'exemple à partir des vidéos...")
        try:
            counts = self.count_samples()
            
            # Limiter le nombre d'espèces pour ne pas avoir une image trop grande
            max_species = 10
            species_list = list(counts['train'].keys())[:max_species]
            
            # Nombre de lignes et colonnes pour le montage
            n_rows = len(species_list)
            n_cols = n_per_species
            
            # Taille de chaque vignette
            thumbnail_size = (160, 120)
            
            # Créer une image composite
            montage = Image.new('RGB', (thumbnail_size[0] * n_cols, thumbnail_size[1] * n_rows))
            
            # Pour chaque espèce, échantillonner quelques vidéos
            for i, species in enumerate(species_list):
                species_dir = self.train_dir / species
                if not species_dir.exists() or not species_dir.is_dir():
                    continue
                
                # Lister tous les fichiers vidéo
                video_files = list(species_dir.glob('*'))
                
                # Échantillonner aléatoirement si nous avons plus de fichiers que nécessaire
                if len(video_files) > n_per_species:
                    video_files = random.sample(video_files, n_per_species)
                
                # Pour chaque vidéo, extraire une image
                for j, video_file in enumerate(video_files):
                    if j >= n_per_species:
                        break
                        
                    try:
                        # Ouvrir la vidéo
                        cap = cv2.VideoCapture(str(video_file))
                        
                        # Déterminer le milieu de la vidéo
                        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        middle_frame = total_frames // 2
                        
                        # Aller au milieu de la vidéo
                        cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)
                        
                        # Lire une frame
                        ret, frame = cap.read()
                        
                        if ret:
                            # Convertir BGR à RGB
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            
                            # Redimensionner
                            thumbnail = cv2.resize(frame_rgb, thumbnail_size)
                            
                            # Convertir en Image PIL
                            thumb_pil = Image.fromarray(thumbnail)
                            
                            # Ajouter au montage
                            x_offset = j * thumbnail_size[0]
                            y_offset = i * thumbnail_size[1]
                            montage.paste(thumb_pil, (x_offset, y_offset))
                        
                        cap.release()
                    except Exception as e:
                        print(f"Erreur lors de l'extraction d'image de {video_file}: {str(e)}")
            
            # Ajouter des labels pour chaque espèce
            montage_with_labels = Image.new('RGB', (montage.width + 150, montage.height), color='white')
            montage_with_labels.paste(montage, (150, 0))
            
            # Créer un contexte de dessin
            import PIL.ImageDraw as ImageDraw
            import PIL.ImageFont as ImageFont
            
            draw = ImageDraw.Draw(montage_with_labels)
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", 12)
            except IOError:
                font = ImageFont.load_default()
            
            # Ajouter les noms des espèces
            for i, species in enumerate(species_list):
                y_offset = i * thumbnail_size[1] + thumbnail_size[1] // 2
                draw.text((10, y_offset), species, fill='black', font=font)
            
            # Sauvegarder si un répertoire de sortie est spécifié
            if output_dir:
                output_dir = Path(output_dir)
                output_dir.mkdir(parents=True, exist_ok=True)
                output_path = output_dir / 'exemples_especes.png'
                montage_with_labels.save(output_path)
                return output_path
            else:
                montage_with_labels.show()
                return None
        
        except Exception as e:
            print(f"Erreur lors de l'échantillonnage des images: {str(e)}")
            return None
    
    def generate_report(self, output_dir=None):
        """
        Génère un rapport complet sur le dataset.
        
        Args:
            output_dir: Répertoire où sauvegarder le rapport (par défaut dans le dossier du dataset)
            
        Returns:
            Path: Chemin du rapport HTML généré
        """
        if output_dir is None:
            output_dir = self.dataset_path / "rapport"
        else:
            output_dir = Path(output_dir)
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Générer tous les graphiques
        distribution_path = self.plot_distribution(output_dir)
        proportions_path = self.plot_proportions(output_dir)
        split_comparison_path = self.plot_split_comparison(output_dir)
        temporal_path = self.plot_temporal_distribution(output_dir)
        examples_path = self.sample_images(n_per_species=3, output_dir=output_dir)
        
        # Collecter les statistiques
        counts = self.count_samples()
        
        # Statistiques globales
        total_samples = sum(counts['total'].values())
        train_samples = sum(counts['train'].values())
        val_samples = sum(counts['val'].values())
        test_samples = sum(counts['test'].values())
        
        # Générer le rapport HTML
        report_path = output_dir / "rapport_dataset.html"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"""
            <!DOCTYPE html>
            <html lang="fr">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>Rapport d'analyse du dataset</title>
                <style>
                    body {{
                        font-family: Arial, sans-serif;
                        line-height: 1.6;
                        margin: 0;
                        padding: 20px;
                        max-width: 1200px;
                        margin: 0 auto;
                    }}
                    h1, h2, h3 {{
                        color: #333;
                    }}
                    table {{
                        border-collapse: collapse;
                        width: 100%;
                        margin-bottom: 20px;
                    }}
                    th, td {{
                        border: 1px solid #ddd;
                        padding: 8px;
                        text-align: left;
                    }}
                    th {{
                        background-color: #f2f2f2;
                    }}
                    tr:nth-child(even) {{
                        background-color: #f9f9f9;
                    }}
                    .stats-container {{
                        display: flex;
                        flex-wrap: wrap;
                        gap: 20px;
                        margin-bottom: 30px;
                    }}
                    .stat-box {{
                        background-color: #f2f2f2;
                        border-radius: 5px;
                        padding: 20px;
                        flex: 1;
                        min-width: 200px;
                        text-align: center;
                    }}
                    .stat-value {{
                        font-size: 24px;
                        font-weight: bold;
                        margin-bottom: 10px;
                    }}
                    .stat-label {{
                        font-size: 14px;
                    }}
                    .chart-container {{
                        margin-bottom: 40px;
                    }}
                    img {{
                        max-width: 100%;
                        height: auto;
                        display: block;
                        margin: 0 auto;
                        box-shadow: 0 2px 5px rgba(0, 0, 0, 0.1);
                    }}
                </style>
            </head>
            <body>
                <h1>Rapport d'analyse du dataset</h1>
                <p>Généré le {datetime.now().strftime('%d/%m/%Y à %H:%M:%S')}</p>
                <p>Chemin du dataset: {self.dataset_path}</p>
                
                <h2>Statistiques globales</h2>
                <div class="stats-container">
                    <div class="stat-box">
                        <div class="stat-value">{total_samples}</div>
                        <div class="stat-label">échantillons au total</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-value">{len(counts['total'])}</div>
                        <div class="stat-label">espèces</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-value">{train_samples}</div>
                        <div class="stat-label">échantillons d'entraînement</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-value">{val_samples}</div>
                        <div class="stat-label">échantillons de validation</div>
                    </div>
                    <div class="stat-box">
                        <div class="stat-value">{test_samples}</div>
                        <div class="stat-label">échantillons de test</div>
                    </div>
                </div>
            """)
            
            # Liste des espèces et leurs statistiques
            species_stats = []
            for species, total in sorted(counts['total'].items(), key=lambda x: x[1], reverse=True):
                train = counts['train'].get(species, 0)
                val = counts['val'].get(species, 0)
                test = counts['test'].get(species, 0)
                species_stats.append((species, train, val, test, total))
            
            f.write("""
                <h2>Détail par espèce</h2>
                <table>
                    <tr>
                        <th>Espèce</th>
                        <th>Entraînement</th>
                        <th>Validation</th>
                        <th>Test</th>
                        <th>Total</th>
                        <th>% du dataset</th>
                    </tr>
            """)
            
            for species, train, val, test, total in species_stats:
                percentage = (total / total_samples) * 100 if total_samples > 0 else 0
                f.write(f"""
                    <tr>
                        <td>{species}</td>
                        <td>{train}</td>
                        <td>{val}</td>
                        <td>{test}</td>
                        <td>{total}</td>
                        <td>{percentage:.2f}%</td>
                    </tr>
                """)
            
            f.write("</table>")
            
            # Inclure les graphiques
            f.write("<h2>Visualisations</h2>")
            
            if distribution_path:
                f.write(f"""
                <div class="chart-container">
                    <h3>Distribution des échantillons par espèce</h3>
                    <img src="{distribution_path.name}" alt="Distribution par espèce">
                </div>
                """)
            
            if proportions_path:
                f.write(f"""
                <div class="chart-container">
                    <h3>Proportion des espèces dans le dataset</h3>
                    <img src="{proportions_path.name}" alt="Proportion des espèces">
                </div>
                """)
            
            if split_comparison_path:
                f.write(f"""
                <div class="chart-container">
                    <h3>Comparaison de la taille des parties du dataset</h3>
                    <img src="{split_comparison_path.name}" alt="Comparaison des splits">
                </div>
                """)
            
            if temporal_path:
                f.write(f"""
                <div class="chart-container">
                    <h3>Distribution temporelle des espèces</h3>
                    <img src="{temporal_path.name}" alt="Distribution temporelle">
                </div>
                """)
            
            if examples_path:
                f.write(f"""
                <div class="chart-container">
                    <h3>Exemples d'images par espèce</h3>
                    <img src="{examples_path.name}" alt="Exemples d'images">
                    <p><em>Note: Images extraites du milieu des vidéos de l'ensemble d'entraînement</em></p>
                </div>
                """)
            
            # Conseils et recommandations
            f.write("""
                <h2>Analyse et recommandations</h2>
            """)
            
            # Déséquilibre de classe
            if len(species_stats) > 0:
                min_samples = min([total for _, _, _, _, total in species_stats])
                max_samples = max([total for _, _, _, _, total in species_stats])
                imbalance_ratio = max_samples / min_samples if min_samples > 0 else float('inf')
                
                if imbalance_ratio > 10:
                    f.write(f"""
                    <p><strong>Déséquilibre de classe important :</strong> Le ratio entre l'espèce la plus fréquente et la moins fréquente est de {imbalance_ratio:.1f}. 
                    Cela pourrait biaiser le modèle vers les classes surreprésentées. Envisagez des techniques comme l'augmentation de données pour les classes sous-représentées
                    ou l'utilisation de fonctions de coût adaptées au déséquilibre de classe.</p>
                    """)
                elif imbalance_ratio > 3:
                    f.write(f"""
                    <p><strong>Déséquilibre de classe modéré :</strong> Le ratio entre l'espèce la plus fréquente et la moins fréquente est de {imbalance_ratio:.1f}.
                    Ce déséquilibre est présent mais relativement modéré. Des techniques comme les poids de classe pourraient être bénéfiques.</p>
                    """)
                else:
                    f.write(f"""
                    <p><strong>Équilibre de classe satisfaisant :</strong> Le ratio entre l'espèce la plus fréquente et la moins fréquente est de {imbalance_ratio:.1f}.
                    Cette distribution relativement équilibrée devrait permettre une bonne généralisation.</p>
                    """)
            
            # Répartition train/val/test
            if total_samples > 0:
                train_ratio = train_samples / total_samples
                val_ratio = val_samples / total_samples
                test_ratio = test_samples / total_samples
                
                f.write(f"""
                <p><strong>Répartition des ensembles :</strong> Le dataset est réparti en {train_ratio:.1%} pour l'entraînement, 
                {val_ratio:.1%} pour la validation et {test_ratio:.1%} pour les tests. 
                """)
                
                if 0.6 <= train_ratio <= 0.85 and 0.05 <= val_ratio <= 0.2 and 0.05 <= test_ratio <= 0.2:
                    f.write("Cette répartition est appropriée pour l'entraînement d'un modèle robuste.</p>")
                else:
                    f.write("""Cette répartition s'écarte des proportions généralement recommandées (70-80% entraînement, 10-15% validation, 10-15% test). 
                    Vous pourriez envisager de réajuster ces proportions pour une meilleure évaluation du modèle.</p>""")
            
            # Taille totale du dataset
            if total_samples < 1000:
                f.write("""
                <p><strong>Taille du dataset :</strong> Le nombre total d'échantillons est relativement faible. L'augmentation de données
                sera probablement nécessaire pour améliorer la généralisation du modèle.</p>
                """)
            elif total_samples < 10000:
                f.write("""
                <p><strong>Taille du dataset :</strong> Le nombre d'échantillons est modéré. Si possible, collecter plus de données
                pourrait améliorer encore la performance, mais le dataset actuel est probablement utilisable.</p>
                """)
            else:
                f.write("""
                <p><strong>Taille du dataset :</strong> Le dataset a une taille substantielle, ce qui devrait permettre
                un bon apprentissage. Assurez-vous toutefois que toutes les classes sont bien représentées.</p>
                """)
            
            # Clôture du HTML
            f.write("""
                <h2>Conclusion</h2>
                <p>Ce rapport fournit un aperçu des caractéristiques principales du dataset. Il est recommandé de prendre en compte 
                les observations et recommandations ci-dessus lors de la configuration du processus d'entraînement.</p>
                <p><em>Rapport généré par DatasetAnalyzer</em></p>
            </body>
            </html>
            """)
        
        print(f"Rapport généré avec succès: {report_path}")
        return report_path


def generate_dataset_report(dataset_path, annotations_file=None, output_dir=None):
    """
    Fonction principale pour générer un rapport sur un dataset.
    
    Args:
        dataset_path: Chemin vers le répertoire du dataset
        annotations_file: Chemin vers le fichier d'annotations (optionnel)
        output_dir: Répertoire où sauvegarder le rapport (optionnel)
        
    Returns:
        Path: Chemin du rapport HTML généré
    """
    analyzer = DatasetAnalyzer(dataset_path, annotations_file)
    return analyzer.generate_report(output_dir)