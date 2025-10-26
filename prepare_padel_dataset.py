"""
Prépare le dataset PadelTracker pour l'entraînement TrackNetV3

Usage:
    python prepare_padel_dataset.py --extract_all
    python prepare_padel_dataset.py --create_splits

Étape 1: Extrait toutes les frames en JPG
Étape 2: Crée les splits train/val/test en préservant les séquences temporelles
"""

import os
import json
import cv2
import shutil
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from rich.progress import track

def parse_coco_json(json_path):
    """Parse le fichier COCO JSON et retourne les annotations de balle"""
    with open(json_path, 'r') as f:
        data = json.load(f)

    # Créer un mapping image_id -> frame_number
    images = {}
    for img in data['images']:
        images[img['id']] = {
            'file_name': img['file_name'],
            'width': img['width'],
            'height': img['height']
        }

    # Extraire les annotations de balle (category_id = 1)
    ball_annotations = {}
    for ann in data['annotations']:
        if ann['category_id'] == 1:  # Ball
            image_id = ann['image_id']
            bbox = ann['bbox']  # [x, y, width, height]

            # Calculer le centre de la bounding box
            cx = bbox[0] + bbox[2] / 2
            cy = bbox[1] + bbox[3] / 2

            ball_annotations[image_id] = {
                'x': int(cx),
                'y': int(cy),
                'visibility': 1
            }

    return images, ball_annotations

def extract_all_frames(video_path, output_dir, quality=95):
    """
    Extrait TOUTES les frames d'une vidéo en JPG

    Args:
        video_path: Chemin vers la vidéo
        output_dir: Dossier de sortie
        quality: Qualité JPG (0-100, défaut 95 = haute qualité)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Vidéo: {video_path}")
    print(f"  FPS: {fps}")
    print(f"  Total frames: {total_frames}")
    print(f"  Format: JPG (quality={quality})")

    for i in track(range(total_frames), description="Extraction frames"):
        ret, frame = cap.read()
        if not ret:
            break

        # Sauvegarder en JPG avec qualité configurable
        cv2.imwrite(
            str(output_dir / f"{i}.jpg"),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, quality]
        )

    cap.release()
    print(f"✓ {total_frames} frames extraites dans {output_dir}")

    return fps, total_frames

def create_tracknet_dataset(
    video_path,
    json_path,
    output_dir,
    match_name='match1',
    rally_name='rally1',
    split='train',
    start_frame=0,
    max_frames=None
):
    """
    Crée la structure TrackNetV3 à partir d'une vidéo et annotations COCO
    """

    video_path = Path(video_path)
    json_path = Path(json_path)
    output_dir = Path(output_dir)

    print(f"\n=== Préparation dataset TrackNetV3 ===")
    print(f"Split: {split}")
    print(f"Match: {match_name}, Rally: {rally_name}")

    # Créer la structure de dossiers
    match_dir = output_dir / split / match_name
    video_dir = match_dir / "video"
    frame_dir = match_dir / "frame" / rally_name
    csv_dir = match_dir / "csv"

    video_dir.mkdir(parents=True, exist_ok=True)
    frame_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copier la vidéo
    print(f"\n1. Copie de la vidéo...")
    dst_video = video_dir / f"{rally_name}.mp4"
    if not dst_video.exists():
        shutil.copy2(video_path, dst_video)
        print(f"✓ Vidéo copiée: {dst_video}")
    else:
        print(f"✓ Vidéo déjà présente: {dst_video}")

    # 2. Extraire les frames
    print(f"\n2. Extraction des frames...")
    fps, num_frames = extract_frames_from_video(
        video_path,
        frame_dir,
        start_frame=start_frame,
        max_frames=max_frames
    )

    # 3. Parser les annotations COCO
    print(f"\n3. Parsing des annotations COCO...")
    images, ball_annotations = parse_coco_json(json_path)
    print(f"✓ {len(images)} images dans le JSON")
    print(f"✓ {len(ball_annotations)} annotations de balle")

    # 4. Créer le CSV TrackNetV3
    print(f"\n4. Génération du CSV TrackNetV3...")
    csv_data = []

    for frame_idx in range(num_frames):
        # Trouver l'image correspondante dans le JSON
        # Les frames JSON commencent à start_frame
        json_frame_idx = start_frame + frame_idx + 1  # +1 car JSON commence à 1

        # Chercher l'annotation correspondante
        annotation = None
        for img_id, img_info in images.items():
            if img_info['file_name'] == f"frame_{json_frame_idx:06d}.PNG":
                annotation = ball_annotations.get(img_id)
                break

        if annotation:
            csv_data.append({
                'Frame': frame_idx,
                'Visibility': annotation['visibility'],
                'X': annotation['x'],
                'Y': annotation['y']
            })
        else:
            # Pas d'annotation pour cette frame (balle cachée ou non annotée)
            csv_data.append({
                'Frame': frame_idx,
                'Visibility': 0,
                'X': 0,
                'Y': 0
            })

    # Sauvegarder le CSV
    csv_path = csv_dir / f"{rally_name}_ball.csv"
    df = pd.DataFrame(csv_data)
    df.to_csv(csv_path, index=False)

    print(f"✓ CSV sauvegardé: {csv_path}")
    print(f"  Total frames: {len(df)}")
    print(f"  Balles visibles: {df['Visibility'].sum()}")
    print(f"  Balles cachées: {len(df) - df['Visibility'].sum()}")

    # 5. Résumé
    print(f"\n=== Dataset créé avec succès ===")
    print(f"Structure:")
    print(f"  {match_dir}/")
    print(f"  ├── video/{rally_name}.mp4")
    print(f"  ├── frame/{rally_name}/")
    print(f"  │   ├── 0.png ... {num_frames-1}.png")
    print(f"  └── csv/{rally_name}_ball.csv")
    print(f"\nProchaines étapes:")
    print(f"1. Créer un validation set (répéter avec split='val' et une autre portion de vidéo)")
    print(f"2. Vérifier: cd TracknetV3 && python preprocess.py")
    print(f"3. Entraîner: cd TracknetV3 && python train.py --model_name TrackNet --epochs 30")

def create_splits_from_all_frames(
    all_frames_dir,
    json_path,
    output_dir,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    seq_len=8,
    seed=42,
    sequential=True
):
    """
    Crée les splits train/val/test en préservant les séquences temporelles

    Args:
        all_frames_dir: Dossier contenant toutes les frames extraites
        json_path: Chemin vers le JSON d'annotations
        output_dir: Dossier de sortie
        train_ratio: Ratio pour train (défaut 0.7)
        val_ratio: Ratio pour val (défaut 0.15)
        test_ratio: Ratio pour test (défaut 0.15)
        seq_len: Longueur des séquences (défaut 8)
        seed: Seed aléatoire (pour mode random)
        sequential: Si True, split séquentiel. Si False, split aléatoire par segments (défaut True)
    """
    np.random.seed(seed)

    all_frames_dir = Path(all_frames_dir)
    output_dir = Path(output_dir)

    split_mode = "séquentiel" if sequential else "aléatoire"
    print(f"\n=== Création des splits ({split_mode}) ===")
    print(f"Splits: train={train_ratio:.0%}, val={val_ratio:.0%}, test={test_ratio:.0%}")
    print(f"Longueur séquence: {seq_len} frames")

    # 1. Lister toutes les frames
    frame_files = sorted(all_frames_dir.glob("*.jpg"), key=lambda x: int(x.stem))
    num_frames = len(frame_files)
    print(f"✓ {num_frames} frames trouvées")

    # 2. Parser les annotations
    print("✓ Parsing annotations...")
    images, ball_annotations = parse_coco_json(json_path)

    # 2.5 Trouver la plage de frames avec annotations
    annotated_frames = set()
    for img_id, img_info in images.items():
        if img_id in ball_annotations:
            # Extraire le numéro de frame du nom de fichier
            frame_num = int(img_info['file_name'].split('_')[1].split('.')[0])
            annotated_frames.add(frame_num)

    if annotated_frames:
        min_annotated = min(annotated_frames)
        max_annotated = max(annotated_frames)
        num_annotated_frames = max_annotated - min_annotated + 1
        print(f"✓ Annotations trouvées: frames {min_annotated} → {max_annotated} ({len(annotated_frames)} frames avec balle)")
        print(f"⚠️  IMPORTANT: On va créer les splits UNIQUEMENT sur la partie annotée ({num_annotated_frames} frames)")
    else:
        print("❌ ERREUR: Aucune annotation trouvée dans le JSON!")
        return

    # 3. Créer des segments de frames (pour préserver les séquences temporelles)
    # IMPORTANT: On utilise uniquement la partie annotée
    segment_size = seq_len * 10  # Segments de 80 frames (pour seq_len=8)
    num_segments = num_annotated_frames // segment_size
    segments = np.arange(num_segments)

    print(f"✓ {num_segments} segments créés (taille={segment_size})")

    # 4. Créer les splits selon le mode choisi
    if sequential:
        # Split séquentiel : train = début, val = milieu, test = fin
        print("  Mode: Split séquentiel (temporel)")
        n_train = int(num_segments * train_ratio)
        n_val = int(num_segments * val_ratio)

        train_segments = segments[:n_train]
        val_segments = segments[n_train:n_train + n_val]
        test_segments = segments[n_train + n_val:]
    else:
        # Split aléatoire par segments
        print("  Mode: Split aléatoire (mélange des segments)")
        np.random.shuffle(segments)

        n_train = int(num_segments * train_ratio)
        n_val = int(num_segments * val_ratio)

        train_segments = segments[:n_train]
        val_segments = segments[n_train:n_train + n_val]
        test_segments = segments[n_train + n_val:]

    print(f"  Train: {len(train_segments)} segments ({len(train_segments) * segment_size} frames)")
    print(f"  Val: {len(val_segments)} segments ({len(val_segments) * segment_size} frames)")
    print(f"  Test: {len(test_segments)} segments ({len(test_segments) * segment_size} frames)")

    if sequential:
        print(f"  Train frames: 0 → {len(train_segments) * segment_size}")
        print(f"  Val frames: {len(train_segments) * segment_size} → {(len(train_segments) + len(val_segments)) * segment_size}")
        print(f"  Test frames: {(len(train_segments) + len(val_segments)) * segment_size} → {num_segments * segment_size}")

    # 5. Créer chaque split
    for split_name, split_segments in [('train', train_segments), ('val', val_segments), ('test', test_segments)]:
        print(f"\n=== Création du split: {split_name} ===")

        match_dir = output_dir / split_name / 'match1'
        video_dir = match_dir / 'video'
        frame_dir = match_dir / 'frame' / 'rally1'
        csv_dir = match_dir / 'csv'

        frame_dir.mkdir(parents=True, exist_ok=True)
        csv_dir.mkdir(parents=True, exist_ok=True)

        # Copier les frames des segments sélectionnés
        csv_data = []
        dst_frame_idx = 0

        for seg_idx in track(sorted(split_segments), description=f"Copie frames {split_name}"):
            # Calculer les frames dans la partie annotée
            start_frame = min_annotated + seg_idx * segment_size
            end_frame = min(start_frame + segment_size, max_annotated + 1)

            for src_frame_idx in range(start_frame, end_frame):
                src_file = all_frames_dir / f"{src_frame_idx}.jpg"
                dst_file = frame_dir / f"{dst_frame_idx}.jpg"

                # Copier la frame
                shutil.copy2(src_file, dst_file)

                # Trouver l'annotation correspondante
                # Les frames JSON commencent à frame_000000.PNG = frame 0
                json_frame_name = f"frame_{src_frame_idx:06d}.PNG"

                annotation = None
                for img_id, img_info in images.items():
                    if img_info['file_name'] == json_frame_name:
                        annotation = ball_annotations.get(img_id)
                        break

                if annotation:
                    csv_data.append({
                        'Frame': dst_frame_idx,
                        'Visibility': annotation['visibility'],
                        'X': annotation['x'],
                        'Y': annotation['y']
                    })
                else:
                    csv_data.append({
                        'Frame': dst_frame_idx,
                        'Visibility': 0,
                        'X': 0,
                        'Y': 0
                    })

                dst_frame_idx += 1

        # Sauvegarder le CSV
        csv_path = csv_dir / 'rally1_ball.csv'
        df = pd.DataFrame(csv_data)
        df.to_csv(csv_path, index=False)

        print(f"✓ CSV sauvegardé: {csv_path}")
        print(f"  Total frames: {len(df)}")
        print(f"  Balles visibles: {df['Visibility'].sum()}")
        print(f"  Balles cachées: {len(df) - df['Visibility'].sum()}")

    print(f"\n✅ Splits créés avec succès dans {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--extract_all', action='store_true', help='Extraire toutes les frames')
    parser.add_argument('--create_splits', action='store_true', help='Créer les splits train/val/test')
    parser.add_argument('--video', type=str, default='dataset/2022_BCN_FinalM_1.mp4', help='Chemin vidéo')
    parser.add_argument('--json', type=str, default='dataset/labels/2022_BCN_FinalM_1_ball.json', help='Chemin JSON annotations')
    parser.add_argument('--frames_dir', type=str, default='dataset/frames_2022_BCN_FinalM', help='Dossier pour toutes les frames')
    parser.add_argument('--output_dir', type=str, default='data', help='Dossier de sortie')
    parser.add_argument('--quality', type=int, default=95, help='Qualité JPG (0-100)')
    parser.add_argument('--train_ratio', type=float, default=0.7, help='Ratio train')
    parser.add_argument('--val_ratio', type=float, default=0.15, help='Ratio val')
    parser.add_argument('--test_ratio', type=float, default=0.15, help='Ratio test')
    parser.add_argument('--random', action='store_true', help='Split aléatoire (défaut: séquentiel)')
    args = parser.parse_args()

    if args.extract_all:
        print("=== ÉTAPE 1: Extraction de toutes les frames ===")
        extract_all_frames(args.video, args.frames_dir, quality=args.quality)
        print("\n✅ Extraction terminée !")
        print(f"Frames sauvegardées dans: {args.frames_dir}")
        print("\nProchaine étape:")
        print(f"  python prepare_padel_dataset.py --create_splits")

    elif args.create_splits:
        print("=== ÉTAPE 2: Création des splits train/val/test ===")
        create_splits_from_all_frames(
            all_frames_dir=args.frames_dir,
            json_path=args.json,
            output_dir=args.output_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            sequential=not args.random  # Par défaut séquentiel, sauf si --random
        )
        print("\n✅ Dataset complet créé !")
        print("Vous pouvez maintenant lancer l'entraînement:")
        print("  cd TracknetV3")
        print("  python train.py --model_name TrackNet --seq_len 8 --epochs 30 --batch_size 8 --verbose")

    else:
        print("Usage:")
        print("  Étape 1 - Extraire toutes les frames:")
        print("    python prepare_padel_dataset.py --extract_all")
        print("\n  Étape 2 - Créer les splits (séquentiel par défaut):")
        print("    python prepare_padel_dataset.py --create_splits")
        print("\n  Étape 2 - Créer les splits (aléatoire):")
        print("    python prepare_padel_dataset.py --create_splits --random")
        print("\n  Les deux étapes ensemble:")
        print("    python prepare_padel_dataset.py --extract_all && python prepare_padel_dataset.py --create_splits")