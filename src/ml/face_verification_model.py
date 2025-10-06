from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import torch
import numpy as np
from scipy.spatial.distance import cosine
import os
import argparse

# Initialize once
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
mtcnn = MTCNN(image_size=160, margin=20, min_face_size=40, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

def load_image(path):
    """Load image as PIL"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    return Image.open(path).convert('RGB')

def get_embedding_from_path(img_path):
    """Detect face, align, and generate 512-d embedding"""
    img = load_image(img_path)
    face = mtcnn(img)
    if face is None:
        print("No face detected in:", img_path)
        return None
    face = face.unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = resnet(face).cpu().numpy().flatten()
    embedding = embedding / np.linalg.norm(embedding)
    return embedding

def cosine_similarity(a, b):
    return 1 - cosine(a, b)

def compare_faces(img1_path, img2_path, threshold=0.6):
    emb1 = get_embedding_from_path(img1_path)
    emb2 = get_embedding_from_path(img2_path)
    if emb1 is None or emb2 is None:
        return {'similarity': 0.0, 'match': False, 'reason': 'no_face_detected'}
    sim = cosine_similarity(emb1, emb2)
    return {'similarity': float(sim), 'match': sim >= threshold}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img1', required=True)
    parser.add_argument('--img2', required=True)
    parser.add_argument('--threshold', type=float, default=0.6)
    args = parser.parse_args()

    res = compare_faces(args.img1, args.img2, threshold=args.threshold)
    print(res)
