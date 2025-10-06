# src/ml/enroll.py
import numpy as np
import os
from .face_verification_model import get_embedding_from_path

def enroll_user(user_id: str, img_path: str):
    """
    Enroll a user by saving the face embedding.
    """
    embedding = get_embedding_from_path(img_path)
    if embedding is None:
        raise ValueError("No face detected — enrollment failed")

    os.makedirs('embeddings', exist_ok=True)
    out_path = os.path.join('embeddings', f"{user_id}.npy")
    np.save(out_path, embedding)
    return out_path

# Optional: for CLI usage
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--user', required=True)
    parser.add_argument('--img', required=True)
    args = parser.parse_args()

    path = enroll_user(args.user, args.img)
    print(f"Saved embedding to {path}")
