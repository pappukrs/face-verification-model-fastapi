# src/ml/verify.py
import numpy as np
import os
from .face_verification_model import get_embedding_from_path, cosine_similarity

def verify_user(user_id: str, img_path: str, threshold: float = 0.6):
    """
    Verify a user by comparing embedding with enrolled embedding.
    Returns: similarity score and boolean match
    """
    emb_path = os.path.join('embeddings', f"{user_id}.npy")
    if not os.path.exists(emb_path):
        raise FileNotFoundError(f"No enrollment found for user: {user_id}")

    enrolled = np.load(emb_path)
    probe = get_embedding_from_path(img_path)
    if probe is None:
        raise ValueError("No face detected in probe image")

    sim = cosine_similarity(enrolled, probe)
    return float(sim), sim >= threshold

# Optional: for CLI usage
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--user', required=True)
    parser.add_argument('--img', required=True)
    parser.add_argument('--threshold', type=float, default=0.6)
    args = parser.parse_args()

    similarity, match = verify_user(args.user, args.img, args.threshold)
    print({'similarity': similarity, 'match': match})
