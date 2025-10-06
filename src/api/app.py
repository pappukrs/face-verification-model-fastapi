# src/api/app.py
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from fastapi import FastAPI, UploadFile, File, Form
import uvicorn

from ml.enroll import enroll_user
from ml.verify import verify_user
from ml.liveness_blink_check import check_liveness

app = FastAPI()

# Create necessary folders if not exist
os.makedirs("data/enroll", exist_ok=True)
os.makedirs("data/verify", exist_ok=True)

@app.get('/')
def root():
    return {'msg': 'face-verification API'}

# -----------------------------
# 🧩 1. Enroll Endpoint
# -----------------------------
@app.post('/enroll')
async def enroll(user_id: str = Form(...), file: UploadFile = File(...)):
    contents = await file.read()
    file_path = f'data/enroll/{user_id}.jpg'
    with open(file_path, 'wb') as f:
        f.write(contents)

    try:
        enroll_user(user_id, file_path)
        status = 'enrolled'
        ml_output = f'Enrollment successful for user {user_id}'
    except Exception as e:
        status = 'error'
        ml_output = str(e)

    return {
        'status': status,
        'path': file_path,
        'ml_output': ml_output
    }

# -----------------------------
# 🔍 2. Verify Endpoint
# -----------------------------
@app.post('/verify')
async def verify(user_id: str = Form(...), file: UploadFile = File(...)):
    contents = await file.read()
    verify_path = f'data/verify/{user_id}.jpg'
    with open(verify_path, 'wb') as f:
        f.write(contents)

    try:
        similarity, match = verify_user(user_id, verify_path)
        # Convert NumPy types to native Python
        similarity = float(similarity)
        match = bool(match)
        status = 'verified'
        ml_output = {'similarity': similarity, 'match': match}
    except Exception as e:
        status = 'error'
        ml_output = str(e)

    return {
        'status': status,
        'path': verify_path,
        'ml_output': ml_output
    }

# -----------------------------
# 👁️ 3. Liveness Check Endpoint
# -----------------------------
@app.post('/liveness')
def liveness_check_api():
    try:
        live = check_liveness()
        live = bool(live)  # ensure native Python type
        status = 'liveness_checked'
    except Exception as e:
        live = False
        status = 'error'
    return {
        'status': status,
        'liveness': live
    }

# -----------------------------
if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8000)
