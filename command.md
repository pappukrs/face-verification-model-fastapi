README (short)

Create venv, activate it

pip install -r requirements.txt

Put enroll images into data/enroll/ and run python src/ml/enroll.py --user alice --img data/enroll/alice1.jpg

Verify with python src/ml/verify.py --user alice --img data/verify/try1.jpg

Run liveness demo: python src/ml/liveness_blink_check.py

Start API (skeleton): python src/api/app.py

Next steps (after you create the project locally)

Run the liveness demo to confirm your webcam works with MediaPipe.

Enroll one user and run a local verification.

If both work, we’ll wire these scripts into the FastAPI endpoints (/enroll, /verify) and add proper request/response JSON.