# Hand & Finger Detection — Streamlit Cloud

## Files
- `app.py` — Streamlit + WebRTC application
- `hand_landmarker.task` — MediaPipe hand landmark model
- `requirements.txt` — Python dependencies

## Run locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open the local URL in a browser and allow camera permission.

## Deploy to Streamlit Community Cloud
1. Create a GitHub repository.
2. Upload all three files (`app.py`, `requirements.txt`, `hand_landmarker.task`).
3. In Streamlit Community Cloud, create an app from that repository.
4. Set the main file path to `app.py` and deploy.
5. Open the HTTPS app URL and allow camera permission.

## Important notes
- The browser camera is accessed through WebRTC; the cloud server's own webcam is not used.
- The original Tkinter GUI and `cv2.VideoCapture(0)` were replaced.
- Direct access to the user's local Arduino COM port is not possible from Streamlit Cloud. Use a local bridge or network messaging (for example MQTT) if Arduino control is required.
- WebRTC connectivity can depend on the user's network/firewall. Some networks may require TURN configuration.
