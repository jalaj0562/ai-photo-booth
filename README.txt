AI Photo Booth - Ready to run

Instructions:
1. Unzip or extract this folder.
2. Install dependencies:
   pip install flask opencv-python numpy pillow
   Optional (better segmentation): pip install mediapipe rembg
3. Run the app:
   python app.py
4. Open your browser at http://127.0.0.1:5000/
5. Allow camera access, capture/upload a photo, choose 'Replace Background', select a heritage background and Apply & Download.

Notes:
- If the UI doesn't show updated backgrounds, stop the server and restart, and hard-refresh the browser (Ctrl+F5).
- Background images are in static/backgrounds/
- Sticker is at static/stickers/star.png
