# app.py - AI Photo Booth with advanced segmentation and effects
import os, base64, io
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_from_directory, abort
from PIL import Image, UnidentifiedImageError, ImageEnhance
import numpy as np
import cv2
from scipy import ndimage

# optional libs
try:
    from rembg import remove as rembg_remove
    HAVE_REMBG = True
except Exception:
    HAVE_REMBG = False

try:
    import mediapipe as mp
    HAVE_MEDIAPIPE = True
except Exception:
    HAVE_MEDIAPIPE = False

app = Flask(__name__, static_folder='static', template_folder='templates')
STATIC_BG_FOLDER = Path(app.static_folder) / 'backgrounds'
STICKER_FOLDER = Path(app.static_folder) / 'stickers'

print("RemBG:", HAVE_REMBG, "Mediapipe:", HAVE_MEDIAPIPE)

# ---------------- utilities ----------------
def b64_to_cv2(img_b64):
    header, data = (img_b64.split(',',1) + [None])[:2]
    b = base64.b64decode(data if data is not None else img_b64)
    try:
        pil = Image.open(io.BytesIO(b)).convert('RGB')
    except UnidentifiedImageError:
        raise ValueError("invalid image")
    arr = np.array(pil)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def cv2_to_b64png(img_bgr):
    _, buf = cv2.imencode('.png', img_bgr)
    return 'data:image/png;base64,' + base64.b64encode(buf).decode('ascii')

def find_largest_face_box(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = cascade.detectMultiScale(gray, 1.1, 4)
    if len(faces)==0:
        return None
    faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
    return faces[0]  # x,y,w,h

# ---------------- segmentation methods ----------------
def seg_rembg(img_bgr):
    # returns mask (0/1) or None on failure
    try:
        pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        out = rembg_remove(pil)   # PIL Image with alpha
        rgba = out.convert('RGBA')
        arr = np.array(rgba)
        alpha = arr[:,:,3] / 255.0
        mask = (alpha > 0.15).astype(np.uint8)
        return mask
    except Exception as e:
        print("rembg error:", e)
        return None

def seg_mediapipe(img_bgr):
    try:
        mp_selfie = mp.solutions.selfie_segmentation
        with mp_selfie.SelfieSegmentation(model_selection=1) as seg:
            res = seg.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            if res.segmentation_mask is None:
                return None
            mask = (res.segmentation_mask > 0.5).astype(np.uint8)
            return mask
    except Exception as e:
        print("mediapipe error:", e)
        return None

def seg_hsv_skin(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 30, 60])
    upper = np.array([20, 180, 255])
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.medianBlur(mask, 7)
    return (mask>0).astype(np.uint8)

def seg_grabcut(img_bgr, rect=None, iter_count=5):
    # rect = (x,y,w,h) initial rect, if None use center big rect
    h,w = img_bgr.shape[:2]
    if rect is None:
        margin_w, margin_h = int(w*0.08), int(h*0.06)
        rect = (margin_w, margin_h, w - 2*margin_w, h - 2*margin_h)
    mask = np.zeros((h,w), np.uint8)
    bgdModel = np.zeros((1,65), np.float64)
    fgdModel = np.zeros((1,65), np.float64)
    cv2.grabCut(img_bgr, mask, rect, bgdModel, fgdModel, iter_count, mode=cv2.GC_INIT_WITH_RECT)
    # convert to binary mask
    mask2 = np.where((mask==2)|(mask==0), 0, 1).astype('uint8')
    return mask2

# ---------------- helper to combine/refine masks ----------------
def refine_mask(mask, method_log=None, morph=7, feather=15):
    # smooth, fill holes, feather with advanced edge refinement
    # mask: uint8 0/1
    k = max(1, int(morph))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k,k))
    m = (mask*255).astype(np.uint8)
    
    # Close holes and smooth
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Distance transform for smoother edges
    f = max(1, int(feather))
    m = cv2.GaussianBlur(m.astype(np.float32), (f|1, f|1), 0)
    
    # Apply CLAHE-like contrast boost on edges for better definition
    alpha = (m/255.0).clip(0,1)
    alpha = np.power(alpha, 0.95)  # Slight contrast boost
    
    return alpha  # float mask 0..1

def enhance_face(img_bgr, alpha_mask=None):
    """Enhance skin tone and features"""
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    
    # Boost saturation slightly for vibrant look
    img_hsv[:,:,1] = np.clip(img_hsv[:,:,1] * 1.1, 0, 255)
    
    if alpha_mask is not None:
        # Apply enhancement mainly to skin areas
        mask3 = np.repeat(alpha_mask[:,:,None], 3, axis=2)
        img_hsv = img_hsv * 0.3 + np.ones_like(img_hsv) * 0.7 * img_hsv * (mask3 * 0.5 + 0.5)
    
    img_hsv = np.clip(img_hsv, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img_hsv, cv2.COLOR_HSV2BGR)

def adjust_brightness_contrast(img, brightness=0, contrast=0):
    """Adjust brightness and contrast of image"""
    img_float = img.astype(np.float32) / 255.0
    
    # Contrast adjustment
    if contrast != 0:
        contrast_factor = 1.0 + (contrast / 100.0)
        img_float = (img_float - 0.5) * contrast_factor + 0.5
    
    # Brightness adjustment
    if brightness != 0:
        brightness_factor = 1.0 + (brightness / 100.0)
        img_float = img_float * brightness_factor
    
    img_float = np.clip(img_float, 0, 1)
    return (img_float * 255).astype(np.uint8)

def denoise_image(img_bgr):
    """Apply light denoising for cleaner results"""
    return cv2.fastNlMeansDenoisingColored(img_bgr, None, h=10, hForColorComponents=10, templateWindowSize=7, searchWindowSize=21)

# ---------------- composition ----------------
def composite_foreground_on_bg(fg_img, bg_img, alpha_mask):
    # fg_img, bg_img are same size BGR, alpha_mask float 0..1
    alpha3 = np.repeat(alpha_mask[:,:,None],3,axis=2)
    out = (fg_img.astype(np.float32)*alpha3 + bg_img.astype(np.float32)*(1-alpha3)).astype(np.uint8)
    return out

# ---------------- route handlers ----------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/backgrounds')
def backgrounds():
    if not STATIC_BG_FOLDER.exists():
        return jsonify({'backgrounds': []})
    files = [f.name for f in STATIC_BG_FOLDER.iterdir() if f.suffix.lower() in ('.jpg','.jpeg','.png')]
    return jsonify({'backgrounds': files})

@app.route('/process', methods=['POST'])
def process():
    data = request.get_json(force=True)
    img_b64 = data.get('image')
    bg_name = data.get('bg')
    # optional refine controls from client
    morph = int(data.get('morph', 7))
    feather = int(data.get('feather', 15))
    grab_iters = int(data.get('grab_iters', 5))

    if not img_b64:
        return jsonify({'error':'no image provided'}), 400

    try:
        img = b64_to_cv2(img_b64)
    except Exception as e:
        return jsonify({'error':'invalid image'}), 400

    h,w = img.shape[:2]

    # Background replacement mode
    if not bg_name:
        return jsonify({'error':'no background selected'}), 400
    bg_path = STATIC_BG_FOLDER / bg_name
    if not bg_path.exists():
        return jsonify({'error':'background not found'}), 404
    bg = cv2.imread(str(bg_path))
    bg = cv2.resize(bg, (w,h), interpolation=cv2.INTER_AREA)

    # segmentation selection log
    seg_used = None
    mask = None

    # 1) try rembg
    if HAVE_REMBG:
        mask = seg_rembg(img)
        if mask is not None and mask.sum()>0:
            seg_used = 'rembg'

    # 2) try grabcut initialized from face box (if rembg failed)
    if mask is None or mask.sum()==0:
        face = find_largest_face_box(img)
        if face is not None:
            # create rect slightly bigger than face
            x,y,fw,fh = face
            rx = max(0, x - int(fw*0.6))
            ry = max(0, y - int(fh*0.8))
            rw = min(w - rx, int(fw*2.2))
            rh = min(h - ry, int(fh*2.6))
            try:
                mask = seg_grabcut(img, rect=(rx,ry,rw,rh), iter_count=grab_iters)
                if mask.sum()>0:
                    seg_used = 'grabcut-face'
            except Exception as e:
                print("grabcut-face failed", e)
        else:
            # fallback grabcut with center rect
            try:
                mask = seg_grabcut(img, rect=None, iter_count=grab_iters)
                if mask.sum()>0:
                    seg_used = 'grabcut'
            except Exception as e:
                print("grabcut failed", e)

    # 3) try mediapipe
    if (mask is None or mask.sum()==0) and HAVE_MEDIAPIPE:
        try:
            mask = seg_mediapipe(img)
            if mask is not None and mask.sum()>0:
                seg_used = 'mediapipe'
        except Exception as e:
            print("mediapipe fallback failed", e)

    # 4) hsv fallback
    if mask is None or mask.sum()==0:
        mask = seg_hsv_skin(img)
        seg_used = 'hsv-fallback'

    # refine with enhanced parameters
    alpha = refine_mask(mask, morph=morph, feather=feather)
    
    # Composite with better blending
    out = composite_foreground_on_bg(img, bg, alpha)
    
    # Apply face enhancement in foreground area
    out = enhance_face(out, alpha)

    print("Segmentation used:", seg_used, "mask sum:", int(mask.sum()))
    return jsonify({'image': cv2_to_b64png(out), 'seg': seg_used})

@app.route('/static/backgrounds/<path:filename>')
def serve_bg(filename):
    safe = Path(filename).name
    f = STATIC_BG_FOLDER / safe
    if not f.exists():
        abort(404)
    return send_from_directory(str(STATIC_BG_FOLDER), safe)

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
