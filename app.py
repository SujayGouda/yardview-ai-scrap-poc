from __future__ import annotations
import math
import os
from collections import Counter
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from detector import Detector, parse_classes, parse_roi
from volume import decode_depth, estimate_volume, synthetic_depth_pair

ROOT=Path(__file__).resolve().parent
app=Flask(__name__,static_folder="static",static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"]=25*1024*1024
Image.MAX_IMAGE_PIXELS=20_000_000
detector=Detector()

def numeric(name,default,minimum,maximum):
    try: val=float(request.form.get(name,default))
    except (TypeError,ValueError): raise ValueError(f"{name} must be numeric.")
    if not math.isfinite(val) or not minimum<=val<=maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return val

@app.get("/")
def home():
    return send_from_directory(app.static_folder,"index.html")

@app.get("/api/status")
def status():
    return jsonify(detector.status())

@app.post("/api/detect")
def infer():
    try:
        classes=parse_classes(request.form.get("classes"))
        confidence=numeric("threshold",0.30,0.05,0.95)
        text=numeric("text_threshold",0.25,0.05,0.95)
        file=request.files.get("image")
        if not file: raise ValueError("Select a JPEG, PNG or WebP image.")
        image=Image.open(file.stream)
        if image.format not in ("JPEG","PNG","WEBP"):
            raise ValueError("Supported image formats: JPEG, PNG and WebP.")
        if image.width*image.height>16_000_000:
            raise ValueError("Image exceeds the 16-million-pixel limit.")
        image=ImageOps.exif_transpose(image).convert("RGB")
        strategy=request.form.get("strategy","baseline")
        if strategy not in ("baseline","cargo","tiled"):raise ValueError("Invalid inference strategy.")
        roi=parse_roi(request.form.get("roi"),image.width,image.height)
    except (ValueError,OSError,UnidentifiedImageError,Image.DecompressionBombError) as exc:
        return jsonify(error=str(exc)),400
    try:
        result=detector.detect(image,classes,confidence,text,strategy,roi,request.form.get("clean","true")=="true")
        result["counts"]=dict(Counter(x["label"] for x in result["detections"]))
        return jsonify(result)
    except Exception:
        app.logger.exception("Model inference failed")
        return jsonify(error="Inference unavailable. Check local model installation and server logs. No simulated detection has been substituted."),503

@app.post("/api/volume")
def volume():
    try:
        length=numeric("length",6.0,0.1,30)
        width=numeric("width",2.4,0.1,5)
        density=numeric("density",450,1,20000)
        min_height=numeric("min_height",25,0,1000)
        synthetic=request.form.get("synthetic")=="true"
        if synthetic:
            empty,loaded=synthetic_depth_pair()
        else:
            if not request.files.get("empty") or not request.files.get("loaded"):
                raise ValueError("Upload aligned empty-bed and loaded-bed 16-bit depth PNGs, or select the explicitly synthetic example.")
            if request.form.get("calibrated")!="true":
                raise ValueError("Confirm that both grids are orthorectified, aligned, and cropped to the same calibrated bed footprint.")
            empty=decode_depth(request.files["empty"].stream)
            loaded=decode_depth(request.files["loaded"].stream)
        result=estimate_volume(empty,loaded,length,width,density,min_height)
        result.update(source="synthetic_math_fixture" if synthetic else "user_supplied_calibrated_depth",
                      label="Synthetic depth example — computed, not measured" if synthetic else "Depth-derived observed volume")
        return jsonify(result)
    except (ValueError,OSError,UnidentifiedImageError,Image.DecompressionBombError) as exc:
        return jsonify(error=str(exc)),400

@app.errorhandler(413)
def too_large(exc):
    return jsonify(error="Request exceeds 25 MB."),413

if __name__=="__main__":
    app.run(host=os.environ.get("YARDVIEW_HOST","127.0.0.1"),port=int(os.environ.get("PORT","8000")),debug=False)
