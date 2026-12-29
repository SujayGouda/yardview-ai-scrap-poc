"""Local, zero-shot Grounding DINO inference. No predefined detections."""
from __future__ import annotations

import inspect
import math
import os
import threading
import time
from pathlib import Path

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
MODEL_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
DEFAULT_CLASSES = ("battery", "pipe", "washing machine", "refrigerator", "metal frame",
                   "pipe elbow", "coil", "motor", "wire mesh", "metal channel", "sheet metal",
                   "wire", "seat", "bracket", "rail", "tire", "plastic container", "drum")
MAX_CLASSES = 24

def parse_classes(text: str | None) -> list[str]:
    if not text:
        return list(DEFAULT_CLASSES)
    raw = text.split(",")
    if len(raw) > MAX_CLASSES:
        raise ValueError(f"Provide at most {MAX_CLASSES} comma-separated categories.")
    result = []
    for value in raw:
        phrase = " ".join(value.strip().lower().rstrip(".").split())
        if not phrase or len(phrase) > 60 or any(c in phrase for c in ".!?"):
            raise ValueError("Each category must be a short, nonempty phrase; use commas between categories.")
        if phrase not in result:
            result.append(phrase)
    return result

def clip_box(box, width, height):
    x1, y1, x2, y2 = map(float, box)
    if not all(math.isfinite(v) for v in (x1,y1,x2,y2)):
        return None
    x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
    y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1,2), round(y1,2), round(x2,2), round(y2,2)]

def iou(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1])
    x2,y2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0

def suppress_duplicates(rows, overlap=0.70, limit=100):
    """Within-label suppression only; overlapping real objects of different types can remain."""
    selected=[]
    for row in sorted(rows,key=lambda r:r["score"],reverse=True):
        if any(prior["label"]==row["label"] and iou(prior["box"],row["box"])>overlap for prior in selected):
            continue
        selected.append(row)
        if len(selected)>=limit:
            break
    return selected

def parse_roi(text, width, height):
    """Convert operator-selected L,T,R,B percentages to a validated pixel crop."""
    if not text:
        return (0,0,width,height)
    try:
        values=[float(v.strip()) for v in text.split(",")]
    except (ValueError,AttributeError):
        raise ValueError("Cargo ROI must be four comma-separated percentages: left, top, right, bottom.")
    if len(values)!=4 or not all(math.isfinite(v) and 0<=v<=100 for v in values):
        raise ValueError("Cargo ROI must contain four percentages from 0 to 100.")
    l,t,r,b=values
    x1,y1,x2,y2=round(l*width/100),round(t*height/100),round(r*width/100),round(b*height/100)
    if x2-x1<max(16,round(width*.05)) or y2-y1<max(16,round(height*.05)):
        raise ValueError("Cargo ROI must have positive width and height, at least 5% of the image.")
    return x1,y1,x2,y2

def crop_tiles(roi, overlap=.25):
    """Four overlapping tile rectangles covering the selected cargo crop."""
    x1,y1,x2,y2=roi
    w,h=x2-x1,y2-y1
    tw,th=math.ceil(w/(2-overlap)),math.ceil(h/(2-overlap))
    return [(x,y,x+tw,y+th) for y in (y1,y2-th) for x in (x1,x2-tw)]

def merge_detail(rows, overlap=.45, cross=.85, limit=150):
    """Suppress overlapping same-class predictions and near-identical cross-class boxes."""
    keep=[]
    for row in sorted(rows,key=lambda r:r["score"],reverse=True):
        if any(iou(k["box"],row["box"])>(overlap if k["label"]==row["label"] else cross) for k in keep):
            continue
        keep.append(row)
        if len(keep)>=limit: break
    return keep

def clean_crop_artifacts(rows, roi):
    """Remove suspicious crop-filling boxes, then near-identical cross-label duplicates.

    A full cargo pass catches large objects; tile boxes occupying over 60% of their
    tile and abutting at least three edges are likely truncated window artifacts.
    This heuristic can reject real objects too. It is optional and auditable.
    """
    selected=[]
    for row in sorted(rows,key=lambda r:r["score"],reverse=True):
        box=row["box"];crop=row.get("source_crop",list(roi))
        w,h=crop[2]-crop[0],crop[3]-crop[1]
        area=(box[2]-box[0])*(box[3]-box[1])/max(1,w*h)
        touching=sum(abs(box[j]-crop[j])<.03*(w if j%2==0 else h) for j in range(4))
        if touching>=3 and area>=(.90 if tuple(crop)==tuple(roi) else .60):
            continue
        if any(iou(box,prior["box"])>.75 for prior in selected):
            continue
        selected.append(row)
    return selected

def prompt_with_spans(classes):
    prompt="";spans=[]
    for name in classes:
        start=len(prompt)
        prompt+=name
        spans.append((start,len(prompt)))
        prompt+=". "
    return prompt.strip(),spans

class Detector:
    def __init__(self):
        self.model = self.processor = self.torch = None
        self.device = None
        self.input_edge = None
        self.lock = threading.Lock()

    def _load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        torch.set_num_threads(min(6, os.cpu_count() or 1))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        location = os.environ.get("YARDVIEW_MODEL_DIR") or MODEL_ID
        kwargs = {} if os.environ.get("YARDVIEW_MODEL_DIR") else {"revision":MODEL_REVISION}
        processor = AutoProcessor.from_pretrained(location, **kwargs)
        edge = int(os.environ.get("YARDVIEW_INPUT_EDGE", "800" if device=="cuda" else "480"))
        if not 320 <= edge <= 1200: raise ValueError("YARDVIEW_INPUT_EDGE must be 320–1200.")
        processor.image_processor.size = {"shortest_edge":edge,"longest_edge":round(edge * 1.6667)}
        self.input_edge=edge
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            location, use_safetensors=True, **kwargs
        ).to(device).eval()
        self.torch, self.processor, self.device, self.model = torch, processor, device, model

    def status(self):
        return {"model":MODEL_ID, "revision":MODEL_REVISION, "ready":self.model is not None,
                "device":self.device,"input_short_edge":self.input_edge, "mode":"real zero-shot inference"}


    def _grounded(self,image,classes,threshold,text_threshold):
        """Original full-image phrase-decoding baseline retained for comparison."""
        prompt=". ".join(classes)+"."
        inputs=self.processor(images=image,text=prompt,return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs=self.model(**inputs)
        proc=self.processor.post_process_grounded_object_detection
        parameters=inspect.signature(proc).parameters
        threshold_arg="box_threshold" if "box_threshold" in parameters else "threshold"
        result=proc(outputs,inputs.input_ids,**{
            threshold_arg:threshold,"text_threshold":text_threshold,
            "target_sizes":[(image.height,image.width)]
        })[0]
        labels=result.get("text_labels")
        if labels is None: labels=result.get("labels")
        if labels is None: raise RuntimeError("The detector did not return grounded text labels.")
        rows=[]
        for box,score,label in zip(result["boxes"].detach().cpu().tolist(),
                                    result["scores"].detach().cpu().tolist(),labels):
            box=clip_box(box,image.width,image.height)
            if box and math.isfinite(score):
                label=str(label).strip().lower().rstrip(".") or "unrecognized region"
                rows.append({"label":label,"score":round(float(score),4),"box":box})
        return suppress_duplicates(rows)

    def _class_batch(self, image, regions, classes, threshold, text_threshold, edge):
        """Real Grounding DINO token logits aggregated by each explicit class phrase."""
        torch=self.torch
        prompt,spans=prompt_with_spans(classes)
        tokenized=self.processor.tokenizer(prompt,return_offsets_mapping=True)
        offsets=tokenized["offset_mapping"]
        groups=[[i for i,(a,b) in enumerate(offsets) if b>a and a>=start and b<=end] for start,end in spans]
        if not all(groups):raise ValueError("A category could not be tokenized.")
        if len(offsets)>256:raise ValueError("Category prompt exceeds the model's 256-token capacity.")
        crops=[image.crop(region) for region in regions]
        old=self.processor.image_processor.size
        self.processor.image_processor.size={"shortest_edge":edge,"longest_edge":round(edge*1.6667)}
        try: inputs=self.processor(images=crops,text=[prompt]*len(crops),return_tensors="pt").to(self.device)
        finally: self.processor.image_processor.size=old
        if inputs.input_ids[0,:len(tokenized["input_ids"])].detach().cpu().tolist()!=tokenized["input_ids"]:
            raise RuntimeError("Tokenizer alignment check failed.")
        with torch.inference_mode():
            out=self.model(**inputs)
        probs=out.logits.sigmoid()
        means=torch.stack([probs[...,indices].mean(dim=-1) for indices in groups],dim=-1)
        peaks=torch.stack([probs[...,indices].amax(dim=-1) for indices in groups],dim=-1)
        score,cls=means.max(dim=-1)
        evidence=peaks.gather(-1,cls.unsqueeze(-1)).squeeze(-1)
        rows=[]
        for i,(x1,y1,x2,y2) in enumerate(regions):
            w,h=x2-x1,y2-y1
            select=(score[i]>=threshold)&(evidence[i]>=text_threshold)
            boxes=out.pred_boxes[i][select].detach().cpu().tolist()
            confs=score[i][select].detach().cpu().tolist()
            labels=cls[i][select].detach().cpu().tolist()
            for (cx,cy,bw,bh),conf,label_idx in zip(boxes,confs,labels):
                crop_box=clip_box([(cx-bw/2)*w,(cy-bh/2)*h,(cx+bw/2)*w,(cy+bh/2)*h],w,h)
                if crop_box is None or not math.isfinite(conf):continue
                # Translate actual crop-local model predictions into original-image coordinates.
                original=[crop_box[0]+x1,crop_box[1]+y1,crop_box[2]+x1,crop_box[3]+y1]
                rows.append({"label":classes[label_idx],"score":round(conf,4),"box":[round(x,2) for x in original],
                             "source_crop":list(regions[i])})
        return rows

    def detect(self, image, classes, threshold=0.30, text_threshold=0.25, strategy="baseline", roi=None, clean=True):
        if strategy not in ("baseline","cargo","tiled"):
            raise ValueError("Unknown detection strategy.")
        roi=roi or (0,0,image.width,image.height)
        with self.lock:
            start=time.perf_counter()
            self._load()
            loaded=time.perf_counter()
            if strategy=="baseline":
                # The original phrase-decoding approach, applied to the requested ROI.
                x1,y1,x2,y2=roi
                rows=self._grounded(image.crop(roi),classes,threshold,text_threshold)
                if x1 or y1:
                    for row in rows:
                        row["box"]=[round(v+(x1 if j%2==0 else y1),2) for j,v in enumerate(row["box"])]
                n_crops=1
                suppressed=0
                scoring="grounded phrase"
            else:
                edge=int(os.environ.get("YARDVIEW_TILE_EDGE","640" if self.device=="cuda" else "320"))
                if not 320<=edge<=1200:raise ValueError("YARDVIEW_TILE_EDGE must be 320–1200.")
                # Global cargo pass protects coverage of large objects. Tile passes lift the scale of smaller objects.
                rows=self._class_batch(image,[roi],classes,threshold,text_threshold,self.input_edge)
                n_crops=1
                if strategy=="tiled":
                    tiles=crop_tiles(roi)
                    batch_size=2 if self.device=="cpu" else 4
                    for k in range(0,len(tiles),batch_size):
                        rows.extend(self._class_batch(image,tiles[k:k+batch_size],classes,threshold,text_threshold,edge))
                    n_crops+=len(tiles)
                rows=merge_detail(rows)
                before=len(rows)
                if clean and strategy=="tiled": rows=clean_crop_artifacts(rows,roi)
                suppressed=before-len(rows)
                scoring="mean grounded-token probability for requested category"
            elapsed=time.perf_counter()
            return {"mode":"real_model","model":MODEL_ID,"revision":MODEL_REVISION,
                    "device":self.device,"input_short_edge":self.input_edge,"image_width":image.width,"image_height":image.height,
                    "threshold":threshold,"text_threshold":text_threshold,"classes":classes,"strategy":strategy,
                    "roi":list(roi),"crop_passes":n_crops,"scoring":scoring,"crop_artifacts_suppressed":suppressed,
                    "detections":rows,"inference_seconds":round(elapsed-loaded,3),"load_seconds":round(loaded-start,3)}
