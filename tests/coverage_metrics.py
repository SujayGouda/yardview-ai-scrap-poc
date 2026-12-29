"""Exploratory category-agnostic overlap metric for grouped manual outlines."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from detector import iou

def match_regions(detections, reference_regions, threshold=.25):
    """Maximum one-to-one bipartite matching by box IoU, independent of label."""
    adjacency=[]
    for r in reference_regions:
        candidates=[(iou(r,p["box"]),i) for i,p in enumerate(detections)]
        adjacency.append([i for score,i in sorted(candidates,reverse=True) if score>=threshold])
    pred_to_ref={}
    def augment(ref,seen):
        for pred in adjacency[ref]:
            if pred in seen:continue
            seen.add(pred)
            if pred not in pred_to_ref or augment(pred_to_ref[pred],seen):
                pred_to_ref[pred]=ref
                return True
        return False
    for ref in range(len(reference_regions)):
        augment(ref,set())
    return {"iou_threshold":threshold,"matched_reference_regions":len(pred_to_ref),
            "reference_regions":len(reference_regions),"prediction_regions":len(detections),
            "matched_prediction_indices":sorted(pred_to_ref)}
