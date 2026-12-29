"""Integrate measured height on a calibrated, orthorectified depth grid."""
from __future__ import annotations
import base64
import io
import math
import numpy as np
from PIL import Image

def decode_depth(file):
    image=Image.open(file)
    # PNG depth encoded in millimetres, exactly aligned to empty reference.
    if image.format!="PNG" or image.mode not in ("I","I;16","I;16L","I;16B"):
        raise ValueError("Depth maps must be 16-bit grayscale PNG files in millimetres.")
    if image.width*image.height>4_000_000:
        raise ValueError("Depth maps must be at most 4 million pixels.")
    array=np.asarray(image,dtype=np.float32)
    if array.ndim!=2 or np.any(array<0) or np.any(array>65535):
        raise ValueError("Invalid depth values.")
    return array

def encode_rgb(x):
    obj=io.BytesIO()
    Image.fromarray(x.astype(np.uint8)).save(obj,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(obj.getvalue()).decode("ascii")

def depth_rgb(depth):
    valid=depth>0
    d=np.zeros(depth.shape,dtype=np.float32)
    if np.any(valid):
        low,high=np.percentile(depth[valid],[2,98])
        d=1-np.clip((depth-low)/max(high-low,1),0,1)
    rgb=np.stack((35+210*d,40+170*d,100+75*(1-d)),axis=-1)
    rgb[~valid]=0
    return rgb

def estimate_volume(empty, loaded, length_m, width_m, density, min_height_mm=25):
    empty=np.asarray(empty,dtype=np.float32);loaded=np.asarray(loaded,dtype=np.float32)
    if empty.ndim!=2 or empty.shape!=loaded.shape or empty.size==0:
        raise ValueError("Both depth maps must have the same nonempty 2-D dimensions.")
    if empty.size>4_000_000:
        raise ValueError("Depth maps must be at most 4 million pixels.")
    if not all(math.isfinite(v) and v>0 for v in (length_m,width_m,density)):
        raise ValueError("Enter positive bed dimensions and bulk density.")
    if length_m>30 or width_m>5 or density>20000:
        raise ValueError("Bed dimensions or bulk density are outside the demonstration input range.")
    if not math.isfinite(min_height_mm) or not 0<=min_height_mm<=1000:
        raise ValueError("Minimum height must be between 0 and 1000 mm.")
    valid=np.isfinite(empty)&np.isfinite(loaded)&(empty>0)&(loaded>0)
    if not np.any(valid):
        raise ValueError("No valid aligned depth pixels.")
    diff=np.where(valid,empty-loaded,0)
    positive=valid&(diff>=min_height_mm)&(diff>0)
    height=np.where(positive,diff/1000.0,0)
    area_per_pixel=length_m*width_m/empty.size
    volume=float(np.sum(height,dtype=np.float64)*area_per_pixel)
    coverage=float(np.mean(valid))
    # Covered pixels only. Missing observations are never silently extrapolated.
    mask=np.zeros((*empty.shape,3),dtype=np.uint8)
    mask[valid]=[30,55,65]
    mask[positive]=[53,222,172]
    mask[~valid]=[195,90,30]
    return {"observed_volume_m3":round(volume,5),"estimated_observed_mass_t":round(volume*density/1000,5),
            "coverage":round(coverage,5),"bed_area_m2":round(length_m*width_m,5),
            "pixel_area_m2":round(area_per_pixel,8),"occupied_area_m2":round(float(np.sum(positive))*area_per_pixel,5),
            "density_kg_m3":density,"min_height_mm":min_height_mm,
            "depth_map":encode_rgb(depth_rgb(loaded)),"height_mask":encode_rgb(mask),
            "complete_coverage":coverage==1.0,"method":"sum((empty_depth - loaded_depth) * calibrated_pixel_area)"}

def synthetic_depth_pair():
    """Deterministic synthetic calibration fixture, not camera data."""
    y,x=np.mgrid[0:96,0:160]
    empty=np.full((96,160),3000,dtype=np.float32)
    height=400+450*np.sin(x/21)**2+250*np.cos(y/17)**2
    occupied=((x-80)/74)**2+((y-48)/43)**2<=1
    loaded=empty-np.where(occupied,height,0)
    return empty,loaded
