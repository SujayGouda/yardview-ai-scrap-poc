"""API and geometry tests; use --real-model for actual Grounding DINO inference."""
import argparse
import io
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app import app
from detector import parse_classes, suppress_duplicates
from volume import estimate_volume

def test_geometry():
    e=np.full((2,2),2000)
    l=np.full((2,2),1000)
    result=estimate_volume(e,l,10,2,500)
    assert result["observed_volume_m3"]==20
    assert result["estimated_observed_mass_t"]==10
    assert result["coverage"]==1
    l[0,0]=0
    result=estimate_volume(e,l,10,2,500)
    assert result["observed_volume_m3"]==15 and result["coverage"]==0.75
    assert not result["complete_coverage"]
    assert parse_classes("metal pipe, tire, metal pipe")==["metal pipe","tire"]
    assert len(suppress_duplicates([{"label":"pipe","score":.75,"box":[0,0,50,50]},{"label":"pipe","score":.65,"box":[1,1,51,51]},{"label":"wire","score":.5,"box":[1,1,51,51]}]))==2

def png(a):
    out=io.BytesIO();Image.fromarray(np.asarray(a,dtype=np.uint16)).save(out,format="PNG");out.seek(0);return out

def test_api():
    with app.test_client() as client:
        assert client.get("/").status_code==200
        assert client.get("/static/app.js").status_code==200
        assert client.get("/static/assets/top/load-01.jpg").status_code==200
        assert client.post("/api/detect",data={}).status_code==400
        assert client.post("/api/volume",data={}).status_code==400
        response=client.post("/api/volume",data={"synthetic":"true","length":"6","width":"2.4","density":"450"})
        assert response.status_code==200,response.json
        assert response.json["source"]=="synthetic_math_fixture" and response.json["observed_volume_m3"]>0
        response=client.post("/api/volume",data={"empty":(png([[2000,2000],[2000,2000]]),"empty.png"),"loaded":(png([[1000,1000],[1000,1000]]),"loaded.png"),"calibrated":"true","length":"10","width":"2","density":"500"})
        assert response.status_code==200,response.json
        assert response.json["observed_volume_m3"]==20.0 and response.json["source"]=="user_supplied_calibrated_depth"
        assert client.post("/api/volume",data={"synthetic":"true","density":"0"}).status_code==400

def test_real(output_dir,field_images=()):
    output_dir.mkdir(parents=True,exist_ok=True)
    reports=[]
    with app.test_client() as client:
        for view,source in [("top",ROOT/"static/assets/top/load-01.jpg"),("rear",ROOT/"static/assets/rear/load-01.jpg")]+[(f"field_{i+1}",Path(p)) for i,p in enumerate(field_images)]:
            with source.open("rb") as f:
                result=client.post("/api/detect",data={"image":(f,"sample.jpg"),"classes":"metal pipe, tire, metal sheet, wire, cable, washing machine, metal drum, metal frame, wheel, motor, battery, metal tank","threshold":"0.25","text_threshold":"0.25"})
            assert result.status_code==200,result.json
            data=result.json
            assert data["mode"]=="real_model"
            assert isinstance(data["detections"],list)
            assert data["image_width"]>0 and data["image_height"]>0
            for det in data["detections"]:
                assert 0<=det["score"]<=1
                box=det["box"]
                assert 0<=box[0]<box[2]<=data["image_width"] and 0<=box[1]<box[3]<=data["image_height"]
            # Never require particular detections from a zero-shot detector. Empty is a valid model result.
            image=Image.open(source).convert("RGB");draw=ImageDraw.Draw(image)
            for detection in data["detections"]:
                box=detection["box"];draw.rectangle(box,outline="#52f4c2",width=3)
                label=f"{detection['label']} {detection['score']:.2f}"
                x,y=box[0],max(0,box[1]-14);b=draw.textbbox((x,y),label)
                draw.rectangle((x,y,b[2]+3,b[3]+2),fill="#52f4c2");draw.text((x+1,y),label,fill="#102931")
            image.save(output_dir/f"{view}_model_output.png")
            data["sample"]=str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else source.name;reports.append(data)
            print(f"REAL MODEL: {view}, {len(data['detections'])} detections, {data['inference_seconds']}s, {data['device']}",flush=True)
    (output_dir/"inference_report.json").write_text(json.dumps(reports,indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--real-model",action="store_true");parser.add_argument("--output-dir",type=Path,default=ROOT/"test-results");parser.add_argument("--field-images",type=Path,nargs="*",default=[]);args=parser.parse_args()
    test_geometry();test_api();print("PASS: geometry, calibration and API validation tests",flush=True)
    if args.real_model:test_real(args.output_dir,args.field_images)
