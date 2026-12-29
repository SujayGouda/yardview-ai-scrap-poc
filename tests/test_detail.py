"""Crop geometry, deduplication, API validation and overlap-metric checks."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from detector import parse_roi,crop_tiles,merge_detail,prompt_with_spans,clean_crop_artifacts
from coverage_metrics import match_regions
from app import app

def test():
    roi=parse_roi("10,10,90,80",1000,500)
    assert roi==(100,50,900,400)
    tiles=crop_tiles(roi)
    assert len(tiles)==4
    for x in range(100,900):
        for y in range(50,400,5):
            assert any(l<=x<r and t<=y<b for l,t,r,b in tiles)
    for malformed in ("0,0,100", "-1,0,50,50","30,0,10,50","0,0,nan,50"):
        try:parse_roi(malformed,1000,500)
        except ValueError:pass
        else:raise AssertionError(malformed)
    assert parse_roi(None,20,20)==(0,0,20,20)
    p,spans=prompt_with_spans(["battery","pipe elbow"])
    assert [p[a:b] for a,b in spans]==["battery","pipe elbow"]
    rows=[{"label":"pipe","box":[0,0,50,50],"score":.9},{"label":"pipe","box":[1,1,51,51],"score":.5},{"label":"battery","box":[0,0,50,50],"score":.4},{"label":"pipe","box":[55,55,90,90],"score":.3}]
    assert len(merge_detail(rows))==2
    assert len(clean_crop_artifacts([{"label":"pipe","box":[0,0,99,99],"score":.9,"source_crop":[0,0,100,100]},{"label":"pipe","box":[20,20,35,35],"score":.7,"source_crop":[0,0,100,100]}],(0,0,200,200)))==1
    metric=match_regions(rows,[[0,0,50,50],[55,55,90,90]],.5)
    assert metric["matched_reference_regions"]==2
    with app.test_client() as c:
        assert c.post("/api/detect",data={"strategy":"invalid"}).status_code==400
        assert c.get("/").status_code==200
    print("PASS: ROI validation, tile coverage, token spans, duplicate merging, one-to-one matching, API routing")
if __name__=="__main__":test()
