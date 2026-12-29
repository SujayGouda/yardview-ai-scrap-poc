"""Download the pinned open model into a local folder for repeatable/offline runs."""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

parser=argparse.ArgumentParser()
parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parents[1]/"models"/"grounding-dino-tiny")
args=parser.parse_args()
snapshot_download("IDEA-Research/grounding-dino-tiny",revision="a2bb814dd30d776dcf7e30523b00659f4f141c71",
                  local_dir=str(args.output),allow_patterns=["*.json","vocab.txt","model.safetensors","README.md"])
print(f"Model files available at {args.output}")
