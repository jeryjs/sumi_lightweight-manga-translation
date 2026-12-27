"""Make a small JPEG preview so image reading stays cheap: python -m pipeline.preview src dst [max_side] [quality]"""
import sys
from PIL import Image

def preview(src, dst, max_side=760, quality=78):
    im = Image.open(src).convert("RGB")
    im.thumbnail((max_side, max_side))
    im.save(dst, "JPEG", quality=quality, optimize=True)
    return im.size

if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    ms = int(sys.argv[3]) if len(sys.argv) > 3 else 760
    q = int(sys.argv[4]) if len(sys.argv) > 4 else 78
    print(preview(src, dst, ms, q))
