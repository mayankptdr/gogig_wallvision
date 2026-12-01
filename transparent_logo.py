from PIL import Image
from pathlib import Path

p = Path("static/images/gogig-logo.png")
img = Image.open(p).convert("RGBA")
pixels = img.load()

for y in range(img.height):
    for x in range(img.width):
        r,g,b,a = pixels[x,y]
        # Remove near-black background while preserving white/orange logo
        if max(r,g,b) < 32:
            pixels[x,y] = (r,g,b,0)

img.save(p)
print("Logo background made transparent.")
