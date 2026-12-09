# Render your lamp (optional)

See your lamp in the living room of the assignment, lit by its bulb. Not graded; a render can be one of the images of
the optional Task 6 in your report.

**Install** [Blender](https://www.blender.org/download/) 4.x (tested with 4.3). On an Apple Silicon Mac, take the
Apple Silicon build. No Python packages are needed.

**Render**, from `assignment_3_3`, with the OBJ that **Export** wrote:

```bash
blender -b -P scene/render_scene.py -- --lamp design_<date>_<time>.obj           # preview: EEVEE, 640 px, seconds
blender -b -P scene/render_scene.py -- --lamp design_<date>_<time>.obj --final   # Cycles, 1600 px, 64 samples, minutes
```

The picture is `scene/out/scene_hero.png` (`--out my_lamp` writes `my_lamp_hero.png`). `blender` is the Blender
executable: on macOS `/Applications/Blender.app/Contents/MacOS/Blender`, on Windows
`"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe"`.

The camera, lights and room are fixed. If your lamp leaves the frame (the script says so), move the camera back
with `--zoom-out 1.3` (up to about 1.6). `--res`, `--samples` and `--lamp-material` change the picture;
`... -- --help` lists every option.

**Explore the scene in Blender:** `--blend-only` builds the scene without rendering and saves `scene/out/scene.blend`
(add `--save-blend` to a render to get both). Open it in Blender: it starts on the camera's view; orbit with the
middle mouse button, zoom with the wheel, Numpad 0 goes back to the camera, F12 renders. The file reads the textures
from `scene/tex`: keep it where it is.
