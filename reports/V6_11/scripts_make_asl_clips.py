import subprocess
from pathlib import Path

FFMPEG = r"C:\Users\USER\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0.2-full_build\bin\ffmpeg.exe"
SRC = Path("data/raw/ASL_dynamic")
OUT = Path("android/app/src/main/assets/asl_clips")
OUT.mkdir(parents=True, exist_ok=True)

classes = sorted([p.name for p in SRC.iterdir() if p.is_dir()])
print("clases:", len(classes), classes, flush=True)
made = []
for cls in classes:
    clips = sorted([p for p in (SRC / cls).iterdir() if p.is_dir() and p.name.endswith("_frames")])
    chosen = None
    for c in clips:
        frames = sorted(c.glob("*.jpg"))
        if len(frames) >= 15:
            chosen = (c, frames)
            break
    if chosen is None:
        print("SIN CLIP usable:", cls, flush=True)
        continue
    cdir, frames = chosen
    first = frames[0].name
    digits = len(first.split("_")[-1].split(".")[0])
    pattern = str(cdir / f"frame_%0{digits}d.jpg")
    out = OUT / f"{cls}.mp4"
    vf = "scale=320:240:force_original_aspect_ratio=decrease,pad=320:240:(ow-iw)/2:(oh-ih)/2,fps=18"
    r = subprocess.run([FFMPEG, "-y", "-framerate", "18", "-i", pattern, "-vf", vf,
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28",
                        "-preset", "veryfast", "-movflags", "+faststart", str(out)],
                       capture_output=True, text=True, timeout=600)
    if out.exists() and out.stat().st_size > 1000:
        made.append((cls, out.stat().st_size, len(frames), cdir.name))
        print(f"OK {cls}: {out.stat().st_size/1024:.0f} KB frames={len(frames)} clip={cdir.name}", flush=True)
    else:
        print("FAIL", cls, r.stderr[-400:], flush=True)
total = sum(s for _, s, _, _ in made)
print(f"clips={len(made)}/31 total={total/1e6:.2f} MB")
