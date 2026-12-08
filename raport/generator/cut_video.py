"""Taie și unește clipuri video (cu sunet) folosind editorul video din Blender.
Rulează ÎN Blender (fără fereastră):

    blender.exe --background --factory-startup --python cut_video.py -- iesire.mp4 \\
        clip1.mp4 0.5 15 clip2.mp4 0.5 19

Pentru fiecare clip: calea, secunda de început și secunda de sfârșit.
Rezultat: un MP4 (H.264 + sunet AAC), la rezoluția și viteza primului clip.
"""
import os
import sys

import bpy

args = sys.argv[sys.argv.index("--") + 1:]
OUT = os.path.abspath(args[0])
clips = [(os.path.abspath(args[i]), float(args[i + 1]), float(args[i + 2]))
         for i in range(1, len(args), 3)]

scene = bpy.context.scene
scene.sequence_editor_create()
ed = scene.sequence_editor
strips = ed.strips if hasattr(ed, "strips") else ed.sequences

pos = 1
fps = None
for path, start, end in clips:
    mov = strips.new_movie(os.path.basename(path), path, channel=2, frame_start=pos)
    if fps is None:
        fps = round(mov.fps)
        scene.render.fps, scene.render.fps_base = fps, 1.0
        el = mov.elements[0]
        scene.render.resolution_x, scene.render.resolution_y = el.orig_width, el.orig_height
        scene.render.resolution_percentage = 100
    snd = strips.new_sound(os.path.basename(path) + " sunet", path, channel=1, frame_start=pos)
    cut_in, cut_out = int(round(start * fps)), int(round(end * fps))
    for s in (mov, snd):
        s.frame_offset_start = cut_in                       # tăiem începutul
        s.frame_offset_end = max(0, s.frame_duration - cut_out)  # tăiem finalul
        s.frame_start = pos - cut_in                        # partea păstrată începe la `pos`
    print(f"CLIP {os.path.basename(path)}: {start}-{end} s -> cadrele {pos}..{pos + cut_out - cut_in - 1}")
    pos += cut_out - cut_in

scene.frame_start, scene.frame_end = 1, pos - 1
# fără filtrul de culoare al lui Blender (AgX/Filmic): culorile rămân ca în înregistrare
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.sequencer_colorspace_settings.name = "sRGB"
r = scene.render
if hasattr(r.image_settings, "media_type"):      # Blender 5: video separat de imagini
    r.image_settings.media_type = "VIDEO"
r.image_settings.file_format = "FFMPEG"
r.ffmpeg.format = "MPEG4"
r.ffmpeg.codec = "H264"
r.ffmpeg.constant_rate_factor = "HIGH"
r.ffmpeg.ffmpeg_preset = "GOOD"
r.ffmpeg.audio_codec = "AAC"
r.ffmpeg.audio_bitrate = 192
r.filepath = OUT
bpy.ops.render.render(animation=True)
print(f"GATA {OUT}: {(pos - 1) / fps:.1f} s")
