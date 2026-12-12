# results/ : final comparison GIFs only
- val/     GIFs on VALIDATION data (MMPTRACK validation recording 0 per scene, plus the 40 WILDTRACK and MultiviewX validation frames).
- testing/ The same clips on the MMPTRACK TEST split (recording 0 per scene). WILDTRACK and MultiviewX have no test split.

Left: bird's-eye view. Right: the same frame from camera C1 (bold on the map). One GIF per scene per model.

Names: <domain>_<split>_[rec0_]c<camera>_<model>_s<seed>.gif with model in {vit-l, vit-b, vivit}. Files that differ only in <model> show the
same frames, camera, window and threshold (0.6), so they compare one-to-one. Summaries, EPFL scores and CSV tables are in run_data/.
