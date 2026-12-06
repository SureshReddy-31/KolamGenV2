
# Pulli Kolam Incremental Training Update

This update adds **12 new Pulli Kolam reference images** provided by the user.

## What was updated
- Added the new images to `dataset_prototype/pulli/` as `uploaded_pulli_01.png` to `uploaded_pulli_12.png`.
- Retrained the four-class prototype classifier so it now uses the expanded Pulli class.
- Rebuilt the learned structure bank so the generation system can use the new Pulli examples.
- Expanded the curated Pulli source list inside `learned_generator.py` for cleaner reference-driven generation.

## Current prototype dataset counts
- Padi: 16 images
- Sikku: 16 images
- Pulli: 28 images
- Lotus: 16 images

## Important note
This is still a **prototype** dataset. Pulli now has more examples than the other classes, so classification may become biased toward Pulli until the remaining families are also expanded.
