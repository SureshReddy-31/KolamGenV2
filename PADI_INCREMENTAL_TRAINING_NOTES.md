
# Padi Kolam Incremental Training Update

This update adds **12 new Padi Kolam reference images** provided by the user.

## What was updated
- Added the new images to `dataset_prototype/padi/` as `uploaded_padi_01.png` to `uploaded_padi_12.png`.
- Retrained the prototype classifier so it uses the expanded Padi class.
- Rebuilt the learned structure bank so the generation system can use the new Padi examples.

## Current prototype dataset counts
- Padi: 28 images
- Sikku: 16 images
- Pulli: 28 images
- Lotus: 16 images

## Important note
This is still a prototype dataset. Since Padi and Pulli now have more examples than Sikku and Lotus, the system may remain biased until all classes are expanded with more balanced data.
