# KOLAM GEN — Lotus training-set update

Five new Lotus Kolam references were added as `lotus_batch_01.png`–`lotus_batch_05.png`.
Two additional images (`lotus_batch_03.png`, `lotus_batch_04.png`) are retained for classifier training and in the full bank but excluded from the curated generation subset due to visibly noisy or incomplete foreground extraction.
The sixth upload (`image(20261128-061420).png`) was excluded because it is a visually near-identical duplicate of `lotus_02.png` (256-bit dHash Hamming distance: 3).

Dataset after this update: Padi 28, Pulli 27, Sikku 28, Lotus 21 = 104 labelled originals. The four-class SVM is a prototype and has **not** been evaluated on a truly independent unseen test set. The structure bank is reference-derived and does not learn a neural generative model.

This project keeps the two-input interface: Kolam Type and Complexity.
