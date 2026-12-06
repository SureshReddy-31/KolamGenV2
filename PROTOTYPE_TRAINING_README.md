# Four-class Kolam prototype (one original per family)

The four supplied photographs are in `dataset_prototype/{pulli,sikku,padi,lotus}`. The order follows the user's labels: first uploaded image = Pulli, second = Sikku, third = Padi, fourth = Lotus. Note: labels should be reviewed with a Kolam expert because Sikku/Pulli styles can overlap.

`prototype_classifier.py` trains an OpenCV HOG/edge/colour-feature SVM on **4 distinct originals**, plus 31 artificial transformations of each (128 training samples total). `kolam_four_class_prototype.pkl` is already trained and included. **Synthetic augmentations are not new photographs.** The model has not been tested on any unseen labelled images. No meaningful test accuracy, probability or proof of generalization is available.

The Streamlit interface still has only two main tabs, per the earlier request. The optional prototype feature appears under the Reconstruction tab → **Experimental Kolam type suggestion**. It can be retrained as independent photographs are added to each labelled dataset folder:

```powershell
python -m pip install -r requirements.txt
python prototype_classifier.py
python -m streamlit run app.py
```

Add *genuinely different* photographs to the appropriate `dataset_prototype/<class>/` folder before retraining. Once multiple independent originals per class are available, use a **grouped holdout split by original photograph** for evaluation. Do not randomly split augmented copies between train and test, as that creates leakage and misleading accuracy.

This module is classification only. **It does not train an image generator**, and existing Kolam generation is still procedural/template-guided.
