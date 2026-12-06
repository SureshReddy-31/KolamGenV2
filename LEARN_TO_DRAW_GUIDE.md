# KOLAM GEN — Learn to Draw

The **Generate New Kolam** tab still has only **Kolam Type** and **Complexity** as inputs. After clicking **Generate Kolam**, a **Learn to Draw** section appears beneath the image and PNG download button.

## Usage

1. Choose Kolam Type and Complexity; click Generate Kolam.
2. Below the generated image, follow the **five progressive reference stages**.
3. Click **Next Step**, **Previous Step**, or **Start Again** to navigate.
4. Generate a new Kolam to reset the walkthrough. Changing the selected type or complexity hides the previous image and tutorial until a new image is generated.

## Implementation

- `drawing_tutorial.py` turns the generated BGR image into five frames.
- The first frame shows a faint full-design guide. Intermediate frames make progressively larger central regions of the **same** generated image visible. The final frame is exactly the original generated image.
- Family-specific written prompts explain Padi, Pulli, Sikku, and Lotus conventions; other Kolam families receive general drawing guidance.
- The visual guide and navigation are driven by Streamlit session state, without extra user configuration.

## Limitations

The existing reference-derived generator does **not** store ordered vector strokes or reliably recover the artist's drawing path. The walkthrough is an **approximate visual learning aid**, not a historical record of the original artist's sequence. Revealed regions can show incomplete individual curves or intersections. For exact draw-by-draw instructions in future, source images must be annotated with dot coordinates, traced curve paths, and explicit stroke sequences.

## Run

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Tests

Run `python test_drawing_tutorial.py` to verify that all existing family/complexity choices create five aligned stages and that the last frame matches the generated output pixel for pixel.
