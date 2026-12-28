"""Gradio adaptation of the original single-cell image uploader and score table."""
import argparse
from io import BytesIO
from pathlib import Path
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from experiment import NAMES, WEIGHTS, decode, load_model, preprocess


def infer(model, raw):
    if raw is None:
        raise ValueError("Choose a single-cell image first.")
    if len(raw) > 8 * 1024**2:
        raise ValueError("The image must be smaller than 8 MB.")
    try:
        with Image.open(BytesIO(raw), formats=["JPEG", "PNG"]) as im:
            if im.width * im.height > 12_000_000:
                raise ValueError("Choose a smaller crop, up to 12 megapixels.")
            x = preprocess(im)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise ValueError("Choose a readable JPEG or PNG.") from e
    scores = model(x[None], training=False).numpy()
    winners, cells = decode(scores)
    winner = winners[0]
    if winner == len(NAMES):
        top = "Unmapped output. No cell label returned."
    else:
        top = f"{NAMES[winner]} · {cells[0, winner]:.2%}"
    table = pd.DataFrame([{"Cell category": NAMES[i], "Model score": f"{cells[0,i]:.2%}"}
                          for i in np.argsort(-cells[0])])
    remaining = max(0., 1. - float(cells[0].sum()))
    note = (f"Outside the eight cell labels: {remaining:.3%}" if scores.shape[1] == 18
            else "Eight-output model")
    return np.rint(x * 255).astype("uint8"), top, table, note


def build(model):
    def analyze(raw):
        try:
            return infer(model, raw)
        except ValueError as e:
            raise gr.Error(str(e)) from e

    with gr.Blocks(analytics_enabled=False, title="Blood cell classification") as ui:
        gr.Markdown("# Blood cell classification\nVarsha S Rao · MobileNetV2 · "
                    "Upload a public image of one cropped cell. Use only de-identified examples.")
        with gr.Row():
            with gr.Column():
                image = gr.File(type="binary", label="Cell crop · JPEG or PNG",
                                file_types=[".jpeg", ".jpg", ".png"])
                submit = gr.Button("Classify cell", variant="primary")
                preview = gr.Image(label="Model input · 224 × 224 RGB", height=255,
                                   interactive=False, buttons=[], format="png")
            with gr.Column():
                label = gr.Textbox(label="Primary classification", interactive=False)
                table = gr.Dataframe(headers=["Cell category", "Model score"],
                                     datatype=["str", "str"], interactive=False,
                                     label="Eight cell categories", max_height=410)
                other = gr.Textbox(label="Output check", interactive=False)
        gr.Markdown("These scores describe a single image. They cannot measure a blood count, "
                    "determine whether a smear is normal or establish a diagnosis. "
                    "Gradio may temporarily cache uploaded files on this computer.")
        fields = [preview, label, table, other]
        image.change(lambda: (None, "", pd.DataFrame(columns=["Cell category", "Model score"]), ""),
                     outputs=fields, queue=False)
        submit.click(analyze, image, fields, concurrency_limit=1, api_visibility="private")
    return ui


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Use the original Colab weights")
    args = parser.parse_args()
    path = WEIGHTS if args.reference else Path("runs/eight/cell.weights.h5")
    model = load_model(args.reference, path)
    build(model).launch(server_name="127.0.0.1", share=False, run_history=False,
                        enable_monitoring=False, max_file_size="8mb",
                        blocked_paths=[str(Path(d).resolve()) for d in ("private", "data", "runs")],
                        theme=gr.themes.Soft(primary_hue="teal", font=["Arial", "sans-serif"]))
