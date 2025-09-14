import gradio as gr
import numpy as np
from PIL import Image, ImageOps

# ——— Model Loading ———
import tensorflow as tf
model = tf.keras.models.load_model("Unet_best_model.keras", compile=False)

IMG_SIZE = 256  # Change if your model expects a different input size

# ——— Preprocessing & Postprocessing ———
def preprocess_image(img):
    img = img.convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img) / 255.0  # Adjust if you did not normalize during training
    return np.expand_dims(arr, 0)

def predict_and_segment(img):
    np_img = preprocess_image(img)
    pred = model.predict(np_img)[0, :, :, 0]
    mask = (pred > 0.5).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask, mode='L').resize(img.size)
    overlay = ImageOps.colorize(mask_img, black="black", white="red", mid="#ffbdbd").convert("RGBA")
    orig_rgba = img.convert("RGBA")
    blended = Image.blend(orig_rgba, overlay, 0.4)
    return mask_img, blended

def clear_outputs_on_input_change(img):
    if img is None:
        return None, None
    return gr.update(), gr.update()

# ——— Gradio Interface ———
with gr.Blocks(theme=gr.themes.Soft(primary_hue="rose")) as demo:
    gr.Markdown(
        """
        <h1 style="text-align: center;">Breast Cancer Ultrasound Image Segmentation</h1>
        <p style="text-align: center;">
        <b>Upload or drop an ultrasound image.</b><br>
        Our AI will segment regions of clinical interest.<br>
        <i>Best for medical professionals, researchers, and advanced students.</i>
        </p>
        <hr>
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            img_in = gr.Image(label="1. Upload an Ultrasound Image", type="pil", sources=["upload"], elem_id="input-image")
            submit_btn = gr.Button("Segment Lesion Region", elem_id="segment-btn")
            gr.Markdown("""
            <ul>
                <li>Accepted formats: <b>PNG, JPEG, BMP</b></li>
                <li>For best results, use high-quality breast ultrasound scans</li>
            </ul>
            """)
            gr.Examples(
                examples=["example_ultrasound1.png", "example_ultrasound2.png"],
                inputs=img_in,
                label="Example Images"
            )
        with gr.Column(scale=1):
            mask_out = gr.Image(label="2. Segmentation Mask", type="pil", elem_id="mask-output")
            overlay_out = gr.Image(label="3. Segmentation Overlay", type="pil", elem_id="overlay-output")
            gr.Markdown("""
            <b>Legend:</b> <span style='color:red;'>Red</span> = Segmented region<br>
            <i>Overlay combines your image and predicted mask for clinical review.</i>
            <br><br>
            <b>Download results by right-clicking the image.</b>
            """)

    submit_btn.click(
        fn=predict_and_segment,
        inputs=img_in,
        outputs=[mask_out, overlay_out]
    )

    img_in.change(
        fn=clear_outputs_on_input_change,
        inputs=img_in,
        outputs=[mask_out, overlay_out]
    )

    gr.Markdown(
        """
        ---
        <center>
        <b>Model:</b> U-Net, custom trained on BUSI breast ultrasound dataset<br>
        <b>App by:</b> [Fahim Ahsan/Ultrasonic Sound Medical Image Classification for Breast Cancer]<br>
        Powered by Hugging Face Spaces & Gradio
        </center>
        """
    )
    with gr.Accordion("How to Use", open=False):
        gr.Markdown("""
        1. Upload your own <b>ultrasound scan</b> or use an example.<br>
        2. Click <b>Segment Lesion Region</b>.<br>
        3. View the predicted mask (white region) and overlay.<br>
        4. Download mask or overlay as needed.<br>
        <br>
        <b>Note:</b> This model is for academic demonstration only. For diagnostic use, consult medical professionals.
        """)

if __name__ == "__main__":
    demo.launch(share=True)
