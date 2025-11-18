from flask import Flask, request, jsonify
from diffusers import StableDiffusionImg2ImgPipeline, EulerDiscreteScheduler
import torch
from PIL import Image
import os
import time

app = Flask(__name__)

# Output folder
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load model (CPU version for compatibility)
print("Loading Stable Diffusion model...")
model_id = "stabilityai/stable-diffusion-2-1"
scheduler = EulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    model_id,
    scheduler=scheduler,
    torch_dtype=torch.float32  # CPU-friendly
).to("cpu")
print("Model loaded successfully.")

@app.route("/generate", methods=["POST"])
def generate_image():
    try:
        # Get prompt
        prompt = request.form.get("prompt")
        if not prompt:
            return jsonify({"error": "Prompt is required"}), 400

        # Get image
        if "image" not in request.files:
            return jsonify({"error": "Image file is required"}), 400
        file = request.files["image"]

        # Prepare init image
        init_image = Image.open(file.stream).convert("RGB").resize((512, 512))

        # Generate output
        output_image = pipe(
            prompt=prompt,
            image=init_image,
            strength=0.75,
            guidance_scale=7.5
        ).images[0]

        # Save file with unique name
        filename = f"generated_{int(time.time())}.png"
        filepath = os.path.join(OUTPUT_DIR, filename)
        output_image.save(filepath)

        return jsonify({
            "message": "Image generated successfully",
            "file_path": filepath
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
