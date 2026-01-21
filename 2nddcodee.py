# -------------------------------------------------
# 1. Install Required Libraries
# -------------------------------------------------
# diffusers  → The main library for Stable Diffusion
# accelerate → Optimizes running models on GPU
# transformers & torch → Backend requirements
!pip install -q diffusers transformers accelerate torch

# -------------------------------------------------
# 2. Import Modules
# -------------------------------------------------
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image

# -------------------------------------------------
# 3. Load the Model
# -------------------------------------------------
# We use "runwayml/stable-diffusion-v1-5" which is a reliable, public model.
# torch_dtype=torch.float16 reduces memory usage by half (crucial for Colab).
model_id = "runwayml/stable-diffusion-v1-5"

print("Loading model... this may take a minute.")

try:
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float16
    )

    # Move the model to the GPU for fast generation
    pipe = pipe.to("cuda")

    print("✅ Model loaded successfully and moved to GPU.")

except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("Ensure your Runtime is set to GPU (Runtime > Change runtime type > T4 GPU)")

# -------------------------------------------------
# 4. Generate the Image
# -------------------------------------------------

def generate_image(prompt):
    print(f"\nGenerating image for: '{prompt}'...")
    
    # Inference: The model creates the image here
    image = pipe(prompt).images[0]
    
    return image

# Define your text prompt
text_prompt = "A butterfly, colourful, highly detailed"

# Run generation
try:
    generated_image = generate_image(text_prompt)

    # Display the image (for Colab/Jupyter)
    display(generated_image)

    # Save the image locally
    generated_image.save("generated_image.png")
    print("\nImage saved as 'generated_image.png'")

except NameError:
    print("Pipeline not loaded. Check GPU settings.")
except Exception as e:
    print(f"Error during generation: {e}")
