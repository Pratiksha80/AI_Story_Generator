# Install required packages if you haven't already:
# pip install openai diffusers transformers torch pillow python-dotenv


import os
import openai
from diffusers import StableDiffusionPipeline
from PIL import Image
from dotenv import load_dotenv

load_dotenv()

# ------------- Configuration -------------

# OpenAI API key for GPT
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Set OPENAI_API_KEY in your environment or .env file.")

# Improve Hugging Face model download reliability
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "1200"  # Timeout in seconds
os.environ["HF_HUB_MAX_RETRIES"] = "10"         # Number of retries

# Stable Diffusion pipeline with retry and resume
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    resume_download=True,
    local_files_only=False
)
pipe = pipe.to("cpu")  # Change to "cuda" if you have a GPU

# ------------- Functions -------------

def generate_story(prompt):
    """Generate story text using GPT-3.5/4"""
    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200
    )
    story = response.choices[0].message.content
    return story

def generate_image(prompt, filename="scene.png"):
    """Generate an image using Stable Diffusion"""
    image = pipe(prompt).images[0]
    image.save(filename)
    return filename

# ------------- Main Program -------------

print("🎉 Welcome to AI-Powered Story Generator!")
user_prompt = input("Enter a story idea or prompt: ")

story = generate_story(user_prompt)
print("\n📖 Generated Story:\n")
print(story)

image_prompt = f"Illustrate this story scene: {story}"
image_file = generate_image(image_prompt)
print(f"\n🖼 Scene image saved as: {image_file}")

# Show the generated image
img = Image.open(image_file)
img.show()  