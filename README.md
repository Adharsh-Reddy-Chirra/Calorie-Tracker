# Calorie Tracker
**Live App:** https://snap-the-food.streamlit.app/

I built this app because I wanted a quick, free way to check calories and macros from meal photos without paying for API credits or creating yet another account. You just upload a picture of your plate (or snap one with your phone camera), confirm the foods it picks up, tweak the gram sliders, and get your totals right away.

## How It Works

Most free food-recognition models struggle when you have a crowded gym bowl with five or six different ingredients—they usually guess one dominant item and ignore the rest. To work around that without using paid APIs, this app splits your photo into a **3×3 overlapping grid** and runs OpenAI's CLIP model across each section in under a second. That way, it can spot individual items like chicken, rice, avocado, strawberries, or seeds all on the same plate.

If the camera misses something or you want to log a meal without a photo, there is also a search bar backed by **7,800+ foods from the USDA FoodData Central database** so you can add whatever is missing manually.

## Features

* **Completely Free & No API Keys:** Everything runs locally on CPU using open-source models—no usage limits or surprise bills.
* **Multi-Item Plate Detection:** Scans different sections of your bowl or plate at once instead of guessing just one food.
* **Upload or Camera Support:** Works with saved photos or directly through your phone's camera.
* **Full Macro Breakdown:** Tracks calories, protein, carbs, and fat, with sliders to adjust each item's weight from 5g to 600g.
* **Built-In USDA Search:** Type to filter thousands of whole foods, fruits, veggies, nuts, and gym staples.

## Built With

* **Python & Streamlit** for the interface and hosting
* **PyTorch & Hugging Face Transformers** (`openai/clip-vit-base-patch32`) for image recognition
* **USDA FoodData Central (SR Legacy)** for nutrition data
* **Pandas & Pillow** for data handling and image cropping

## Running It Locally

If you want to run this on your own machine:

1. **Clone the repo and open the folder:**
   ```bash
   git clone https://github.com
   cd Calorie-Tracker
   
