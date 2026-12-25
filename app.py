import json
import os
import torch
import pandas as pd
import streamlit as st
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

st.set_page_config(page_title="Calorie Tracker", page_icon="🥗", layout="centered")

# Format: "Food Name": [default_grams, kcal_100g, protein_100g, carbs_100g, fat_100g, "visual cue for CLIP"]
VISUAL_GYM_FOODS = {
    # --- Proteins ---
    "Grilled Chicken Breast": [180, 165, 31.0, 0.0, 3.6, "cooked grilled chicken breast meat"],
    "Boiled Eggs": [100, 155, 13.0, 1.1, 11.0, "peeled hard boiled eggs"],
    "Scrambled Eggs": [150, 149, 10.0, 1.6, 11.0, "yellow scrambled eggs"],
    "Omelette": [180, 154, 11.0, 0.6, 12.0, "folded egg omelette"],
    "Egg Whites": [150, 52, 10.9, 0.7, 0.2, "cooked white egg whites"],
    "Grilled Salmon": [180, 208, 20.0, 0.0, 13.0, "cooked pink salmon fillet"],
    "Steak": [200, 271, 26.0, 0.0, 18.0, "sliced grilled beef steak"],
    "Ground Beef": [180, 250, 26.0, 0.0, 15.0, "cooked brown ground beef"],
    "Tuna": [150, 132, 28.0, 0.0, 1.3, "flaked tuna fish"],
    "Shrimp": [150, 99, 24.0, 0.2, 0.3, "cooked pink shrimp"],
    "Greek Yogurt": [200, 59, 10.0, 3.6, 0.4, "creamy white greek yogurt in a bowl"],
    "Cottage Cheese": [150, 98, 11.0, 3.4, 4.3, "lumpy white cottage cheese"],
    "Paneer": [100, 265, 18.3, 1.2, 20.8, "cubes of white paneer cheese"],
    "Tofu": [150, 76, 8.0, 1.9, 4.8, "cubes of white tofu"],
    "Whey Protein Shake": [300, 50, 10.0, 1.5, 0.8, "protein shake in a shaker bottle"],

    # --- Nuts, Seeds & Healthy Fats ---
    "Avocado": [100, 160, 2.0, 8.5, 14.7, "sliced green avocado with pit or skin"],
    "Coconut": [40, 354, 3.3, 15.2, 33.5, "fresh white coconut meat strips"],
    "Cashews": [30, 553, 18.2, 30.2, 43.8, "curved cashew nuts"],
    "Almonds": [30, 579, 21.2, 21.6, 49.9, "brown whole almonds"],
    "Walnuts": [30, 654, 15.2, 13.7, 65.2, "walnut halves"],
    "Pistachios": [30, 560, 20.2, 27.2, 45.3, "green pistachio nuts"],
    "Peanuts": [30, 567, 25.8, 16.1, 49.2, "roasted peanuts"],
    "Pumpkin Seeds": [30, 559, 30.2, 10.7, 49.0, "green pumpkin seeds pepitas"],
    "Chia Seeds": [15, 486, 16.5, 42.1, 30.7, "tiny black chia seeds"],
    "Peanut Butter": [30, 588, 25.0, 20.0, 50.0, "creamy brown peanut butter"],

    # --- Dried Fruits ---
    "Dates": [40, 277, 1.8, 75.0, 0.2, "brown dried medjool dates"],
    "Raisins": [30, 299, 3.1, 79.2, 0.5, "dark dried raisins"],

    # --- Carbs & Grains ---
    "White Rice": [200, 130, 2.7, 28.0, 0.3, "cooked white rice grains"],
    "Brown Rice": [200, 112, 2.6, 23.5, 0.9, "cooked brown rice"],
    "Oatmeal": [250, 71, 2.5, 12.0, 1.5, "bowl of cooked oatmeal porridge"],
    "Sweet Potato": [180, 86, 1.6, 20.0, 0.1, "cooked orange sweet potato"],
    "Baked Potato": [180, 93, 2.5, 21.0, 0.1, "cooked potato"],
    "Quinoa": [185, 120, 4.4, 21.3, 1.9, "cooked quinoa grains"],
    "Whole Wheat Bread": [70, 247, 13.0, 41.0, 3.4, "slices of brown whole wheat bread"],
    "Pasta": [220, 131, 5.0, 25.0, 1.1, "cooked pasta noodles"],

    # --- Fresh Fruits (Verified USDA per 100g) ---
    "Banana": [100, 89, 1.1, 22.8, 0.3, "round slices of peeled white banana"],
    "Apple": [150, 52, 0.3, 13.8, 0.2, "sliced fresh apple"],
    "Blueberries": [100, 57, 0.7, 14.5, 0.3, "small round blue blueberries"],
    "Strawberries": [120, 32, 0.7, 7.7, 0.3, "fresh red strawberries with seeds"],
    "Raspberries": [100, 52, 1.2, 11.9, 0.7, "fresh red raspberries"],
    "Blackberries": [100, 43, 1.4, 9.6, 0.5, "dark black blackberries"],
    "Orange": [140, 47, 0.9, 11.8, 0.1, "orange citrus slices"],
    "Watermelon": [180, 30, 0.6, 7.6, 0.2, "red watermelon cubes"],
    "Cantaloupe": [140, 34, 0.8, 8.2, 0.2, "orange cantaloupe melon cubes"],
    "Honeydew Melon": [120, 36, 0.5, 9.1, 0.1, "pale light green honeydew melon cubes"],
    "Grapes": [120, 69, 0.7, 18.1, 0.2, "whole green or purple grapes"],
    "Mango": [140, 60, 0.8, 15.0, 0.4, "smooth yellow mango slices"],
    "Pineapple": [140, 50, 0.5, 13.1, 0.1, "yellow pineapple chunks"],
    "Kiwi": [80, 61, 1.1, 14.7, 0.5, "round green kiwi fruit slices with black seeds"],
    "Starfruit": [70, 31, 1.0, 6.7, 0.3, "yellow star-shaped starfruit carambola slices"],
    "Pomegranate": [120, 83, 1.7, 18.7, 1.2, "ruby red pomegranate seeds"],

    # --- Vegetables ---
    "Broccoli": [150, 34, 2.8, 6.6, 0.4, "green broccoli florets"],
    "Spinach": [100, 23, 2.9, 3.6, 0.4, "fresh green spinach leaves"],
    "Asparagus": [130, 20, 2.2, 3.9, 0.1, "green asparagus spears"],
    "Carrots": [100, 41, 0.9, 9.6, 0.2, "orange carrot slices"],
    "Cucumber": [120, 15, 0.7, 3.6, 0.1, "round green cucumber slices"],
    "Tomato": [120, 18, 0.9, 3.9, 0.2, "red tomato slices"],
    "Red Cabbage": [100, 31, 1.4, 7.4, 0.2, "shredded purple red cabbage"],
    "Mixed Green Salad": [150, 20, 1.4, 3.3, 0.2, "leafy green salad"],

    # --- Full Meals ---
    "Burger": [220, 275, 17.0, 24.0, 12.0, "hamburger sandwich"],
    "Pizza": [250, 266, 11.0, 33.0, 10.0, "slice of cheese pizza"],
    "Sushi": [200, 145, 6.0, 28.0, 1.5, "sushi rolls"],
    "French Fries": [150, 312, 3.4, 41.0, 15.0, "crispy french fries"],
}

VISUAL_NAMES = list(VISUAL_GYM_FOODS.keys())

@st.cache_data
def load_full_food_db():
    combined = {k: v[:5] for k, v in VISUAL_GYM_FOODS.items()}
    if os.path.exists("usda_foods.json"):
        with open("usda_foods.json", "r", encoding="utf-8") as f:
            for k, v in json.load(f).items():
                if k not in combined:
                    combined[k] = v
    return combined

@st.cache_resource
def load_clip_engine_v2():
    model_id = "openai/clip-vit-base-patch32"
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id)
    model.eval()

    prompts = [f"a close-up food photo of {VISUAL_GYM_FOODS[name][5]}" for name in VISUAL_NAMES]
    text_inputs = processor(text=prompts, return_tensors="pt", padding=True)
    with torch.no_grad():
        text_features = model.get_text_features(**text_inputs)
        if not isinstance(text_features, torch.Tensor):
            text_features = text_features.pooler_output
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

    return processor, model, text_features

def get_plate_grid_crops(image: Image.Image) -> list[Image.Image]:
    """Slice the inner 85% of the photo into a 3x3 overlapping grid to isolate individual ingredients."""
    w, h = image.size
    margin_x, margin_y = int(w * 0.08), int(h * 0.08)
    inner_w = w - 2 * margin_x
    inner_h = h - 2 * margin_y

    crops = [image]
    step_x = inner_w / 3.0
    step_y = inner_h / 3.0
    pad_x = step_x * 0.25
    pad_y = step_y * 0.25

    for row in range(3):
        for col in range(3):
            left = max(0, int(margin_x + col * step_x - pad_x))
            top = max(0, int(margin_y + row * step_y - pad_y))
            right = min(w, int(margin_x + (col + 1) * step_x + pad_x))
            bottom = min(h, int(margin_y + (row + 1) * step_y + pad_y))
            crops.append(image.crop((left, top, right, bottom)))

    return crops

def predict_foods(image: Image.Image, max_items: int = 8):
    processor, model, text_features = load_clip_engine_v2()
    crops = get_plate_grid_crops(image)
    img_inputs = processor(images=crops, return_tensors="pt")

    with torch.no_grad():
        image_features = model.get_image_features(**img_inputs)
        if not isinstance(image_features, torch.Tensor):
            image_features = image_features.pooler_output
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        crop_probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)

    best_scores = {}
    tile_winners = set()

    for crop_idx in range(crop_probs.shape[0]):
        probs = crop_probs[crop_idx]
        top_vals, top_idxs = torch.topk(probs, k=2)
        for rank, (val, idx) in enumerate(zip(top_vals, top_idxs)):
            name = VISUAL_NAMES[int(idx)]
            score = float(val) * 100.0
            if score > best_scores.get(name, 0.0):
                best_scores[name] = score
            if rank == 0 and score >= 28.0:
                tile_winners.add(name)

    sorted_foods = [
        (name, score)
        for name, score in sorted(best_scores.items(), key=lambda x: x[1], reverse=True)
        if score >= 25.0
    ][:max_items]
    return [(name, score, name in tile_winners) for name, score in sorted_foods]

# --- App UI ---
FULL_DB = load_full_food_db()

st.title("🥗 Calorie Tracker")
st.caption(f"Instant photo detection + {len(FULL_DB):,} searchable foods.")

# Choose between uploading an existing photo or snapping one with the camera
input_mode = st.radio("How would you like to add a photo?", ["📁 Upload Photo", "📸 Take Photo"], horizontal=True)
if input_mode == "📁 Upload Photo":
    image_file = st.file_uploader("Upload meal photo", type=["jpg", "jpeg", "png", "webp"])
else:
    image_file = st.camera_input("Take a picture of your meal")

selected_foods = []

if image_file:
    img = Image.open(image_file).convert("RGB")
    st.image(img, use_container_width=True)

    detected = predict_foods(img, max_items=8)
    st.subheader("Detected Foods on Your Plate")
    st.caption("Detected items are pre-selected. Uncheck anything not on your plate:")

    cols = st.columns(2)
    for i, (food, score, is_winner) in enumerate(detected):
        with cols[i % 2]:
            auto_check = (i == 0) or is_winner or (score >= 30.0)
            if st.checkbox(food, value=auto_check, key=f"chk_{food}"):
                selected_foods.append(food)

st.subheader("➕ Add Missing Foods")
st.write("Did the photo miss anything (or want to log without a photo)? Search below to add whatever is missing to your total:")

extra_foods = st.multiselect(
    "Search and select any missing food:",
    options=sorted(FULL_DB.keys()),
    placeholder="Start typing a food name (e.g., Strawberries, Banana, Olive Oil, Oats)...",
)
for item in extra_foods:
    if item not in selected_foods:
        selected_foods.append(item)

if selected_foods:
    st.divider()
    total_kcal = 0
    total_p = 0.0
    total_c = 0.0
    total_f = 0.0
    breakdown = []

    for food in selected_foods:
        def_g, kcal100, p100, c100, f100 = FULL_DB.get(food, [150, 150, 10.0, 15.0, 5.0])
        grams = st.slider(f"{food} portion (g):", min_value=5, max_value=600, value=def_g, step=5, key=f"sl_{food}")
        scale = grams / 100.0

        kcal = round(kcal100 * scale)
        p = round(p100 * scale, 1)
        c = round(c100 * scale, 1)
        f = round(f100 * scale, 1)

        total_kcal += kcal
        total_p += p
        total_c += c
        total_f += f
        breakdown.append({
            "Food": food,
            "Portion": f"{grams} g",
            "Calories": f"{kcal} kcal",
            "Protein": f"{p} g",
            "Carbs": f"{c} g",
            "Fat": f"{f} g",
        })

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🔥 Calories", f"{total_kcal} kcal")
    m2.metric("🥩 Protein", f"{total_p:.1f} g")
    m3.metric("🍚 Carbs", f"{total_c:.1f} g")
    m4.metric("🥑 Fat", f"{total_f:.1f} g")

    st.dataframe(pd.DataFrame(breakdown), use_container_width=True, hide_index=True)
