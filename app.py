import os
import gradio as gr
from PIL import Image
import shutil
import glob

# Ensure we run in the file's own directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))


from model_handler import CLIPEmbeddingGenerator
from db_handler import ChromaDBHandler

# 1. Configuration & Setup
UPLOAD_DIR = "./stored_images"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def get_dynamic_threshold(matches: list[dict]) -> float:
    """
    Calculates a dynamic threshold based on the similarity scores of all matches
    using Otsu's method / 1D K-Means clustering specifically calibrated for CLIP.
    """
    if not matches:
        return 0.22
        
    scores = [m["similarity"] for m in matches]
    max_score = max(scores)
    min_score = min(scores)
    
    # 1. Absolute Exclude Floor: If the best match is extremely low, nothing matches
    if max_score < 0.18:
        return 0.25  # High threshold to filter out everything
        
    # 2. Keep-All Rule: If even the worst match is a highly confident match (>= 0.21),
    # then the entire database is related. Show everything.
    if min_score >= 0.21:
        return 0.18
        
    # 3. Small Range Rule: If all scores are clustered very tightly (range < 0.05)
    if max_score - min_score < 0.05:
        return 0.18 if max_score >= 0.21 else 0.25
        
    # 4. 1D K-Means / Otsu's Split: Find the split that maximizes inter-class variance
    sorted_scores = sorted(scores, reverse=True)
    best_threshold = 0.20
    max_variance = -1
    
    for i in range(1, len(sorted_scores)):
        left = sorted_scores[:i]
        right = sorted_scores[i:]
        
        w_l = len(left) / len(sorted_scores)
        w_r = len(right) / len(sorted_scores)
        
        mean_l = sum(left) / len(left)
        mean_r = sum(right) / len(right)
        
        variance = w_l * w_r * ((mean_l - mean_r) ** 2)
        if variance > max_variance:
            max_variance = variance
            best_threshold = (left[-1] + right[0]) / 2
            
    # Enforce CLIP bounds for maximum safety and recall:
    # - Threshold must not be lower than the absolute floor (0.18)
    best_threshold = max(0.18, best_threshold)
    # - Threshold must allow reasonable deviation from the highest match (cap it)
    best_threshold = min(best_threshold, max_score - 0.04)
    # - Re-apply floor after capping
    best_threshold = max(0.18, best_threshold)
    
    return best_threshold


# Define custom styling for a premium glassmorphic dark theme
custom_css = """
/* Glassmorphism panels */
.glass-panel {
    background: rgba(22, 28, 45, 0.6) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 16px !important;
    box-shadow: 0 12px 40px 0 rgba(0, 0, 0, 0.25) !important;
    padding: 20px !important;
    margin-bottom: 15px !important;
}

/* Gradient Header */
.header-title {
    background: linear-gradient(90deg, #818cf8 0%, #c084fc 50%, #f472b6 100%);
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    font-weight: 800 !important;
    font-size: 2.6rem !important;
    text-align: center !important;
    margin-top: 10px !important;
    margin-bottom: 5px !important;
}

.header-subtitle {
    color: #94a3b8 !important;
    text-align: center !important;
    font-size: 1.15rem !important;
    margin-bottom: 25px !important;
}

/* Custom transitions for gallery items */
.gradio-gallery img {
    border-radius: 8px !important;
    transition: transform 0.3s cubic-bezier(0.4, 0, 0.2, 1), box-shadow 0.3s ease !important;
}

.gradio-gallery img:hover {
    transform: scale(1.03) !important;
    box-shadow: 0 8px 24px rgba(129, 140, 248, 0.4) !important;
}
"""

# Custom theme overrides
theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="pink",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Outfit"), "sans-serif"]
).set(
    body_background_fill="#0b0f19",
    body_text_color="#e2e8f0",
    block_background_fill="#111827",
    block_border_color="#1f2937",
    input_background_fill="#1f2937",
    input_border_color="#374151",
    button_primary_background_fill="linear-gradient(90deg, #6366f1, #a855f7)",
    button_primary_text_color="#ffffff",
    button_primary_background_fill_hover="linear-gradient(90deg, #4f46e5, #9333ea)"
)

# 2. Initialization of CLIP and ChromaDB
# These will load at startup to make search extremely snappy once the app is running
print("Starting Semantic Image Search Application Backend...")
try:
    generator = CLIPEmbeddingGenerator()
    db = ChromaDBHandler(persist_directory="./chroma_db", collection_name="image_store")
    print(f"Backend loaded successfully. Current DB size: {db.count_items()} images.")
except Exception as e:
    print(f"CRITICAL ERROR during initialization: {e}")
    generator = None
    db = None

# 3. Actions / Controller Functions
def process_uploads(files):
    if not generator or not db:
        return "Backend is not initialized. Please check logs."
    if not files:
        return "No files uploaded."
    
    ids = []
    embeddings = []
    filepaths = []
    
    for file_path in files:
        filename = os.path.basename(file_path)
        dest_path = os.path.join(UPLOAD_DIR, filename)
        
        # Copy to stored_images local folder
        shutil.copy(file_path, dest_path)
        
        try:
            img = Image.open(dest_path)
            emb = generator.get_image_embedding(img)
            
            ids.append(filename)
            embeddings.append(emb)
            filepaths.append(dest_path)
        except Exception as e:
            print(f"Error indexing {filename}: {e}")
            continue
            
    if ids:
        db.add_images(ids=ids, embeddings=embeddings, filepaths=filepaths)
        return f"✨ Successfully indexed {len(ids)} uploaded image(s)!\nTotal images in database: {db.count_items()}"
    return "❌ Failed to index uploaded images."

def index_local_directory(dir_path):
    if not generator or not db:
        return "Backend is not initialized. Please check logs."
    if not dir_path or not os.path.isdir(dir_path):
        return f"❌ Error: '{dir_path}' is not a valid local directory."
        
    # Standard image extensions to scan
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.JPG", "*.JPEG", "*.PNG", "*.WEBP")
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(dir_path, "**", ext), recursive=True))
        
    if not image_paths:
        return f"ℹ️ No images found in '{dir_path}' (scanned JPEG, PNG, WEBP)."
        
    ids = []
    embeddings = []
    filepaths = []
    success_count = 0
    
    for path in image_paths:
        # Create a unique ID from path representation
        unique_id = os.path.abspath(path).replace("/", "_").replace("\\", "_")
        
        # Avoid re-embedding if already exists (optional optimization, but we do simple upsert)
        try:
            img = Image.open(path)
            emb = generator.get_image_embedding(img)
            
            ids.append(unique_id)
            embeddings.append(emb)
            filepaths.append(path)
            success_count += 1
        except Exception as e:
            print(f"Error indexing local path {path}: {e}")
            continue
            
    if ids:
        db.add_images(ids=ids, embeddings=embeddings, filepaths=filepaths)
        return f"✨ Successfully indexed {success_count} local images from '{dir_path}'!\nTotal images in database: {db.count_items()}"
    return "❌ Failed to index any images from the folder."

def search_query(query):
    if not generator or not db:
        return [], "Backend is not initialized. Please check logs."
    if not query:
        return [], "Please type a search query."
        
    try:
        # Get total number of items in the DB
        total_items = db.count_items()
        if total_items == 0:
            return [], "The database is empty. Please index some images first."
            
        # Generate text embedding from prompt
        text_emb = generator.get_text_embedding(query)
        
        # Query ChromaDB for all items in the database
        matches = db.query_images(text_emb, top_n=total_items)
        
        if not matches:
            return [], f"No matching images found for '{query}'."
            
        # Compute the dynamic threshold for this specific search query
        dynamic_threshold = get_dynamic_threshold(matches)
        
        # Filter matches based on the dynamic threshold
        filtered_matches = [m for m in matches if m["similarity"] >= dynamic_threshold]
        
        if not filtered_matches:
            return [], f"ℹ️ No images matching '{query}' found in the database above the calculated similarity threshold ({dynamic_threshold * 100:.1f}%)."
            
        gallery_results = []
        status_msg = f"🔍 Found {len(filtered_matches)} matching image(s) for '{query}' (Dynamic Threshold: {dynamic_threshold * 100:.1f}%):\n"
        
        for idx, match in enumerate(filtered_matches):
            fp = match["filepath"]
            sim = match["similarity"]
            
            if os.path.exists(fp):
                try:
                    img = Image.open(fp)
                    label = f"Match {idx+1} ({sim * 100:.1f}%)"
                    gallery_results.append((img, label))
                    status_msg += f"• [{sim * 100:.1f}%] {os.path.basename(fp)}\n  Path: {fp}\n"
                except Exception as e:
                    status_msg += f"⚠️ [Corrupted Image] {os.path.basename(fp)}: {e}\n"
            else:
                status_msg += f"❌ [File Missing] {os.path.basename(fp)} (Similarity: {sim * 100:.1f}%)\n"
                
        return gallery_results, status_msg
    except Exception as e:
        return [], f"Search failed with error: {e}"

# 4. Gradio UI Layout
with gr.Blocks(theme=theme, css=custom_css, title="Semantic Image Search") as demo:
    # Title & Subtitle block
    gr.HTML(
        """
        <h1 class="header-title">EyeCLIP Semantic Image Search</h1>
        <p class="header-subtitle">Search your local and uploaded photos using natural language queries powered by CLIP + ChromaDB</p>
        """
    )
    
    with gr.Row():
        # Left Column: Indexing (Data Intake)
        with gr.Column(scale=1, elem_classes=["glass-panel"]):
            gr.Markdown("### 📂 Image Indexing / Ingestion")
            
            with gr.Tab("Scan Local Directory"):
                gr.Markdown("Scan and index an existing folder on your local machine.")
                local_dir_input = gr.Textbox(
                    placeholder="/Users/username/Pictures/Holiday",
                    label="Local Directory Path",
                    info="Absolute path to a folder containing images on your computer"
                )
                local_index_btn = gr.Button("Scan & Index Directory", variant="secondary")
                
            with gr.Tab("Upload Files"):
                gr.Markdown("Upload new photos from your browser to index them.")
                upload_input = gr.File(
                    file_count="multiple",
                    file_types=["image"],
                    label="Select Images to Upload"
                )
                upload_index_btn = gr.Button("Index Uploaded Files", variant="secondary")
                
            index_status = gr.Textbox(
                label="Indexing Status",
                interactive=False,
                placeholder="Awaiting action..."
            )
            
        # Right Column: Search & Gallery
        with gr.Column(scale=2, elem_classes=["glass-panel"]):
            gr.Markdown("### 🔍 Search & Results")
            
            search_input = gr.Textbox(
                placeholder="e.g. 'a cute fluffy dog playing in grass' or 'grocery receipt'",
                label="Search Query (Natural Language)"
            )
                
            search_btn = gr.Button("Find Matching Images", variant="primary")
            
            search_status = gr.Textbox(
                label="Search Details / Match Scores",
                interactive=False,
                max_lines=6
            )
            
            results_gallery = gr.Gallery(
                label="Query Results",
                columns=[2, 3],
                height="auto",
                object_fit="contain",
                elem_classes=["gradio-gallery"]
            )

    # Event handlers
    upload_index_btn.click(
        fn=process_uploads,
        inputs=upload_input,
        outputs=index_status
    )
    
    local_index_btn.click(
        fn=index_local_directory,
        inputs=local_dir_input,
        outputs=index_status
    )
    
    # Trigger search either by pressing Enter or clicking the search button
    search_btn.click(
        fn=search_query,
        inputs=[search_input],
        outputs=[results_gallery, search_status]
    )
    search_input.submit(
        fn=search_query,
        inputs=[search_input],
        outputs=[results_gallery, search_status]
    )




if __name__ == "__main__":
    # Launch Gradio app
    # share=False by default for privacy, but runs on local server
    demo.launch(server_name="127.0.0.1", server_port=7860)
