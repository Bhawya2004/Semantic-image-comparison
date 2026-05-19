import os
import shutil
from PIL import Image, ImageDraw

# Ensure we run in the file's own directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from model_handler import CLIPEmbeddingGenerator
from db_handler import ChromaDBHandler


def main():
    print("=== STARTING BACKEND VERIFICATION ===")
    
    # 1. Clean previous runs
    test_db_dir = "./test_chroma_db"
    if os.path.exists(test_db_dir):
        shutil.rmtree(test_db_dir)
        
    # 2. Create test images
    os.makedirs("./test_images", exist_ok=True)
    
    # Image 1: Red circle (we'll query for "red circle" or similar)
    img1_path = "./test_images/red_circle.png"
    img1 = Image.new("RGB", (224, 224), color="white")
    draw1 = ImageDraw.Draw(img1)
    draw1.ellipse([50, 50, 174, 174], fill="red")
    img1.save(img1_path)
    print(f"Created test image: {img1_path}")
    
    # Image 2: Blue square
    img2_path = "./test_images/blue_square.png"
    img2 = Image.new("RGB", (224, 224), color="white")
    draw2 = ImageDraw.Draw(img2)
    draw2.rectangle([50, 50, 174, 174], fill="blue")
    img2.save(img2_path)
    print(f"Created test image: {img2_path}")

    # 3. Initialize Embeddings Generator
    print("Loading CLIP Model (this might take some time to download on first run)...")
    generator = CLIPEmbeddingGenerator()
    
    # 4. Initialize ChromaDB Handler
    print("Initializing test ChromaDB collection...")
    db = ChromaDBHandler(persist_directory=test_db_dir, collection_name="test_collection")
    
    # 5. Index images
    print("Generating embeddings and indexing...")
    for path in [img1_path, img2_path]:
        filename = os.path.basename(path)
        img = Image.open(path)
        emb = generator.get_image_embedding(img)
        db.add_images(ids=[filename], embeddings=[emb], filepaths=[path])
        
    print(f"ChromaDB total items: {db.count_items()}")
    assert db.count_items() == 2, "ChromaDB should have 2 items"
    
    # 6. Test Querying
    print("\n--- Test Query 1: 'a drawing of a red circle' ---")
    query_emb_1 = generator.get_text_embedding("a drawing of a red circle")
    results_1 = db.query_images(query_emb_1, top_n=2)
    
    for idx, match in enumerate(results_1):
        print(f"Match {idx+1}: {match['filepath']} (Similarity: {match['similarity']:.4f})")
    
    assert "red_circle.png" in results_1[0]["id"], "Top match for 'red circle' should be red_circle.png"
    
    print("\n--- Test Query 2: 'a blue square shape' ---")
    query_emb_2 = generator.get_text_embedding("a blue square shape")
    results_2 = db.query_images(query_emb_2, top_n=2)
    
    for idx, match in enumerate(results_2):
        print(f"Match {idx+1}: {match['filepath']} (Similarity: {match['similarity']:.4f})")
        
    assert "blue_square.png" in results_2[0]["id"], "Top match for 'blue square' should be blue_square.png"
    
    # Clean up test files
    shutil.rmtree(test_db_dir)
    shutil.rmtree("./test_images")
    print("\n=== BACKEND VERIFICATION COMPLETED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()
