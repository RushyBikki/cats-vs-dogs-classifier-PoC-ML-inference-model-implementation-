import os
import json
from model_loader import predict_image

# Define paths
IMAGES_FOLDER = "images"
OUTPUT_FILE = "results.json"

# Store results
all_results = []

# Process images 1 through 10
for i in range(1, 11):
    image_name = f"image {i}.jpg"
    image_path = os.path.join(IMAGES_FOLDER, image_name)
    
    print(f"Processing {image_name}...")
    
    # Check if file exists
    if not os.path.exists(image_path):
        print(f"Error: File not found.\n")
        # Add error entry to results
        all_results.append({
            "image_name": image_name,
            "image_path": image_path,
            "status": "error",
            "error_message": "File not found."
        })
    else:
        try:
            # Run prediction
            prediction = predict_image(image_path)
            
            # Print result
            print(f"Prediction: {prediction['predicted_label']}")
            print(f"Confidence: {prediction['confidence']}%\n")
            
            # Add to results
            all_results.append({
                "image_name": image_name,
                "image_path": image_path,
                "status": "success",
                "predicted_label": prediction["predicted_label"],
                "confidence": prediction["confidence"],
                "raw_results": prediction["raw_results"]
            })
        
        except Exception as e:
            print(f"Error: {str(e)}\n")
            # Add error entry to results
            all_results.append({
                "image_name": image_name,
                "image_path": image_path,
                "status": "error",
                "error_message": str(e)
            })

# Save results to JSON file
with open(OUTPUT_FILE, "w") as f:
    json.dump(all_results, f, indent=2)

print(f"Done. Results saved to {OUTPUT_FILE}.")