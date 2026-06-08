from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch

#Load the image processor and model once when the module is imported
processor = AutoImageProcessor.from_pretrained('akahana/vit-base-cats-vs-dogs')
model = AutoModelForImageClassification.from_pretrained('akahana/vit-base-cats-vs-dogs')


def predict_image(image_path):
    #Predict the class of the image at the given path.
    try:
        #Open and convert image to RGB
        image = Image.open(image_path).convert("RGB")
        
        #Process the image
        inputs = processor(images=image, return_tensors="pt")
        
        #Run the model
        outputs = model(**inputs)
        logits = outputs.logits
        
        #Convert logits to probabilities using softmax
        probabilities = torch.softmax(logits, dim=-1)
        scores = probabilities[0].detach().cpu().numpy()
        
        #Get predictions for both classes
        processed_results = []
        for idx, score in enumerate(scores):
            label = model.config.id2label[idx]
            processed_results.append({
                "label": label,
                "score": float(score)
            })
        
        #Sort by score (highest first) to get top prediction
        processed_results.sort(key=lambda x: x["score"], reverse=True)
        
        #Get top prediction
        top_label = processed_results[0]["label"]
        top_score = processed_results[0]["score"]
        confidence = round(top_score * 100, 2)
        
        return {
            "predicted_label": top_label,
            "confidence": confidence,
            "raw_results": processed_results
        }
    
    except Exception as e:
        raise Exception(f"Error processing image: {str(e)}")
