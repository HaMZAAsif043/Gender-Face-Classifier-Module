import os
import json
import cv2
import numpy as np
from module import CVModelPipeline

def main():
    # Define paths relative to this script
    base_dir = os.path.dirname(os.path.abspath(__file__))
    detection_model_path = os.path.join(base_dir, "Gender Model", "best.pt")
    classification_model_path = os.path.join(base_dir, "Classifier", "best.pt")
    
    # Use test.jpg if available
    test_image_path = os.path.join(base_dir, "test.jpg") 

    print("Initializing CV Model Pipeline...")
    pipeline = CVModelPipeline(
        detection_model_path=detection_model_path,
        classification_model_path=classification_model_path
    )

    if not os.path.exists(test_image_path):
        print(f"\nWarning: Test image not found at {test_image_path}.")
        print("Creating a dummy image for testing...")
        dummy_img = np.zeros((500, 500, 3), dtype=np.uint8)
        test_image_path = os.path.join(base_dir, "dummy_test.jpg")
        cv2.imwrite(test_image_path, dummy_img)

    print(f"\nProcessing image: {test_image_path}")
    results = pipeline.process_image(test_image_path)
    
    print("\n--- Pipeline Output ---")
    print(json.dumps(results, indent=4))

if __name__ == "__main__":
    main()
