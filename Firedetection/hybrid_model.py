import os
import joblib
import numpy as np
import torch
import torch.nn as nn
from feature_extractor import FeatureExtractor
from gradcam import GradCAM

class HybridClassifier:
    def __init__(self, model_dir=None):
        self.extractor = FeatureExtractor()
        
        # Default directory relative to the script location
        if model_dir is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_dir = os.path.join(base_dir, 'weights', 'hybrid')
            
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        
        self.classes = ['No Fire', 'Smoke', 'Fire']
        
        # ML models placeholders
        self.models = {
            'lr': None, # Logistic Regression
            'rf': None, # Random Forest
            'svm': None # SVM
        }
        
        # ResNet classification head for Grad-CAM and fallback
        # ResNet50 deep features are 2048-dim
        self.resnet_head = nn.Linear(2048, len(self.classes))
        self.device = self.extractor.device
        self.resnet_head.to(self.device).eval()
        
        self.load_models()

    def load_models(self):
        """Load trained ML models and ResNet head weights."""
        for name in self.models.keys():
            path = os.path.join(self.model_dir, f'{name}_model.joblib')
            if os.path.exists(path):
                self.models[name] = joblib.load(path)
                print(f"Loaded ML model: {name}")
                
        head_path = os.path.join(self.model_dir, 'resnet_head.pth')
        if os.path.exists(head_path):
            self.resnet_head.load_state_dict(torch.load(head_path, map_location=self.device))
            print("Loaded ResNet classification head")
            
    def predict(self, image, method='rf'):
        """Predict using one of the ML methods or fallback."""
        # Use RF as default if trained
        if method not in self.models:
            method = 'rf'
            
        if self.models[method] is not None:
            features = self.extractor.get_combined_features(image).reshape(1, -1)
            pred_idx = self.models[method].predict(features)[0]
            probs = self.models[method].predict_proba(features)[0]
            confidence = float(probs[pred_idx])
            return self.classes[pred_idx], confidence
        else:
            # Fallback to ResNet head if ML model not trained
            with torch.no_grad():
                deep_feat = self.extractor.extract_deep_features(image)
                deep_feat_t = torch.tensor(deep_feat, dtype=torch.float32).to(self.device).reshape(1, -1)
                logits = self.resnet_head(deep_feat_t)
                probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                pred_idx = np.argmax(probs)
                return self.classes[pred_idx], float(probs[pred_idx])
                
    def get_gradcam_heatmap(self, image):
        """Generate Grad-CAM heatmap using the ResNet50 + simple head."""
        # ResNet50 structure in self.extractor.resnet is Sequential of conv1, bn1, relu, maxpool, layer1...layer4
        # We need the full model for Grad-CAM backward
        
        class FullModel(nn.Module):
            def __init__(self, resnet_feat, head):
                super().__init__()
                self.resnet_feat = resnet_feat
                self.head = head
            def forward(self, x):
                x = self.resnet_feat(x)
                x = torch.flatten(x, 1)
                x = self.head(x)
                return x
        
        full_model = FullModel(self.extractor.resnet, self.resnet_head).to(self.device).eval()
        
        # Target the last convolution of layer4
        # self.extractor.resnet is a Sequential. Index 7 should be layer4
        try:
            target_layer = self.extractor.resnet[0][7][-1].conv3 # If it's the 1st element of the sequential
        except:
             # If resnet was not wrapped in another sequential during list conversion
             # Models.resnet50().children()[:-1] returns:
             # conv1, bn1, relu, maxpool, l1, l2, l3, l4, avgpool
             # index 7 is layer4
             target_layer = self.extractor.resnet[7][-1].conv3
        
        cam = GradCAM(full_model, target_layer)
        img_t = self.extractor.transform(image).unsqueeze(0).to(self.device)
        heatmap = cam.generate_heatmap(img_t)
        return heatmap
