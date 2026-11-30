import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
from feature_extractor import FeatureExtractor

def train_hybrid_models(data_dir, model_save_dir='weights/hybrid'):
    """
    Train ML classifiers and ResNet head using a structured dataset.
    data_dir should have subfolders: 'No Fire', 'Smoke', 'Fire'
    """
    extractor = FeatureExtractor()
    os.makedirs(model_save_dir, exist_ok=True)
    
    classes = ['No Fire', 'Smoke', 'Fire']
    X = []
    y = []
    deep_X = []
    
    print("Extracting features from dataset...")
    for idx, cls in enumerate(classes):
        cls_path = os.path.join(data_dir, cls)
        if not os.path.exists(cls_path):
            print(f"Warning: Folder {cls_path} not found.")
            continue
            
        for img_name in os.listdir(cls_path):
            img_path = os.path.join(cls_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            # Extract features
            deep_feat = extractor.extract_deep_features(img)
            color_feat = extractor.extract_color_features(img)
            texture_feat = extractor.extract_texture_features(img)
            
            combined = np.concatenate([deep_feat, color_feat, texture_feat])
            
            X.append(combined)
            deep_X.append(deep_feat)
            y.append(idx)
            
    if not X:
        print("No data found to train!")
        return

    X = np.array(X)
    deep_X = np.array(deep_X)
    y = np.array(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 1. Train ML models
    models = {
        'lr': LogisticRegression(max_iter=1000),
        'rf': RandomForestClassifier(n_estimators=100),
        'svm': SVC(probability=True)
    }
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        print(f"{name} Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        joblib.dump(model, os.path.join(model_save_dir, f'{name}_model.joblib'))

    # 2. Train ResNet head (Simplified)
    print("Training ResNet classification head...")
    device = extractor.device
    head = nn.Linear(2048, len(classes)).to(device)
    optimizer = optim.Adam(head.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    deep_X_t = torch.tensor(deep_X, dtype=torch.float32).to(device)
    y_t = torch.tensor(y, dtype=torch.long).to(device)
    
    head.train()
    for epoch in range(50):
        optimizer.zero_grad()
        outputs = head(deep_X_t)
        loss = criterion(outputs, y_t)
        loss.backward()
        optimizer.step()
        if (epoch+1) % 10 == 0:
            print(f"Epoch [{epoch+1}/50], Loss: {loss.item():.4f}")
            
    torch.save(head.state_dict(), os.path.join(model_save_dir, 'resnet_head.pth'))
    print("Training complete and models saved.")

if __name__ == "__main__":
    # Example usage:
    # train_hybrid_models('path/to/dataset')
    
    # Generate dummy models for testing if no dataset provided
    print("No dataset provided. Creating dummy ResNet head for demonstration...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_save_dir = os.path.join(base_dir, 'weights', 'hybrid')
    os.makedirs(model_save_dir, exist_ok=True)
    
    head = nn.Linear(2048, 3) # No Fire, Smoke, Fire
    torch.save(head.state_dict(), os.path.join(model_save_dir, 'resnet_head.pth'))
    print(f"Dummy head saved to {model_save_dir}")
