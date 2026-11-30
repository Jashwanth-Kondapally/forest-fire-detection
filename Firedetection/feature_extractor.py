import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from skimage.feature import graycomatrix, graycoprops

class FeatureExtractor:
    def __init__(self):
        # Load pre-trained ResNet50
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # Use newer weights parameter instead of pretrained=True
        self.resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        # Remove the classification head to get deep features (2048-dim)
        modules = list(self.resnet.children())
        self.resnet = nn.Sequential(*modules[:-1])
        self.resnet.to(self.device)
        self.resnet.eval()
        
        # Preprocessing for ResNet
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def extract_deep_features(self, image):
        """Extract features using ResNet50."""
        with torch.no_grad():
            img_t = self.transform(image).unsqueeze(0).to(self.device)
            features = self.resnet(img_t)
            return features.cpu().numpy().flatten()

    def extract_color_features(self, image):
        """Extract HSV and RGB histograms."""
        # RGB Histogram
        chans = cv2.split(image)
        rgb_hist = []
        for chan in chans:
            hist = cv2.calcHist([chan], [0], None, [32], [0, 256])
            rgb_hist.extend(hist.flatten())
        
        # HSV Histogram
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        chans = cv2.split(hsv)
        hsv_hist = []
        for chan in chans:
            hist = cv2.calcHist([chan], [0], None, [32], [0, 256])
            hsv_hist.extend(hist.flatten())
            
        return np.concatenate([rgb_hist, hsv_hist])

    def extract_texture_features(self, image):
        """Extract GLCM texture features."""
        # Resize for performance
        small_gray = cv2.cvtColor(cv2.resize(image, (256, 256)), cv2.COLOR_BGR2GRAY)
        
        # Quantize to 32 levels to reduce GLCM size and speed up
        small_gray = (small_gray // 8).astype(np.uint8)
        
        glcm = graycomatrix(small_gray, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], levels=32, symmetric=True, normed=True)
        
        # Extract properties
        contrast = graycoprops(glcm, 'contrast').mean()
        dissimilarity = graycoprops(glcm, 'dissimilarity').mean()
        homogeneity = graycoprops(glcm, 'homogeneity').mean()
        energy = graycoprops(glcm, 'energy').mean()
        correlation = graycoprops(glcm, 'correlation').mean()
        asm = graycoprops(glcm, 'ASM').mean()
        
        return np.array([contrast, dissimilarity, homogeneity, energy, correlation, asm])

    def get_combined_features(self, image):
        """Combine all features (2048 + 192 + 6 = 2246 dim)."""
        deep = self.extract_deep_features(image)
        color = self.extract_color_features(image)
        texture = self.extract_texture_features(image)
        
        return np.concatenate([deep, color, texture])
