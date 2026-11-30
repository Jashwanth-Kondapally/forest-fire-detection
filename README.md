A hybrid forest fire and smoke detection system that integrates object detection, deep learning, and traditional machine learning to deliver accurate, real-time monitoring under varying environmental conditions.

Key Features & Architecture:

Multi-Stage Detection & Classification: Processes image and video streams using YOLO for spatial localization of fire and smoke regions, paired with ResNet for high-level feature extraction.

SLRC Hybrid Framework: Combines Support Vector Machine (SVM), Logistic Regression (LR), and Random Forest (RF) classifiers to boost prediction robustness and minimize false positives.

Explainable AI (XAI): Integrates Grad-CAM to generate visual heatmaps, highlighting the exact image regions driving model decisions for greater transparency.

Real-Time Alerting: Includes an automated notification mechanism to immediately alert users upon fire detection.
