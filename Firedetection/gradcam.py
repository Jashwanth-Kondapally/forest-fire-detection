import torch
import torch.nn as nn
import cv2
import numpy as np

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        # Using register_full_backward_hook for compatibility
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_tensor, class_idx=None):
        """Generate a heatmap for a given input tensor and class index."""
        self.model.eval()
        # Forward pass
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
            
        # Backward pass
        self.model.zero_grad()
        output[0, class_idx].backward()
        
        # Pool the gradients across the channels
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        
        # Weight the channels by corresponding gradients
        # We need a clone because we modify it in-place
        weighted_activations = self.activations.clone()
        for i in range(weighted_activations.shape[1]):
            weighted_activations[:, i, :, :] *= pooled_gradients[i]
            
        # Average the channels of the activations
        heatmap = torch.mean(weighted_activations, dim=1).squeeze()
        
        # ReLU on heatmap
        heatmap = np.maximum(heatmap.detach().cpu().numpy(), 0)
        
        # Normalize the heatmap
        max_val = np.max(heatmap)
        if max_val > 0:
            heatmap /= max_val
        
        return heatmap

def overlay_heatmap(image, heatmap):
    """Overlay the heatmap on the original image."""
    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    
    # Superimpose the heatmap on the original image
    result = cv2.addWeighted(image, 0.6, heatmap_color, 0.4, 0)
    return result
