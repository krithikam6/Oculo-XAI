import torch
import torch.nn.functional as F
import numpy as np
import cv2
from src.data_loader import transform


class OculoPipeline:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()

    def get_heatmap(self, img_tensor, meta_tensor, target_layer):
        activations = []
        gradients = []

        def forward_hook(module, input, output):
            activations.append(output)

        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0])

        f_handle = target_layer.register_forward_hook(forward_hook)
        b_handle = target_layer.register_full_backward_hook(backward_hook)

        self.model.zero_grad()

        output = self.model(img_tensor, meta_tensor)
        score = output.squeeze()

        score.backward()

        f_handle.remove()
        b_handle.remove()

        if len(activations) == 0 or len(gradients) == 0:
            return np.zeros((224, 224), dtype=np.float32)

        acts = activations[0].detach()
        grads = gradients[0].detach()

        weights = torch.mean(grads, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * acts, dim=1).squeeze()

        cam = F.relu(cam)
        cam = cam.detach().cpu().numpy()

        cam = cv2.resize(cam, (224, 224))
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.astype(np.float32)

    def overlay_heatmap(self, image, heatmap, alpha=0.38):
        img_np = np.array(image.convert("RGB").resize((224, 224)))
        heat_uint8 = np.uint8(255 * heatmap)
        heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)
        heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(img_np, 1 - alpha, heat_color, alpha, 0)
        return overlay

    def predict(self, image, age, sex_val):
        img_tensor = transform(image).unsqueeze(0).to(self.device)
        meta_tensor = torch.tensor([[age / 100.0, sex_val]], dtype=torch.float32).to(self.device)

        self.model.zero_grad()
        output = self.model(img_tensor, meta_tensor)
        prob = torch.sigmoid(output).item()

        target_layer = self.model.resnet.layer4[-1]
        raw_heatmap = self.get_heatmap(img_tensor, meta_tensor, target_layer)

        return prob, raw_heatmap