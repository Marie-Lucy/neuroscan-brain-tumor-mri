import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt


def generar_gradcam(model, tensor, img_original, class_idx, alpha=0.45, colormap="turbo"):
    """Genera un mapa de calor Grad-CAM sobre la imagen original."""
    activaciones = {}
    gradientes = {}

    def forward_hook(module, inp, out):
        activaciones["valor"] = out
        out.register_hook(lambda grad: gradientes.__setitem__("valor", grad))

    capa_objetivo = model.features[-1]
    handle = capa_objetivo.register_forward_hook(forward_hook)

    try:
        model.eval()
        model.zero_grad()
        logits = model(tensor)
        score = logits[0, class_idx]
        score.backward()
    finally:
        handle.remove()

    grads = gradientes["valor"].detach()
    acts = activaciones["valor"].detach()

    pesos = grads.mean(dim=(2, 3), keepdim=True)
    cam = (pesos * acts).sum(dim=1, keepdim=True)
    cam = F.relu(cam)

    cam_max = cam.max()
    if cam_max > 0:
        cam = cam / cam_max

    orig_w, orig_h = img_original.size
    cam_resized = F.interpolate(
        cam, size=(orig_h, orig_w), mode="bilinear", align_corners=False
    )
    cam_np = cam_resized[0, 0].cpu().numpy()

    cmap = plt.get_cmap(colormap)
    mapa_color = (cmap(cam_np)[:, :, :3] * 255).astype(np.uint8)
    img_np = np.array(img_original.convert("RGB"), dtype=np.float32)

    superpuesta = (1 - alpha) * img_np + alpha * mapa_color.astype(np.float32)
    superpuesta = np.clip(superpuesta, 0, 255).astype(np.uint8)

    return Image.fromarray(superpuesta)