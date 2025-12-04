import gradio as gr
from PIL import Image
import torch
import cv2
import numpy as np
import os
import requests
import warnings
warnings.filterwarnings("ignore")

# SRPGAN imports (assuming RealESRGAN is installed)
from RealESRGAN import RealESRGAN

# SwinIR imports (assuming network_swinir.py is in models folder)
from models.network_swinir import SwinIR as net

# SRPGAN Setup
def setup_srpgan():
    model_name = 'RealESRGAN_x4.pth'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = RealESRGAN(device, scale=4)
    model_path = f'weights/{model_name}'
    # if not os.path.exists(model_path):
    #     os.makedirs('weights', exist_ok=True)
    #     url = f'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/{model_name}'
    #     r = requests.get(url, allow_redirects=True)
    #     open(model_path, 'wb').write(r.content)
    model.load_weights(model_path)
    return model, device

# SwinIR Setup
def setup_swinir():
    def define_model():
        model = net(upscale=4, in_chans=3, img_size=64, window_size=8,
                   img_range=1., depths=[6, 6, 6, 6, 6, 6], embed_dim=180, num_heads=[6, 6, 6, 6, 6, 6],
                   mlp_ratio=2, upsampler='nearest+conv', resi_connection='1conv')
        param_key_g = 'params_ema'
        model_path = 'experiments/pretrained_models/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth'
        if not os.path.exists(model_path):
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            url = 'https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth'
            r = requests.get(url, allow_redirects=True)
            open(model_path, 'wb').write(r.content)
        pretrained_model = torch.load(model_path)
        model.load_state_dict(pretrained_model[param_key_g] if param_key_g in pretrained_model.keys() else pretrained_model, strict=True)
        return model
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = define_model()
    model.eval()
    model = model.to(device)
    return model, device

# Processing functions
def process_srpgan(image, model, device):
    sr_image = model.predict(image)
    return sr_image

def process_swinir(image, model, device):
    window_size = 8
    img_lq = np.array(image.convert('RGB'))
    img_lq = img_lq.astype(np.float32) / 255.
    img_lq = np.transpose(img_lq[:, :, [2, 1, 0]], (2, 0, 1))  # HCW-BGR to CHW-RGB
    img_lq = torch.from_numpy(img_lq).float().unsqueeze(0).to(device)
    
    with torch.no_grad():
        _, _, h_old, w_old = img_lq.size()
        h_pad = (h_old // window_size + 1) * window_size - h_old
        w_pad = (w_old // window_size + 1) * window_size - w_old
        img_lq = torch.cat([img_lq, torch.flip(img_lq, [2])], 2)[:, :, :h_old + h_pad, :]
        img_lq = torch.cat([img_lq, torch.flip(img_lq, [3])], 3)[:, :, :, :w_old + w_pad]
        output = model(img_lq)
        output = output[..., :h_old * 4, :w_old * 4]
    
    output = output.data.squeeze().float().cpu().clamp_(0, 1).numpy()
    output = np.transpose(output[[2, 1, 0], :, :], (1, 2, 0))
    output = (output * 255.0).round().astype(np.uint8)
    return Image.fromarray(output)

def process_bilinear(image):
    img_cv = np.array(image.convert('RGB'))
    h, w = img_cv.shape[:2]
    upscaled = cv2.resize(img_cv, (w*4, h*4), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(upscaled)

def process_bicubic(image):
    img_cv = np.array(image.convert('RGB'))
    h, w = img_cv.shape[:2]
    upscaled = cv2.resize(img_cv, (w*4, h*4), interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(upscaled)

# Main processing function
def process_image(input_image):
    # Setup models
    srpgan_model, srpgan_device = setup_srpgan()
    swinir_model, swinir_device = setup_swinir()
    
    # Process with all methods
    srpgan_result = process_srpgan(input_image, srpgan_model, srpgan_device)
    swinir_result = process_swinir(input_image, swinir_model, swinir_device)
    bilinear_result = process_bilinear(input_image)
    bicubic_result = process_bicubic(input_image)
    
    return [
        (srpgan_result, "SRPGAN"),
        (swinir_result, "SwinIR"),
        (bilinear_result, "Bilinear Interpolation"),
        (bicubic_result, "Bicubic Interpolation")
    ]

# Gradio interface
with gr.Blocks(title="Image Super-Resolution Comparison") as demo:
    gr.Markdown("# Image Super-Resolution Comparison")
    gr.Markdown("Upload an image to see it enhanced with different methods (4x upscaling)")
    
    with gr.Row():
        input_image = gr.Image(type="pil", label="Input Image")
    
    with gr.Row():
        gallery = gr.Gallery(label="Results", show_label=True, elem_id="gallery", columns=4, height="auto")
    
    submit_btn = gr.Button("Process Image")
    
    submit_btn.click(
        fn=process_image,
        inputs=input_image,
        outputs=gallery
    )

demo.launch()