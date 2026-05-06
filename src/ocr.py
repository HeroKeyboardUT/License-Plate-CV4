import cv2
import torch
from PIL import Image
from torchvision import transforms
from src.utils import format_plate

class LicensePlateOCR:
    def __init__(self):
        print("Loading PARSeq model from PyTorch Hub...")
                                                 
        self.parseq = torch.hub.load('baudm/parseq', 'parseq', pretrained=True).eval()
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.parseq.to(self.device)
        
        self.img_transform = transforms.Compose([
            transforms.Resize((32, 128), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(0.5, 0.5)
        ])

    def read_text(self, plate_img):
                   
        if plate_img.size == 0:
            return "", 0.0

        h, w = plate_img.shape[:2]
        ratio = w / h
        
        if ratio < 2.8:
                                                              
            mid = h // 2
            row1_img = plate_img[0:int(h*0.6), :]
            row2_img = plate_img[int(h*0.4):, :]
            
            text1, conf1 = self._predict(row1_img)
            text2, conf2 = self._predict(row2_img)
            
            combined_text = f"{text1}-{text2}".strip("-")
            avg_conf = (conf1 + conf2) / 2 if text1 and text2 else max(conf1, conf2)
            
            return format_plate(combined_text), avg_conf
        else:
                         
            text, conf = self._predict(plate_img)
            return format_plate(text), conf

    def _predict(self, img):
                                                                         
        if img.size == 0:
            return "", 0.0
            
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        padding = 2
        rgb_img = cv2.copyMakeBorder(rgb_img, padding, padding, padding, padding, cv2.BORDER_REPLICATE)
        
        pil_img = Image.fromarray(rgb_img)
        img_tensor = self.img_transform(pil_img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            preds = self.parseq(img_tensor)
            
        preds_prob = preds.softmax(-1)
        text_list, conf_list = self.parseq.tokenizer.decode(preds_prob)
        
        if not text_list or not isinstance(text_list, list):
            return "", 0.0
            
        text = text_list[0]
        score = float(conf_list[0].mean().item()) if conf_list[0].numel() > 0 else 0.95
        
        text = text.replace(" ", "").upper()
        
        return text, score

