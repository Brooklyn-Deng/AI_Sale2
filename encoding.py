import os
import pickle
import cv2
import torch
import numpy as np
from torchvision import transforms
from nets.facenet import Facenet
from torch import nn

class Face_Encoding:
    def __init__(self, encoding=0):
        self.input_shape = [160, 160, 3]
        self.facenet_backbone = "mobilenet"
        self.cuda = torch.cuda.is_available()
        self.facenet_model_path = "model_data/facenet_mobilenet.pth"
        # self.path = r"face_database\faces"
        self.generate()

    def generate(self):
        # 载入模型与权值
        self.facenet = Facenet(backbone=self.facenet_backbone, mode="predict").eval()
        device = torch.device('cuda' if self.cuda else 'cpu')

        state_dict = torch.load(self.facenet_model_path, map_location=device)
        self.facenet.load_state_dict(state_dict, strict=False)
        # 加速训练
        if self.cuda:
            self.facenet = nn.DataParallel(self.facenet)
            self.facenet = self.facenet.cuda()
        print('模型加载完成！')
    def img_generate(self, image, size):
        """
        Resize and pad the input image to the target size.

        Args:
            image: Input image (NumPy array, shape: [height, width, 3])
            size: Target size (width, height)

        Returns:
            new_image: Processed image (NumPy array, shape: [size[1], size[0], 3])
        """
        # 检查输入图像是否有效
        if image is None or image.size == 0:
            print("错误：输入图像为空")
            return None

        ih, iw, _ = image.shape if len(image.shape) == 3 else (0, 0, 0)
        if ih == 0 or iw == 0:
            print(f"错误：输入图像尺寸无效，shape={image.shape}")
            return None

        w, h = size
        # 计算缩放到目标尺寸的比例
        scale = min(w / iw, h / ih)
        nw = int(iw * scale)
        nh = int(ih * scale)

        # 调整图像大小
        try:
            image = cv2.resize(image, (nw, nh))
            # 创建目标尺寸的空白图像，填充为 128
            new_image = np.ones([size[1], size[0], 3], dtype=np.float32) * 128
            # 将调整后的图像放置到中心
            new_image[(h - nh) // 2:nh + (h - nh) // 2, (w - nw) // 2:nw + (w - nw) // 2] = image
            return new_image
        except Exception as e:
            print(f"图像处理失败：{str(e)}")
            return None

    def encode_reface(self, img):
        """
        Encode a face image to a feature vector.

        Args:
            img: Input face image (NumPy array)

        Returns:
            face_encoding: Feature vector (NumPy array) or None if encoding fails
        """
        with torch.no_grad():
            crop_img = self.img_generate(img, (self.input_shape[0], self.input_shape[1]))
            if crop_img is None:
                print("人脸编码失败：图像预处理失败")
                return None

            crop_img = torch.from_numpy(
                np.expand_dims(np.transpose(np.array(crop_img, np.float32) / 255, (2, 0, 1)), 0))
            if self.cuda:
                crop_img = crop_img.cuda()
            try:
                face_encoding = self.facenet(crop_img)[0].cpu().numpy()
                return face_encoding
            except Exception as e:
                print(f"人脸编码失败：{str(e)}")
                return None