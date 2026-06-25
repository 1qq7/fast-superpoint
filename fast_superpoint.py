import torch
from torch import nn
import torch.nn.functional as F
from types import SimpleNamespace

import cv2
import numpy as np


class SuperPoint(torch.nn.Module):
    """SuperPoint Convolutional Detector and Descriptor

    SuperPoint: Self-Supervised Interest Point Detection and
    Description. Daniel DeTone, Tomasz Malisiewicz, and Andrew
    Rabinovich. In CVPRW, 2019. https://arxiv.org/abs/1712.07629

    """

    def __init__(self):
        super().__init__()
        self.conf = SimpleNamespace(**{
            "descriptor_dim": 256,
            "nms_radius": 4,
            "max_num_keypoints": None,
            "detection_threshold": 0.0005,
            "remove_borders": 4,
        })

        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        c1, c2, c3, c4, c5 = 64, 64, 128, 128, 256

        self.conv1a = nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1)
        self.conv1b = nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1)
        self.conv2a = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.conv2b = nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)
        self.conv3a = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.conv3b = nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1)
        self.conv4a = nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
        self.conv4b = nn.Conv2d(c4, c4, kernel_size=3, stride=1, padding=1)

        self.convPa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convPb = nn.Conv2d(c5, 65, kernel_size=1, stride=1, padding=0)

        self.convDa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convDb = nn.Conv2d(
            c5, self.conf.descriptor_dim, kernel_size=1, stride=1, padding=0
        )

        self.nms = nn.MaxPool2d(kernel_size=self.conf.nms_radius * 2 + 1,
                                stride=1, padding=self.conf.nms_radius)
        if self.conf.max_num_keypoints is not None and self.conf.max_num_keypoints <= 0:
            raise ValueError("max_num_keypoints must be positive or None")

    def forward(self, image):
        """Compute keypoints scores, descriptors for image"""

        # Shared Encoder
        x = self.relu(self.conv1a(image))
        x = self.relu(self.conv1b(x))
        x = self.pool(x)
        x = self.relu(self.conv2a(x))
        x = self.relu(self.conv2b(x))
        x = self.pool(x)
        x = self.relu(self.conv3a(x))
        x = self.relu(self.conv3b(x))
        x = self.pool(x)
        x = self.relu(self.conv4a(x))
        x = self.relu(self.conv4b(x))

        # Compute the dense keypoint scores
        cPa = self.relu(self.convPa(x))
        scores = self.convPb(cPa).squeeze(0).permute(1, 2, 0)
        scores = torch.nn.functional.softmax(scores, 2)[:, :, :-1]
        h, w, _ = scores.shape
        scores = scores.reshape(h, w, 8, 8)
        scores = scores.permute(0, 2, 1, 3).reshape(1, 1, h * 8, w * 8)

        scores_nms = self.nms(scores)
        scores = scores * (scores == scores_nms)

        # Compute the dense descriptors
        cDa = self.relu(self.convDa(x))
        descriptors = self.convDb(cDa)
        # descriptors = torch.nn.functional.normalize(descriptors, p=2, dim=1)

        return scores, descriptors


class SuperPointExtractor:
    def __init__(self, weights_path='', max_keypoints=500, score_threshold=0.1, target_size=224, device='cuda'):
        self.target_size = target_size
        self.max_keypoints = max_keypoints
        self.score_threshold = score_threshold
        self.device = torch.device(device)
        self.model = SuperPoint().to(self.device)
        state_dict = torch.load(
            weights_path, weights_only=True, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def extract(self, img):
        input_image, scale = self.superpoint_preprocess(img, self.target_size)
        with torch.no_grad():
            scores, descriptors = self.model.forward(input_image.to(self.device))
        keypoints, scores, descriptors = self.superpoint_postprocess(
            scores, descriptors, self.max_keypoints, self.score_threshold)
        keypoints = keypoints / scale + 0.5
        keypoints = keypoints.cpu().numpy().astype(np.int32)
        scores = scores.cpu().numpy()
        descriptors = descriptors.cpu().numpy()
        return keypoints, scores, descriptors

    @staticmethod
    def superpoint_preprocess(input_data, target_size):
        """
        Preprocess the image.
        :param input_data: Image path (str) or a numpy array.
        :return: (torch.Tensor, float) Preprocessed image and scaling factor.
        """
        # Load the image
        if isinstance(input_data, str):
            image = cv2.imread(input_data, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Failed to read image: {input_data}")
        elif isinstance(input_data, np.ndarray):
            image = input_data
        else:
            raise TypeError(
                "Input must be a file path (str) or a numpy array (np.ndarray).")

        # Convert to grayscale
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Get the original dimensions
        original_height, original_width = gray_image.shape[:2]

        # Compute the scaling factor
        scale = target_size / max(original_height, original_width)

        # Resize the image
        new_width = int(original_width * scale)
        new_height = int(original_height * scale)
        resized_image = cv2.resize(
            gray_image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

        # Convert to a torch Tensor (NCHW format)
        tensor_image = torch.from_numpy(
            resized_image).float().unsqueeze(0).unsqueeze(0) / 255.0

        return tensor_image, scale

    @staticmethod
    def superpoint_postprocess(scores, descriptors, max_keypoints=500, score_threshold=0.1, remove_borders=4):
        """
        SuperPoint post-processing function
        Inputs:
        - scores: (1, 1, H, W), score map after NMS
        - descriptors: (1, 256, H/8, W/8), descriptors output by the network
        - max_keypoints: Maximum number of keypoints to output
        - score_threshold: Threshold for keypoint scores
        - remove_borders: number of borders to remove

        Outputs:
        - keypoints: (N, 2), keypoint coordinates in the format (x, y)
        - keypoint_scores: (N,), scores of the keypoints
        - sampled_descriptors: (N, 256), L2-normalized descriptors
        """
        # Step 1: Initial filtering - extract points with scores above the threshold
        H, W = scores.shape[2], scores.shape[3]
        scores[:, :, :remove_borders] = 0
        scores[:, :, :, :remove_borders] = 0
        scores[:, :, -remove_borders:] = 0
        scores[:, :, :, -remove_borders:] = 0
        scores_flat = scores.view(-1)  # Flatten the score map
        indices = torch.nonzero(scores_flat > score_threshold).squeeze(
            1)  # Get indices of points above the threshold
        if indices.numel() == 0:  # If no points meet the threshold, return empty tensors
            return torch.empty(0, 2), torch.empty(0), torch.empty(256, 0)

        # Step 2: Extract coordinates and scores based on indices
        keypoint_scores = scores_flat[indices]  # Get corresponding scores
        y_coords, x_coords = torch.div(
            indices, W, rounding_mode='floor'), indices % W
        keypoints = torch.stack([x_coords, y_coords], dim=-1)  # (N, 2)

        # Step 3: Sort by scores in descending order and limit to max_keypoints
        top_k = torch.topk(keypoint_scores, min(max_keypoints, keypoints.size(0)))
        keypoint_scores = top_k.values
        keypoints = keypoints[top_k.indices]

        # Step 4: Normalize keypoint coordinates to the range [0, 1]
        keypoints_norm = keypoints / \
            torch.tensor([W, H], device=keypoints.device, dtype=torch.float)

        # Step 5: Map keypoint coordinates to the range [-1, 1]
        keypoints_grid = 2.0 * keypoints_norm - 1.0  # (N, 2)

        # Step 6: Use grid_sample to obtain descriptors
        # grid_sample requires the grid to be in the shape (1, N, 1, 2)
        grid = keypoints_grid.view(1, -1, 1, 2)  # (1, N, 1, 2)
        sampled_descriptors = F.grid_sample(
            descriptors, grid, align_corners=True)  # (1, 256, N, 1)
        sampled_descriptors = sampled_descriptors.squeeze(
            3).squeeze(0)  # (256, N)

        # Step 7: Perform L2 normalization on the descriptors
        sampled_descriptors = F.normalize(
            sampled_descriptors, p=2, dim=0)  # Normalize each column

        return keypoints, keypoint_scores, sampled_descriptors.T


if __name__ == '__main__':
    torch_model = SuperPoint()
    torch_input = torch.randn(1, 1, 224, 224)
    onnx_program = torch.onnx.export(torch_model, torch_input, "superpoint.onnx", opset_version=11)

