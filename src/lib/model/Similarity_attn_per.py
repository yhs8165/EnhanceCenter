import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18
import matplotlib.pyplot as plt
import numpy as np
import math
import scipy

class ChannelAttention(nn.Module):
    def __init__(self, chan, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(chan, chan // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(chan // reduction, chan, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_out = self.avg_pool(x).view(b, c)
        max_out = self.max_pool(x).view(b, c)
        y = self.fc(avg_out + max_out).view(b, c, 1, 1)
        return x * y.expand_as(x)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        x = self.conv1(avg_out)
        return self.sigmoid(x)

class TemporalAttention(nn.Module):
    def __init__(self, chan, key_dim, value_dim, heads):
        super(TemporalAttention, self).__init__()
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.heads = heads
        self.to_q = nn.Linear(chan, key_dim * heads, bias=False)
        self.to_k = nn.Linear(224 * 80, key_dim * heads, bias=False)
        self.to_v = nn.Linear(224 * 80, value_dim * heads, bias=False)
        self.to_out = nn.Linear(value_dim * heads, chan, bias=False)

    def forward(self, cur, prev):
        b, c = cur.size(0), cur.size(1)
        h, w = prev.size(0), prev.size(1)
        prev = prev.view(1, h * w)
        
        q = self.to_q(cur).view(b, self.heads, -1)
        k = self.to_k(prev).view(1, self.heads, -1)
        v = self.to_v(prev).view(1, self.heads, -1)

        attn = torch.einsum('bhd,bhd->bh', q, k.softmax(dim=-1))
        out = torch.einsum('bh,bhd->bhd', attn, v)
        out = out.reshape(b, -1)
        out = self.to_out(out)
        return out

class TransformerSimilarityModel(nn.Module):
    def __init__(self, opt, pretrained=True, channel_reduction=64, kernel_size=3, d_model=512, nhead=4, num_layers=1, dropout=0.1):
        super(TransformerSimilarityModel, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.feature_extractor = resnet18(pretrained=pretrained).to(self.device)
        self.feature_extractor = nn.Sequential(*list(self.feature_extractor.children())[:-2]).to(self.device)
        self.opt = opt
        self.channel_attention_scale = nn.Parameter(torch.tensor([1.0]))
        self.spatial_attention_scale = nn.Parameter(torch.tensor([1.0]))
        self.self_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout).to(self.device)
        self.channel_attention = ChannelAttention(d_model, reduction=channel_reduction).to(self.device)
        self.spatial_attention = SpatialAttention(kernel_size=kernel_size).to(self.device)
        self.temporal_attention = TemporalAttention(d_model, key_dim=64, value_dim=64, heads=nhead).to(self.device)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=1024, dropout=dropout).to(self.device)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers).to(self.device)

        self.dropout = nn.Dropout(dropout).to(self.device)
        self.norm = nn.LayerNorm(d_model).to(self.device)
        
        self.feature_transform = nn.Linear(10752, d_model).to(self.device)
        self._init_weights()

    def forward(self, image, pre_img, anns_cur, pre_anns_cur, track_ids=None, pre_track_ids=None):
        if self.opt.test:
            self.eval()
            with torch.no_grad():
                features = self.test_process_image(image, pre_img, anns_cur, pre_anns_cur)
        else:
            features = self.process_image(image, pre_img, anns_cur, pre_anns_cur, track_ids, pre_track_ids)
        return features

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.MultiheadAttention):
                nn.init.xavier_uniform_(m.in_proj_weight)
                if m.in_proj_bias is not None:
                    nn.init.constant_(m.in_proj_bias, 0)
    
    def load_pretrained_weights(self, pretrained_weights):
        model_dict = self.state_dict()
        pretrained_dict = {}
        for k,v in pretrained_weights.items():
            if k in model_dict and v.size() == model_dict[k].size():
                pretrained_dict[k] = v
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)

    def process_image(self, cur_img, pre_img, cur_anns, pre_anns, track_ids, pre_track_ids):
        all_cur_features, all_pre_features = [], []
        for b in range(len(cur_img)):
            cur_track_ids = track_ids[b]
            cur_pre_track_ids = pre_track_ids[b]

            track_id_map = {track_id.item(): idx for idx, track_id in enumerate(cur_track_ids) if track_id.item() > 0}
            pre_track_id_map = {track_id.item(): idx for idx, track_id in enumerate(cur_pre_track_ids) if track_id.item() > 0}
            cur_rois, cur_roi_hms, cur_valid_indices = self.extract_roi_and_transform_ct(cur_img[b], cur_anns[b])
            pre_rois, pre_roi_hms, pre_valid_indices = self.extract_roi_and_transform_ct(pre_img[b], pre_anns[b])

            matched_pre_rois, matched_pre_roi_hms, matched_cur_rois, matched_cur_roi_hms = [], [], [], []

            for track_id, cur_idx in track_id_map.items():
                if track_id in pre_track_id_map:
                    pre_idx = pre_track_id_map[track_id]

                    if cur_idx < cur_rois.size(0) and pre_idx < pre_rois.size(0):
                        matched_pre_rois.append(pre_rois[pre_idx])
                        matched_pre_roi_hms.append(pre_roi_hms[pre_idx])
                        matched_cur_rois.append(cur_rois[cur_idx])
                        matched_cur_roi_hms.append(cur_roi_hms[cur_idx])
            if len(matched_pre_rois) > 0:
                matched_pre_rois = torch.stack(matched_pre_rois)
                matched_pre_roi_hms = torch.stack(matched_pre_roi_hms)
                matched_cur_rois = torch.stack(matched_cur_rois)
                matched_cur_roi_hms = torch.stack(matched_cur_roi_hms)
            else:
                matched_pre_rois = torch.empty(0, 3, 224, 80, device=self.device)
                matched_pre_roi_hms = torch.empty(0, 1, 224, 80, device=self.device)
                matched_cur_rois = torch.empty(0, 3, 224, 80, device=self.device)
                matched_cur_roi_hms = torch.empty(0, 1, 224, 80, device=self.device)
            pre_features = self.extract_features(matched_pre_rois, matched_pre_roi_hms)
            
            cur_features = self.extract_features(matched_cur_rois, matched_cur_roi_hms)
            all_pre_features.append(pre_features)
            all_cur_features.append(cur_features)

        return {
            'cur_features': all_cur_features,
            'pre_features': all_pre_features
        }

    def test_process_image(self, cur_img, pre_img, cur_anns, pre_anns):
        all_cur_features, all_pre_features = [], []
        cur_rois, cur_roi_hms = self.test_transform_ct(cur_img, cur_anns)
        pre_rois, pre_roi_hms = self.test_transform_ct(pre_img, pre_anns)
        cur_features = self.test_extract_features(cur_rois, cur_roi_hms)
        pre_features = self.test_extract_features(pre_rois, pre_roi_hms)
        all_pre_features.append(pre_features)
        all_cur_features.append(cur_features)
        
        return {
            'cur_features': all_cur_features,
            'pre_features': all_pre_features
        }

    def test_transform_ct(self, img, anns, valid_indices=None):
        target_width = 80
        target_height = 224
        rois = []
        roi_hms = []
        img = np.transpose(img, (2, 0, 1))
        img_height, img_width = img.shape[1], img.shape[2]
        
        hm = np.zeros((1, img_height, img_width), dtype=np.float32)
        for j in range(len(anns)):
            box = anns[j]
            bbox = box[0], box[1], box[2], box[3]
            h, w = bbox[3] - bbox[1], bbox[2] - bbox[0]
            if h > 0 and w > 0:
                radius = gaussian_radius((math.ceil(h), math.ceil(w)))
                radius = max(0, int(radius))

                ct = np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])
                x1 = int(box[0])
                x2 = int(box[2])
                y1 = int(box[1])
                y2 = int(box[3])

                if x1 < x2 and y1 < y2:
                    ct_int = np.round(ct).astype(np.int32)
                    roi = img[:, y1:y2, x1:x2]  # 차원 순서 수정
                    roi = np.transpose(roi, (1, 2, 0))
                    if roi.shape[0] > 0 and roi.shape[1] > 0:
                        scale = (target_height / roi.shape[0], target_width / roi.shape[1], 1)
                        roi = scipy.ndimage.zoom(roi, scale, order=1)  # H, W, C
                    else:
                        roi = np.zeros((target_height, target_width, 3), dtype=roi.dtype)
                    import matplotlib.pyplot as plt

                    roi_hm = draw_umich_gaussian_np(hm[:, y1:y2, x1:x2], ct_int - np.array([x1, y1]), radius)

                    if roi_hm.shape[1] > 0 and roi_hm.shape[2] > 0:
                        scale_hm = (target_height / roi_hm.shape[1], target_width / roi_hm.shape[2])
                        roi_hm_2d = roi_hm[0]  # 첫 번째 차원 제거
                        roi_hm_2d = scipy.ndimage.zoom(roi_hm_2d, scale_hm, order=1)  # order=1은 bilinear interpolation을 의미합니다.
                        roi_hm = roi_hm_2d[np.newaxis, ...]  # 첫 번째 차원 추가
                    else:
                        roi_hm = np.zeros((1, target_height, target_width), dtype=roi_hm.dtype)
                    rois.append((roi, bbox))
                    roi_hms.append(roi_hm)

        if len(rois) > 0:
            rois = np.stack([r[0] for r in rois])
            roi_hms = np.stack(roi_hms)
        else:
            rois = np.empty((0, 3, target_height, target_width))
            roi_hms = np.empty((0, 1, target_height, target_width))

        return rois, roi_hms
    

    def apply_spatial_attention(self, feature):
        spatial_att = torch.sigmoid(self.spatial_attention(feature.view(feature.size(0), 1, 1, -1)))
        scale = self.spatial_attention_scale.to(feature.device)  # Move scale tensor to the same device as feature
        return feature + scale * spatial_att.view(feature.size(0), -1)

    def apply_temporal_attention(self, feature, valid_roi_hm):
        temporal_feature = self.temporal_attention(feature, valid_roi_hm)
        return feature + temporal_feature

    def apply_channel_attention(self, feature):
        ch_att = torch.sigmoid(self.channel_attention(feature.view(feature.size(0), -1, 1, 1)))
        scale = self.channel_attention_scale.to(feature.device)  # Move scale tensor to the same device as feature
        return feature + scale * ch_att.view(feature.size(0), -1)

    def extract_features(self, rois, roi_hms):
        roi_features = []
        for idx in range(rois.size(0)):
            
            roi = rois[idx]
            roi_hm = roi_hms[idx]

            feature = self.feature_extractor(roi.unsqueeze(0).float())
            feature = feature.view(feature.size(0), -1)
            feature = self.feature_transform(feature)
            feature = self.apply_channel_attention(feature)
            valid_roi_hm = roi_hm.squeeze()
            feature = self.apply_temporal_attention(feature, valid_roi_hm)
            feature = self.apply_spatial_attention(feature)
            feature = self.norm(feature)
            roi_features.append(feature)

        if roi_features:
            roi_features = torch.cat(roi_features, dim=0)
            roi_features = roi_features.view(roi_features.size(0), -1)
        else:
            roi_features = torch.zeros(1, self.feature_transform.out_features, device=self.device)

        adjusted_features = self.transformer_encoder(roi_features.unsqueeze(0))
        adjusted_features, _ = self.self_attention(adjusted_features, adjusted_features, adjusted_features)
        adjusted_features = self.dropout(adjusted_features)
        adjusted_features = self.norm(adjusted_features)
        return adjusted_features.squeeze()


    def test_extract_features(self, rois, roi_hms):
        roi_features = []
        for idx in range(rois.shape[0]):
            roi = rois[idx]
            roi_hm = roi_hms[idx]
            roi_tensor = torch.from_numpy(roi).float().to(self.device)  # NumPy 배열을 PyTorch 텐서로 변환
            roi_tensor = roi_tensor.permute(2, 0, 1).unsqueeze(0)  # (H, W, C) -> (C, H, W) 및 배치 차원 추가
            roi_hm_tensor = torch.from_numpy(roi_hm).float().to(self.device)  # NumPy 배열을 PyTorch 텐서로 변환

            feature = self.feature_extractor(roi_tensor)
            feature = feature.view(feature.size(0), -1)
            feature = self.feature_transform(feature)
            feature = self.apply_channel_attention(feature)
            valid_roi_hm = roi_hm_tensor.squeeze()
            feature = self.apply_temporal_attention(feature, valid_roi_hm)
            feature = self.apply_spatial_attention(feature)
            feature = self.norm(feature)
            roi_features.append(feature)
        if roi_features:
            roi_features = torch.cat(roi_features, dim=0)
            roi_features = roi_features.view(roi_features.size(0), -1)
        else:
            roi_features = torch.zeros(1, self.feature_transform.out_features, device=self.device)
        adjusted_features = self.transformer_encoder(roi_features.unsqueeze(0))
        adjusted_features, _ = self.self_attention(adjusted_features, adjusted_features, adjusted_features)
        adjusted_features = self.dropout(adjusted_features)
        adjusted_features = self.norm(adjusted_features)
        return adjusted_features.squeeze()
    
    def extract_roi_and_transform_ct(self, img, anns, valid_indices=None):
        target_height = 224
        target_width = 80

        rois = []
        roi_hms = []
        valid_indices_list = []

        img_height, img_width = img.shape[1], img.shape[2]
        hm = torch.zeros((1, img_height, img_width), dtype=torch.float32, device=anns.device)

        if valid_indices is not None:
            indices_to_process = [j for j in range(anns.size(0)) if j in valid_indices]
        else:
            indices_to_process = range(anns.size(0))

        for j in indices_to_process:
            box = anns[j, :]
            bbox = box[0], box[1], box[0] + box[2], box[1] + box[3]

            h, w = bbox[3] - bbox[1], bbox[2] - bbox[0]

            if h > 0 and w > 0:
                radius = gaussian_radius((math.ceil(h), math.ceil(w)))
                radius = max(0, int(radius))

                ct = torch.tensor([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2], device=anns.device)
                ctx, cty = round(ct[0].item()), round(ct[1].item())

                x1 = max(0, int(ctx - target_width // 2))
                x2 = min(img_width, int(ctx + target_width // 2))
                y1 = max(0, int(cty - target_height // 2))
                y2 = min(img_height, int(cty + target_height // 2))

                if x1 < x2 and y1 < y2:
                    ct_int = ct.to(torch.int32)

                    roi = img[:, y1:y2, x1:x2]
                    roi_hm = draw_umich_gaussian(hm[0, y1:y2, x1:x2], ct_int - torch.tensor([x1, y1], device=anns.device), radius)
                    if roi.size(1) != target_height or roi.size(2) != target_width:
                        roi = F.interpolate(roi.unsqueeze(0).float(), size=(target_height, target_width), mode='bilinear', align_corners=False).squeeze(0)
                    if roi_hm.size(1) != target_height or roi_hm.size(2) != target_width:
                        roi_hm = F.interpolate(roi_hm.unsqueeze(0).float(), size=(target_height, target_width), mode='bilinear', align_corners=False).squeeze(0)

                    rois.append((roi, bbox))
                    roi_hms.append(roi_hm)
                    valid_indices_list.append(j)

        if len(rois) > 0:
            rois = torch.stack([r[0] for r in rois])
            roi_hms = torch.stack(roi_hms)
            valid_indices_list = torch.tensor(valid_indices_list, dtype=torch.long, device=anns.device)
        else:
            rois = torch.empty(0, 3, target_height, target_width, device=anns.device)
            roi_hms = torch.empty(0, 1, target_height, target_width, device=anns.device)
            valid_indices_list = torch.tensor([], dtype=torch.long, device=anns.device)

        return rois, roi_hms, valid_indices_list
        
    def test_extract_roi_and_transform_ct(self, img, anns, valid_indices=None):
        target_height = 224
        target_width = 80
        rois = []
        roi_hms = []
        valid_indices_list = []
        img = np.transpose(img, (2, 0, 1))
        img_height, img_width = img.shape[2], img.shape[1]
        
        hm = torch.zeros((1, img_height, img_width), dtype=torch.float32, device=self.device)

        if valid_indices is not None:
            indices_to_process = [j for j in range(len(anns)) if j in valid_indices]
        else:
            indices_to_process = range(len(anns))

        for j in indices_to_process:
            box = anns[j]
            bbox = box[0], box[1], box[2], box[3]
            h, w = bbox[3] - bbox[1], bbox[2] - bbox[0]
            if h > 0 and w > 0:
                radius = gaussian_radius((math.ceil(h), math.ceil(w)))
                radius = max(0, int(radius))

                ct = torch.tensor([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2], device=self.device)
                ctx, cty = round(ct[0].item()), round(ct[1].item())

                x1 = max(0, (ctx - target_width) // 2)
                x2 = min(x1 + target_width, img_width)
                y1 = max(0, (cty - target_height) // 2)
                y2 = min(y1 + target_height, img_height)
                if x1 < x2 and y1 < y2:
                    ct_int = ct.to(torch.int32)
                    roi = img[:, y1:y2, x1:x2]  # 차원 순서 수정
                    roi = torch.from_numpy(roi).float().to(self.device)
                    if roi.shape[0] != target_height or roi.shape[1] != target_width or roi.shape[2] != 3:  # size 대신 shape 사용
                        roi = F.interpolate(roi.unsqueeze(0), size=(target_height, target_width), mode='bilinear', align_corners=False).squeeze(0)

                    roi_hm = draw_umich_gaussian(hm[0, y1:y2, x1:x2], ct_int - torch.tensor([x1, y1], device=self.device), radius)
                    if roi_hm.shape[0] != target_height or roi_hm.shape[1] != target_width:  # size 대신 shape 사용
                        roi_hm = F.interpolate(roi_hm.unsqueeze(0), size=(target_height, target_width), mode='bilinear', align_corners=False).squeeze(0)

                    rois.append((roi, bbox))
                    roi_hms.append(roi_hm)
                    valid_indices_list.append(j)

        if len(rois) > 0:
            rois = torch.stack([r[0] for r in rois])
            roi_hms = torch.stack(roi_hms)
            valid_indices_list = torch.tensor(valid_indices_list, dtype=torch.long, device=self.device)
        else:
            rois = torch.empty(0, 3, target_height, target_width, device=self.device)  # 차원 순서 수정
            roi_hms = torch.empty(0, target_height, target_width, device=self.device)  # 차원 수정
            valid_indices_list = torch.tensor([], dtype=torch.long, device=self.device)

        return rois, roi_hms, valid_indices_list


    def calculate_similarity(self, feature1, feature2):
        if feature1.nelement() == 0 or feature2.nelement() == 0:
            return torch.zeros(1, device=self.device)

        # Ensure both features are 2D tensors
        if feature1.dim() == 1:
            feature1 = feature1.unsqueeze(0)
        if feature2.dim() == 1:
            feature2 = feature2.unsqueeze(0)

        if feature1.size(0) < feature2.size(0):
            pad_size = feature2.size(0) - feature1.size(0)
            padded_feature1 = F.pad(feature1, (0, 0, 0, pad_size), "constant", 0)
            feature1 = padded_feature1
        elif feature2.size(0) < feature1.size(0):
            pad_size = feature1.size(0) - feature2.size(0)
            padded_feature2 = F.pad(feature2, (0, 0, 0, pad_size), "constant", 0)
            feature2 = padded_feature2

        if feature1.size(1) < feature2.size(1):
            pad_size = feature2.size(1) - feature1.size(1)
            feature1 = torch.cat([feature1, torch.zeros(feature1.size(0), pad_size, device=self.device)], dim=1)
        elif feature2.size(1) < feature1.size(1):
            pad_size = feature1.size(1) - feature2.size(1)
            feature2 = torch.cat([feature2, torch.zeros(feature2.size(0), pad_size, device=self.device)], dim=1)

        feature1_norm = F.normalize(feature1, p=2, dim=1)
        feature2_norm = F.normalize(feature2, p=2, dim=1)

        similarity = torch.sum(feature1_norm * feature2_norm, dim=1)
        return similarity
    



    def test_calculate_similarity(self, feature1, feature2):
        if feature1.nelement() == 0 or feature2.nelement() == 0:
            return torch.tensor(0.0, device=self.device)

        # Ensure both features are 2D tensors
        if feature1.dim() == 1:
            feature1 = feature1.unsqueeze(0)
        if feature2.dim() == 1:
            feature2 = feature2.unsqueeze(0)

        if feature1.size(0) < feature2.size(0):
            pad_size = feature2.size(0) - feature1.size(0)
            padded_feature1 = F.pad(feature1, (0, 0, 0, pad_size), "constant", 0)
            feature1 = padded_feature1
        elif feature2.size(0) < feature1.size(0):
            pad_size = feature1.size(0) - feature2.size(0)
            padded_feature2 = F.pad(feature2, (0, 0, 0, pad_size), "constant", 0)
            feature2 = padded_feature2

        if feature1.size(1) < feature2.size(1):
            pad_size = feature2.size(1) - feature1.size(1)
            feature1 = torch.cat([feature1, torch.zeros(feature1.size(0), pad_size, device=self.device)], dim=1)
        elif feature2.size(1) < feature1.size(1):
            pad_size = feature1.size(1) - feature2.size(1)
            feature2 = torch.cat([feature2, torch.zeros(feature2.size(0), pad_size, device=self.device)], dim=1)

        feature1_norm = F.normalize(feature1, p=2, dim=1)
        feature2_norm = F.normalize(feature2, p=2, dim=1)

        similarity = (feature1_norm * feature2_norm).sum(dim=1)
        return similarity

def draw_umich_gaussian(heatmap, center, radius, k=1):
    diameter = 2 * radius + 1
    gaussian = gaussian2D((diameter, diameter), sigma=diameter / 6).to(heatmap.device)
    
    x, y = int(center[0]), int(center[1])

    height, width = heatmap.shape[0:2]
        
    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)
    
    masked_heatmap = heatmap[y - top:y + bottom, x - left:x + right]
    masked_gaussian = gaussian[radius - top:radius + bottom, radius - left:radius + right]
    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
        torch.max(masked_heatmap, masked_gaussian * k, out=masked_heatmap)
    return heatmap.unsqueeze(0)

def gaussian2D(shape, sigma=1):
    m, n = [(ss - 1.) / 2. for ss in shape]
    y, x = np.ogrid[-m:m+1, -n:n+1]
    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return torch.from_numpy(h).float()

def gaussian_radius(det_size, min_overlap=0.7):
    height, width = det_size

    a1 = 1
    b1 = (height + width)
    c1 = width * height * (1 - min_overlap) / (1 + min_overlap)
    sq1 = np.sqrt(b1 ** 2 - 4 * a1 * c1)
    r1 = (b1 + sq1) / 2

    a2 = 4
    b2 = 2 * (height + width)
    c2 = (1 - min_overlap) * width * height
    sq2 = np.sqrt(b2 ** 2 - 4 * a2 * c2)
    r2 = (b2 + sq2) / 2

    a3 = 4 * min_overlap
    b3 = -2 * min_overlap * (height + width)
    c3 = (min_overlap - 1) * width * height
    sq3 = np.sqrt(b3 ** 2 - 4 * a3 * c3)
    r3 = (b3 + sq3) / 2
    return min(r1, r2, r3)

def visualize_tensor(tensor):
    tensor_np = tensor.cpu().detach().numpy()
    
    if tensor_np.ndim == 1:
        fig, ax = plt.subplots(1)
        ax.plot(tensor_np)
        ax.set_xlabel('Index')
        ax.set_ylabel('Value')
        ax.set_title('1D Tensor Visualization')
        plt.show()
    
    elif tensor_np.ndim == 2:
        fig, ax = plt.subplots(figsize=(10, 10))
        im = ax.imshow(tensor_np, cmap='coolwarm', aspect='auto')
        ax.set_title('2D Tensor Heatmap')
        ax.set_xlabel('Dimension 1')
        ax.set_ylabel('Dimension 0')
        
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=14)
        ax.tick_params(axis='both', which='major', labelsize=14)
        plt.tight_layout()
        plt.show()
    
    elif tensor_np.ndim >= 3:
        if tensor_np.shape[0] == 3 or tensor_np.shape[0] == 1:
            tensor_np = tensor_np.transpose(1, 2, 0)
        
        fig, ax = plt.subplots(1)
        im = ax.imshow(tensor_np)
        plt.colorbar(im)
        plt.show()

def visualize_tensors(tensor1, tensor2, title1="Tensor 1", title2="Tensor 2"):
    # Handle case where tensor1 and tensor2 are 3D
    if tensor1.ndim == 3 and tensor2.ndim == 3:
        tensor_np1 = tensor1.cpu().numpy().transpose(1, 2, 0)
        tensor_np2 = tensor2.cpu().numpy().transpose(1, 2, 0)
        
        fig, axs = plt.subplots(1, 2, figsize=(12, 6))
        
        im1 = axs[0].imshow(tensor_np1)
        axs[0].set_title(f'{title1}')
        plt.colorbar(im1, ax=axs[0])

        im2 = axs[1].imshow(tensor_np2)
        axs[1].set_title(f'{title2}')
        plt.colorbar(im2, ax=axs[1])

        plt.show()
    else:
        batch_size1, channels1, height1, width1 = tensor1.shape
        batch_size2, channels2, height2, width2 = tensor2.shape

        for i in range(min(batch_size1, batch_size2)):
            tensor_np1 = tensor1[i].cpu().numpy()
            tensor_np2 = tensor2[i].cpu().numpy()

            if tensor_np1.shape[0] == 3:
                tensor_np1 = tensor_np1.transpose(1, 2, 0)
            if tensor_np2.shape[0] == 3:
                tensor_np2 = tensor_np2.transpose(1, 2, 0)

            fig, axs = plt.subplots(1, 2, figsize=(12, 6))
            
            im1 = axs[0].imshow(tensor_np1)
            axs[0].set_title(f'{title1} - ROI {i+1}')
            plt.colorbar(im1, ax=axs[0])

            im2 = axs[1].imshow(tensor_np2)
            axs[1].set_title(f'{title2} - ROI {i+1}')
            plt.colorbar(im2, ax=axs[1])

            plt.show()
def calculate_similarity_sm(tracks, detections, metric='cosine'):
    """
    :param tracks: list[STrack]
    :param detections: list[BaseTrack]
    :param metric: str
    :return: cost_matrix np.ndarray
    """
    cost_matrix = np.zeros((len(tracks), len(detections)), dtype=np.float32)
    if cost_matrix.size == 0:
        return cost_matrix

    track_features = np.asarray([track.smooth_feat.cpu().numpy() for track in tracks], dtype=np.float32)
    det_features = np.asarray([track.curr_feat.cpu().numpy() for track in detections], dtype=np.float32)

    cost_matrix = np.maximum(0.0, np.cdist(track_features, det_features, metric))

    return cost_matrix

def draw_umich_gaussian_np(heatmap, center, radius, k=1):
    diameter = 2 * radius + 1
    gaussian = gaussian2D_np((diameter, diameter), sigma=diameter / 6)
    x, y = int(center[0]), int(center[1])
    height, width = heatmap.shape[0:2]
    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)
    masked_heatmap = heatmap[y - top:y + bottom, x - left:x + right]
    masked_gaussian = gaussian[radius - top:radius + bottom, radius - left:radius + right]
    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:
        np.maximum(masked_heatmap, masked_gaussian * k, out=masked_heatmap)
    
    # 3차원 출력 생성
    if heatmap.ndim == 2:
        heatmap = heatmap[..., np.newaxis]
    elif heatmap.ndim == 3:
        pass
    else:
        raise ValueError("Heatmap must be either 2D or 3D.")
    
    return heatmap

def gaussian2D_np(shape, sigma=1):
    m, n = [(ss - 1.) / 2. for ss in shape]
    y, x = np.ogrid[-m:m+1,-n:n+1]
    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return h