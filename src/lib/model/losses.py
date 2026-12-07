# ------------------------------------------------------------------------------
# Portions of this code are from
# CornerNet (https://github.com/princeton-vl/CornerNet)
# Copyright (c) 2018, University of Michigan
# Licensed under the BSD 3-Clause License
# ------------------------------------------------------------------------------
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import torch
import torch.nn as nn
from .utils import _tranpose_and_gather_feat, _nms, _topk
import torch.nn.functional as F
from utils.image import draw_umich_gaussian
torch.autograd.set_detect_anomaly(True)
class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = F.pairwise_distance(output1, output2)
        loss_contrastive = torch.mean((1-label) * torch.pow(euclidean_distance, 2) +
                                      (label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2))
        return loss_contrastive


import torch
import torch.nn as nn

# class CrossEntropyLoss(nn.Module):
#     def __init__(self):
#         super(CrossEntropyLoss, self).__init__()

#     def forward(self, features):
#         losses = []
#         for i in range(len(features['cur_features'])):
#             roi_current = features['cur_features'][i]
#             roi_prev = features['pre_features'][i]

#             roi_current_flat = roi_current.view(roi_current.size(0), -1)
#             roi_previous_flat = roi_prev.view(roi_prev.size(0), -1)

#             if roi_current_flat.size(0) != roi_previous_flat.size(0):
#                 min_size = min(roi_current_flat.size(0), roi_previous_flat.size(0))
#                 roi_current_flat = roi_current_flat[:min_size]
#                 roi_previous_flat = roi_previous_flat[:min_size]

#             roi_current_probs = F.softmax(roi_current_flat, dim=-1)
#             roi_previous_probs = F.softmax(roi_previous_flat, dim=-1)

#             loss = -torch.sum(roi_current_probs * torch.log(roi_previous_probs), dim=-1)
#             losses.append(loss.mean())

#         if len(losses) == 0:
#             return torch.tensor(0.0, requires_grad=True)

#         total_loss = torch.stack(losses).mean()
#         return total_loss
# 현재는 crossentropyloss로 하고 ㅣㅇㅆ음 
class CosineSimilarityLoss(nn.Module):
    def __init__(self):
        super(CosineSimilarityLoss, self).__init__()

    def forward(self, features):
        losses = []
        for i in range(len(features['cur_features'])):
            roi_current = features['cur_features'][i]
            roi_prev = features['pre_features'][i]
            if roi_current.dim() == 1:
                roi_current = roi_current.unsqueeze(0)
            if roi_prev.dim() == 1:
                roi_prev = roi_prev.unsqueeze(0)

            if roi_current.size(0) != roi_prev.size(0):
                max_size = max(roi_current.size(0), roi_prev.size(0))
                if roi_current.size(0) < max_size:
                    roi_current = F.pad(roi_current, (0, 0, 0, max_size - roi_current.size(0)))
                if roi_prev.size(0) < max_size:
                    roi_prev = F.pad(roi_prev, (0, 0, 0, max_size - roi_prev.size(0)))

            roi_current_norm = F.normalize(roi_current, p=2, dim=-1)
            roi_prev_norm = F.normalize(roi_prev, p=2, dim=-1)
            cosine_similarity = torch.mm(roi_current_norm, roi_prev_norm.t())
            
            # Calculate loss without margin
            loss = F.relu(1 - cosine_similarity).mean()
            losses.append(loss)

        if len(losses) > 0:
            total_loss = torch.stack(losses).mean()
            return total_loss
        else:
            return None


class DynamicMarginContrastiveLoss(nn.Module):
    def __init__(self, positive_scale=2.1, negative_scale=0.4):
        super(DynamicMarginContrastiveLoss, self).__init__()
        self.positive_scale = positive_scale
        self.negative_scale = negative_scale

    def forward(self, similarity_scores):
        margin = similarity_scores.mean()  # 동적 마진 계산: 유사도 점수의 평균
        positive_pairs_mask = similarity_scores >= margin
        negative_pairs_mask = similarity_scores < margin

        # 양의 쌍과 음의 쌍에 대한 손실 계산
        positive_scores = similarity_scores[positive_pairs_mask]
        negative_scores = similarity_scores[negative_pairs_mask]
        positive_loss = self.positive_scale * torch.pow(torch.clamp(1 - positive_scores, min=0), 2)
        negative_loss = self.negative_scale * torch.pow(torch.clamp(negative_scores, min=0), 2)
        # 손실의 평균 계산
        positive_loss_mean = positive_loss.mean() if positive_loss.numel() > 0 else torch.tensor(0.0, device=similarity_scores.device)
        negative_loss_mean = negative_loss.mean() if negative_loss.numel() > 0 else torch.tensor(0.0, device=similarity_scores.device)

        # 최종 손실 값
        loss = positive_loss_mean + negative_loss_mean
        return loss


def _slow_neg_loss(pred, gt):
  '''focal loss from CornerNet'''
  pos_inds = gt.eq(1).float()
  neg_inds = gt.lt(1).float()

  neg_weights = torch.pow(1 - gt[neg_inds], 4)

  loss = 0
  pos_pred = pred[pos_inds]
  neg_pred = pred[neg_inds]

  pos_loss = torch.log(pos_pred) * torch.pow(1 - pos_pred, 2)
  neg_loss = torch.log(1 - neg_pred) * torch.pow(neg_pred, 2) * neg_weights

  num_pos  = pos_inds.float().sum()
  pos_loss = pos_loss.sum()
  neg_loss = neg_loss.sum()

  if pos_pred.nelement() == 0:
    loss = loss - neg_loss
  else:
    loss = loss - (pos_loss + neg_loss) / num_pos
  return loss

def _neg_loss(pred, gt):
  ''' Reimplemented focal loss. Exactly the same as CornerNet.
      Runs faster and costs a little bit more memory
    Arguments:
      pred (batch x c x h x w)
      gt_regr (batch x c x h x w)
  '''
  pos_inds = gt.eq(1).float()
  neg_inds = gt.lt(1).float()

  neg_weights = torch.pow(1 - gt, 4)

  loss = 0
  pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
  neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds

  num_pos  = pos_inds.float().sum()
  pos_loss = pos_loss.sum()
  neg_loss = neg_loss.sum()
  if num_pos == 0:
    loss = loss - neg_loss
  else:
    loss = loss - (pos_loss + neg_loss) / num_pos
  return loss


def _only_neg_loss(pred, gt):
  gt = torch.pow(1 - gt, 4)
  neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * gt
  return neg_loss.sum()

class FastFocalLoss(nn.Module):
  '''
  Reimplemented focal loss, exactly the same as the CornerNet version.
  Faster and costs much less memory.
  '''
  def __init__(self, opt=None):
    super(FastFocalLoss, self).__init__()
    self.only_neg_loss = _only_neg_loss

  def forward(self, out, target, ind, mask, cat):
    '''
    Arguments:
      out, target: B x C x H x W
      ind, mask: B x M
      cat (category id for peaks): B x M
    '''
    neg_loss = self.only_neg_loss(out, target)
    pos_pred_pix = _tranpose_and_gather_feat(out, ind) # B x M x C
    pos_pred = pos_pred_pix.gather(2, cat.unsqueeze(2)) # B x M
    num_pos = mask.sum()
    pos_loss = torch.log(pos_pred) * torch.pow(1 - pos_pred, 2) * \
               mask.unsqueeze(2)
    pos_loss = pos_loss.sum()
    if num_pos == 0:
      return - neg_loss
    return - (pos_loss + neg_loss) / num_pos

def _reg_loss(regr, gt_regr, mask):
  ''' L1 regression loss
    Arguments:
      regr (batch x max_objects x dim)
      gt_regr (batch x max_objects x dim)
      mask (batch x max_objects)
  '''
  num = mask.float().sum()
  mask = mask.unsqueeze(2).expand_as(gt_regr).float()

  regr = regr * mask
  gt_regr = gt_regr * mask
    
  regr_loss = nn.functional.smooth_l1_loss(regr, gt_regr, reduction='sum')
  regr_loss = regr_loss / (num + 1e-4)
  return regr_loss


class RegWeightedL1Loss(nn.Module):
  def __init__(self):
    super(RegWeightedL1Loss, self).__init__()
  
  def forward(self, output, mask, ind, target):
    pred = _tranpose_and_gather_feat(output, ind)
    # loss = F.l1_loss(pred * mask, target * mask, reduction='elementwise_mean')
    loss = F.l1_loss(pred * mask, target * mask, reduction='sum')
    loss = loss / (mask.sum() + 1e-4)
    return loss


class WeightedBCELoss(nn.Module):
  def __init__(self):
    super(WeightedBCELoss, self).__init__()
    self.bceloss = torch.nn.BCEWithLogitsLoss(reduction='none')

  def forward(self, output, mask, ind, target):
    # output: B x F x H x W
    # ind: B x M
    # mask: B x M x F
    # target: B x M x F
    pred = _tranpose_and_gather_feat(output, ind) # B x M x F
    loss = mask * self.bceloss(pred, target)
    loss = loss.sum() / (mask.sum() + 1e-4)
    return loss

class BinRotLoss(nn.Module):
  def __init__(self):
    super(BinRotLoss, self).__init__()
  
  def forward(self, output, mask, ind, rotbin, rotres):
    pred = _tranpose_and_gather_feat(output, ind)
    loss = compute_rot_loss(pred, rotbin, rotres, mask)
    return loss

def compute_res_loss(output, target):
    return F.smooth_l1_loss(output, target, reduction='elementwise_mean')

def compute_bin_loss(output, target, mask):
    mask = mask.expand_as(output)
    output = output * mask.float()
    return F.cross_entropy(output, target, reduction='elementwise_mean')

def compute_rot_loss(output, target_bin, target_res, mask):
    # output: (B, 128, 8) [bin1_cls[0], bin1_cls[1], bin1_sin, bin1_cos, 
    #                 bin2_cls[0], bin2_cls[1], bin2_sin, bin2_cos]
    # target_bin: (B, 128, 2) [bin1_cls, bin2_cls]
    # target_res: (B, 128, 2) [bin1_res, bin2_res]
    # mask: (B, 128, 1)
    output = output.view(-1, 8)
    target_bin = target_bin.view(-1, 2)
    target_res = target_res.view(-1, 2)
    mask = mask.view(-1, 1)
    loss_bin1 = compute_bin_loss(output[:, 0:2], target_bin[:, 0], mask)
    loss_bin2 = compute_bin_loss(output[:, 4:6], target_bin[:, 1], mask)
    loss_res = torch.zeros_like(loss_bin1)
    if target_bin[:, 0].nonzero().shape[0] > 0:
        idx1 = target_bin[:, 0].nonzero()[:, 0]
        valid_output1 = torch.index_select(output, 0, idx1.long())
        valid_target_res1 = torch.index_select(target_res, 0, idx1.long())
        loss_sin1 = compute_res_loss(
          valid_output1[:, 2], torch.sin(valid_target_res1[:, 0]))
        loss_cos1 = compute_res_loss(
          valid_output1[:, 3], torch.cos(valid_target_res1[:, 0]))
        loss_res += loss_sin1 + loss_cos1
    if target_bin[:, 1].nonzero().shape[0] > 0:
        idx2 = target_bin[:, 1].nonzero()[:, 0]
        valid_output2 = torch.index_select(output, 0, idx2.long())
        valid_target_res2 = torch.index_select(target_res, 0, idx2.long())
        loss_sin2 = compute_res_loss(
          valid_output2[:, 6], torch.sin(valid_target_res2[:, 1]))
        loss_cos2 = compute_res_loss(
          valid_output2[:, 7], torch.cos(valid_target_res2[:, 1]))
        loss_res += loss_sin2 + loss_cos2
    return loss_bin1 + loss_bin2 + loss_res