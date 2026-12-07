from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import _init_paths
import os
import json
import cv2
import numpy as np
import time
from progress.bar import Bar
import torch
import copy

from opts import opts
from logger import Logger
from utils.utils import AverageMeter
from dataset.dataset_factory import dataset_factory
from detector import Detector
from scipy.optimize import linear_sum_assignment as linear_assignment
from collections import defaultdict

class PrefetchDataset(torch.utils.data.Dataset):
  def __init__(self, opt, dataset, pre_process_func):
    self.images = dataset.images
    self.load_image_func = dataset.coco.loadImgs
    self.img_dir = dataset.img_dir
    self.pre_process_func = pre_process_func
    self.get_default_calib = dataset.get_default_calib
    self.opt = opt
 
  def __getitem__(self, index):
    img_id = self.images[index]
    img_info = self.load_image_func(ids=[img_id])[0]
    img_path = os.path.join(self.img_dir, img_info['file_name'])
    image = cv2.imread(img_path)
    images, meta = {}, {}
    for scale in opt.test_scales:
      input_meta = {}
      calib = img_info['calib'] if 'calib' in img_info \
        else self.get_default_calib(image.shape[1], image.shape[0])
      input_meta['calib'] = calib
      images[scale], meta[scale] = self.pre_process_func(
        image, scale, input_meta)
    ret = {'images': images, 'image': image, 'meta': meta}
    if 'frame_id' in img_info and img_info['frame_id'] == 1:
      ret['is_first_frame'] = 1
      ret['video_id'] = img_info['video_id']
    return img_id, ret

  def __len__(self):
    return len(self.images)

def prefetch_test(opt):
  if not opt.not_set_cuda_env:
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpus_str
  Dataset = dataset_factory[opt.test_dataset]
  opt = opts().update_dataset_info_and_set_heads(opt, Dataset)
  print(opt)
  Logger(opt)
 
  split = 'val' if not opt.trainval else 'test'
  dataset = Dataset(opt, split)
  detector = Detector(opt)
 
  if opt.load_results != '':
    load_results = json.load(open(opt.load_results, 'r'))
    for img_id in load_results:
      for k in range(len(load_results[img_id])):
        if load_results[img_id][k]['class'] - 1 in opt.ignore_loaded_cats:
          load_results[img_id][k]['score'] = -1
  else:
    load_results = {}

  data_loader = torch.utils.data.DataLoader(
    PrefetchDataset(opt, dataset, detector.pre_process),
    batch_size=1, shuffle=False, num_workers=1, pin_memory=True)

  results = {}
  num_iters = len(data_loader) if opt.num_iters < 0 else opt.num_iters
  bar = Bar('{}'.format(opt.exp_id), max=num_iters)
  time_stats = ['tot', 'load', 'pre', 'net', 'dec', 'post', 'merge', 'track']
  avg_time_stats = {t: AverageMeter() for t in time_stats}
  if opt.use_loaded_results:
    for img_id in data_loader.dataset.images:
      results[img_id] = load_results['{}'.format(img_id)]
    num_iters = 0
  for ind, (img_id, pre_processed_images) in enumerate(data_loader):
    if ind >= num_iters:
      break
    if opt.tracking and ('is_first_frame' in pre_processed_images):
      if '{}'.format(int(img_id.numpy().astype(np.int32)[0])) in load_results:
        pre_processed_images['meta']['pre_dets'] = \
          load_results['{}'.format(int(img_id.numpy().astype(np.int32)[0]))]
      else:
        print()
        print('No pre_dets for', int(img_id.numpy().astype(np.int32)[0]),
          '. Use empty initialization.')
        pre_processed_images['meta']['pre_dets'] = []
      detector.reset_tracking()
      print('Start tracking video', int(pre_processed_images['video_id']))
    if opt.public_det:
      if '{}'.format(int(img_id.numpy().astype(np.int32)[0])) in load_results:
        pre_processed_images['meta']['cur_dets'] = \
          load_results['{}'.format(int(img_id.numpy().astype(np.int32)[0]))]
      else:
        print('No cur_dets for', int(img_id.numpy().astype(np.int32)[0]))
        pre_processed_images['meta']['cur_dets'] = []
    thresh_hold = 1
    ret = detector.run(pre_processed_images, thresh_hold)
    results[int(img_id.numpy().astype(np.int32)[0])] = ret['results']
   
    Bar.suffix = '[{0}/{1}]|Tot: {total:} |ETA: {eta:} '.format(
                   ind, num_iters, total=bar.elapsed_td, eta=bar.eta_td)
    for t in avg_time_stats:
      avg_time_stats[t].update(ret[t])
      Bar.suffix = Bar.suffix + '|{} {tm.val:.3f}s ({tm.avg:.3f}s) '.format(
        t, tm = avg_time_stats[t])
    if opt.print_iter > 0:
      if ind % opt.print_iter == 0:
        print('{}/{}| {}'.format(opt.task, opt.exp_id, Bar.suffix))
    else:
      bar.next()
  bar.finish()
  if opt.save_results:
    print('saving results to', opt.save_dir + '/save_results_{}{}.json'.format(
      opt.test_dataset, opt.dataset_version))
    json.dump(_to_list(copy.deepcopy(results)),
              open(opt.save_dir + '/save_results_{}{}.json'.format(
                opt.test_dataset, opt.dataset_version), 'w'))
  summary, detailed_stats = analyze_tracking_performance(results, dataset, opt)
  
  # Save analysis results
  analysis_file = os.path.join(opt.save_dir, 
                              f'tracking_analysis_{opt.test_dataset}{opt.dataset_version}.json')
  json.dump({'summary': summary, 'detailed_stats': detailed_stats}, open(analysis_file, 'w'))
  
  # Print key findings
  print('\nTracking Performance Analysis:')
  print(f"Total sequences analyzed: {summary['overall']['total_sequences']}")
  print(f"Long sequences (>5000 frames): {summary['sequence_distribution']['large']}")
  print(f"Total long-term occlusions: {summary['long_term_analysis']['total_long_occlusions']}")
  print(f"Average occlusion length: {summary['overall']['avg_occlusion_length']:.2f} frames")
  dataset.run_eval(results, opt.save_dir)

def test(opt):
  os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpus_str

  Dataset = dataset_factory[opt.test_dataset]
  opt = opts().update_dataset_info_and_set_heads(opt, Dataset)
  print(opt)
  Logger(opt)
 
  split = 'val' if not opt.trainval else 'test'
  dataset = Dataset(opt, split)
  detector = Detector(opt)

  if opt.load_results != '': # load results in json
    load_results = json.load(open(opt.load_results, 'r'))

  results = {}
  num_iters = len(dataset) if opt.num_iters < 0 else opt.num_iters
  bar = Bar('{}'.format(opt.exp_id), max=num_iters)
  time_stats = ['tot', 'load', 'pre', 'net', 'dec', 'post', 'merge']
  avg_time_stats = {t: AverageMeter() for t in time_stats}
  for ind in range(num_iters):
    img_id = dataset.images[ind]
    img_info = dataset.coco.loadImgs(ids=[img_id])[0]
    img_path = os.path.join(dataset.img_dir, img_info['file_name'])
    input_meta = {}
    if 'calib' in img_info:
      input_meta['calib'] = img_info['calib']
    if (opt.tracking and ('frame_id' in img_info) and img_info['frame_id'] == 1):
      detector.reset_tracking()
      input_meta['pre_dets'] = load_results[img_id]

    ret = detector.run(img_path, input_meta)    
    results[img_id] = ret['results']

    Bar.suffix = '[{0}/{1}]|Tot: {total:} |ETA: {eta:} '.format(
                   ind, num_iters, total=bar.elapsed_td, eta=bar.eta_td)
    for t in avg_time_stats:
      avg_time_stats[t].update(ret[t])
      Bar.suffix = Bar.suffix + '|{} {:.3f} '.format(t, avg_time_stats[t].avg)
    bar.next()
  bar.finish()
  if opt.save_results:
    print('saving results to', opt.save_dir + '/save_results_{}{}.json'.format(
      opt.test_dataset, opt.dataset_version))
    json.dump(_to_list(copy.deepcopy(results)),
              open(opt.save_dir + '/save_results_{}{}.json'.format(
                opt.test_dataset, opt.dataset_version), 'w'))
  dataset.run_eval(results, opt.save_dir)

def analyze_tracking_performance(results, dataset, opt):
    """
    Analyze tracking performance with official MOT metrics focusing on ID switches
    Args:
        results: Dictionary containing tracking results
        dataset: Dataset object containing ground truth annotations
        opt: Configuration options
    Returns:
        summary: Dictionary containing overall performance metrics
        sequence_stats: Dictionary containing per-sequence statistics
    """
    img_to_seq = {}
    seq_to_imgs = {}
    
    # Ground truth 데이터 로드
    gt_data = {}
    for img_id in dataset.images:
        img_info = dataset.coco.loadImgs([img_id])[0]
        ann_ids = dataset.coco.getAnnIds(imgIds=[img_id])
        anns = dataset.coco.loadAnns(ann_ids)
        filtered_anns = []
        for ann in anns:
            # Dontcare 클래스 제외
            if 'category_id' in ann and ann['category_id'] > 0:
                filtered_anns.append(ann)
        gt_data[img_id] = filtered_anns
        
        seq_id = img_info.get('video_id', img_id // 1000)
        img_to_seq[img_id] = seq_id
        if seq_id not in seq_to_imgs:
            seq_to_imgs[seq_id] = []
        seq_to_imgs[seq_id].append(img_id)
    
    for seq_id in seq_to_imgs:
        seq_to_imgs[seq_id].sort()
    
    sequence_stats = {}
    total_id_switches = 0
    total_fragments = 0
    
    for seq_id, seq_imgs in seq_to_imgs.items():
        seq_results = {k: v for k, v in results.items() if k in seq_imgs}
        
        if not seq_results:
            continue
            
        track_states = {}  # 트랙별 상태 저장
        occlusions = []  # 폐색 기간 저장
        id_switches = 0  # ID 스위치 카운트
        fragments = 0  # 단편화 카운트
        trajectories = defaultdict(list)  # GT ID별 추적 궤적
        
        # 시퀀스의 모든 프레임에 대해 처리
        for frame_idx, img_id in enumerate(seq_imgs):
            if img_id not in seq_results:
                continue
                
            current_dets = seq_results[img_id]
            current_gts = gt_data[img_id]
            
            # IoU 행렬 계산
            cost_matrix = np.zeros((len(current_gts), len(current_dets)))
            for i, gt in enumerate(current_gts):
                for j, det in enumerate(current_dets):
                    if 'bbox' not in det or 'bbox' not in gt:
                        cost_matrix[i, j] = float('inf')
                        continue
                    cost_matrix[i, j] = 1 - calculate_iou(gt['bbox'], det['bbox'])
            
            # Hungarian 알고리즘으로 최적 매칭
            if cost_matrix.size > 0:
                gt_indices, det_indices = linear_assignment(cost_matrix)
                
                # 매칭 결과 처리
                for gt_idx, det_idx in zip(gt_indices, det_indices):
                    if cost_matrix[gt_idx, det_idx] > 0.8:  # IoU 임계값
                        continue
                        
                    gt = current_gts[gt_idx]
                    det = current_dets[det_idx]
                    
                    gt_id = gt.get('track_id', -1)
                    track_id = det.get('tracking_id', -1)
                    
                    if gt_id != -1 and track_id != -1:
                        trajectories[gt_id].append(track_id)
                        
                        # ID 스위치 감지
                        if len(trajectories[gt_id]) > 1:
                            if trajectories[gt_id][-1] != trajectories[gt_id][-2]:
                                id_switches += 1
                                if frame_idx > 1:
                                    fragments += 1
            
            # 트랙 상태 업데이트
            for det in current_dets:
                if 'tracking_id' not in det:
                    continue
                
                track_id = det['tracking_id']
                if track_id not in track_states:
                    track_states[track_id] = [False] * len(seq_imgs)
                track_states[track_id][frame_idx] = True
        
        # 폐색 계산
        for track_id, states in track_states.items():
            occlusion_length = 0
            for appeared in states:
                if not appeared:
                    occlusion_length += 1
                elif occlusion_length > 0:
                    occlusions.append(occlusion_length)
                    occlusion_length = 0
            if occlusion_length > 0:
                occlusions.append(occlusion_length)
        
        # 시퀀스 통계 저장
        sequence_stats[seq_id] = {
            'length': len(seq_imgs),
            'num_tracks': len(track_states),
            'num_occlusions': len(occlusions),
            'avg_occlusion_length': np.mean(occlusions) if occlusions else 0,
            'max_occlusion_length': max(occlusions) if occlusions else 0,
            'long_term_occlusions': sum(1 for x in occlusions if x > 30),
            'id_switches': id_switches,
            'fragments': fragments,
            'switch_rate': id_switches / len(track_states) if track_states else 0
        }
        
        total_id_switches += id_switches
        total_fragments += fragments
    
    # 시퀀스 길이별 분류
    small_seqs = {k: v for k, v in sequence_stats.items() if v['length'] < 1000}
    medium_seqs = {k: v for k, v in sequence_stats.items() if 1000 <= v['length'] < 5000}
    large_seqs = {k: v for k, v in sequence_stats.items() if v['length'] >= 5000}
    
    # 전체 요약 통계
    summary = {
        'overall': {
            'total_sequences': len(sequence_stats),
            'total_tracks': sum(s['num_tracks'] for s in sequence_stats.values()),
            'total_occlusions': sum(s['num_occlusions'] for s in sequence_stats.values()),
            'avg_occlusion_length': np.mean([s['avg_occlusion_length'] 
                                           for s in sequence_stats.values() if s['num_occlusions'] > 0]),
            'total_id_switches': total_id_switches,
            'total_fragments': total_fragments,
            'avg_id_switches_per_seq': total_id_switches / len(sequence_stats) if sequence_stats else 0,
            'overall_switch_rate': total_id_switches / sum(s['num_tracks'] 
                                                         for s in sequence_stats.values())
                                 if sum(s['num_tracks'] for s in sequence_stats.values()) > 0 else 0
        },
        'sequence_distribution': {
            'small': len(small_seqs),
            'medium': len(medium_seqs),
            'large': len(large_seqs)
        },
        'long_term_analysis': {
            'total_long_occlusions': sum(s['long_term_occlusions'] for s in sequence_stats.values()),
            'long_seq_performance': {
                'avg_tracks_per_seq': np.mean([s['num_tracks'] for s in large_seqs.values()]) 
                    if large_seqs else 0,
                'avg_occlusions_per_seq': np.mean([s['num_occlusions'] for s in large_seqs.values()]) 
                    if large_seqs else 0
            }
        }
    }
    
    return summary, sequence_stats

def calculate_iou(bbox1, bbox2):
    """
    Calculate IoU between two bboxes in different formats
    bbox1: [x, y, w, h] format (ground truth)
    bbox2: [x1, y1, x2, y2] format (detection)
    """
    # Convert bbox1 to [x1, y1, x2, y2] format
    x1_1, y1_1 = bbox1[0], bbox1[1]
    x2_1, y2_1 = bbox1[0] + bbox1[2], bbox1[1] + bbox1[3]
    
    # Get coordinates from bbox2
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # Calculate intersection
    x1 = max(x1_1, x1_2)
    y1 = max(y1_1, y1_2)
    x2 = min(x2_1, x2_2)
    y2 = min(y2_1, y2_2)
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
        
    intersection = (x2 - x1) * (y2 - y1)
    area1 = bbox1[2] * bbox1[3]  # width * height for bbox1
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)  # area for bbox2
    
    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0.0

def _to_list(results):
  for img_id in results:
    for t in range(len(results[img_id])):
      for k in results[img_id][t]:
        if isinstance(results[img_id][t][k], (np.ndarray, np.float32)):
          results[img_id][t][k] = results[img_id][t][k].tolist()
  return results

if __name__ == '__main__':
  opt = opts().parse()
  if opt.not_prefetch_test:
    test(opt)
  else:
    prefetch_test(opt)