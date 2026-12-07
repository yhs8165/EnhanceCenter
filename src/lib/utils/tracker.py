import numpy as np
# from scipy.optimize import linear_sum_assignment as linear_assignment
import torch
import copy
from scipy.spatial.distance import cdist
from cython_bbox import bbox_overlaps as bbox_ious
from model.kalman_filter import KalmanFilter
from model import kalman_filter
import lap
import cv2

def gate(cost_matrix, emb_cost, threshold=None):
    """
    :param cost_matrix: np.ndarray
    :param emb_cost: np.ndarray
    :param threshold: float
    :return: cost_matrix np.ndarray
    """
    if cost_matrix.size == 0:
        return cost_matrix
    index = emb_cost > 0.3
    cost_matrix[index] = 1
   
    return cost_matrix

def normalize_cost_matrix(cost_matrix):
    if cost_matrix.size == 0:
        return cost_matrix
    min_val = np.min(cost_matrix)
    max_val = np.max(cost_matrix)
    if max_val > min_val:
        cost_matrix = (cost_matrix - min_val) / (max_val - min_val)
    return cost_matrix

def combine_cost_matrices(iou_cost, emb_cost, lambda_=0.5):
    if iou_cost.size == 0 or emb_cost.size == 0:
        return iou_cost  # or handle this case as needed
    
    if iou_cost.shape != emb_cost.shape:
        # Resize emb_cost to match the shape of iou_cost
        emb_cost = cv2.resize(emb_cost, (iou_cost.shape[1], iou_cost.shape[0]))
    
    combined_cost = lambda_ * iou_cost + (1 - lambda_) * emb_cost
    return combined_cost

def match_with_different_thresholds(cost_matrix, thresholds):
    best_matches = None
    best_unmatched_a = None
    best_unmatched_b = None
    best_cost = float('inf')
    
    for thresh in thresholds:
        matches, unmatched_a, unmatched_b = linear_assignment(cost_matrix, thresh=thresh)
        total_cost = np.sum(cost_matrix[matches[:, 0], matches[:, 1]])
        
        if total_cost < best_cost:
            best_cost = total_cost
            best_matches = matches
            best_unmatched_a = unmatched_a
            best_unmatched_b = unmatched_b
            
    return best_matches, best_unmatched_a, best_unmatched_b

class Tracker(object):
    def __init__(self, opt, similarity_model):
        self.opt = opt
        self.reset()
        self.similarity_model = similarity_model

        self.kalman_filter = KalmanFilter()
        self.frame_count = 0

    def init_track(self, results):
        for item in results:
            if item['score'] > self.opt.new_thresh:
                is_duplicate = False
                for track in self.tracks:
                    if self.iou(item['bbox'], track['bbox']) > 0.3:
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    self.id_count += 1
                    item['active'] = 1
                    item['age'] = 1
                    item['tracking_id'] = self.id_count
                    if 'ct' not in item:
                        bbox = item['bbox']
                        item['ct'] = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
                    item['mean'], item['covariance'] = self.kalman_filter.initiate(self.tlwh_to_xywh(item['bbox']))
                    self.tracks.append(item)
    
    def reset(self):
        self.id_count = 0
        self.tracks = []

    def step(self, results, image, pre_image, public_det=None, thres_hold=None):
        self.frame_count += 1
        results = self.remove_duplicates(results)

        N = len(results)
        M = len(self.tracks)

        if pre_image is None:
            pre_image = image.copy()
        dets = np.array([det['ct'] + det['tracking'] for det in results], np.float32)
        item_size = np.array([((item['bbox'][2] - item['bbox'][0]) * (item['bbox'][3] - item['bbox'][1])) for item in results], np.float32)
        item_cat = np.array([item['class'] for item in results], np.int32)
        tracks = np.array([pre_det['ct'] for pre_det in self.tracks], np.float32)

        for track in self.tracks:
            track['mean'], track['covariance'] = self.kalman_filter.predict(track['mean'], track['covariance'])
        
        cur_anns = np.array([det['bbox'] for det in results])
        pre_anns = np.array([track['bbox'] for track in self.tracks])
        features = self.similarity_model(image, pre_image, cur_anns, pre_anns)
        det_features = features['cur_features'][0].cpu().numpy()
        track_features = features['pre_features'][0].cpu().numpy()

        iou_cost = self.iou_distance(self.tracks, results)
        emb_cost = self.embedding_distance(track_features, det_features)
        dists_emb = self.fuse_motion(self.kalman_filter, emb_cost, self.tracks, results)

        if dists_emb.size != 0:
            dists = gate(iou_cost, dists_emb)
        else:
            dists = iou_cost

        if dists.shape[0] > 0 and dists.shape[1] > 0:
            # print(dists)
            cost_threshold = 0.1
            invalid = ((dists.T > cost_threshold))< 0
            dists = dists.T + invalid
        else:
            dists = np.zeros((N, M), dtype=np.float32)

        if self.opt.hungarian:
            item_score = np.array([item['score'] for item in results], np.float32)
            dists[dists > 1] = 1
            thresholds = [3.5, 4.0]
            matches, unmatched_dets, unmatched_tracks = match_with_different_thresholds(dists, thresholds)
            matched_indices = matches
        else:
            matched_indices, unmatched_dets, unmatched_tracks = linear_assignment(dists, thresh=0.9)

        if len(matched_indices) == 0:
            unmatched_dets = list(range(dets.shape[0]))
            unmatched_tracks = list(range(tracks.shape[0]))
        else:
            unmatched_dets = [d for d in range(dets.shape[0]) if not (d in matched_indices[:, 0])]
            unmatched_tracks = [d for d in range(tracks.shape[0]) if not (d in matched_indices[:, 1])]

        if self.opt.hungarian:
            matches = []
            for m in matched_indices:
                if dists[m[0], m[1]] > 0.9:
                    unmatched_dets.append(m[0])
                    unmatched_tracks.append(m[1])
                else:
                    matches.append(m)
            matches = np.array(matches).reshape(-1, 2)
        else:
            matches = []
            for m in matched_indices:
                if dists[m[0], m[1]] > thres_hold:
                    unmatched_dets.append(m[0])
                    unmatched_tracks.append(m[1])
                else:
                    matches.append(m)
            matches = np.array(matches).reshape(-1, 2)

        ret = []
        used_ids = set()
        matched_det_indices = set()
        
        for m in matches:
            if m[0] not in matched_det_indices and self.tracks[m[1]]['tracking_id'] not in used_ids:
                track = results[m[0]]
                track['frame'] = self.frame_count
                track['tracking_id'] = self.tracks[m[1]]['tracking_id']
                track['age'] = 1
                track['active'] = self.tracks[m[1]]['active'] + 1
                track['mean'], track['covariance'] = self.kalman_filter.update(
                    self.tracks[m[1]]['mean'], self.tracks[m[1]]['covariance'], 
                    self.tlwh_to_xywh(track['bbox']))
                ret.append(track)
                used_ids.add(track['tracking_id'])
                matched_det_indices.add(m[0])

        for i in unmatched_dets:
            if i not in matched_det_indices:
                track = results[i]
                track['frame'] = self.frame_count
                if track['score'] > 0.45:
                    while self.id_count in used_ids:
                        self.id_count += 1
                    track['tracking_id'] = self.id_count
                    track['age'] = 1
                    track['active'] = 1
                    track['mean'], track['covariance'] = self.kalman_filter.initiate(self.tlwh_to_xywh(track['bbox']))
                    ret.append(track)
                    used_ids.add(track['tracking_id'])
                    matched_det_indices.add(i)

        if len(unmatched_dets) > 0 and len(unmatched_tracks) > 0:
            second_dets = [results[i] for i in unmatched_dets]
            second_tracks = [self.tracks[i] for i in unmatched_tracks]
            
            # Sort detections and tracks by score
            second_dets = sorted(second_dets, key=lambda x: x['score'], reverse=True)
            second_tracks = sorted(second_tracks, key=lambda x: x['score'], reverse=True)

            # Apply stricter threshold for second matching
            strict_threshold = 0.5 # Adjust this value as needed
            
            for det, track in zip(second_dets, second_tracks):
                if track['tracking_id'] not in used_ids and det['score'] > strict_threshold:
                    iou = self.iou(det['bbox'], track['bbox'])
                    if iou > 0.3:  # Apply stricter IOU threshold
                        track['tracking_id'] = track['tracking_id']
                        track['age'] = 1
                        track['active'] = track['active'] + 1
                        track['mean'], track['covariance'] = self.kalman_filter.update(
                            track['mean'], track['covariance'], self.tlwh_to_xywh(det['bbox']))
                        ret.append(track)
                        used_ids.add(track['tracking_id'])

            # Handle remaining unmatched detections
            for i in range(len(second_dets)):
                if i >= len(second_tracks):
                    track = second_dets[i]
                    if track['score'] > 0.6:  # Increase threshold for new tracks
                        while self.id_count in used_ids:
                            self.id_count += 1
                        track['tracking_id'] = self.id_count
                        track['age'] = 1
                        track['active'] = 1
                        track['mean'], track['covariance'] = self.kalman_filter.initiate(self.tlwh_to_xywh(track['bbox']))
                        ret.append(track)
                        used_ids.add(track['tracking_id'])

            # Handle remaining unmatched tracks
            for i in range(len(second_tracks)):
                if i >= len(second_dets):
                    track = second_tracks[i]
                    if track['age'] < self.opt.max_age and track['tracking_id'] not in used_ids:
                        if track['score'] > 0.4:  # Add score threshold for maintaining tracks
                            track['age'] += 1
                            track['active'] = 0
                            bbox = track['bbox']
                            ct = track['ct']
                            v = [0, 0]
                            track['bbox'] = [bbox[0] + v[0], bbox[1] + v[1], bbox[2] + v[0], bbox[3] + v[1]]
                            track['ct'] = [ct[0] + v[0], ct[1] + v[1]]
                            track['mean'], track['covariance'] = self.kalman_filter.predict(track['mean'], track['covariance'])
                            ret.append(track)
                            used_ids.add(track['tracking_id'])

        for i in unmatched_tracks:
            track = self.tracks[i]
            if track['age'] < self.opt.max_age and track['tracking_id'] not in used_ids:
                track['age'] += 1
                track['active'] = 0
                bbox = track['bbox']
                ct = track['ct']
                v = [0, 0]
                track['bbox'] = [bbox[0] + v[0], bbox[1] + v[1], bbox[2] + v[0], bbox[3] + v[1]]
                track['ct'] = [ct[0] + v[0], ct[1] + v[1]]
                track['mean'], track['covariance'] = self.kalman_filter.predict(track['mean'], track['covariance'])
                ret.append(track)
                used_ids.add(track['tracking_id'])

        self.tracks = ret
        return self.post_process(ret)
    
    def post_process(self, tracks):
        frame_dict = {}
        for track in tracks:
            frame = track['frame']
            if frame not in frame_dict:
                frame_dict[frame] = {}
            
            if track['tracking_id'] in frame_dict[frame]:
                if track['score'] > frame_dict[frame][track['tracking_id']]['score']:
                    frame_dict[frame][track['tracking_id']] = track
            else:
                frame_dict[frame][track['tracking_id']] = track
        
        final_tracks = []
        for frame in sorted(frame_dict.keys()):
            final_tracks.extend(list(frame_dict[frame].values()))
        
        return final_tracks
    
    def remove_duplicates(self, results):
        unique_results = {}
        for res in results:
            key = (res['bbox'][0], res['bbox'][1], res['bbox'][2], res['bbox'][3])
            if key not in unique_results or res['score'] > unique_results[key]['score']:
                unique_results[key] = res
        return list(unique_results.values())
   
    def iou_distance(self, atracks, btracks):
        """
        Compute cost based on IoU
        :type atracks: list[STrack]
        :type btracks: list[STrack]
         :rtype cost_matrix np.ndarray
        """
        if (len(atracks) > 0 and isinstance(atracks[0], np.ndarray)) or (len(btracks) > 0 and isinstance(btracks[0], np.ndarray)):
            atlbrs = atracks
            btlbrs = btracks
        else:
            atlbrs = [track['bbox'] for track in atracks]
            btlbrs = [track['bbox'] for track in btracks]
        _ious = self.ious(atlbrs, btlbrs)
        cost_matrix = 1 - _ious
        return cost_matrix
   
    def ious(self, atlbrs, btlbrs):
      """
      Compute cost based on IoU
      :type atlbrs: list[tlbr] | np.ndarray
      :type atlbrs: list[tlbr] | np.ndarray

      :rtype ious np.ndarray
      """
      ious = np.zeros((len(atlbrs), len(btlbrs)), dtype=np.float64)
      if ious.size == 0:
          return ious

      ious = bbox_ious(
          np.ascontiguousarray(atlbrs, dtype=np.float64),
          np.ascontiguousarray(btlbrs, dtype=np.float64)
      )

      return ious
   
    def iou(self, bbox1, bbox2):
        """
        Calculates the intersection-over-union of two bounding boxes.
        """
        bbox1 = [float(x) for x in bbox1]
        bbox2 = [float(x) for x in bbox2]

        (x0_1, y0_1, x1_1, y1_1) = bbox1
        (x0_2, y0_2, x1_2, y1_2) = bbox2

        # Calculate the (y1, x1, y2, x2) coordinates of the intersection of box1 and box2.
        x1 = max(x0_1, x0_2)
        y1 = max(y0_1, y0_2)
        x2 = min(x1_1, x1_2)
        y2 = min(y1_1, y1_2)

        if x1 >= x2 or y1 >= y2:
            return 0.0

        # Calculate the area of intersection rectangle.
        inter_area = (x2 - x1) * (y2 - y1)

        # Calculate the area of both the prediction and ground-truth rectangles.
        bbox1_area = (x1_1 - x0_1) * (y1_1 - y0_1)
        bbox2_area = (x1_2 - x0_2) * (y1_2 - y0_2)

        # Calculate the intersection over union by taking the intersection area and
        # dividing it by the sum of prediction + ground-truth areas - the intersection area.
        iou = inter_area / float(bbox1_area + bbox2_area - inter_area)

        return iou

    def embedding_distance(self, tracks, detections, metric='cosine'):
        """
        :param tracks: list[STrack]
        :param detections: list[BaseTrack]
        :param metric:
        :return: cost_matrix np.ndarray
        """
        # Ensure both arrays are not empty
        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)), dtype=np.float64)

        # Convert to numpy arrays if not already
        det_features = np.asarray(detections, dtype=np.float64)
        track_features = np.asarray(tracks, dtype=np.float64)
       
        # Ensure both features are at least 2D arrays
        if det_features.ndim == 1:
            det_features = det_features.reshape(1, -1)
        if track_features.ndim == 1:
            track_features = track_features.reshape(1, -1)
       
        # Ensure both feature arrays have the same number of columns
        if det_features.shape[1] != track_features.shape[1]:
            max_len = max(det_features.shape[1], track_features.shape[1])
            pad_size = max_len - min(det_features.shape[1], track_features.shape[1])
            if det_features.shape[1] < max_len:
                det_features = np.pad(det_features, ((0, 0), (0, pad_size)), mode='constant')
            else:
                track_features = np.pad(track_features, ((0, 0), (0, pad_size)), mode='constant')
       
        # Calculate the cost matrix using the specified metric
        cost_matrix = np.maximum(0.0, cdist(track_features, det_features, metric))  # Normalized features
        return cost_matrix

    @staticmethod
    def tlwh_to_xywh(tlwh):
        """Convert bounding box to format `(center x, center y, width,
        height)`.
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        return ret

    def fuse_motion(self, kf, cost_matrix, tracks, detections, only_position=False, lambda_=0.98):
        if cost_matrix.size == 0:
            return cost_matrix

        gating_dim = 2 if only_position else 4
        gating_threshold = 20
        measurements = np.asarray([self.tlwh_to_xywh(det['bbox']) for det in detections])

        if len(measurements) == 0:
            return cost_matrix

        for row, track in enumerate(tracks):
            gating_distance = kf.gating_distance(
                track['mean'], track['covariance'], measurements[:, :gating_dim], only_position, metric='maha')
            cost_matrix[row, gating_distance > gating_threshold] = np.inf
            cost_matrix[row] = lambda_ * cost_matrix[row] + (1 - lambda_) * gating_distance
        return cost_matrix

def greedy_assignment(dist):
    matched_indices = []
    if dist.shape[1] == 0:
        return np.array(matched_indices, np.int32).reshape(-1, 2)
    for i in range(dist.shape[0]):
        j = dist[i].argmin()
        if dist[i][j] < 1e16:
            dist[:, j] = 1e18
            matched_indices.append([i, j])
    return np.array(matched_indices, np.int32).reshape(-1, 2)

def linear_assignment(cost_matrix, thresh):
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
    matches, unmatched_a, unmatched_b = [], [], []
    cost, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
    for ix, mx in enumerate(x):
        if mx >= 0:
            matches.append([ix, mx])
    unmatched_a = np.where(x < 0)[0]
    unmatched_b = np.where(y < 0)[0]
    matches = np.asarray(matches)
    return matches, unmatched_a, unmatched_b
