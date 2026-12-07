import numpy as np
# from scipy.optimize import linear_sum_assignment as linear_assignment
import torch
from model.Similarity_attn_per import TransformerSimilarityModel
import copy
from scipy.spatial.distance import cdist
from cython_bbox import bbox_overlaps as bbox_ious
from model.kalman_filter import KalmanFilter
from model import kalman_filter
import lap

def gate(cost_matrix, emb_cost, threshold=None):
    """
    :param cost_matrix: np.ndarray
    :param emb_cost: np.ndarray
    :param threshold: float
    :return: cost_matrix np.ndarray
    """
    if cost_matrix.size == 0:
        return cost_matrix
    index = emb_cost > 40
    cost_matrix[index] = 1e18
    
    return cost_matrix

class Tracker(object):
    def __init__(self, opt):
        self.opt = opt
        self.reset()
        self.similarity_model = TransformerSimilarityModel(opt, pretrained=True)
        self.kalman_filter = KalmanFilter()
        self.to_xywh = self._to_xywh  # self.to_xywh 정의

    def init_track(self, results):
        for item in results:
            if item['score'] > self.opt.new_thresh:
                self.id_count += 1
                item['active'] = 1
                item['age'] = 1
                item['tracking_id'] = self.id_count
                if 'ct' not in item:
                    bbox = item['bbox']
                    item['ct'] = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
                item['mean'], item['covariance'] = self.kalman_filter.initiate(self.tlwh_to_xywh(item['bbox']))
                self.tracks.append(item)
    @staticmethod
    def _to_xywh(tlwh):
        """Convert bounding box to format `(center x, center y, width,
        height)`.
        """
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        return ret
    
    def reset(self):
        self.id_count = 0
        self.tracks = []

    def step(self, results, image, pre_image, public_det=None):
        N = len(results)
        M = len(self.tracks)

        if pre_image is None:
            pre_image = image.copy()

        dets = np.array([det['ct'] + det['tracking'] for det in results], np.float32)  # N x 2
        track_size = np.array([((track['bbox'][2] - track['bbox'][0]) * (track['bbox'][3] - track['bbox'][1])) for track in self.tracks], np.float32)  # M
        track_cat = np.array([track['class'] for track in self.tracks], np.int32)  # M
        item_size = np.array([((item['bbox'][2] - item['bbox'][0]) * (item['bbox'][3] - item['bbox'][1])) for item in results], np.float32)  # N
        item_cat = np.array([item['class'] for item in results], np.int32)  # N
        tracks = np.array([pre_det['ct'] for pre_det in self.tracks], np.float32)  # M x 2

        # 칼만 필터 예측
        for track in self.tracks:
            track['mean'], track['covariance'] = self.kalman_filter.predict(track['mean'], track['covariance'])

        # IoU 거리 계산
        iou_cost = self.iou_distance(self.tracks, results)
        # 특징 임베딩 거리 계산
        cur_anns = np.array([det['bbox'] for det in results])
        pre_anns = np.array([track['bbox'] for track in self.tracks])
        features = self.similarity_model(image, pre_image, cur_anns, pre_anns)
        det_features = features['cur_features'][0].cpu().numpy()
        track_features = features['pre_features'][0].cpu().numpy()
        emb_cost = self.embedding_distance(track_features, det_features)
        dists_emb = self.fuse_motion(self.kalman_filter, emb_cost, self.tracks, results)
        if dists_emb.size != 0:
            dists = gate(iou_cost, dists_emb)
        else:
            dists = iou_cost
        # 크기 불일치 문제 해결을 위해 배열 크기 조정
        if M > 0:
            track_size = np.expand_dims(track_size, axis=0)
            track_cat = np.expand_dims(track_cat, axis=0)
        if N > 0:
            item_size = np.expand_dims(item_size, axis=1)
            item_cat = np.expand_dims(item_cat, axis=1)

        if dists.shape[0] > 0 and dists.shape[1] > 0:
            cost_threshold = 10
            track_size = np.tile(track_size, (N, 1))
            item_size = np.tile(item_size, (1, M))
            track_cat = np.tile(track_cat, (N, 1))
            item_cat = np.tile(item_cat, (1, M))
            # invalid = ((cost_matrix.T > track_size) + (cost_matrix.T > item_size) + (item_cat != track_cat)) > 0
            invalid = ((dists.T > cost_threshold)+ (item_cat != track_cat))> 0
            dists = dists.T + invalid * 1e18
        else:
            dists = np.zeros((N, M), dtype=np.float32) + 1e18

        if self.opt.hungarian:
            item_score = np.array([item['score'] for item in results], np.float32)  # N
            dists[dists > 1e18] = 1e18
            matched_indices = linear_assignment(dists)
        else:
            matched_indices, unmatched_dets, unmatched_tracks = linear_assignment(dists, thresh=0.7)
        
        if len(matched_indices) == 0:
            unmatched_dets = list(range(dets.shape[0]))
            unmatched_tracks = list(range(tracks.shape[0]))
        else:
            unmatched_dets = [d for d in range(dets.shape[0]) if not (d in matched_indices[:, 0])]
            unmatched_tracks = [d for d in range(tracks.shape[0]) if not (d in matched_indices[:, 1])]

        if self.opt.hungarian:
            matches = []
            for m in matched_indices:
                if dists[m[0], m[1]] > 1e16:
                    unmatched_dets.append(m[0])
                    unmatched_tracks.append(m[1])
                else:
                    matches.append(m)
            matches = np.array(matches).reshape(-1, 2)
        else:
            matches = matched_indices

        ret = []
        for m in matches:
            track = results[m[0]]
            track['tracking_id'] = self.tracks[m[1]]['tracking_id']
            track['age'] = 1
            track['active'] = self.tracks[m[1]]['active'] + 1
            track['mean'], track['covariance'] = self.kalman_filter.update(self.tracks[m[1]]['mean'], self.tracks[m[1]]['covariance'], self.tlwh_to_xywh(track['bbox']))
            ret.append(track)

        for i in unmatched_dets:
            track = results[i]
            if track['score'] > self.opt.new_thresh:
                self.id_count += 1
                track['tracking_id'] = self.id_count
                track['age'] = 1
                track['active'] = 1
                track['mean'], track['covariance'] = self.kalman_filter.initiate(self.tlwh_to_xywh(track['bbox']))
                ret.append(track)

        for i in unmatched_tracks:
            track = self.tracks[i]
            if track['age'] < self.opt.max_age:
                track['age'] += 1
                track['active'] = 0
                bbox = track['bbox']
                ct = track['ct']
                v = [0, 0]
                track['bbox'] = [bbox[0] + v[0], bbox[1] + v[1], bbox[2] + v[0], bbox[3] + v[1]]
                track['ct'] = [ct[0] + v[0], ct[1] + v[1]]
                track['mean'], track['covariance'] = self.kalman_filter.predict(track['mean'], track['covariance'])
                ret.append(track)

        self.tracks = ret
        return ret

    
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
      gating_threshold = 80
      # measurements = np.asarray([det.to_xyah() for det in detections])
      # measurements = np.asarray([det['bbox'] for det in detections])  # bbox 정보 추출
      measurements = np.asarray([self.tlwh_to_xywh(det['bbox']) for det in detections])  # bbox 정보 추출
      for row, track in enumerate(tracks):
          gating_distance = kf.gating_distance(
              track['mean'], track['covariance'], measurements, only_position, metric='maha')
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

