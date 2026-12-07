from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import _init_paths

import os
import sys
import cv2
import json
import copy
import numpy as np
from opts import opts
from detector import Detector

image_ext = ['jpg', 'jpeg', 'png', 'webp']
video_ext = ['mp4', 'mov', 'avi', 'mkv', 'mp4v']
time_stats = ['tot', 'load', 'pre', 'net', 'dec', 'post', 'merge', 'display']

def demo(opt):
    os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpus_str
    opt.debug = max(opt.debug, 1)
    detector = Detector(opt)

    # Determine whether input is video or image sequence
    if opt.demo == 'webcam' or \
       opt.demo[opt.demo.rfind('.') + 1:].lower() in video_ext:
        is_video = True
        cam = cv2.VideoCapture(0 if opt.demo == 'webcam' else opt.demo)
        if not cam.isOpened():
            print("VideoCapture not opened. Check file path or device availability.")
            sys.exit(1)
        # Get original video resolution
        frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    else:
        is_video = False
        if os.path.isdir(opt.demo):
            image_names = []
            ls = os.listdir(opt.demo)
            for file_name in sorted(ls):
                ext = file_name[file_name.rfind('.') + 1:].lower()
                if ext in image_ext:
                    image_names.append(os.path.join(opt.demo, file_name))
            # 이미지 시퀀스에서 첫 이미지를 읽어 해상도 파악
            if len(image_names) > 0:
                first_img = cv2.imread(image_names[0])
                frame_height, frame_width = first_img.shape[:2]
            else:
                print("No valid image files found in the directory.")
                sys.exit(1)
        else:
            # 단일 이미지
            single_img = cv2.imread(opt.demo)
            if single_img is None:
                print("Image not found or invalid:", opt.demo)
                sys.exit(1)
            frame_height, frame_width = single_img.shape[:2]
            image_names = [opt.demo]

    out = None
    out_name = opt.demo[opt.demo.rfind('/') + 1:]
    print('out_name', out_name)

    # Initialize output video with high quality settings
    if opt.save_video:
        # Try a codec with better quality/compatibility
        # If 'avc1' does not work, try 'mp4v', 'X264', 'MJPG' or 'XVID'
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        output_path = '/home/yhs/Documents/centrack/results/{}.mp4'.format(opt.exp_id + '_' + out_name)
        out = cv2.VideoWriter(output_path, fourcc, opt.save_framerate, (frame_width, frame_height))
        if not out.isOpened():
            print("VideoWriter not opened with 'avc1'. Trying 'mp4v'")
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, opt.save_framerate, (frame_width, frame_height))
            if not out.isOpened():
                print("VideoWriter still not opened. Check codecs or permissions:", output_path)
                sys.exit(1)

    if opt.debug < 5:
        detector.pause = False

    cnt = 0
    results = {}

    while True:
        if is_video:
            ret_read, img = cam.read()
            if not ret_read or img is None:
                save_and_exit(opt, out, results, out_name)
        else:
            if cnt < len(image_names):
                img = cv2.imread(image_names[cnt])
                if img is None:
                    print("Could not read image:", image_names[cnt])
                    save_and_exit(opt, out, results, out_name)
            else:
                save_and_exit(opt, out, results, out_name)
        cnt += 1

        # skip the first X frames of the video
        if cnt < opt.skip_first:
            continue

        cv2.imshow('input', img)
        if cv2.waitKey(1) == 27:  # ESC to quit
            save_and_exit(opt, out, results, out_name)
            return

        # track or detect the image
        ret = detector.run(img, 0.7)

        # log run time
        time_str = 'frame {} |'.format(cnt)
        for stat in time_stats:
            time_str = time_str + '{} {:.3f}s |'.format(stat, ret[stat])
        print(time_str)

        # results[cnt] is a list of dicts:
        # [{'bbox': [x1, y1, x2, y2], 'tracking_id': id, 'category_id': c, ...}]
        results[cnt] = ret['results']

        # save debug image to video
        if opt.save_video:
            if ret['generic'] is not None and len(ret['generic'].shape) == 3:
                # Assuming ret['generic'] is the same size as img, which is frame_width x frame_height
                frame = ret['generic']
                if (frame.shape[1], frame.shape[0]) != (frame_width, frame_height):
                    frame = cv2.resize(frame, (frame_width, frame_height))
                out.write(frame)
            else:
                print("Invalid frame, not writing to video.")

    # If loop ends normally
    save_and_exit(opt, out, results, out_name)

def save_and_exit(opt, out=None, results=None, out_name=''):
    if opt.save_results and (results is not None):
        save_dir = '../results/{}_results.json'.format(opt.exp_id + '_' + out_name)
        print('saving results to', save_dir)
        json.dump(_to_list(copy.deepcopy(results)),
                  open(save_dir, 'w'))
    if opt.save_video and out is not None:
        out.release()
    sys.exit(0)

def _to_list(results):
    for img_id in results:
        for t in range(len(results[img_id])):
            for k in results[img_id][t]:
                if isinstance(results[img_id][t][k], (np.ndarray, np.float32)):
                    results[img_id][t][k] = results[img_id][t][k].tolist()
    return results

if __name__ == '__main__':
    opt = opts().init()
    demo(opt)
