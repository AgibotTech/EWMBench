from pathlib import Path
import os
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import cv2
from PIL import Image
from tqdm import tqdm


def cal_ssim(gt_img, pd_img):
    return structural_similarity(gt_img, pd_img, channel_axis=-1)


def _frame_paths(folder):
    frames = {}
    for path in Path(folder).glob("frame_*"):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"} or not path.is_file():
            continue
        if path.stem in frames:
            raise ValueError(f"Duplicate frame {path.stem} in {folder}")
        frames[path.stem] = path
    if not frames:
        raise ValueError(f"No frames found in {folder}")
    return frames


def compute_basic_metrics(gt_path, pd_path, metric_names=["psnr", "ssim"]):

    metric_funcs = dict({
        "psnr": peak_signal_noise_ratio,
        "ssim": cal_ssim,
    })
    res = dict()
    for _ in metric_names:
        assert(_ in metric_funcs)
        res.update({_: dict()})
    
    for task_id in sorted(os.listdir(pd_path)):
        task_path = os.path.join(pd_path, task_id)
        
        for _ in metric_names:
            res[_][task_id] = {}

        for episode_id in tqdm(sorted(os.listdir(task_path))):
            if episode_id.endswith(('.png', '.json')): 
                continue
            
            for _ in metric_names:
                res[_][task_id][episode_id] = {}

            reference = _frame_paths(os.path.join(gt_path, task_id, episode_id, "video"))
            n_frames = len(reference)

            gid_list = sorted(os.listdir(os.path.join(task_path, episode_id)))
            for gid in gid_list:
                folder = os.path.join(task_path, episode_id, gid, "video")
                predicted = _frame_paths(folder)
                if predicted.keys() != reference.keys():
                    mismatch = min(predicted.keys() ^ reference.keys())
                    raise ValueError(f"Unpaired frame {mismatch} for {folder}")
                cur_metrics = dict()
                for name in sorted(reference):
                    with Image.open(predicted[name]) as pred, Image.open(reference[name]) as ref:
                        pd_img = np.asanyarray(pred)
                        gt_img = np.asanyarray(ref)
                    if pd_img.shape != gt_img.shape:
                        pd_img = cv2.resize(pd_img, dsize=tuple(gt_img.shape[:2][::-1]), interpolation=cv2.INTER_CUBIC)
                    for _ in metric_names:
                        if _ not in cur_metrics:
                            cur_metrics.update({_: 0.0})
                        cur_metrics[_] += metric_funcs[_](gt_img, pd_img)
                for _ in metric_names:
                    res[_][task_id][episode_id].update({gid: cur_metrics[_]/n_frames})
    
    return res
