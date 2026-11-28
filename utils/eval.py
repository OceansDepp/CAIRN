import torch
import random
import sys
sys.path.append('.')
from utils.box_utils import box3d_iou, construct_bbox_corners
import re
from collections import defaultdict, OrderedDict
import json
import os
import numpy as np
from scipy.optimize import linear_sum_assignment

from utils.helper import clean_answer, answer_match, scanrefer_get_unique_multiple_lookup

# Fallbacks, used only when a scorer is called without a config (e.g. from a notebook).
_ANNO_ROOT = os.environ.get("ANNO_ROOT", "annotations")
default_instance_attr_file = os.path.join(_ANNO_ROOT, "scannet_mask3d_val_attributes.pt")

def calc_scanrefer_score(preds, config=None):
    instance_attribute_file = config.val_file_dict['scanrefer'][2] if config is not None else default_instance_attr_file
    scannet_attribute_file = config.gt_val_attr_file if config is not None else os.path.join(_ANNO_ROOT, "scannet_val_attributes.pt")

    instance_attrs = torch.load(instance_attribute_file, map_location='cpu')
    scannet_attrs = torch.load(scannet_attribute_file, map_location='cpu')

    unique_multiple_lookup = scanrefer_get_unique_multiple_lookup(config)

    iou25_acc = 0
    iou50_acc = 0
    unique_iou25_acc = 0
    unique_iou50_acc = 0
    unique_all = 0
    multiple_iou25_acc = 0
    multiple_iou50_acc = 0
    multiple_all = 0

    # count_list = [0] * 150
    # iou25_acc_list = [0] * 150
    # iou50_acc_list = [0] * 150
    id_format = "<OBJ\\d{3}>"

    for i, output in enumerate(preds):
        scene_id = output["scene_id"]
        obj_id = output["gt_id"]
        instance_locs = instance_attrs[scene_id]["locs"]
        scannet_locs = scannet_attrs[scene_id]["locs"]
        unique_multiple = unique_multiple_lookup[scene_id][str(obj_id)]
        if unique_multiple == 0:
            unique_all += 1
        else:
            multiple_all += 1
        pred = output["pred"]
        instance_num = instance_locs.shape[0]
        pred_id = 0
        for match in re.finditer(id_format, pred):
            idx = match.start()
            cur_id = int(pred[idx+4:idx+7])
            if cur_id < instance_num:
                pred_id = cur_id
                break
        pred_locs = instance_locs[pred_id].tolist()
        gt_locs = scannet_locs[obj_id].tolist()
        pred_corners = construct_bbox_corners(pred_locs[:3], pred_locs[3:])
        gt_corners = construct_bbox_corners(gt_locs[:3], gt_locs[3:])
        iou = box3d_iou(pred_corners, gt_corners)
        if iou >= 0.25:
            iou25_acc += 1
            if unique_multiple == 0:
                unique_iou25_acc += 1
            else:
                multiple_iou25_acc += 1
            # iou25_acc_list[scannet_locs.shape[0]] += 1
        if iou >= 0.5:
            iou50_acc += 1
            if unique_multiple == 0:
                unique_iou50_acc += 1
            else:
                multiple_iou50_acc += 1
            # iou50_acc_list[scannet_locs.shape[0]] += 1
        # count_list[scannet_locs.shape[0]] += 1

    val_scores = {
        '[scanrefer] Acc@0.25': float(iou25_acc) / len(preds),
        '[scanrefer] Acc@0.50': float(iou50_acc) / len(preds),
        '[scanrefer] Unique Acc@0.25': float(unique_iou25_acc) / unique_all,
        '[scanrefer] Unique Acc@0.50': float(unique_iou50_acc) / unique_all,
        '[scanrefer] Multiple Acc@0.25': float(multiple_iou25_acc) / multiple_all,
        '[scanrefer] Multiple Acc@0.50': float(multiple_iou50_acc) / multiple_all
    }

    return val_scores


def calc_referit3d_score(preds, eval_name, config=None):
    acc, easy_acc, hard_acc, view_dep_acc, view_indep_acc = 0, 0, 0, 0, 0
    easy_num, hard_num, dep_num, indep_num = 0, 0, 0, 0
    scannet_attribute_file = config.gt_val_attr_file if config is not None else os.path.join(_ANNO_ROOT, "scannet_val_attributes.pt")
    scannet_attrs = torch.load(scannet_attribute_file, map_location='cpu')
    
    id_format = "<OBJ\\d{3}>"

    for i, output in enumerate(preds):
        scene_id = output["scene_id"]
        gt_id = output["gt_id"]
        pred = output["pred"]
        easy_hard, dep_indep = output['type_info'].split('_')
        gt_num = len(scannet_attrs[scene_id]['locs'])
        pred_id = 0
        for match in re.finditer(id_format, pred):
            idx = match.start()
            cur_id = int(pred[idx+4:idx+7])
            if cur_id < gt_num:
                pred_id = cur_id
                break
        if easy_hard == 'easy':
            easy_num += 1
        else:
            hard_num += 1
        if dep_indep == 'dep':
            dep_num += 1
        else:
            indep_num += 1
        if pred_id == gt_id:
            acc += 1
            if easy_hard == 'easy':
                easy_acc += 1
            else:
                hard_acc += 1
            if dep_indep == 'dep':
                view_dep_acc += 1
            else:
                view_indep_acc += 1

    val_scores = {
        f'[{eval_name}] Overall Acc': float(acc) / len(preds),
        f'[{eval_name}] Easy Acc': float(easy_acc) / easy_num,
        f'[{eval_name}] Hard Acc': float(hard_acc) / hard_num,
        f'[{eval_name}] View Dep Acc': float(view_dep_acc) / dep_num,
        f'[{eval_name}] View Indep Acc': float(view_indep_acc) / indep_num
    }

    return val_scores


def calc_multi3dref_score(preds, config=None):
    instance_attribute_file = config.val_file_dict['multi3dref'][2] if config is not None else default_instance_attr_file
    scannet_attribute_file = config.gt_val_attr_file if config is not None else os.path.join(_ANNO_ROOT, "scannet_val_attributes.pt")

    instance_attrs = torch.load(instance_attribute_file, map_location='cpu')
    scannet_attrs = torch.load(scannet_attribute_file, map_location='cpu')
    id_format = "<OBJ\\d{3}>"

    evaluation_types = {"zt_w_d": 0, "zt_wo_d": 1, "st_w_d": 2, "st_wo_d": 3, "mt": 4}
    eval_type_mask = np.empty(len(preds), dtype=np.uint8)
    # iou_25_f1_scores = np.empty(len(preds), dtype=np.float32)
    # iou_50_f1_scores = np.empty(len(preds), dtype=np.float32)
    iou_25_f1_scores = defaultdict(list)
    iou_50_f1_scores = defaultdict(list)

    for i, pred in enumerate(preds):
        scene_id = pred['scene_id']
        obj_id = pred['gt_id']
        gt_ids = pred['ref_captions']
        pred_sentence = pred['pred']
        instance_locs = instance_attrs[scene_id]["locs"]
        scannet_locs = scannet_attrs[scene_id]["locs"]
        instance_num = instance_locs.shape[0]
        pred_ids = []
        for match in re.finditer(id_format, pred_sentence):
            idx = match.start()
            cur_id = int(pred_sentence[idx+4:idx+7])
            if cur_id < instance_num:
                pred_ids.append(cur_id)
        eval_type = pred['type_info']
        eval_type_mask[i] = evaluation_types[eval_type]
        iou_25_f1, iou_50_f1 = 0, 0
        if eval_type in ['zt_wo_d', 'zt_w_d']:
            if len(pred_ids) == 0:
                iou_25_f1 = iou_50_f1 = 1
            else:
                iou_25_f1 = iou_50_f1 = 0
        else:
            pred_corners_list = []
            gt_corners_list = []
            for pred_id in pred_ids:
                pred_locs = instance_locs[pred_id].tolist()
                pred_corners_list.append(construct_bbox_corners(pred_locs[:3], pred_locs[3:]))
            for gt_id in gt_ids:
                gt_locs = scannet_locs[gt_id].tolist()
                gt_corners_list.append(construct_bbox_corners(gt_locs[:3], gt_locs[3:]))
            square_matrix_len = max(len(pred_ids), len(gt_ids))
            iou_matrix = np.zeros(shape=(square_matrix_len, square_matrix_len), dtype=np.float32)
            for pred_idx, pred_corners in enumerate(pred_corners_list):
                for gt_idx, gt_corners in enumerate(gt_corners_list):
                    iou_matrix[pred_idx, gt_idx] = box3d_iou(pred_corners, gt_corners)
            iou_25_tp = 0
            iou_50_tp = 0
            row_idx, col_idx = linear_sum_assignment(iou_matrix * -1)
            for ii in range(len(pred_ids)):
                iou = iou_matrix[row_idx[ii], col_idx[ii]]
                if iou >= 0.25:
                    iou_25_tp += 1
                if iou >= 0.5:
                    iou_50_tp += 1
            iou_25_f1 = 2 * iou_25_tp / (len(pred_ids) + len(gt_ids))
            iou_50_f1 = 2 * iou_50_tp / (len(pred_ids) + len(gt_ids))
        iou_25_f1_scores['all'].append(iou_25_f1)
        iou_50_f1_scores['all'].append(iou_50_f1)
        iou_25_f1_scores[eval_type].append(iou_25_f1)
        iou_50_f1_scores[eval_type].append(iou_50_f1)

    val_scores = {}
    for k in iou_25_f1_scores.keys():
        val_scores[f"[multi3dref] {k} F1@0.25"] = np.mean(iou_25_f1_scores[k])
        val_scores[f"[multi3dref] {k} F1@0.50"] = np.mean(iou_50_f1_scores[k])
    return val_scores


def calc_scan2cap_score(preds, tokenizer, scorers, config=None):
    instance_attribute_file = config.val_file_dict['scan2cap'][2] if config is not None else default_instance_attr_file
    scannet_attribute_file = config.gt_val_attr_file if config is not None else os.path.join(_ANNO_ROOT, "scannet_val_attributes.pt")

    instance_attrs = torch.load(instance_attribute_file, map_location='cpu')
    scannet_attrs = torch.load(scannet_attribute_file, map_location='cpu')

    gt_dict = json.load(open(config.scan2cap_val_corpus_file if config is not None else os.path.join(_ANNO_ROOT, "scan2cap_val_corpus.json")))
    tmp_preds_iou25 = {}
    tmp_preds_iou50 = {}
    tmp_targets = {}
    for pred in preds:
        scene_id = pred['scene_id']
        pred_id = pred['pred_id']
        gt_id = pred['gt_id']
        pred_locs = instance_attrs[scene_id]['locs'][pred_id].tolist()
        gt_locs = scannet_attrs[scene_id]['locs'][gt_id].tolist()
        pred_corners = construct_bbox_corners(pred_locs[:3], pred_locs[3:])
        gt_corners = construct_bbox_corners(gt_locs[:3], gt_locs[3:])
        iou = box3d_iou(pred_corners, gt_corners)
        key = f"{scene_id}|{gt_id}"
        if iou >= 0.25:
            tmp_preds_iou25[key] = [{'caption': f"sos {pred['pred']} eos".replace('\n', ' ')}]
        else:
            tmp_preds_iou25[key] = [{'caption': f"sos eos"}]
        if iou >= 0.5:
            tmp_preds_iou50[key] = [{'caption': f"sos {pred['pred']} eos".replace('\n', ' ')}]
        else:
            tmp_preds_iou50[key] = [{'caption': f"sos eos"}]
        tmp_targets[key] = [{'caption': caption} for caption in gt_dict[key]]
    
    missing_keys = gt_dict.keys() - tmp_targets.keys()

    for missing_key in missing_keys:
        tmp_preds_iou25[missing_key] = [{'caption': "sos eos"}]
        tmp_preds_iou50[missing_key] = [{'caption': "sos eos"}]
        tmp_targets[missing_key] = [{'caption': caption} for caption in gt_dict[missing_key]]
    
    tmp_preds_iou25 = tokenizer.tokenize(tmp_preds_iou25)
    tmp_preds_iou50 = tokenizer.tokenize(tmp_preds_iou50)
    tmp_targets = tokenizer.tokenize(tmp_targets)
    val_scores = {}
    for scorer, method in scorers:
        score, scores = scorer.compute_score(tmp_targets, tmp_preds_iou25)
        if type(method) == list:
            for sc, scs, m in zip(score, scores, method):
                val_scores[f"[scan2cap] {m}@0.25"] = sc
        else:
            val_scores[f"[scan2cap] {method}@0.25"] = score
    for scorer, method in scorers:
        score, scores = scorer.compute_score(tmp_targets, tmp_preds_iou50)
        if type(method) == list:
            for sc, scs, m in zip(score, scores, method):
                val_scores[f"[scan2cap] {m}@0.50"] = sc
        else:
            val_scores[f"[scan2cap] {method}@0.50"] = score
    return val_scores


def _calc_qa_score(preds, tokenizer, scorers, tag="scanqa", config=None):
    val_scores = {}
    tmp_preds = {}
    tmp_targets = {}
    acc, refined_acc = 0, 0
    print("Total samples:", len(preds))
    for i, output in enumerate(preds):
        item_id = f"{output['scene_id']}_{output['gt_id']}_{output['qid']}_{i}"
        pred = output["pred"]
        if len(pred) > 1:
            if pred[-1] == '.':
                pred = pred[:-1]
            pred = pred[0].lower() + pred[1:]
        pred = clean_answer(pred)
        ref_captions = [clean_answer(caption) for caption in output['ref_captions']]
        ref_captions = output['ref_captions']
        tmp_acc, tmp_refined_acc = answer_match(pred, ref_captions)
        acc += tmp_acc
        refined_acc += tmp_refined_acc
        tmp_preds[item_id] = [{'caption': pred}]
        ref_captions = [p.replace("\n", " ").strip() for p in ref_captions]
        tmp_targets[item_id] = [{'caption': caption} for caption in ref_captions]
    tmp_preds = tokenizer.tokenize(tmp_preds)
    tmp_targets = tokenizer.tokenize(tmp_targets)
    acc = acc / len(preds)
    refined_acc = refined_acc / len(preds)
    val_scores[f"[{tag}] EM1"] = acc
    val_scores[f"[{tag}] EM1_refined"] = refined_acc
    for scorer, method in scorers:
        score, scores = scorer.compute_score(tmp_targets, tmp_preds)
        if type(method) == list:
            for sc, scs, m in zip(score, scores, method):
                val_scores[f"[{tag}] {m}"] = sc
        else:
            val_scores[f"[{tag}] {method}"] = score
    return val_scores


def calc_scanqa_score(preds, tokenizer, scorers, config=None):
    return _calc_qa_score(preds, tokenizer, scorers, tag="scanqa", config=config)


def calc_graph_relation_score(preds, tokenizer, scorers, config=None):
    return _calc_qa_score(preds, tokenizer, scorers, tag="graph_relation", config=config)


def calc_xr_qa_score(preds, tokenizer, scorers, config=None):
    return _calc_qa_score(preds, tokenizer, scorers, tag="xr_qa", config=config)


def calc_xr_scene_caption_score(preds, tokenizer, scorers, config=None):
    tmp_preds = {}
    tmp_targets = {}
    for i, output in enumerate(preds):
        item_id = f"{output['scene_id']}_{output['qid']}_{i}"
        pred = output["pred"].replace("\n", " ").strip()
        tmp_preds[item_id] = [{'caption': f"sos {pred} eos"}]
        ref_captions = [p.replace("\n", " ").strip() for p in output['ref_captions']]
        tmp_targets[item_id] = [{'caption': f"sos {cap} eos"} for cap in ref_captions]
    tmp_preds = tokenizer.tokenize(tmp_preds)
    tmp_targets = tokenizer.tokenize(tmp_targets)
    val_scores = {}
    for scorer, method in scorers:
        score, scores = scorer.compute_score(tmp_targets, tmp_preds)
        if type(method) == list:
            for sc, scs, m in zip(score, scores, method):
                val_scores[f"[xr_scene_caption] {m}"] = sc
        else:
            val_scores[f"[xr_scene_caption] {method}"] = score
    return val_scores


def calc_xr_embodied_planning_score(preds, tokenizer, scorers, config=None):
    return _calc_qa_score(preds, tokenizer, scorers, tag="xr_embodied_planning", config=config)


def calc_hm3drefer_mr_score(preds, config=None):
    id_format = r"<OBJ(\d+)>"
    attr_file = config.val_file_dict['hm3drefer_mr'][2] if config is not None else None
    instance_attrs = torch.load(attr_file, map_location='cpu') if attr_file else None

    correct = 0
    iou25_acc = 0
    iou50_acc = 0
    for output in preds:
        gt_id = int(output["gt_id"])
        pred = output["pred"]
        pred_id = None
        for match in re.finditer(id_format, pred):
            pred_id = int(match.group(1))
            break
        if pred_id is not None and pred_id == gt_id:
            correct += 1
        # IoU-based metrics when locs are available
        if instance_attrs is not None and pred_id is not None:
            scene_id = output["scene_id"]
            locs = instance_attrs[scene_id]["locs"]
            n = locs.shape[0]
            if pred_id < n and gt_id < n:
                pred_locs = locs[pred_id].tolist()
                gt_locs   = locs[gt_id].tolist()
                pred_corners = construct_bbox_corners(pred_locs[:3], pred_locs[3:])
                gt_corners   = construct_bbox_corners(gt_locs[:3],   gt_locs[3:])
                iou = box3d_iou(pred_corners, gt_corners)
                if iou >= 0.25:
                    iou25_acc += 1
                if iou >= 0.5:
                    iou50_acc += 1

    n = len(preds) if preds else 1
    val_scores = {"[hm3drefer_mr] accuracy": float(correct) / n}
    if instance_attrs is not None:
        val_scores["[hm3drefer_mr] Acc@0.25"] = float(iou25_acc) / n
        val_scores["[hm3drefer_mr] Acc@0.50"] = float(iou50_acc) / n
    return val_scores


def calc_hm3dcap_mr_score(preds, tokenizer, scorers, config=None):
    attr_file = config.val_file_dict['hm3dcap_mr'][2] if config is not None else None
    instance_attrs = torch.load(attr_file, map_location='cpu') if attr_file else None

    id_format = r"<OBJ(\d+)>"
    tmp_preds_iou25 = {}
    tmp_preds_iou50 = {}
    tmp_preds_all   = {}
    tmp_targets = {}
    for i, output in enumerate(preds):
        item_id = f"{output['scene_id']}_{output['qid']}_{i}"
        pred = output["pred"].replace("\n", " ").strip()
        ref_captions = [p.replace("\n", " ").strip() for p in output['ref_captions']]
        tmp_targets[item_id] = [{'caption': f"sos {cap} eos"} for cap in ref_captions]
        tmp_preds_all[item_id] = [{'caption': f"sos {pred} eos"}]
        # IoU-based filtering
        if instance_attrs is not None:
            scene_id = output["scene_id"]
            gt_id    = int(output["gt_id"])
            pred_id  = output.get("pred_id", None)
            if pred_id is None:
                for match in re.finditer(id_format, pred):
                    pred_id = int(match.group(1)); break
            locs = instance_attrs[scene_id]["locs"]
            iou = 0.0
            if pred_id is not None and pred_id < locs.shape[0] and gt_id < locs.shape[0]:
                pred_locs = locs[pred_id].tolist()
                gt_locs   = locs[gt_id].tolist()
                iou = box3d_iou(construct_bbox_corners(pred_locs[:3], pred_locs[3:]),
                                construct_bbox_corners(gt_locs[:3],   gt_locs[3:]))
            tmp_preds_iou25[item_id] = [{'caption': f"sos {pred} eos"}] if iou >= 0.25 else [{'caption': "sos eos"}]
            tmp_preds_iou50[item_id] = [{'caption': f"sos {pred} eos"}] if iou >= 0.50 else [{'caption': "sos eos"}]

    tmp_preds_all   = tokenizer.tokenize(tmp_preds_all)
    tmp_targets_tok = tokenizer.tokenize(tmp_targets)
    val_scores = {}
    for scorer, method in scorers:
        score, scores = scorer.compute_score(tmp_targets_tok, tmp_preds_all)
        if type(method) == list:
            for sc, scs, m in zip(score, scores, method):
                val_scores[f"[hm3dcap_mr] {m}"] = sc
        else:
            val_scores[f"[hm3dcap_mr] {method}"] = score
    if instance_attrs is not None:
        tmp_preds_iou25 = tokenizer.tokenize(tmp_preds_iou25)
        tmp_preds_iou50 = tokenizer.tokenize(tmp_preds_iou50)
        for scorer, method in scorers:
            for tag, tmp_p in [("@0.25", tmp_preds_iou25), ("@0.50", tmp_preds_iou50)]:
                score, scores = scorer.compute_score(tmp_targets_tok, tmp_p)
                if type(method) == list:
                    for sc, scs, m in zip(score, scores, method):
                        val_scores[f"[hm3dcap_mr] {m}{tag}"] = sc
                else:
                    val_scores[f"[hm3dcap_mr] {method}{tag}"] = score
    return val_scores


# ── HM3D Type I–V eval ────────────────────────────────────────────────────────

def _extract_mc_letter(text):
    """Extract first A/B/C/D from model output."""
    m = re.search(r'\b([A-D])\b', text.strip())
    if m:
        return m.group(1).upper()
    if text.strip() and text.strip()[0].upper() in 'ABCD':
        return text.strip()[0].upper()
    return ''


def _extract_yes_no(text):
    """Normalize Yes/No from model output."""
    t = text.strip().lower().rstrip('.')
    if t.startswith('yes'):
        return 'yes'
    if t.startswith('no'):
        return 'no'
    if 'yes' in t:
        return 'yes'
    if 'no' in t:
        return 'no'
    return t


def _extract_number(text):
    """Extract integer from model output; return None if not found."""
    m = re.search(r'\b(\d+)\b', text)
    if m:
        return int(m.group(1))
    word_map = {'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4,
                'five': 5, 'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}
    tl = text.lower()
    for w, n in word_map.items():
        if re.search(r'\b' + w + r'\b', tl):
            return n
    return None


def _calc_mc_score(preds, tag, extract_fn):
    """EM for multiple-choice types (I, III, IV, V)."""
    correct = 0
    for output in preds:
        pred_raw = output['pred'].strip()
        gt_raw   = output['ref_captions'][0].strip()
        pred_norm = extract_fn(pred_raw)
        gt_norm   = extract_fn(gt_raw)
        if pred_norm and pred_norm == gt_norm:
            correct += 1
    acc = correct / len(preds) if preds else 0.0
    return {f'[{tag}] EM': acc}


def _mean_relative_accuracy(pred, target, start, end, interval):
    num_pts = int((end - start) / interval + 2)
    conf_intervals = torch.linspace(start, end, steps=num_pts, dtype=torch.float64)
    accuracy = (abs(pred - target) / target) <= (1 - conf_intervals)
    return accuracy.to(conf_intervals.dtype).mean()


def calc_hm3d_typeI_score(preds, config=None):
    """Type I: object identification MC (A/B/C/D) — EM on letter."""
    return _calc_mc_score(preds, tag='hm3d_typeI', extract_fn=_extract_mc_letter)


def calc_hm3d_typeII_score(preds, config=None):
    """Type II: counting — Mean Relative Accuracy."""
    mra_sum = 0.0
    valid = 0
    for output in preds:
        pred_num = _extract_number(output['pred'])
        gt_num   = _extract_number(output['ref_captions'][0])
        if pred_num is None or gt_num is None or gt_num == 0:
            continue
        mra = _mean_relative_accuracy(
            torch.tensor(float(pred_num)),
            torch.tensor(float(gt_num)),
            start=0.50, end=0.95, interval=0.05,
        )
        mra_sum += mra.item()
        valid += 1
    score = mra_sum / valid if valid > 0 else 0.0
    return {'[hm3d_typeII] MRA': score}


def calc_hm3d_typeIII_score(preds, config=None):
    """Type III: existence Yes/No — EM."""
    return _calc_mc_score(preds, tag='hm3d_typeIII', extract_fn=_extract_yes_no)


def calc_hm3d_typeIV_score(preds, config=None):
    """Type IV: inter-room comparison A./B. — EM on letter."""
    return _calc_mc_score(preds, tag='hm3d_typeIV', extract_fn=_extract_mc_letter)




def calc_sqa3d_score(preds, tokenizer, scorers, config=None):
    val_scores = {}
    tmp_preds = {}
    tmp_targets = {}
    metrics = {
        'type0_count': 1e-10, 'type1_count': 1e-10, 'type2_count': 1e-10,
        'type3_count': 1e-10, 'type4_count': 1e-10, 'type5_count': 1e-10,
    }
    em_overall = 0
    em_refined_overall = 0
    em_type = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    em_refined_type = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    print("Total samples:", len(preds))
    for i, output in enumerate(preds):
        item_id = f"{output['scene_id']}_{output['gt_id']}_{output['qid']}_{i}"
        pred = output["pred"]
        if len(pred) > 1:
            if pred[-1] == '.':
                pred = pred[:-1]
            pred = pred[0].lower() + pred[1:]
        pred = clean_answer(pred)
        ref_captions = [clean_answer(caption) for caption in output['ref_captions']]
        em_flag, em_refined_flag = answer_match(pred, ref_captions)
        em_overall += em_flag
        em_refined_overall += em_refined_flag
        sqa_type = int(output['type_info'])
        em_type[sqa_type] += em_flag
        em_refined_type[sqa_type] += em_refined_flag
        metrics[f'type{sqa_type}_count'] += 1
        tmp_preds[item_id] = [{'caption': pred}]
        ref_captions = [p.replace("\n", " ").strip() for p in ref_captions]
        tmp_targets[item_id] = [{'caption': caption} for caption in ref_captions]
    tmp_preds = tokenizer.tokenize(tmp_preds)
    tmp_targets = tokenizer.tokenize(tmp_targets)
    em_overall = em_overall / len(preds)
    em_refined_overall = em_refined_overall / len(preds)
    val_scores["[sqa3d] EM1"] = em_overall
    val_scores["[sqa3d] EM1_refined"] = em_refined_overall
    for key in em_type.keys():
        val_scores[f'[sqa3d] EM_type{key}'] = em_type[key] / metrics[f'type{key}_count']
        val_scores[f'[sqa3d] EM_refined_type{key}'] = em_refined_type[key] / metrics[f'type{key}_count']
    for scorer, method in scorers:
        score, scores = scorer.compute_score(tmp_targets, tmp_preds)
        if type(method) == list:
            for sc, scs, m in zip(score, scores, method):
                val_scores[f"[sqa3d] {m}"] = sc
        else:
            val_scores[f"[sqa3d] {method}"] = score
    return val_scores


def extract_locs(loc_str):
    loc_format = "<LOC\\d{3}>"
    locs = []
    for match in re.finditer(loc_format, loc_str):
        idx = match.start()
        loc_idx = int(loc_str[idx+4:idx+7])
        loc_num = float(loc_idx - 500) / 100
        locs.append(loc_num)
    return locs

def calc_scanrefer_location_score(preds, config=None):
    instance_attribute_file = config.val_file_dict['scanrefer'][2] if config is not None else default_instance_attr_file
    scannet_attribute_file = config.gt_val_attr_file if config is not None else os.path.join(_ANNO_ROOT, "scannet_val_attributes.pt")

    instance_attrs = torch.load(instance_attribute_file, map_location='cpu')
    scannet_attrs = torch.load(scannet_attribute_file, map_location='cpu')

    unique_multiple_lookup = scanrefer_get_unique_multiple_lookup(config)

    iou25_acc = 0
    iou50_acc = 0
    unique_iou25_acc = 0
    unique_iou50_acc = 0
    unique_all = 0
    multiple_iou25_acc = 0
    multiple_iou50_acc = 0
    multiple_all = 0

    # count_list = [0] * 150
    # iou25_acc_list = [0] * 150
    # iou50_acc_list = [0] * 150

    for i, output in enumerate(preds):
        scene_id = output["scene_id"]
        obj_id = output["gt_id"]
        instance_locs = instance_attrs[scene_id]["locs"]
        scannet_locs = scannet_attrs[scene_id]["locs"]
        unique_multiple = unique_multiple_lookup[scene_id][str(obj_id)]
        if unique_multiple == 0:
            unique_all += 1
        else:
            multiple_all += 1
        pred = output["pred"]
        pred_locs = extract_locs(pred.split('</LOCATION>')[0])
        if len(pred_locs) == 6:
            gt_locs = scannet_locs[obj_id].tolist()
            pred_corners = construct_bbox_corners(pred_locs[:3], pred_locs[3:])
            gt_corners = construct_bbox_corners(gt_locs[:3], gt_locs[3:])
            iou = box3d_iou(pred_corners, gt_corners)
        else:
            iou = 0.
        if iou >= 0.25:
            iou25_acc += 1
            if unique_multiple == 0:
                unique_iou25_acc += 1
            else:
                multiple_iou25_acc += 1
            # iou25_acc_list[scannet_locs.shape[0]] += 1
        if iou >= 0.5:
            iou50_acc += 1
            if unique_multiple == 0:
                unique_iou50_acc += 1
            else:
                multiple_iou50_acc += 1
            # iou50_acc_list[scannet_locs.shape[0]] += 1
        # count_list[scannet_locs.shape[0]] += 1

    val_scores = {
        '[scanrefer] Acc@0.25': float(iou25_acc) / len(preds),
        '[scanrefer] Acc@0.50': float(iou50_acc) / len(preds),
        '[scanrefer] Unique Acc@0.25': float(unique_iou25_acc) / unique_all,
        '[scanrefer] Unique Acc@0.50': float(unique_iou50_acc) / unique_all,
        '[scanrefer] Multiple Acc@0.25': float(multiple_iou25_acc) / multiple_all,
        '[scanrefer] Multiple Acc@0.50': float(multiple_iou50_acc) / multiple_all
    }

    return val_scores


def calc_multi3dref_location_score(preds, config=None):
    instance_attribute_file = config.val_file_dict['multi3dref'][2] if config is not None else default_instance_attr_file
    scannet_attribute_file = config.gt_val_attr_file if config is not None else os.path.join(_ANNO_ROOT, "scannet_val_attributes.pt")

    instance_attrs = torch.load(instance_attribute_file, map_location='cpu')
    scannet_attrs = torch.load(scannet_attribute_file, map_location='cpu')

    evaluation_types = {"zt_w_d": 0, "zt_wo_d": 1, "st_w_d": 2, "st_wo_d": 3, "mt": 4}
    eval_type_mask = np.empty(len(preds), dtype=np.uint8)
    # iou_25_f1_scores = np.empty(len(preds), dtype=np.float32)
    # iou_50_f1_scores = np.empty(len(preds), dtype=np.float32)
    iou_25_f1_scores = defaultdict(list)
    iou_50_f1_scores = defaultdict(list)

    for i, pred in enumerate(preds):
        scene_id = pred['scene_id']
        obj_id = pred['gt_id']
        gt_ids = pred['ref_captions']
        pred_sentence = pred['pred']
        instance_locs = instance_attrs[scene_id]["locs"]
        scannet_locs = scannet_attrs[scene_id]["locs"]
        instance_num = instance_locs.shape[0]
        pred_ids = []
        pred_locs_list = []
        for tmp_str in pred_sentence.split('</LOCATION>')[:-1]:
            tmp_locs = extract_locs(tmp_str)
            if len(tmp_locs) == 6:
                pred_locs_list.append(tmp_locs)
        eval_type = pred['type_info']
        eval_type_mask[i] = evaluation_types[eval_type]
        iou_25_f1, iou_50_f1 = 0, 0
        if eval_type in ['zt_wo_d', 'zt_w_d']:
            if len(pred_locs_list) == 0:
                iou_25_f1 = iou_50_f1 = 1
            else:
                iou_25_f1 = iou_50_f1 = 0
        else:
            pred_corners_list = []
            gt_corners_list = []
            for pred_locs in pred_locs_list:
                pred_corners_list.append(construct_bbox_corners(pred_locs[:3], pred_locs[3:]))
            for gt_id in gt_ids:
                gt_locs = scannet_locs[gt_id].tolist()
                gt_corners_list.append(construct_bbox_corners(gt_locs[:3], gt_locs[3:]))
            square_matrix_len = max(len(pred_corners_list), len(gt_ids))
            iou_matrix = np.zeros(shape=(square_matrix_len, square_matrix_len), dtype=np.float32)
            for pred_idx, pred_corners in enumerate(pred_corners_list):
                for gt_idx, gt_corners in enumerate(gt_corners_list):
                    iou_matrix[pred_idx, gt_idx] = box3d_iou(pred_corners, gt_corners)
            iou_25_tp = 0
            iou_50_tp = 0
            row_idx, col_idx = linear_sum_assignment(iou_matrix * -1)
            for ii in range(len(pred_corners_list)):
                iou = iou_matrix[row_idx[ii], col_idx[ii]]
                if iou >= 0.25:
                    iou_25_tp += 1
                if iou >= 0.5:
                    iou_50_tp += 1
            iou_25_f1 = 2 * iou_25_tp / (len(pred_corners_list) + len(gt_ids))
            iou_50_f1 = 2 * iou_50_tp / (len(pred_corners_list) + len(gt_ids))
        iou_25_f1_scores['all'].append(iou_25_f1)
        iou_50_f1_scores['all'].append(iou_50_f1)
        iou_25_f1_scores[eval_type].append(iou_25_f1)
        iou_50_f1_scores[eval_type].append(iou_50_f1)

    val_scores = {}
    for k in iou_25_f1_scores.keys():
        val_scores[f"[multi3dref] {k} F1@0.25"] = np.mean(iou_25_f1_scores[k])
        val_scores[f"[multi3dref] {k} F1@0.50"] = np.mean(iou_50_f1_scores[k])
    return val_scores
