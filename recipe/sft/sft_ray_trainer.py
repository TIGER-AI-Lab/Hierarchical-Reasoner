# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""
import json
import numpy as np
import random
import uuid
import os
from collections import defaultdict, deque, Counter
from copy import deepcopy
from pprint import pprint
import re
import numpy as np
import torch
from tqdm import tqdm
from codetiming import Timer
from verl import DataProto
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    reduce_metrics,
)

from verl.utils.model import compute_position_id_with_mask
from verl.trainer.ppo.ray_trainer import AdvantageEstimator, RayPPOTrainer, _timer, apply_kl_penalty, compute_advantage, compute_response_mask
from nltk.util import ngrams
from scipy.stats import entropy

def calculate_ngram_diversity(texts, n):
    """
    Calculates distinct-n and the entropy of n-gram frequencies for a list of texts.

    Args:
        texts (list[str]): A list of text strings.
        n (int): The size of the n-grams (e.g., 1 for unigrams, 2 for bigrams).

    Returns:
        tuple[float, float]: A tuple containing:
            - distinct_n (float): The ratio of unique n-grams to total n-grams.
            - entropy_n (float): The Shannon entropy of the n-gram frequency distribution.
    """
    if not texts:
        return 0.0, 0.0

    all_ngrams = []
    for text in texts:
        # Simple tokenization: lowercase and split by non-alphanumeric characters
        tokens = [token for token in re.split(r'\W+', text.lower()) if token]
        if len(tokens) >= n:
            all_ngrams.extend(list(ngrams(tokens, n)))

    if not all_ngrams:
        print(f"Warning: No {n}-grams were found in the provided texts.")
        return 0.0, 0.0

    # Calculate distinct-n
    ngram_counts = Counter(all_ngrams)
    distinct_n = len(ngram_counts) / len(all_ngrams)

    # Calculate entropy
    # Get the probabilities of each n-gram
    probabilities = [count / len(all_ngrams) for count in ngram_counts.values()]
    entropy_n = entropy(probabilities)
    unique_ngrams = list(ngram_counts.keys())

    return distinct_n, entropy_n, unique_ngrams

def get_maxppl_segment_start(segment_ids, response_log_probs, response_mask):
    """
    计算每个段的困惑度并生成高困惑度段的token掩码
    
    参数:
    segment_ids (torch.Tensor): 段ID张量，形状为 (batch_size, max_seq_len)
    response_log_probs (torch.Tensor): 响应对数概率，形状为 (batch_size, max_seq_len)
    response_mask (torch.Tensor): 响应掩码，形状为 (batch_size, max_seq_len)
    threshold (float): 阈值百分比，用于标记高困惑度的段
    
    返回:
    torch.Tensor: 高困惑度token的掩码，形状为 (batch_size, max_seq_len)
    """
    batch_size, max_seq_len = segment_ids.shape
    # high_perplexity_mask = torch.zeros_like(response_mask, dtype=torch.bool)
    results = []
    ppls = []
    ntokens = []
    for i in range(batch_size):
        # 获取当前样本的实际序列
        seq_len = response_mask[i].sum().item()
        actual_segment_ids = segment_ids[i, :seq_len]
        actual_log_probs = response_log_probs[i, :seq_len]
        
        # 确定段的数量
        max_seg_id = actual_segment_ids.max().item() # if actual_segment_ids.numel() > 0 else -1
        
        
        # 初始化每个段的对数概率列表
        num_segments = max_seg_id + 1
        assert num_segments>0
        segment_log_probs_list = []
        
        segment_ntokens = []
        for ii in range(num_segments):
            ids_of_this_segment = actual_segment_ids==ii
            segment_logp = actual_log_probs[ids_of_this_segment]
            segment_log_probs_list.append(segment_logp)
            segment_ntokens.append(len(segment_logp))

        segment_ppl = [-x.mean().item() for x in segment_log_probs_list]
        max_segment = np.argmax(segment_ppl)
        idx_after_max_segment = sum(segment_ntokens[:max_segment+1])
        results.append(idx_after_max_segment)
        ntokens.append(segment_ntokens)
        ppls.append(segment_ppl)
    return results, ntokens, ppls

def find_last_non_pad_cumprod(input_ids, pad_token_id):
    """
    使用累积乘积和argmax高效找到每个序列最后一个非填充token的位置
    
    参数:
        input_ids (torch.Tensor): 输入张量，形状为 [batch_size, seq_len]
        pad_token_id (int): 填充token的ID
    
    返回:
        torch.Tensor: 每个序列最后一个非填充token的位置，形状为 [batch_size]
    """
    # 创建布尔掩码，表示非填充位置
    non_pad_mask = input_ids != pad_token_id  # [batch_size, seq_len]
    
    # 反转序列（从后往前处理）
    reversed_mask = non_pad_mask.flip(dims=[1])  # [batch_size, seq_len]
    
    # 计算累积乘积：从后往前，第一个非填充位置之后的所有位置都会变为0
    # 例如：[0, 1, 1, 0] -> [0, 1, 1, 1]（反转后）-> [0, 1, 1, 1]（累积乘积）
    cumprod = torch.cumprod(reversed_mask.float(), dim=1)  # [batch_size, seq_len]
    
    # 找到第一个非零位置（即反转后的第一个非填充位置）
    # argmax返回第一个最大值的索引（对于0-1张量，即第一个1的位置）
    first_non_zero = torch.argmax(cumprod, dim=1)  # [batch_size]
    
    # 转换为原始序列中的最后一个非填充位置
    # 例如：seq_len=5，反转后的索引2对应原始索引5-1-2=2
    last_positions = input_ids.shape[1] - 1 - first_non_zero
    
    return last_positions
    
def concatenate_dict_arrays(dict_list):
    """
    将包含相同键的字典列表中对应的值（NumPy 数组）进行拼接
    
    参数:
    dict_list (list): 包含字典的列表，每个字典的值为 NumPy 数组
    
    返回:
    dict: 拼接后的字典，其中每个键对应的值是原字典列表中对应值的拼接结果
    """
    if not dict_list:
        return {}
    
    result = {}
    # 遍历第一个字典的键（假设所有字典具有相同的键）
    for key in dict_list[0]:
        # 收集所有字典中该键对应的数组
        arrays = [d[key] for d in dict_list]
        # 拼接数组
        result[key] = np.concatenate(arrays)
    
    return result

def sample_in_groups(index_list, n, k):

    arr = np.array(index_list)
    
    # Check if the array can be reshaped into groups of k
    if len(arr) % k != 0:
        raise ValueError(f"Index list length ({len(arr)}) must be divisible by k ({k})")
    
    # Reshape into groups of k
    groups = arr.reshape(-1, k)
    
    if len(groups) < n:
        raise ValueError(f"Only {len(groups)} groups available, cannot sample {n} groups")
    
    # Randomly sample n groups
    indices = random.sample(range(len(groups)), n)
    return groups[indices].reshape(-1).tolist()

def get_attention_mask(all_input_ids, pad_token_id, dtype):
    indices =  torch.nonzero(all_input_ids!=pad_token_id, as_tuple=True)
    all_attn_mask = (all_input_ids!=pad_token_id).to(dtype)

    batch_indices = indices[0]
    seq_indices = indices[1]
    
    for i in range(all_input_ids.shape[0]):
        # 获取当前样本的所有非填充位置索引
        mask = batch_indices == i
        if torch.any(mask):
            # 如果存在非填充位置，取最大索引
            # last_positions[i] = seq_indices[mask].max()
            pos = seq_indices[mask].max() + 1
            if pos<all_attn_mask.shape[1]: 
                all_attn_mask[i,pos] = 1
    return all_attn_mask

def sample_buffer(memory, n, pad_token_id, num_rollouts=8):
    index2idx = dict()
    cnt = 0 
    all_prompts = []
    for entry in memory:
        index_keys, prompts = entry[:2]
        for ii,kk in enumerate(index_keys):
            index2idx[kk] = cnt + ii
        cnt += len(index_keys)
        all_prompts.append(prompts)
    reduced_all_prompts = torch.cat(all_prompts, dim=0)
       
    # 垂直拼接所有张量
    all_non_tensor = concatenate_dict_arrays([entry[-1] for entry in memory]) # dict of arrays
    all_indexes = [idx for entry in memory for idx in entry[2]]  # 保持为列表
    all_idxlist = [index2idx[index] for index in all_indexes]
    all_prompts = reduced_all_prompts[all_idxlist] # prompts 
    all_responses = torch.cat([entry[3] for entry in memory], dim=0) # responses
    all_input_ids = torch.cat([all_prompts, all_responses], dim=-1) 
    all_attn_mask = get_attention_mask(all_input_ids, pad_token_id, all_responses.dtype)
    all_pos_ids = compute_position_id_with_mask(all_attn_mask)
    # all_attention_mask
    all_masks = torch.cat([entry[4] for entry in memory], dim=0)
    all_scores = torch.cat([entry[5] for entry in memory], dim=0)
    all_difficulties = np.concatenate([entry[6] for entry in memory])
    
    # 筛选分数大于0.5的索引
    # valid_indices = torch.where(all_scores > -0.5)[0]
    valid_indices = [idx for idx, diff in enumerate(all_difficulties) if 1.0>diff>0.0]
    if len(valid_indices)<n:
        print(f"===> sample_buffer warning: valid has {len(valid_indices)} but requires {n}")
        valid_indices = np.arange(len(all_difficulties))
    else:
        print(f"===> sample_buffer: sampling from {len(valid_indices)} valid for {n} samples")
    ngroups = n//num_rollouts # please make sure n is divisable by num_rollouts
    sampled_indices = sample_in_groups(valid_indices, ngroups, num_rollouts)
    
    # 如果有效样本不足n个，使用全部有效样本
    k = n # len(all_masks) # min(n, len(valid_indices))
    
    # ['attention_mask', 'responses', 'position_ids', 'prompts', 'input_ids', 'token_level_scores', 'token_level_rewards', 'response_mask']
    if k > 0:
        # sampled_indices = valid_indices[torch.randperm(len(valid_indices))[:k]].tolist()
        
        ret = {
            'index':np.asarray(["offpolicy"+all_indexes[i] for i in sampled_indices]),  # 提取对应索引的列表元素
            'attention_mask': all_attn_mask[sampled_indices],
            "responses": all_responses[sampled_indices],
            'position_ids': all_pos_ids[sampled_indices],
            'prompts': all_prompts[sampled_indices],
            'input_ids': all_input_ids[sampled_indices],
            "response_mask": all_masks[sampled_indices],
            
        }
        scores = all_scores[sampled_indices]
        token_level_scores = torch.zeros((k, ret['responses'].shape[1]), dtype=torch.float32)
        token_level_scores[:,-1] = scores 
        ret['token_level_scores'] = token_level_scores
        ret['token_level_rewards'] = token_level_scores
        ret.update({k:v[sampled_indices] for k,v in all_non_tensor.items()})
        return ret 
            
    else:
        
        return None

def extract_batch_info(batch, tokenizer):
    results = []
    tensor_batch = batch.batch
    # 遍历批次中的每个样本
    for i in range(tensor_batch.batch_size[0]):
        # 1. 提取response token ids (without padding tokens)
        response_mask = tensor_batch["response_mask"][i].bool()
        response_ids = tensor_batch["responses"][i][response_mask]
        
        # 2. 提取response log probs (without padding tokens)
        # log_probs = tensor_batch["old_log_probs"][i][response_mask]
        # entropys = tensor_batch["entropys"][i][response_mask]
        # 3. 提取raw text of query (prompt)
        prompt_ids = tensor_batch["prompts"][i]
        num_in = len(prompt_ids)
        atn_mask = tensor_batch['attention_mask'][i, :num_in].bool()
        raw_prompt = tokenizer.decode(prompt_ids[atn_mask], skip_special_tokens=False)
        
        # 4. 提取raw text of response
        raw_response = tokenizer.decode(response_ids, skip_special_tokens=False)
        
        # 5. 提取correctness/format_score of each response
        score = batch.non_tensor_batch["score"][i]
        format_score = batch.non_tensor_batch.get("format_score", [None] * tensor_batch.batch_size[0])[i]
        
        # 6. 提取ground truth
        extra_info = batch.non_tensor_batch["extra_info"][i]
        ground_truth = extra_info.get("ground_truth", None)
        
        # 7. 提取extracted answer
        extracted_answer = batch.non_tensor_batch.get("extracted_gt", [None] * tensor_batch.batch_size[0])[i]
        
        # 8. 提取uid
        uid = batch.non_tensor_batch["uid"][i]
        
        # 9. 提取temperature
        temperature = batch.meta_info.get("temperature", None)
        
        # 收集当前样本的所有结果
        sample_result = {
            "uid": uid,
            "score": score,
            "format_score": format_score,
            "response_text": raw_response,
            "ground_truth": extracted_answer,
            "query": raw_prompt,
            "temperature": temperature,
            # "response_ids": response_ids.detach().cpu().numpy(),
            # "response_log_probs": log_probs.detach().cpu().numpy(),
            # "entropys": entropys.detach().cpu().numpy()
        }
        # logp = np.round(sample_result['response_log_probs'],2)
        # entropy = np.round(sample_result['entropys'],2)
        # rsp = raw_response
        # import pdb; pdb.set_trace()
        for k,v in sample_result.items():
            if isinstance(v, np.ndarray):
                sample_result[k] = v.tolist()

        results.append(sample_result)
    
    return sorted(results, key=lambda x: x['uid'])

def segment_response(inp, sep='\n\n'):
    segments = []
    temp = ''
    i = 0
    n = len(inp)
    
    while i < n:
        if inp[i:i+2] == '\\[':
            # Start of a LaTeX block, collect until we find '\\]'
            j = i + 2
            while j < n and inp[j:j+2] != '\\]':
                j += 1
            # Add the LaTeX block including '\\[' and '\\]'
            # segments.append(inp[i:j+2])
            temp += inp[i:j+2]
            i = j + 2  # Move past '\\]'
        elif inp[i:len(sep)+i] == sep:
            segments.append(temp)
            temp = ''
            j = i+1
            while j<n and inp[j].strip()=='':
                j += 1
            segments.append(inp[i:j])
            i = j
            
        else:
            # Add character to current segment
            temp += inp[i]
            i += 1
    
    # If there's any remaining text, add it
    if temp:
        segments.append(temp)
    # return segments
    
    final = []
    buffer = []
    for seg in segments:
        if seg.strip()=='': 
            buffer.append(seg)
        elif len(seg)<100: # if previous is quite short, append with it
            buffer.append(seg)
        else:
            if len(buffer)>0: 
                prefix = "".join(buffer)
                buffer = []
                seg = prefix + seg 
            final.append(seg)
    if len(buffer)>0: 
        prefix = "".join(buffer)
        buffer = []
        if final: final[-1] += prefix
        else: final = [prefix]
    return final

def identify_segments(
    response_ids,
    response_mask,
    offset_mapping, 
    tokenizer,
    sep="\n\n"
) -> torch.Tensor:
    """
    Identifies segments by mapping character-level separators back to tokens
    using a precise offset mapping. This is the most robust method.

    To get the offset_mapping, you must call the tokenizer with:
    `tokenizer(text, return_offsets_mapping=True, ...)`

    Args:
        response_ids: A tensor of token IDs.
        response_mask: The attention mask for the token IDs.
        offset_mapping: An np array (batch_size, max_seq_len, 2) where
                        each entry is a (start_char, end_char) tuple for a token.
        tokenizer: The tokenizer used.
        sep: The string separator used to define segments.

    Returns:
        A tensor of segment IDs. Padding tokens are assigned -1.
    """
    batch_size = response_ids.shape[0]
    segment_ids = torch.full_like(response_ids, -1, dtype=torch.long)

    for i in range(batch_size):
        seq_len = response_mask[i].sum().item()
        if seq_len == 0:
            continue

        # 1. Decode the full text for this item. This is our ground truth.
        # We decode only the actual tokens, not the padding.
        actual_ids = response_ids[i, :seq_len]
        decoded_text = tokenizer.decode(actual_ids, skip_special_tokens=True)

        # 2. Find all character-level start positions of the separator.
        segments = segment_response(decoded_text, sep)
        segment_boundaries = np.cumsum([len(x) for x in segments])
        # separator_starts: List[int] = []
        # cursor = 0
        # while True:
        #     pos = decoded_text.find(sep, cursor)
        #     if pos == -1:
        #         break
        #     separator_starts.append(pos)
        #     cursor = pos + len(sep)

        # # 3. Create character-level segment boundaries.
        # # Each segment runs from the end of one separator to the end of the next.
        # segment_boundaries: List[int] = [0]
        # for pos in separator_starts:
        #     segment_boundaries.append(pos + len(sep))
        
        # Add the final boundary at the end of the text if it's not already there.
        if len(segment_boundaries)==0 or segment_boundaries[-1] < len(decoded_text):
            segment_boundaries = segment_boundaries.tolist()
            segment_boundaries.append(len(decoded_text) + 1) # +1 to make it inclusive

        # This will hold the final list of lists
        result = []
        # Pointer for the current position in the offsets list
        offset_idx = 0 
        offsets = offset_mapping[i]
        token_pos = 0
        # Iterate through each segment's upper boundary
        for current_segment_idx,upper_bound in enumerate(segment_boundaries):
            
            # This sublist will store the offsets for the current segment
            current_segment_offsets = []
            
            # Go through the offsets list starting from where we last left off
            while offset_idx < len(offsets) and offsets[offset_idx][0] < upper_bound:
                current_segment_offsets.append(offsets[offset_idx])
                offset_idx += 1
                
            result.append(current_segment_offsets)
            num_token = len(current_segment_offsets)
            segment_ids[i, token_pos: num_token+token_pos] = current_segment_idx
            token_pos += num_token
        
        # segment_labels = segment_ids
        # print("--- Verification of Segments ---\n")
        # if i==0:
        #     print(f"--- Processing Batch Item {i} ---")
            
        #     # full_text = tokenizer.decode(response_ids[i, response_mask[i] == 1], skip_special_tokens=True)
        #     # print(f"Full Decoded Text:\n---\n{full_text}\n---\n")

        #     # Find unique, non-padding segment IDs
        #     unique_segments = torch.unique(segment_labels[i, segment_labels[i] != -1])
            
        #     if unique_segments.numel() == 0:
        #         print("No segments found for this item.")
        #         continue

        #     print("Detected Segments:")
        #     for seg_id in unique_segments:
        #         # Create a boolean mask for tokens belonging to the current segment
        #         segment_token_mask = (segment_labels[i] == seg_id)
        #         segment_token_ids = response_ids[i, segment_token_mask]
                
        #         segment_text = tokenizer.decode(segment_token_ids, skip_special_tokens=True)
        #         print(f"  Segment {seg_id.item()}:==== \n{segment_text.strip()}\n====")
        #     print("-" * (len(f"--- Processing Batch Item {i} ---") + 2))

    return segment_ids
    # batch_size, max_seq_len = response_ids.shape
    # segment_ids = torch.full_like(response_ids, -1, dtype=torch.long)

    # for i in range(batch_size):
    #     seq_len = response_mask[i].sum().item()
    #     if seq_len == 0:
    #         continue
    #     actual_ids = response_ids[i, :seq_len]

    #     # --- DEBUG PRINT: Start of processing for a batch item ---
    #     # print(f"\n{'='*40}")
    #     # print(f"🚀 Processing Batch Item {i} (Sequence Length: {seq_len})")
    #     # print(f"{'='*40}")

    #     decoded_text = tokenizer.decode(actual_ids, skip_special_tokens=True)
        
    #     # --- DEBUG PRINT: Show the full decoded text ---
    #     # print("\n[1. Full Decoded Text]")
    #     # print("--- START TEXT ---")
    #     # print(decoded_text)
    #     # print("--- END TEXT ---\n")

    #     segment_boundaries: List[Tuple[int, int]] = []
    #     current_pos = 0
    #     text_cursor = 0
    #     while True:
    #         separator_pos = decoded_text.find(sep, text_cursor)
    #         if separator_pos == -1:
    #             segment_boundaries.append((current_pos, len(decoded_text)))
    #             break
    #         else:
    #             segment_end = separator_pos + len(sep)
    #             segment_boundaries.append((current_pos, segment_end))
    #             current_pos = segment_end
    #             text_cursor = segment_end

    #     # --- DEBUG PRINT: Show the identified segments ---
    #     # print("[2. Identified Segments (based on character boundaries)]")
    #     for seg_idx, (start, end) in enumerate(segment_boundaries):
    #         # Use repr() to make whitespace characters like '\n' visible
    #         segment_text_repr = repr(decoded_text[start:end])
    #         # print(f"  Segment {seg_idx} [chars {start}:{end}]: {segment_text_repr}")
    #     # print()

    #     token_char_offsets: List[Tuple[int, int]] = []
    #     current_char_idx = 0
    #     for token_id in actual_ids:
    #         token_text = tokenizer.decode([token_id], skip_special_tokens=True)
    #         try:
    #             token_start_char = decoded_text.index(token_text, current_char_idx)
    #         except ValueError:
    #             token_start_char = current_char_idx
    #         token_end_char = token_start_char + len(token_text)
    #         token_char_offsets.append((token_start_char, token_end_char))
    #         current_char_idx = token_end_char

    #     if not segment_boundaries:
    #         if seq_len > 0:
    #             segment_ids[i, :seq_len] = 0
    #         continue

    #     # Assign segment IDs
    #     segment_idx = 0
    #     seg_start, seg_end = segment_boundaries[segment_idx]
    #     assigned_token_segs = []
    #     for token_idx, (tok_start, tok_end) in enumerate(token_char_offsets):
    #         while tok_start >= seg_end and segment_idx < len(segment_boundaries) - 1:
    #             segment_idx += 1
    #             seg_start, seg_end = segment_boundaries[segment_idx]
    #         segment_ids[i, token_idx] = segment_idx
    #         assigned_token_segs.append(segment_idx) # Store for printing

    #     # --- DEBUG PRINT: Show the detailed token-to-segment mapping ---
    #     # print("[3. Token-by-Token Assignment Verification]")
    #     # print(f"{'Token #':<8} {'Token Text':<25} {'Char Range':<15} {'Assigned SegID'}")
    #     # print("-" * 65)
    #     # for idx in range(seq_len):
    #     #     tok_start, tok_end = token_char_offsets[idx]
    #     #     tok_text_repr = repr(decoded_text[tok_start:tok_end])
    #     #     assigned_id = assigned_token_segs[idx]
    #     #     print(f"{idx:<8} {tok_text_repr:<25} {f'({tok_start}-{tok_end})':<15} {assigned_id}")
    #     # num_seg = segment_ids[i].max().item() + 1 
    #     # for i in range(num_seg):
    #     #     print(f"seq-{i}: {tokenizer.decode(response_ids[segment_ids==i])}")
    #     # --- DEBUG PRINT: Final result for the item ---
    #     # print("\n[4. Final Result for Item]")
    #     # print(f"Segment IDs Tensor: {segment_ids[i, :seq_len].tolist()}")
    #     # print(f"{'='*40}\n")

    # return segment_ids

def get_ppl(response_mask, log_probs):
    # response_mask = batch.batch["response_mask"].bool()
    # batch.batch["old_log_probs"]
    ppls = []

    for ii,xx in  enumerate(log_probs):
        rmask = response_mask[ii] 
        logp = xx[rmask]
        
        ppl = -logp.mean()
        ppls.append(ppl)
    ppls = torch.stack(ppls, dim=0) 
    sigma = (ppls.mean() - ppls.min())/3. 
    upper = sigma*3.0 + ppls.mean() 
    ppls = torch.clamp(ppls, max=upper)
    return ppls 



class RaySFTTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """
    def make_sftbatch_from_batchdict(self, batch_dict, timing_raw):
        metrics = {}
        new_batch: DataProto = DataProto.from_single_dict(batch_dict)

        # pop those keys for generation
        if "multi_modal_inputs" in new_batch.non_tensor_batch.keys():
            gen_batch = new_batch.pop(
                batch_keys=["input_ids", "attention_mask", "position_ids"],
                non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data", "multi_modal_inputs"],
                # meta_info_keys=["min_pixels", "max_pixels", "video_fps"]
            )
        else:
            gen_batch = new_batch.pop(
                batch_keys=["input_ids", "attention_mask", "position_ids"],
                non_tensor_batch_keys=["raw_prompt_ids"],
            )

        prompts = gen_batch.batch['input_ids']
        new_batch.batch['prompts'] = prompts 
        responses = new_batch.batch['responses']

        input_ids = torch.cat([prompts, responses], dim=-1) 
        all_attn_mask = get_attention_mask(input_ids, self.tokenizer.pad_token_id, responses.dtype)
        all_pos_ids = compute_position_id_with_mask(all_attn_mask)
        new_batch.batch['input_ids'] = input_ids
        new_batch.batch['attention_mask'] = all_attn_mask
        new_batch.batch['position_ids'] = all_pos_ids
        print(f"====> done rollout new_batch. Compute reward")   
        # we will consider the same question as the same uid (regardless of what prompt they used)
        new_batch.non_tensor_batch["uid"] = np.array([xx.strip('explore').strip('offpolicy') for xx in new_batch.non_tensor_batch['index']])
        response_mask = compute_response_mask(new_batch)
        new_batch.batch['response_mask'] = response_mask
        new_batch.meta_info["micro_batch_size"] = self.config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu
        new_batch.meta_info["max_token_len"] = self.config.actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu
        new_batch.meta_info["use_dynamic_bsz"] = self.config.actor_rollout_ref.rollout.log_prob_use_dynamic_bsz
        new_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        
        # new_batch.batch["sequence_level_ppl"] = get_ppl(response_mask.bool(), new_batch.batch["vllm_log_probs"])
        return new_batch, metrics

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        print(f"===> loaded checkpoint, performing initial validation")
        if self.val_reward_fn is not None and (self.config.trainer.get("val_before_train", True) or self.config.trainer.get("val_only", False)):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None

        timing_raw = defaultdict(float)
        batch = None
        num_prompt_in_batch = 0
        num_gen_batches = 0
        is_explore = self.config.data.explore
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                
                initial_batch = batch_dict 
                with _timer("step", timing_raw):
                    new_batch, metrics = self.make_sftbatch_from_batchdict(initial_batch, timing_raw)
                    sources = batch_dict['data_source']
                    counts = dict(Counter(sources))
                    for k,v in counts.items():
                        metrics[f'sources/{k}'] = v
                    batch = new_batch
                    print(f"====> done adv. Dynamic Filtering: Not Enabled")
                    
                    # === Updating ===
                    if "vllm_log_probs" in batch.batch:
                        batch.pop(batch_keys=['vllm_log_probs'])
                    if "sequence_level_ppl" in batch.batch and is_explore:
                        print(f"===> Warning: if you use ppl_reg, explorer not compatible with sse")
                        batch.pop(batch_keys=['sequence_level_ppl'])
                    if "response_mask" not in batch.batch:
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    
                    ###################
                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)
                    
                    print(f"====> done filtering. Compute entropy")  
                    # todo: compute train entropy
                    with Timer(name='compute_all_entropy', text="{name}: {seconds:.1f} seconds") as timer:
                        batch.meta_info['is_filtered'] = False
                        batch.meta_info['train_mode'] = False
                        batch.meta_info['val_set'] = False
                        # data_source_lst = []
                        # data_source_reward = {}
                        # data_source_entropy = {}
                      
                        actor_output_entropy = self.actor_rollout_wg.compute_entropy_for_every_source(data=batch)
                        # actor_output_entropy_final = actor_output_entropy.batch['output_entropy_loss_val'] 
                        
                        batch.batch['entropy'] = actor_output_entropy.batch['output_entropy_val']
                        
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    print(f"====> Compute log probs. ")
                    
                    response_mask = batch.batch['response_mask']
                    response = batch.batch['responses'].detach().numpy()
                    batch_texts = self.tokenizer.batch_decode(response, skip_special_tokens=True)
                    print(f"---- training on {len(batch_texts)} examples -----")
                    # print("[prompt]", self.tokenizer.batch_decode(batch.batch['prompts'], skip_special_tokens=True)[0])
                    # print("[response]", batch_texts[0])
                    offsets = self.tokenizer(batch_texts, return_offsets_mapping=True)['offset_mapping']
                    segments = identify_segments(batch.batch['responses'], response_mask, offsets, self.tokenizer)
                    batch.batch["segments"] = segments
                        
                    print(f"====> done adv. Perform Gradient Update.")  
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with _timer("update_actor", timing_raw):
                            actor_output = self.actor_rollout_wg.update_actor(batch, do_sft=batch) # do_sft is bool?
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    is_last_step = self.global_steps >= self.total_training_steps
                    # validate
                    should_save = False 
                    is_docvl = self.config.data.sft_template in {"doc_vl"}
                    is_sft2rl = self.config.data.sft_template in {"sft2rl"}
                    too_early = self.global_steps<100 and not is_sft2rl and not is_docvl
                    test_freq = self.config.trainer.test_freq
                    # if not too_early and not is_sft2rl and not is_docvl:
                    #     if self.global_steps<200:
                    #         test_freq = 20
                    #         self.max_val_step = 1
                    #     elif self.global_steps<400:
                    #         test_freq = 40
                    #         self.max_val_step = 2
                    #     else:
                    #         test_freq = 20
                    #         self.max_val_step = 3
                    do_val_this = self.config.trainer.get("do_val", True) and self.val_reward_fn is not None and test_freq > 0 and (is_last_step or self.global_steps % test_freq == 0)
                    print(f"do_val_this={do_val_this}, test_freq={test_freq}")
                    # should_save = (is_last_step or self.global_steps % test_freq == 0)
                    if do_val_this:
                    # if self.config.trainer.get("do_val", True) and self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or (not too_early and self.global_steps % test_freq == 0)):
                        with _timer("testing", timing_raw):
                            print(f"====>  Perform VAL @Step{self.global_steps}.")  
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)
                        # modified by xuqixin, previous code will result in bug if test_freq != 1
                        keys = [k for k in val_metrics if 'acc/mean' in k or 'reward/mean@' in k]
                        values = [val_metrics[k] for k in keys]
                        current_score = sum(values)/len(values)
                        best = getattr(self, 'best_acc', -100.0)
                        if current_score<0.01: # should be writing task 
                            rep_score = metrics['val/repetition'] # lower the better
                            end_score = metrics['val/think_end'] # higher the better
                            print(f'val-score: rep: {rep_score}, end: {end_score}')
                            current_score  = end_score - rep_score # + min(- rep_score, -0.25)

                        if best<current_score:
                            self.best_acc = current_score 
                            should_save = True
                    if (should_save and self.global_steps>10): #  or (self.config.trainer.save_freq<0 and (self.global_steps+1)%5==0) or (self.config.trainer.save_freq>0 and (self.global_steps+1)%self.config.trainer.save_freq==0): # or (self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0)):
                        with _timer("save_checkpoint", timing_raw):
                            print(f"====> done Gradient. Saving Checkpoint")  
                            self._save_checkpoint()

                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic, dense_reward=False, do_sft=True))
                if "critic/bonus/mean" in metrics: 
                    target = 0.05 * 0.8 # 只有50%
                    ratio = target/(metrics["critic/bonus/mean"]+1e-6)*self.config.algorithm.get("bonus_ratio", 0.1)
                    self.bonus_ratio = ratio
                    print(f"===> bonus ratio: {ratio}")

                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                timing_raw = defaultdict(float)  # clear timing

                metrics["train/num_gen_batches"] = num_gen_batches
                batch = None
                num_prompt_in_batch = 0
                num_gen_batches = 0

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1
