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
from collections import defaultdict, deque
from copy import deepcopy
from pprint import pprint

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
from verl.utils.torch_functional import pad_2d_list_to_length, pad_sequence_to_length
from verl.utils.model import compute_position_id_with_mask
from verl.trainer.ppo.ray_trainer import AdvantageEstimator, RayPPOTrainer, _timer, apply_kl_penalty, compute_advantage, compute_response_mask
from verl.utils.reasoning_hierarchy import get_planning_token_text_indices, get_highlight_token_positions
from nltk.util import ngrams
from collections import Counter
from scipy.stats import entropy
import numpy as np
import re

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



def get_maxppl_segment_start(segment_ids, response_log_probs, response_mask, boxed_token, budget=1000, topk=False):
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
    results2 = []
    ppls = []
    ntokens = []
    for i in range(batch_size):
        # 获取当前样本的实际序列
        seq_len = response_mask[i].sum().item() if boxed_token is None else boxed_token
        actual_segment_ids = segment_ids[i, :seq_len]
        actual_log_probs = response_log_probs[i, :seq_len]
        
        # 确定段的数量
        max_seg_id = actual_segment_ids.max().item() # if actual_segment_ids.numel() > 0 else -1
        
        
        # 初始化每个段的对数概率列表
        num_segments = max_seg_id + 1
        # assert num_segments>0
        segment_log_probs_list = []
        
        segment_ntokens = []
        cnt = 0
        # budget = 1000 # int(seq_len*0.75) # do not allow start index after 1000 tokens
        for ii in range(num_segments):
            ids_of_this_segment = actual_segment_ids==ii
            segment_logp = actual_log_probs[ids_of_this_segment]
            cnt += len(segment_logp)
            if cnt> budget: break 
            segment_log_probs_list.append(segment_logp)
            segment_ntokens.append(len(segment_logp))
        segment_ppl = [-x.mean().item() for x in segment_log_probs_list]
        if len(segment_ppl)>1:
            if topk:
                sorted_idx = np.argsort(segment_ppl) 
                topk = max(int(0.5*len(sorted_idx)),1) 
                max_segment = np.random.choice(sorted_idx[-topk:])
            else: 
                max_segment = np.argmax(segment_ppl[1:]) +1
        else:
            max_segment = 0
        idx_after_max_segment = sum(segment_ntokens[:max_segment+1])
        idx_before_max_segment = sum(segment_ntokens[:max_segment])
        results.append(idx_after_max_segment)
        results2.append(idx_before_max_segment)
        ntokens.append(segment_ntokens)
        ppls.append(segment_ppl)
    return results, results2, ntokens, ppls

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
    indices =  torch.nonzero(all_input_ids!=pad_token_id, as_tuple=True)
    all_attn_mask = (all_input_ids!=pad_token_id).to(all_responses.dtype)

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
    
    all_pos_ids = compute_position_id_with_mask(all_attn_mask)
    # all_attention_mask
    all_masks = torch.cat([entry[4] for entry in memory], dim=0)
    all_scores = torch.cat([entry[5] for entry in memory], dim=0)
    all_difficulties = np.concatenate([entry[6] for entry in memory])
    
    # 筛选分数大于0.5的索引
    # valid_indices = torch.where(all_scores > -0.5)[0]
    valid_indices = [idx for idx, diff in enumerate(all_difficulties) if 1.0>diff>0.0]
    if len(valid_indices)<n:
        print(f"===> [sample_buffer] warning: valid has {len(valid_indices)} but requires {n}")
        valid_indices = np.arange(len(all_difficulties))
    else:
        print(f"===> [sample_buffer] sampling from {len(valid_indices)} valid for {n} samples")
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
        log_probs = tensor_batch["old_log_probs"][i][response_mask]
        entropys = tensor_batch["entropys"][i][response_mask]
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
        extracted_gt = batch.non_tensor_batch.get("extracted_gt", [None] * tensor_batch.batch_size[0])[i]
        
        # 8. 提取uid
        uid = batch.non_tensor_batch["uid"][i]
        index = batch.non_tensor_batch["index"][i]
        
        # 9. 提取temperature
        temperature = batch.meta_info.get("temperature", None)
        
        # 收集当前样本的所有结果
        sample_result = {
            "uid": uid,
            "index": index, 
            "score": score,
            "format_score": format_score,
            "response_text": raw_response,
            "ground_truth": extracted_gt,
            "query": raw_prompt,
            "temperature": temperature,
            "response_ids": response_ids.detach().cpu().numpy().tolist(),
            "response_log_probs": log_probs.detach().cpu().numpy().tolist(),
            "entropys": entropys.detach().cpu().numpy().tolist()
        }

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
    num_newlines = sep.count('\n')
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
        elif inp[i:i+num_newlines] == sep:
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
        # elif len(seg)<100: # if previous is quite short, append with it
        #     buffer.append(seg)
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
            print(f"[identify_segments] warning: no response")
            continue

        # 1. Decode the full text for this item. This is our ground truth.
        # We decode only the actual tokens, not the padding.
        actual_ids = response_ids[i, :seq_len]
        decoded_text = tokenizer.decode(actual_ids)
        boxed_index = decoded_text.find("\\boxed")
        boxed_token = None

        # 2. Find all character-level start positions of the separator.
        segments = segment_response(decoded_text, sep)
        if len(segments)<=1:
            segments = segment_response(decoded_text, '\n')

        segment_boundaries = np.cumsum([len(x) for x in segments])
        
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
                if boxed_index>-1 and offsets[offset_idx][0]>boxed_index and boxed_token is None:
                    boxed_token = offset_idx
                offset_idx += 1
                
            result.append(current_segment_offsets)
            num_token = len(current_segment_offsets)
            segment_ids[i, token_pos: num_token+token_pos] = current_segment_idx
            token_pos += num_token
        if not (segment_ids[i].max()+1>0):
            print(f"!!!! [identify_segments]\ndecoded={[decoded_text]}\nsegments={segments}")
        elif i==0:
            print(f"==== Last Segment of {len(segments)} segments:\n{segments[-1]}")
        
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

    return segment_ids, boxed_token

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
        return 0.0, 0.0, None

    all_ngrams = []
    for text in texts:
        # Simple tokenization: lowercase and split by non-alphanumeric characters
        tokens = [token for token in re.split(r'\W+', text.lower()) if token]
        if len(tokens) >= n:
            all_ngrams.extend(list(ngrams(tokens, n)))

    if not all_ngrams:
        print(texts)
        print('----')
        print(tokens)
        print(f"Warning: No {n}-grams were found in the provided texts.")
        return 0.0, 0.0, None

    # Calculate distinct-n
    ngram_counts = Counter(all_ngrams)
    distinct_n = len(ngram_counts) / len(all_ngrams)

    # Calculate entropy
    # Get the probabilities of each n-gram
    probabilities = [count / len(all_ngrams) for count in ngram_counts.values()]
    entropy_n = entropy(probabilities)
    unique_ngrams = list(ngram_counts.keys())

    return distinct_n, entropy_n, unique_ngrams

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

def ngram_stats(new_batch, tokenizer):
    correctness = new_batch.non_tensor_batch["acc"]
    responses = new_batch.batch['responses']
    texts = tokenizer.batch_decode(responses, skip_special_tokens=True)
    good_rsps = [tt for tt,cc in zip(texts, correctness) if cc]
    bad_rsps = [tt for tt,cc in zip(texts, correctness) if cc]
    good_ratio, good_entropy, _ = calculate_ngram_diversity(good_rsps, 3)
    bad_ratio, bad_entropy, _ = calculate_ngram_diversity(bad_rsps, 3)
    return {
        "good_3_gram_unique_ratio": good_ratio, 
        "good_3_gram_entropy": good_entropy,
        "bad_3_gram_unique_ratio": bad_ratio,
        "bad_3_gram_entropy": bad_entropy,
    }


def calculate_statistics(new_batch):
    """
    Calculates correctness statistics for a batch of model outputs, grouped by a unique ID.
    This version uses fractional ratios to determine difficulty, making it robust to
    variable numbers of examples per UID.

    Args:
        new_batch: An object containing batch data, with attributes:
                   - batch["token_level_scores"]: A tensor where each row is a score.
                     We assume sum(dim=-1) > 0 indicates a correct response.
                   - non_tensor_batch["uid"]: A list of unique identifiers (UIDs)
                     corresponding to each row in the scores tensor.

    Returns:
        A dictionary containing the calculated statistics:
        - all_correct_ratio
        - all_incorrect_ratio
        - hard_ratio
        - medium_ratio
        - easy_ratio
        - total_uids
    """
    # Assumption: A correctness score > 0 means the example is correct.
    # The .numpy() call converts the tensor to a NumPy array for easier handling.
    # correctness = new_batch.non_tensor_batch["acc"]
    correctness = new_batch.non_tensor_batch['score']
    # Group correctness scores (0s and 1s) by their UID.
    prompt_uid2correctness = defaultdict(list)
    for uid, is_correct in zip(new_batch.non_tensor_batch["uid"], correctness):
        prompt_uid2correctness[uid].append(is_correct)

    if not prompt_uid2correctness:
        return {
            "all_correct_ratio": 0,
            "all_incorrect_ratio": 0,
            "hard_ratio": 0,
            "medium_ratio": 0,
            "easy_ratio": 0,
            "total_uids": 0
        }

    # Initialize counters for each category.
    all_correct_count = 0
    all_incorrect_count = 0
    hard_count = 0
    medium_count = 0
    easy_count = 0
    
    total_uids = len(prompt_uid2correctness)

    # Iterate over each unique prompt to calculate its specific stats.
    for uid, scores in prompt_uid2correctness.items():
        num_total = len(scores)
        if num_total == 0:
            continue # Skip UIDs with no scores
            
        num_correct = sum(scores)
        accuracy = num_correct / num_total

        # --- Tally Statistics ---

        # 1. Check for all-correct or all-incorrect UIDs.
        if accuracy == 1.0:
            all_correct_count += 1
        if accuracy == 0.0:
            all_incorrect_count += 1
            
        # 2. Categorize difficulty based on the accuracy ratio.
        #    - Hard: accuracy in [0, 2/8] (i.e., <= 0.25)
        #    - Medium: accuracy in [3/8, 5/8] (i.e., 0.375 to 0.625)
        #    - Easy: accuracy in [6/8, 1] (i.e., >= 0.75)
        if accuracy < 3./8.: # This covers the [0/8, 2/8] range
            hard_count += 1
        elif accuracy < 6./8.: # This covers the [3/8, 5/8] range
            medium_count += 1
        else: # This covers the [6/8, 8/8] range
            easy_count += 1

    # --- Calculate Final Ratios ---
    stats = {
        "all_correct_ratio": all_correct_count / total_uids,
        "all_incorrect_ratio": all_incorrect_count / total_uids,
        "hard_ratio": hard_count / total_uids,
        "medium_ratio": medium_count / total_uids,
        "easy_ratio": easy_count / total_uids,
        "total_uids": total_uids
    }
    print(stats)
    return stats

def reduce_consecutive_repeats(lst, target):
    result = []
    prev = None
    for item in lst:
        if item == target:
            if prev != target:
                result.append(item)
        else:
            result.append(item)
        prev = item
    return result

def get_cyclic_iterator(dataloader):
    """Creates a generator that endlessly cycles through the DataLoader."""
    while True:
        for batch in dataloader:
            yield batch

class RayDAPOTrainer(RayPPOTrainer):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """
    def make_newbatch_from_batchdict(self, batch_dict, timing_raw, meta_info={}):
        metrics = {}
        # dict_keys(['input_ids', 'attention_mask', 'position_ids', 'data_source', 'ability', 'reward_model', 'extra_info', 'raw_prompt_ids', 'raw_prompt', 'index', 'tools_kwargs'])
        # dict_keys(['input_ids', 'attention_mask', 'position_ids', 'data_source', 'ability', 'reward_model', 'extra_info', 'multi_modal_data', 'multi_modal_inputs', 'raw_prompt_ids', 'raw_prompt', 'index', 'tools_kwargs'])
        new_batch: DataProto = DataProto.from_single_dict(batch_dict)
        # pop those keys for generation
        if "multi_modal_inputs" in new_batch.non_tensor_batch.keys():
            multi_modal_datas = new_batch.non_tensor_batch['multi_modal_data']
            multimodal = True
            gen_batch = new_batch.pop(
                batch_keys=["input_ids", "attention_mask", "position_ids"],
                non_tensor_batch_keys=["raw_prompt_ids", "multi_modal_data", "multi_modal_inputs"],
            )
        else:
            multimodal = False
            gen_batch = new_batch.pop(
                batch_keys=["input_ids", "attention_mask", "position_ids"],
                non_tensor_batch_keys=["raw_prompt_ids"] if "raw_prompt_ids" in new_batch.non_tensor_batch else [],
            )

        raw_batchsize = gen_batch.batch['input_ids'].size(0)
        gen_batch.meta_info.update(meta_info)
        print(f"===> [rollout] processing new_batch {raw_batchsize} queries, meta_info={gen_batch.meta_info}")
        
        
        with _timer("gen", timing_raw):
            if not self.async_rollout_mode:
                gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
            else:
                self.async_rollout_manager.wake_up()
                gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch)
                self.async_rollout_manager.sleep()
        print(f"===> [rollout] done rollout. Compute reward")   
        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
            with _timer("gen_max", timing_raw):
                gen_baseline_batch = deepcopy(gen_batch)
                gen_baseline_batch.meta_info["do_sample"] = False
                gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                new_batch = new_batch.union(gen_baseline_output)
                reward_baseline_tensor = self.reward_fn(new_batch)
                reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                new_batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                new_batch.batch["reward_baselines"] = reward_baseline_tensor

                del gen_baseline_batch, gen_baseline_output

        # new_batch.non_tensor_batch["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(new_batch.batch))], dtype=object)
        # we will consider the same question as the same uid (regardless of what prompt they used)
        new_batch.non_tensor_batch["uid"] = np.array([xx.strip('explore').strip('offpolicy') for xx in new_batch.non_tensor_batch['index']])
        # call uid2multi_modal_data to log the multi-modal data
        if multimodal:
            print("logging multi-modal data!")
            self.log_uid2multi_modal_data(new_batch, multi_modal_datas)
        # repeat to align with repeated responses in rollout
        if not meta_info.get("do_single", False):
            new_batch = new_batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
        new_batch = new_batch.union(gen_batch_output)

        with _timer("reward", timing_raw):
            # compute scores. Support both model and function-based.
            # We first compute the scores using reward model. Then, we call reward_fn to combine
            # the results from reward model and rule-based results.
            if self.use_rm:
                # we first compute reward model score
                reward_tensor = self.rm_wg.compute_rm_score(new_batch)
                new_batch = new_batch.union(reward_tensor)

            # we combine with rule-based rm
            reward_extra_infos_dict: dict[str, list]
            try:
                reward_result = self.reward_fn(new_batch, return_dict=True)
                reward_tensor = reward_result["reward_tensor"]
                reward_extra_infos_dict = reward_result["reward_extra_info"]
            except Exception as e:
                print(f"Error in reward_fn: {e}")
                reward_tensor = self.reward_fn(new_batch)
                reward_extra_infos_dict = {}

            new_batch.batch["token_level_scores"] = reward_tensor


            if reward_extra_infos_dict:
                # for k,v in reward_extra_infos_dict.items():
                #     if k in {"score", "acc"}:
                #         print(k, [type(x) for x in v])
                #         print('---')
                new_batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

            # compute rewards. apply_kl_penalty if available
            if self.config.algorithm.use_kl_in_reward:
                new_batch, kl_metrics = apply_kl_penalty(new_batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty)
                metrics.update(kl_metrics)  # TODO: This will be cleared if we use multiple genenration batches
            else:
                new_batch.batch["token_level_rewards"] = new_batch.batch["token_level_scores"]

        response_mask = compute_response_mask(new_batch)
        new_batch.batch['response_mask'] = response_mask
        new_batch.batch["sequence_level_ppl"] = get_ppl(response_mask.bool(), new_batch.batch["vllm_log_probs"])
        return new_batch, metrics
    
    def log_uid2multi_modal_data(self, new_batch: DataProto, multi_modal_datas):
        for uid, multi_modal_data in zip(new_batch.non_tensor_batch["uid"], multi_modal_datas):
            self.uid2multi_modal_data[uid].update(multi_modal_data)

    def update_pass_at_k_tracking(self, new_batch: DataProto):
        # log the result immediately after generation
        if "acc" in new_batch.non_tensor_batch and "uid" in new_batch.non_tensor_batch:
            correctness_scores = new_batch.non_tensor_batch["acc"]
            uids = new_batch.non_tensor_batch["uid"]
            for uid, score in zip(uids, correctness_scores):
                is_pass = score
                self.step_prompt_to_correctness[uid].append(is_pass)
    
    def report_pass_at_k(self):
        metrics = {}
        num_unique_prompts = len(self.step_prompt_to_correctness)
        if num_unique_prompts > 0:
            pass_at_k = defaultdict(int)
            for uid, correctness in self.step_prompt_to_correctness.items():
                for k in [2, 4, 8]:
                    pass_at_k[k] += 1 if any(correctness[:k]) else 0
            # calculate the ratio
            for k in [2, 4, 8]:
                pass_at_k[k] /= num_unique_prompts
                metrics[f"exploration/pass@{k}"] = pass_at_k[k]
            print(f"===> [exploration] pass@k: {pass_at_k}")
            self.step_prompt_to_correctness.clear()
        return metrics
    
    def make_sftbatch_from_batchdict(self, batch_dict):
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
        new_batch.non_tensor_batch["uid"] = np.array(["sft"+xx for xx in new_batch.non_tensor_batch['index']])
        
        response_mask = compute_response_mask(new_batch)
        new_batch.batch['response_mask'] = response_mask
        new_batch.meta_info["micro_batch_size"] = self.config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu
        new_batch.meta_info["max_token_len"] = self.config.actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu
        new_batch.meta_info["use_dynamic_bsz"] = self.config.actor_rollout_ref.rollout.log_prob_use_dynamic_bsz
        new_batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
        
        # new_batch.batch["sequence_level_ppl"] = get_ppl(response_mask.bool(), new_batch.batch["vllm_log_probs"])
        return new_batch 

    def maybe_explore(self, is_explore, batch: DataProto):
        extra_data = None
        if is_explore:
            # filter the data that has positive scores 
            scores = batch.batch['token_level_scores'].sum(-1) # N, 
            # select all 
            selector = [('explore' in x['index']) and (y>-1.) for x,y in zip(batch.non_tensor_batch["extra_info"], scores)]
            explored = batch[selector]
            index_keys = list({x.split('explore')[-1] for x in explored.non_tensor_batch['index']})
            
            responses = explored.batch['responses']
            masks = explored.batch['response_mask']
            scores = explored.batch['token_level_scores'].sum(-1) # N, 
            non_tensor_batch = explored.non_tensor_batch
            indexes = np.asarray([x.split('explore')[-1] for x in explored.non_tensor_batch['index']])
            index2diff = defaultdict(list)
            for sc, ind in zip(scores, indexes): 
                index2diff[ind].append(sc.item())
            for ind, ls in index2diff.items():
                index2diff[ind] = np.mean(ls)
            difficulties = np.asarray([index2diff[ind] for ind in indexes])
            # corresponding_prompts_selector = [x in keys for x,y in zip(batch.non_tensor_batch["index"], scores)]
            corresponding_batch = batch[[not x for x in selector]] # non-explore batch 
            select_keys = ["prompts"]
            # attention_mask: prompts + responses != 151643 self.tokenizer.pad_token_id
            # select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "seq_level_rewards"]
            # prompts = corresponding_batch.batch['prompts']
            index2id = dict()
            for iidx, ind in enumerate(corresponding_batch.non_tensor_batch['index']):
                if ind not in index2id: index2id[ind] = iidx 
            
            idxlist = [index2id[idx] for idx in index_keys]
            non_explore_infos = [index_keys] + [corresponding_batch.batch[kk][idxlist] for kk in select_keys]
            memory = getattr(self, 'explore_replay_buffer', deque(maxlen=4))
            # need: ['prompts', 'attention_mask', 'input_ids', 'responses', 'position_ids', 'token_level_scores', 'token_level_rewards', 'response_mask', 'entropy', 'entropys', 'old_log_probs', 'advantages', 'returns']
            # breakpoint()
            
            memory.append(non_explore_infos + [indexes, responses, masks, scores, difficulties] + [{k:non_tensor_batch[k] for k in non_tensor_batch if k!='index'}])
            self.explore_replay_buffer = memory
            # print(responses.device, masks.device, scores.device)
            # ['attention_mask', 'responses', 'position_ids', 'prompts', 'input_ids', 'token_level_scores', 'token_level_rewards', 'response_mask']
            num_explore = scores.shape[0]
            nsamples = max(64, num_explore//2)
            print(f"===> add to buffer, num_explore {num_explore}")
            if len(self.explore_replay_buffer)>=4 or self.config.algorithm.filter_groups.enable:
                extra_data = sample_buffer(memory, n=nsamples, pad_token_id=self.tokenizer.pad_token_id, num_rollouts=self.config.actor_rollout_ref.rollout.n)
            
            if extra_data is not None:
                extra_data: DataProto = DataProto.from_single_dict(extra_data)
                print(f"===> concating {batch.batch.shape} and {extra_data.batch.shape}")
                # breakpoint()
                batch = DataProto.concat([batch, extra_data])
                size = batch.batch.shape[0]
                batch.reorder(torch.randperm(size))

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
        self.step_prompt_to_correctness = defaultdict(list)
        self.uid2multi_modal_data = defaultdict(dict)

        timing_raw = defaultdict(float)
        batch = None
        num_prompt_in_batch = 0
        num_gen_batches = 0
        is_explore = self.config.data.explore
        accompany_sft = getattr(self.config.trainer, "accompany_sft", False)
        if accompany_sft:
            sft_iterator = get_cyclic_iterator(self.sft_dataloader)
        else: sft_iterator = None
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                initial_batch = batch_dict 
                with _timer("step", timing_raw):
                    new_batch, metrics = self.make_newbatch_from_batchdict(initial_batch, timing_raw)
                    self.update_pass_at_k_tracking(new_batch)
                    num_gen_batches += 1
                    
                    # State Space Exploration
                    if getattr(self.config.algorithm, "sse", False)=="v2":
                        seq_ppl = new_batch.batch["sequence_level_ppl"].detach().numpy()
                        # correctness = new_batch.batch["token_level_scores"].sum(dim=-1).numpy()
                        correctness = new_batch.non_tensor_batch['acc'].astype(float)
                        
                        prompt_uid2metric_vals = defaultdict(list)
                        for uid, ppl, c in zip(new_batch.non_tensor_batch["uid"], seq_ppl, correctness):
                            prompt_uid2metric_vals[uid].append([ppl, c])
                        instability_list, confident_mistake_list = [], []
                        for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                            ppls, corrects = list(zip(*metric_vals)) # ppls => list of avg log PPL
                            correct_ppls = [ppl for ppl,cc in zip(ppls, corrects) if cc>0.5]
                            incorrect_ppls = [ppl for ppl,cc in zip(ppls, corrects) if cc<0.5]
                            over_instability_score = np.mean(correct_ppls) if len(correct_ppls)>0 else 0.0 # model is not confident in correct behavior
                            over_confidence_score = np.mean(incorrect_ppls) if len(incorrect_ppls)>0 else 0.0 
                            correct_weight = sum(corrects)/len(corrects)
                            prompt_uid2metric_vals[prompt_uid] = [over_instability_score, over_confidence_score, correct_weight]
                            if over_instability_score>0: instability_list.append(over_instability_score)
                            if over_confidence_score>0: confident_mistake_list.append(over_confidence_score)

                        instabilitys, confident_mistakes, c_weights = list(zip(*prompt_uid2metric_vals.values()))
                        uid_list = np.array(list(prompt_uid2metric_vals.keys()))
                        confident_mistakes = np.array(confident_mistakes)
                        instabilitys = np.array(instabilitys)
                        c_weights = np.array(c_weights)
                        normalized_confmistakes = (-confident_mistakes +max(confident_mistake_list))/(max(confident_mistake_list)-min(confident_mistake_list))
                        normalized_instabilitys = instabilitys
                        if len(instability_list)==0 or max(instability_list)-min(instability_list)==0:
                            print(f"==> [exploration] warning: instabilitys has less than one items")
                            normalized_instabilitys[normalized_instabilitys>1.] = 1.0
                        else:
                            print(f"instabilitys", instability_list)
                            normalized_instabilitys = (instabilitys - min(instability_list))/(max(instability_list)-min(instability_list))
                            normalized_instabilitys[normalized_instabilitys<0] = 0.0 
                        normalized_confmistakes[confident_mistakes<=0.] = 0.0
                        scores = np.maximum(normalized_instabilitys, normalized_confmistakes)
                        selected_idxes = np.argsort(scores)[-len(scores)//2:]
                        selected_acc = [prompt_uid2metric_vals[uid][-1] for uid in np.array(uid_list)[selected_idxes]]
                        index_list = set(np.array(uid_list)[selected_idxes]) # change by xuqixin, seems a typo of variable name
                        kept_traj_idxs = []
                        print(f"===> SSE v2: avg instabilitys of correct responses: {np.mean(instability_list)}; avg over confidence: {np.mean(confident_mistake_list)}")
                        for idx, uid in enumerate(new_batch.non_tensor_batch["uid"]):
                            if uid in index_list:
                                kept_traj_idxs.append(idx)
                        prev = new_batch
                        new_batch = new_batch[kept_traj_idxs]
                        batch = new_batch if batch is None else DataProto.concat([batch, new_batch])

                        num_qa_in_batch = batch.batch.shape[0]
                        target_qa = self.config.data.train_batch_size*self.config.actor_rollout_ref.rollout.n
                        if num_qa_in_batch < target_qa:
                            print(f"{num_qa_in_batch=} < {target_qa=}")
                            max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                            if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                print(f"{num_gen_batches=}. Keep generating...")
                                continue
                            else:
                                remain_qa = target_qa - num_qa_in_batch
                                batch = DataProto.concat([batch, prev[-remain_qa:]])
                                print(f"{num_gen_batches=} >= {max_num_gen_batches=}, have to fill with zero-advantages")
                                # raise ValueError(f"{num_gen_batches=} >= {max_num_gen_batches=}." + " Generated too many. Please check if your data are too difficult." + " You could also try set max_num_gen_batches=0 to enable endless trials.")
                        else:
                            # Align the batch
                            traj_bsz = target_qa
                            print(f"Collected {num_qa_in_batch} / {target_qa} qas. Collecting finished.")
                            batch = batch[:traj_bsz]
                        print(f"====> SSE done filtering with remaining {target_qa} qas. ")  
                    
                    elif getattr(self.config.algorithm, "sse", False)=="vl":
                        seq_ppl = new_batch.batch["sequence_level_ppl"].detach().numpy()
                        correctness = new_batch.non_tensor_batch['acc'].astype(float)
                        ntokens = new_batch.batch["response_mask"].sum(dim=-1).numpy()
                        ability_instability_w, uncertainty_w = 0.7, 0.3 
                        prompt_uid2metric_vals = defaultdict(list)
                        for uid, ppl, c, ntok in zip(new_batch.non_tensor_batch["uid"], seq_ppl, correctness, ntokens):
                            prompt_uid2metric_vals[uid].append([ppl, c, ntok])
                        for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                            ppls, corrects, ntoks = list(zip(*metric_vals)) # ppls => list of avg log PPL
                            state_uncertainty = np.mean(ppls) # the greater, the more uncertain 
                            state_instability = np.var(corrects) # the greater, the more unstable 
                            state_length = np.mean(ntoks)
                            prompt_uid2metric_vals[prompt_uid] = [state_uncertainty, state_instability, state_length]
                        uncertaintys, instabilitys, lengths = list(zip(*prompt_uid2metric_vals.values()))
                        uid_list = np.array(list(prompt_uid2metric_vals.keys()))
                        # std ranges from 0.0 to 0.5 
                        uncertaintys = np.array(uncertaintys)
                        lengths = np.array(lengths)
                        normalized_uncertaintys = (uncertaintys - uncertaintys.min())/(uncertaintys.max()-uncertaintys.min())
                        # normalized_instabilitys = np.array(instabilitys) * 2.0 # 0.0, 
                        instabilitys = np.array(instabilitys)
                        normalized_instabilitys = np.clip((instabilitys - instabilitys.min())/(instabilitys.max()-instabilitys.min()+1e-8), 0.0, 1.0)  
                        normalized_lengths = (lengths > np.mean(lengths)).astype(float)
                        scores = normalized_uncertaintys*uncertainty_w + normalized_instabilitys*ability_instability_w + normalized_lengths
                        # thresh = np.percentile(normalized_uncertaintys, 85) * uncertainty_w
                        # selected_idxes = np.arange(len(scores))[scores>thresh]
                        selected_idxes = np.argsort(scores)[-len(scores)//2:]
                        selected_acc = [prompt_uid2metric_vals[uid][-1] for uid in np.array(uid_list)[selected_idxes]]
                        print(f"===> SSE vl: {selected_acc=}")
                        print(f"===> SSE vl: avg uncertainty: {np.mean(uncertaintys)}; avg instability: {np.mean(instabilitys)}; avg length: {np.mean(lengths)}")
                        index_list = set(np.array(uid_list)[selected_idxes]) # change by xuqixin, seems a typo of variable name
                        kept_traj_idxs = []
                        for idx, uid in enumerate(new_batch.non_tensor_batch["uid"]):
                            if uid in index_list:
                                kept_traj_idxs.append(idx)
                        prev = new_batch
                        new_batch = new_batch[kept_traj_idxs]
                        batch = new_batch
                        print(f"===> [exploration] SSE VL done filtering with half qas. ")
                        # batch = new_batch if batch is None else DataProto.concat([batch, new_batch])

                        # num_qa_in_batch = batch.batch.shape[0]
                        # target_qa = self.config.data.train_batch_size*self.config.actor_rollout_ref.rollout.n
                        # if num_qa_in_batch < target_qa:
                        #     print(f"{num_qa_in_batch=} < {target_qa=}")
                        #     max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                        #     if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                        #         print(f"{num_gen_batches=}. Keep generating...")
                        #         continue
                        #     else:
                        #         remain_qa = target_qa - num_qa_in_batch
                        #         batch = DataProto.concat([batch, prev[-remain_qa:]])
                        #         print(f"{num_gen_batches=} >= {max_num_gen_batches=}, have to fill with zero-advantages")
                        #         # raise ValueError(f"{num_gen_batches=} >= {max_num_gen_batches=}." + " Generated too many. Please check if your data are too difficult." + " You could also try set max_num_gen_batches=0 to enable endless trials.")
                        # else:
                        #     # Align the batch
                        #     traj_bsz = target_qa
                        #     print(f"Collected {num_qa_in_batch} / {target_qa} qas. Collecting finished.")
                        #     batch = batch[:traj_bsz]
                        # print(f"===> [exploration] SSE done filtering with remaining {target_qa} qas. ")
                    elif getattr(self.config.algorithm, "sse", False)=="text":
                        seq_ppl = new_batch.batch["sequence_level_ppl"].detach().numpy()
                        correctness = new_batch.non_tensor_batch['acc'].astype(float)
                        ntokens = new_batch.batch["response_mask"].sum(dim=-1).numpy()
                        ability_instability_w, uncertainty_w = 0.7, 0.3 
                        prompt_uid2metric_vals = defaultdict(list)
                        for uid, ppl, c, ntok in zip(new_batch.non_tensor_batch["uid"], seq_ppl, correctness, ntokens):
                            prompt_uid2metric_vals[uid].append([ppl, c, ntok])
                        for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                            ppls, corrects, ntoks = list(zip(*metric_vals)) # ppls => list of avg log PPL
                            state_uncertainty = np.mean(ppls) # the greater, the more uncertain 
                            state_instability = np.var(corrects) # the greater, the more unstable 
                            state_length = np.mean(ntoks)
                            prompt_uid2metric_vals[prompt_uid] = [state_uncertainty, state_instability, state_length]
                        uncertaintys, instabilitys, lengths = list(zip(*prompt_uid2metric_vals.values()))
                        uid_list = np.array(list(prompt_uid2metric_vals.keys()))
                        # std ranges from 0.0 to 0.5 
                        uncertaintys = np.array(uncertaintys)
                        lengths = np.array(lengths)
                        normalized_uncertaintys = (uncertaintys - uncertaintys.min())/(uncertaintys.max()-uncertaintys.min())
                        instabilitys = np.array(instabilitys)
                        normalized_instabilitys = np.clip((instabilitys - instabilitys.min())/(instabilitys.max()-instabilitys.min()+1e-8), 0.0, 1.0)  
                        normalized_lengths = (lengths > np.mean(lengths)).astype(float)
                        scores = normalized_uncertaintys*uncertainty_w + normalized_instabilitys*ability_instability_w # + normalized_lengths
                        # thresh = np.percentile(normalized_uncertaintys, 85) * uncertainty_w
                        # selected_idxes = np.arange(len(scores))[scores>thresh]
                        selected_idxes = np.argsort(scores)[-len(scores)//2:]
                        selected_acc = [prompt_uid2metric_vals[uid][-1] for uid in np.array(uid_list)[selected_idxes]]
                        print(f"===> SSE text: {selected_acc=}")
                        print(f"===> SSE text: avg uncertainty: {np.mean(uncertaintys)}; avg instability: {np.mean(instabilitys)}; avg length: {np.mean(lengths)}")
                        index_list = set(np.array(uid_list)[selected_idxes]) # change by xuqixin, seems a typo of variable name
                        kept_traj_idxs = []
                        for idx, uid in enumerate(new_batch.non_tensor_batch["uid"]):
                            if uid in index_list:
                                kept_traj_idxs.append(idx)
                        prev = new_batch
                        new_batch = new_batch[kept_traj_idxs]
                        batch = new_batch 
                        
                        print(f"===> [exploration] SSE text done filtering with half qas. ")

                    # State Space exploration
                    elif getattr(self.config.algorithm, "sse", False)=="v1":
                        seq_ppl = new_batch.batch["sequence_level_ppl"].detach().numpy()
                        correctness = new_batch.non_tensor_batch['acc'].astype(float)
                        ability_instability_w, uncertainty_w = 0.7, 0.3 
                        prompt_uid2metric_vals = defaultdict(list)
                        for uid, ppl, c in zip(new_batch.non_tensor_batch["uid"], seq_ppl, correctness):
                            prompt_uid2metric_vals[uid].append([ppl, c])
                        for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                            ppls, corrects = list(zip(*metric_vals)) # ppls => list of avg log PPL
                            state_uncertainty = np.mean(ppls) # the greater, the more uncertain 
                            state_instability = np.var(corrects) # the greater, the more unstable 
                            prompt_uid2metric_vals[prompt_uid] = [state_uncertainty, state_instability]
                        uncertaintys, instabilitys = list(zip(*prompt_uid2metric_vals.values()))
                        uid_list = np.array(list(prompt_uid2metric_vals.keys()))
                        # std ranges from 0.0 to 0.5 
                        uncertaintys = np.array(uncertaintys)
                        normalized_uncertaintys = (uncertaintys - uncertaintys.min())/(uncertaintys.max()-uncertaintys.min())
                        # normalized_instabilitys = np.array(instabilitys) * 2.0 # 0.0, 
                        instabilitys = np.array(instabilitys)
                        normalized_instabilitys = np.clip((instabilitys - instabilitys.min())/(instabilitys.max()-instabilitys.min()+1e-8), 0.0, 1.0)  
                        scores = normalized_uncertaintys*uncertainty_w + normalized_instabilitys*ability_instability_w 
                        # thresh = np.percentile(normalized_uncertaintys, 85) * uncertainty_w
                        # selected_idxes = np.arange(len(scores))[scores>thresh]
                        selected_idxes = np.argsort(scores)[-len(scores)//2:]
                        selected_acc = [prompt_uid2metric_vals[uid][-1] for uid in np.array(uid_list)[selected_idxes]]
                        print(f"===> SSE v1: {selected_acc=}")
                        print(f"===> SSE v1: avg uncertainty: {np.mean(uncertaintys)}; avg instability: {np.mean(instabilitys)}")
                        index_list = set(np.array(uid_list)[selected_idxes]) # change by xuqixin, seems a typo of variable name
                        kept_traj_idxs = []
                        for idx, uid in enumerate(new_batch.non_tensor_batch["uid"]):
                            if uid in index_list:
                                kept_traj_idxs.append(idx)
                        prev = new_batch
                        new_batch = new_batch[kept_traj_idxs]
                        batch = new_batch if batch is None else DataProto.concat([batch, new_batch])

                        num_qa_in_batch = batch.batch.shape[0]
                        target_qa = self.config.data.train_batch_size*self.config.actor_rollout_ref.rollout.n
                        if num_qa_in_batch < target_qa:
                            print(f"{num_qa_in_batch=} < {target_qa=}")
                            max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                            if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                print(f"{num_gen_batches=}. Keep generating...")
                                continue
                            else:
                                remain_qa = target_qa - num_qa_in_batch
                                batch = DataProto.concat([batch, prev[-remain_qa:]])
                                print(f"{num_gen_batches=} >= {max_num_gen_batches=}, have to fill with zero-advantages")
                                # raise ValueError(f"{num_gen_batches=} >= {max_num_gen_batches=}." + " Generated too many. Please check if your data are too difficult." + " You could also try set max_num_gen_batches=0 to enable endless trials.")
                        else:
                            # Align the batch
                            traj_bsz = target_qa
                            print(f"Collected {num_qa_in_batch} / {target_qa} qas. Collecting finished.")
                            batch = batch[:traj_bsz]
                        print(f"===> [exploration] SSE done filtering with remaining {target_qa} qas. ")

                    # No Dynamic Filtering
                    elif not self.config.algorithm.filter_groups.enable:
                        batch = new_batch
                        print(f"===> [rollout] done adv. Dynamic Filtering: Not Enabled")

                    else:  # NOTE: When prompts after filtering is less than train batch size,
                        # we skip to the next generation batch
                        print(f"===> [exploration] done adv. Dynamic Filtering: Enabled")
                        metric_name = self.config.algorithm.filter_groups.metric
                        if metric_name == "seq_final_reward":
                            # Turn to numpy for easier filtering
                            new_batch.non_tensor_batch["seq_final_reward"] = new_batch.batch["token_level_rewards"].sum(dim=-1).numpy()
                        elif metric_name == "seq_reward":
                            new_batch.non_tensor_batch["seq_reward"] = new_batch.batch["token_level_scores"].sum(dim=-1).numpy()

                        # Collect the sequence reward for each trajectory
                        prompt_uid2metric_vals = defaultdict(list)
                        for uid, metric_val in zip(new_batch.non_tensor_batch["uid"], new_batch.non_tensor_batch[metric_name]):
                            prompt_uid2metric_vals[uid].append(metric_val)

                        prompt_uid2metric_std = {}

                        for prompt_uid, metric_vals in prompt_uid2metric_vals.items():
                            prompt_uid2metric_std[prompt_uid] = np.std(metric_vals)

                        kept_prompt_uids = [uid for uid, std in prompt_uid2metric_std.items() if std > 0 or len(prompt_uid2metric_vals[uid]) == 1]
                        num_prompt_in_batch += len(kept_prompt_uids)

                        kept_traj_idxs = []
                        for idx, traj_from_prompt_uid in enumerate(new_batch.non_tensor_batch["uid"]):
                            if traj_from_prompt_uid in kept_prompt_uids:
                                kept_traj_idxs.append(idx)
                        prev = new_batch
                        filtered_batch = new_batch[kept_traj_idxs]
                        target_qa = self.config.data.train_batch_size*self.config.actor_rollout_ref.rollout.n
                        if filtered_batch.batch.shape[0]>target_qa//2:
                            batch = new_batch 
                            print(f"directly using the un-filtered batch because it is not lower than half", filtered_batch.batch.shape[0], target_qa)
                        else:
                            batch = new_batch if batch is None else DataProto.concat([batch, filtered_batch])
                            print(f"concat filtered batch because it is lower than half", filtered_batch.batch.shape[0], target_qa)

                        num_qa_in_batch = batch.batch.shape[0]
                        
                        if num_qa_in_batch < target_qa:
                            print(f"{num_qa_in_batch=} < {target_qa=}")
                            max_num_gen_batches = self.config.algorithm.filter_groups.max_num_gen_batches
                            if max_num_gen_batches <= 0 or num_gen_batches < max_num_gen_batches:
                                print(f"{num_gen_batches=}. Keep generating...")
                                continue
                            else:
                                remain_qa = target_qa - num_qa_in_batch
                                batch = DataProto.concat([batch, prev[-remain_qa:]])
                                print(f"{num_gen_batches=} >= {max_num_gen_batches=}, have to fill with zero-advantages")
                                # raise ValueError(f"{num_gen_batches=} >= {max_num_gen_batches=}." + " Generated too many. Please check if your data are too difficult." + " You could also try set max_num_gen_batches=0 to enable endless trials.")
                        else:
                            # Align the batch
                            traj_bsz = target_qa
                            print(f"Collected {num_qa_in_batch} / {target_qa} qas. Collecting finished.")
                            batch = batch[:traj_bsz]
                        
                        print(f"===> [exploration] done filtering with remaining {target_qa} qas. ")  
                        
                    print(f"!!! [exploration] ase={self.config.algorithm.ase}")

                    # Action Space Exploration
                    if getattr(self.config.algorithm, "ase", "False")=="v1":
                        new_batch = batch 
                        response_mask = new_batch.batch['response_mask']
                        exceed_length = response_mask.sum(-1)==self.config.data.max_response_length
                        response = new_batch.batch['responses'].detach().numpy()

                        # 1. decode tokens and then segment steps. then get the maxppl segment
                        batch_texts = self.tokenizer.batch_decode(response, skip_special_tokens=True)
                        offsets = self.tokenizer(batch_texts, return_offsets_mapping=True)['offset_mapping']
                        segments, boxed_token = identify_segments(new_batch.batch['responses'], response_mask, offsets, self.tokenizer)
                        afters, befores, seg_ntokens, seg_ppls = get_maxppl_segment_start(segments, new_batch.batch['vllm_log_probs'], response_mask, boxed_token)
                        

                        # 2. combine the initial prompt and the response before maxppl segment
                        all_ids = new_batch.batch['input_ids']  
                        prompt_len = new_batch.batch['prompts'].size(1)
                        new_max = 0
                        new_prompts = []  
                        initial_prompt_ntokens = []
                        vocab_size_plus_added_tokens = self.tokenizer.vocab_size + len(self.tokenizer.added_tokens_encoder)
                        for i,pos in enumerate(befores):
                            rr = new_batch.batch['responses'][i]
                            if pos>0: # there are tokens that exceed vocab size in vllm generation. wierd.
                                maxv = rr[:pos].max().item()
                                if maxv >= vocab_size_plus_added_tokens or exceed_length[i]:
                                    pos = 0 
                                    befores[i] = 0

                            pp = new_batch.batch['prompts'][i]
                            num_left_pad = (pp==self.tokenizer.pad_token_id).sum().item()
                            num_prompt_tokens = prompt_len - num_left_pad
                            initial_prompt_ntokens.append(num_prompt_tokens)
                            right_index = prompt_len + pos
                            # assert right_index< all_ids.size(1), f"right_index {right_index} exceeds input_ids size {all_ids.size(1)}"
                            temp = all_ids[i, num_left_pad:right_index]
                            # temp = torch.cat([pp[num_left_pad:], rr[:pos]], dim=0)
                            new_prompts.append(temp) 
                            new_max = max(new_max, len(temp))
                        new_prompts = torch.stack([torch.nn.functional.pad(entry, [new_max-len(entry), 0], "constant", self.tokenizer.pad_token_id) for entry in new_prompts], dim=0)
                        
                        # 3. mock a batch for the prompt-partial-response inputs
                        all_attn_mask = get_attention_mask(new_prompts, self.tokenizer.pad_token_id, new_batch.batch['prompts'].dtype)
                        all_pos_ids = compute_position_id_with_mask(all_attn_mask)
                        sel_keys = ['data_source', 'ability', 'reward_model', 'extra_info', 'raw_prompt', 'index', ]
                        # new_batch_dict = {k:np.array([xx for xx in initial_batch[k] for _ in range(self.config.actor_rollout_ref.rollout.n)]) for k in sel_keys} # initial_batch? if sse or online filter, there might be many batch_dict
                        new_batch_dict = {k: new_batch.non_tensor_batch[k]  for k in sel_keys}
                        if "multi_modal_inputs" in new_batch.non_tensor_batch.keys():
                            new_batch_dict['multi_modal_inputs'] = np.array(new_batch.non_tensor_batch['multi_modal_inputs'])
                            multi_modal_data_list = [self.uid2multi_modal_data[uid] for uid in new_batch.non_tensor_batch['uid']]
                            new_batch_dict['multi_modal_data'] = np.array(multi_modal_data_list)
                            new_batch_dict['raw_prompt_ids'] = []
                            for new_prompt in new_prompts:
                                raw_prompt_ids = new_prompt.tolist()
                                if self.tokenizer.pad_token_id in raw_prompt_ids:
                                    last_index = len(raw_prompt_ids) - raw_prompt_ids[::-1].index(self.tokenizer.pad_token_id)
                                    raw_prompt_ids = raw_prompt_ids[last_index:] # remove the padding tokens
                                assert self.tokenizer.encode('<|image_pad|>')[0] == 151655, "Check if base model is from Qwen-Series"
                                raw_prompt_ids = reduce_consecutive_repeats(raw_prompt_ids, self.tokenizer.encode('<|image_pad|>')[0])
                                new_batch_dict['raw_prompt_ids'].append(raw_prompt_ids)
                            new_batch_dict['raw_prompt_ids'] = np.array(new_batch_dict['raw_prompt_ids'], dtype=object)
                        new_batch_dict['input_ids'] = new_prompts 
                        new_batch_dict['attention_mask'] = all_attn_mask 
                        new_batch_dict['position_ids'] = all_pos_ids 

                        # 4. vllm generation for the mocked batch
                        new_ase_batch, metrics_ = self.make_newbatch_from_batchdict(new_batch_dict, timing_raw, meta_info={'do_single':'True'}) # just a hack to keep sampling n=1
                        self.update_pass_at_k_tracking(new_ase_batch)
                        
                        # 5. get the explored new partial rollout
                        gen_ids = new_ase_batch.batch['input_ids']
                        allowed_rsp_len = new_batch.batch['responses'].size(1)
                        new_gens = []
                        
                        for i,(partial_rsp_n, prompt_n) in enumerate(zip(befores,initial_prompt_ntokens)):
                            # [pad][prompt]|[partial][new response]
                            num_left_pad = (new_ase_batch.batch['prompts'][i]==self.tokenizer.pad_token_id).sum()
                            num_new_response = new_ase_batch.batch['response_mask'][i].sum().item()
                            num_full_response = num_new_response + partial_rsp_n
                            response_start = prompt_n + num_left_pad
                            print(f"initial response {partial_rsp_n}, following response {num_new_response}, full response {num_full_response}")
                            this_response = gen_ids[i, response_start:response_start+allowed_rsp_len]
                            # this_text = self.tokenizer.decode(this_response, skip_special_tokens=True)
                            new_gens.append(pad_sequence_to_length(this_response, allowed_rsp_len, self.tokenizer.pad_token_id, left_pad=False)) 
                        
                        # 6. make new_ase_batch from the explored rollout
                        new_gens = torch.stack(new_gens, dim=0)
                        prompts = new_batch.batch['prompts']
                        all_ids = torch.cat([prompts, new_gens], dim=-1)
                        all_attn_mask = get_attention_mask(all_ids, self.tokenizer.pad_token_id, new_batch.batch['prompts'].dtype)
                        all_pos_ids = compute_position_id_with_mask(all_attn_mask)
                        new_ase_batch.batch['input_ids'] = all_ids
                        new_ase_batch.batch['attention_mask'] = all_attn_mask
                        new_ase_batch.batch['position_ids'] = all_pos_ids
                        new_ase_batch.batch['prompts'] = prompts
                        new_ase_batch.batch['responses'] = new_gens
                        new_ase_batch.non_tensor_batch['index'] = np.array(["ase"+xx for xx in new_ase_batch.non_tensor_batch['index']])
                        # new_ase_batch.batch['vllm_log_probs'] = new_vllm_logps
                        new_ase_batch.batch['response_mask'] = compute_response_mask(new_ase_batch)
                        # new_ase_batch.batch['sequence_level_ppl'] = get_ppl(new_ase_batch.batch['response_mask'].bool(), new_ase_batch.batch['vllm_log_probs'])
                        # TODO: since some new rollouts will be truncated, directly copying the outcome somes seems to induce incorrect reward?
                        # might need to check whether such truncated rollouts are with eos. 
                        # scores = new_ase_batch.batch["token_level_scores"].sum(dim=-1)
                        scores = new_ase_batch.non_tensor_batch['acc'] # new_ase_batch.batch["token_level_scores"].sum(dim=-1)
                        new_ase_batch.batch["token_level_scores"][:] = 0. 
                        for iii, sc in enumerate(scores):
                            new_ase_batch.batch["token_level_scores"][iii,0] = float(sc)
                        new_ase_batch.batch["token_level_rewards"] = new_ase_batch.batch["token_level_scores"]
                        print(f'prev batch avg score: {new_batch.batch["token_level_scores"].sum(-1).mean().item()}, new batch avg score: {new_ase_batch.batch["token_level_scores"].sum(-1).mean().item()}')

                        new_ase_batch.pop(batch_keys=["vllm_log_probs", "sequence_level_ppl"])
                        ase_keys = new_ase_batch.batch.keys() 
                        drop_keys = [k for k in new_batch.batch.keys() if k not in ase_keys]
                        new_batch.pop(batch_keys=drop_keys)
                        ase_keys = new_ase_batch.non_tensor_batch.keys()
                        drop_keys = [k for k in new_batch.non_tensor_batch.keys() if k not in ase_keys]
                        [new_batch.non_tensor_batch.pop(k) for k in drop_keys]
                        batch = DataProto.concat([new_batch, new_ase_batch]) 
                    elif getattr(self.config.algorithm, "ase", False)=="v2": # TODO: if already has but wait, use v1
                        new_batch = batch 
                        response_mask = new_batch.batch['response_mask']
                        response = new_batch.batch['responses'].detach().numpy()
                        exceed_length = response_mask.sum(-1)==self.config.data.max_response_length

                        # 1. decode tokens and then segment steps. then get the maxppl segment
                        batch_texts = self.tokenizer.batch_decode(response, skip_special_tokens=True)
                        offsets = self.tokenizer(batch_texts, return_offsets_mapping=True)['offset_mapping']
                        befores = [len(ls) for ls in offsets]
                        # segments, boxed_token = identify_segments(new_batch.batch['responses'], response_mask, offsets, self.tokenizer)
                        # afters, befores, seg_ntokens, seg_ppls = get_maxppl_segment_start(segments, new_batch.batch['vllm_log_probs'], response_mask, boxed_token)
                        

                        # 2. combine the initial prompt and the response before maxppl segment
                        all_ids = new_batch.batch['input_ids']  
                        prompt_len = new_batch.batch['prompts'].size(1)
                        new_max = 0
                        new_prompts = []  
                        initial_prompt_ntokens = []
                        append_ids = self.tokenizer("\n\nAlternatively", return_tensors='pt', add_special_tokens=False,)['input_ids'][0]
                        append_ids2 = self.tokenizer("\n\nWait", return_tensors='pt', add_special_tokens=False,)['input_ids'][0]
                        
                        # append_ids = self.tokenizer("\n\nBut wait", return_tensors='pt', add_special_tokens=False,)['input_ids'][0]
                        # append_ids2 = self.tokenizer("\n\nAlternatively", return_tensors='pt', add_special_tokens=False,)['input_ids'][0]
                        space_id = self.tokenizer(" ", return_tensors='pt')['input_ids'][0][0]
                        vocab_size_plus_added_tokens = self.tokenizer.vocab_size + len(self.tokenizer.added_tokens_encoder)
                        bsz = new_batch.batch['responses'].size(0) 
                        selector = [True for _ in range(bsz)] 
                        remove_size = bsz//2 
                        removed_indices = []
                        exceed = 0
                        already = 0
                        for i,pos in enumerate(befores):
                            rr = new_batch.batch['responses'][i]

                            pp = new_batch.batch['prompts'][i]
                            num_left_pad = (pp==self.tokenizer.pad_token_id).sum().item()
                            num_prompt_tokens = prompt_len - num_left_pad
                            initial_prompt_ntokens.append(num_prompt_tokens)
                            right_index = prompt_len + pos
                            if right_index-num_left_pad>self.config.data.max_response_length or exceed_length[i]:
                                print(f"[ase] {right_index}->{num_left_pad}: exceeding {self.config.data.max_response_length}")
                                befores[i] = 0
                                exceed += 1
                                right_index = prompt_len
                            if (all_ids[i, num_left_pad:right_index]==append_ids[-1]).any():
                                print(f"[ase] already has but wait")
                                to_append = append_ids2
                                already += 1
                            else: to_append = append_ids
                            # assert right_index< all_ids.size(1), f"right_index {right_index} exceeds input_ids size {all_ids.size(1)}"
                            temp = torch.cat([all_ids[i, num_left_pad:right_index], to_append])
                            has_abnormal_token = temp.max().item()>=vocab_size_plus_added_tokens
                            temp[temp>=vocab_size_plus_added_tokens] = space_id
                            # there are definitely bad generations, first remove them 
                            if has_abnormal_token and len(removed_indices)<remove_size:
                                print(f"[ase] has abnormal tokens, remove")
                                removed_indices.append(i)
                                selector[i] = False
                            new_prompts.append(temp) 
                            new_max = max(new_max, len(temp))
                        new_prompts = torch.stack([torch.nn.functional.pad(entry, [new_max-len(entry), 0], "constant", self.tokenizer.pad_token_id) for entry in new_prompts], dim=0)
                        
                        # 3. mock a batch for the prompt-partial-response inputs
                        all_attn_mask = get_attention_mask(new_prompts, self.tokenizer.pad_token_id, new_batch.batch['prompts'].dtype)
                        all_pos_ids = compute_position_id_with_mask(all_attn_mask)
                        sel_keys = ['data_source', 'ability', 'reward_model', 'extra_info', 'raw_prompt', 'index', ]
                        # new_batch_dict = {k:np.array([xx for xx in initial_batch[k] for _ in range(self.config.actor_rollout_ref.rollout.n)]) for k in sel_keys} # initial_batch? if sse or online filter, there might be many batch_dict
                        new_batch_dict = {k: new_batch.non_tensor_batch[k]  for k in sel_keys}
                        if "multi_modal_inputs" in new_batch.non_tensor_batch.keys():
                            new_batch_dict['multi_modal_inputs'] = np.array(new_batch.non_tensor_batch['multi_modal_inputs'])
                            multi_modal_data_list = [self.uid2multi_modal_data[uid] for uid in new_batch.non_tensor_batch['uid']]
                            new_batch_dict['multi_modal_data'] = np.array(multi_modal_data_list)
                            new_batch_dict['raw_prompt_ids'] = []
                            for new_prompt in new_prompts:
                                raw_prompt_ids = new_prompt.tolist()
                                if self.tokenizer.pad_token_id in raw_prompt_ids:
                                    last_index = len(raw_prompt_ids) - raw_prompt_ids[::-1].index(self.tokenizer.pad_token_id)
                                    raw_prompt_ids = raw_prompt_ids[last_index:] # remove the padding tokens
                                assert self.tokenizer.encode('<|image_pad|>')[0] == 151655, "Check if base model is from Qwen-Series"
                                raw_prompt_ids = reduce_consecutive_repeats(raw_prompt_ids, self.tokenizer.encode('<|image_pad|>')[0])
                                new_batch_dict['raw_prompt_ids'].append(raw_prompt_ids)
                            new_batch_dict['raw_prompt_ids'] = np.array(new_batch_dict['raw_prompt_ids'], dtype=object)
                        new_batch_dict['input_ids'] = new_prompts 
                        new_batch_dict['attention_mask'] = all_attn_mask 
                        new_batch_dict['position_ids'] = all_pos_ids 

                        # 4. vllm generation for the mocked batch
                        new_ase_batch, metrics_ = self.make_newbatch_from_batchdict(new_batch_dict, timing_raw, meta_info={'do_single':'True'}) # just a hack to keep sampling n=1
                        acc_score = new_ase_batch.non_tensor_batch['acc']
                        
                        # maybe we can set some false selector by checking whether the new_ase response is too long
                        group_size = self.config.actor_rollout_ref.rollout.n
                        # --- Pass 1: Find 'False' entries ---
                        print(f"--- Pass 1: Searching for 'False' entries (current {len(removed_indices)}, exceed {exceed}/{len(befores)}, already {already}/{len(befores)} ---")
                        # Iterate through the starting points of the groups
                        for i in range(group_size):
                            # Iterate through the elements with a step of group_size
                            for j in range(i, bsz, group_size):
                                # Check if we have already found the desired number of elements
                                if len(removed_indices) >= remove_size:
                                    break
                                # If the score is False and the element has not been selected yet
                                if not acc_score[j] and selector[j]:
                                    # Mark the element as selected
                                    selector[j] = False
                                    # Add the index to our list
                                    removed_indices.append(j)
                            # Break the outer loop as well if we've found enough elements
                            if len(removed_indices) >= remove_size:
                                break

                        print(f"Found {len(removed_indices)} 'False' entries: {removed_indices}")

                        # --- Pass 2: Fill with any entries if needed ---
                        if len(removed_indices) < remove_size:
                            print("\n--- Pass 2: Not enough 'False' entries found. Adding any available entries. ---")
                            # Iterate again to fill the remaining spots
                            for i in range(group_size):
                                for j in range(i, bsz, group_size):
                                    if len(removed_indices) >= remove_size:
                                        break
                                    # If the element has not been selected yet, add it
                                    if selector[j]:
                                        selector[j] = False
                                        removed_indices.append(j)
                                if len(removed_indices) >= remove_size:
                                    break

                        print(f"\nFinal indices to remove: {removed_indices}")
                        print(f"Total elements to remove: {len(removed_indices)}")
                        new_ase_batch = new_ase_batch[selector]
                        self.update_pass_at_k_tracking(new_ase_batch)
                        ############ re-add the initial response
                        # 5. get the explored new partial rollout
                        gen_ids = new_ase_batch.batch['input_ids']
                        allowed_rsp_len = new_batch.batch['responses'].size(1)
                        new_gens = []
                        befores = [x for x,ss in zip(befores, selector) if ss]
                        initial_prompt_ntokens = [x for x,ss in zip(initial_prompt_ntokens, selector) if ss]
                        for i,(partial_rsp_n, prompt_n) in enumerate(zip(befores,initial_prompt_ntokens)):
                            # [pad][prompt]|[partial][new response]
                            num_left_pad = (new_ase_batch.batch['prompts'][i]==self.tokenizer.pad_token_id).sum()
                            num_new_response = new_ase_batch.batch['response_mask'][i].sum().item()
                            num_full_response = num_new_response + partial_rsp_n
                            response_start = prompt_n + num_left_pad
                            print(f"initial response {partial_rsp_n}, following response {num_new_response}, full response {num_full_response}")
                            this_response = gen_ids[i, response_start:response_start+allowed_rsp_len]
                            # this_text = self.tokenizer.decode(this_response, skip_special_tokens=True)
                            new_gens.append(pad_sequence_to_length(this_response, allowed_rsp_len, self.tokenizer.pad_token_id, left_pad=False)) 
                        
                        # 6. make new_ase_batch from the explored rollout
                        new_gens = torch.stack(new_gens, dim=0)
                        prompts = new_batch.batch['prompts'][selector]
                        all_ids = torch.cat([prompts, new_gens], dim=-1)
                        all_attn_mask = get_attention_mask(all_ids, self.tokenizer.pad_token_id, new_batch.batch['prompts'].dtype)
                        all_pos_ids = compute_position_id_with_mask(all_attn_mask)
                        new_ase_batch.batch['input_ids'] = all_ids
                        new_ase_batch.batch['attention_mask'] = all_attn_mask
                        new_ase_batch.batch['position_ids'] = all_pos_ids
                        new_ase_batch.batch['prompts'] = prompts
                        new_ase_batch.batch['responses'] = new_gens
                        new_ase_batch.batch['response_mask'] = compute_response_mask(new_ase_batch)
                        ############
                        new_ase_batch.non_tensor_batch['index'] = np.array(["ase"+xx for xx in new_ase_batch.non_tensor_batch['index']])
                        scores = new_ase_batch.batch["token_level_scores"].sum(dim=-1)
                        new_ase_batch.batch["token_level_scores"][:] = 0. 
                        new_ase_batch.batch["token_level_scores"][:, 0] = scores
                        new_ase_batch.batch["token_level_rewards"] = new_ase_batch.batch["token_level_scores"]
                        print(f'prev batch avg score: {new_batch.batch["token_level_scores"].sum(-1).mean().item()}, new batch avg score: {new_ase_batch.batch["token_level_scores"].sum(-1).mean().item()}')

                        new_ase_batch.pop(batch_keys=["vllm_log_probs", "sequence_level_ppl"])
                        ase_keys = new_ase_batch.batch.keys() 
                        drop_keys = [k for k in new_batch.batch.keys() if k not in ase_keys]
                        new_batch.pop(batch_keys=drop_keys)
                        ase_keys = new_ase_batch.non_tensor_batch.keys()
                        drop_keys = [k for k in new_batch.non_tensor_batch.keys() if k not in ase_keys]
                        [new_batch.non_tensor_batch.pop(k) for k in drop_keys]
                        # breakpoint()
                        batch = DataProto.concat([new_batch, new_ase_batch]) 
                        acc_scores = batch.non_tensor_batch['acc']
                        avg_score = batch.batch["token_level_scores"].sum(-1).mean().item()
                        print(f"mean acc: {np.mean(acc_scores)} vs {avg_score}")
                    
                    elif getattr(self.config.algorithm, "ase", "False")=="v3" and self.global_steps>=40:
                        new_batch = batch 
                        response_mask = new_batch.batch['response_mask']
                        exceed_length = response_mask.sum(-1)==self.config.data.max_response_length
                        response = new_batch.batch['responses'].detach().numpy()

                        # 1. decode tokens and then segment steps. then get the maxppl segment
                        batch_texts = self.tokenizer.batch_decode(response, skip_special_tokens=True)
                        offsets = self.tokenizer(batch_texts, return_offsets_mapping=True)['offset_mapping']
                        segments, boxed_token = identify_segments(new_batch.batch['responses'], response_mask, offsets, self.tokenizer)
                        # breakpoint()
                        afters, befores, seg_ntokens, seg_ppls = get_maxppl_segment_start(segments, new_batch.batch['vllm_log_probs'], response_mask, boxed_token, budget=2000, topk=True)
                        
                        append_ids = self.tokenizer("\n\nHmm, maybe", return_tensors='pt', add_special_tokens=False,)['input_ids'][0]
                        append_ids2 = self.tokenizer("\n\nBut wait", return_tensors='pt', add_special_tokens=False,)['input_ids'][0]
                        append_ids3 = self.tokenizer("\n\nWait, let me think", return_tensors='pt', add_special_tokens=False,)['input_ids'][0]

                        append_collections = [append_ids, append_ids2, append_ids3]
                        # 2. combine the initial prompt and the response before maxppl segment
                        all_ids = new_batch.batch['input_ids']  
                        prompt_len = new_batch.batch['prompts'].size(1)
                        new_max = 0
                        new_prompts = []  
                        initial_prompt_ntokens = []
                        vocab_size_plus_added_tokens = self.tokenizer.vocab_size + len(self.tokenizer.added_tokens_encoder)
                        abnormal = 0
                        noseg = 0
                        exc = 0
                        for i,pos in enumerate(befores):
                            rr = new_batch.batch['responses'][i]
                            # check abnormal tokens
                            if pos>0: 
                                maxv = rr[:pos].max().item()
                                if maxv >= vocab_size_plus_added_tokens or exceed_length[i]:
                                    pos = 0 
                                    befores[i] = 0
                                    abnormal += 0 if exceed_length[i] else 1 
                                    if exceed_length[i]: exc += 1
                            else: noseg += 1

                            pp = new_batch.batch['prompts'][i]
                            num_left_pad = (pp==self.tokenizer.pad_token_id).sum().item()
                            num_prompt_tokens = prompt_len - num_left_pad
                            initial_prompt_ntokens.append(num_prompt_tokens)
                            right_index = prompt_len + pos
                            if right_index-num_left_pad>self.config.data.max_response_length:
                                print(f"[ase] {right_index}->{num_left_pad}: exceeding {self.config.data.max_response_length}")
                                befores[i] = 0
                                exc += 1
                                right_index = prompt_len
                            if befores[i]>0:
                                to_append_idx = np.random.choice(np.arange(len(append_collections)))
                                to_append = append_collections[to_append_idx]
                                temp = torch.cat([all_ids[i, num_left_pad:right_index], to_append])
                            else:
                                temp = all_ids[i, num_left_pad:right_index]
                            new_prompts.append(temp) 
                            new_max = max(new_max, len(temp))
                        print(f"asev3 stats: abnormal={abnormal}, exceed={exc}, zero_from_noseg={noseg}, total={len(befores)}")
                        new_prompts = torch.stack([torch.nn.functional.pad(entry, [new_max-len(entry), 0], "constant", self.tokenizer.pad_token_id) for entry in new_prompts], dim=0)
                        
                        # 3. mock a batch for the prompt-partial-response inputs
                        all_attn_mask = get_attention_mask(new_prompts, self.tokenizer.pad_token_id, new_batch.batch['prompts'].dtype)
                        all_pos_ids = compute_position_id_with_mask(all_attn_mask)
                        sel_keys = ['data_source', 'ability', 'reward_model', 'extra_info', 'raw_prompt', 'index', ]
                        # new_batch_dict = {k:np.array([xx for xx in initial_batch[k] for _ in range(self.config.actor_rollout_ref.rollout.n)]) for k in sel_keys} # initial_batch? if sse or online filter, there might be many batch_dict
                        new_batch_dict = {k: new_batch.non_tensor_batch[k]  for k in sel_keys}
                        if "multi_modal_inputs" in new_batch.non_tensor_batch.keys():
                            new_batch_dict['multi_modal_inputs'] = np.array(new_batch.non_tensor_batch['multi_modal_inputs'])
                            multi_modal_data_list = [self.uid2multi_modal_data[uid] for uid in new_batch.non_tensor_batch['uid']]
                            new_batch_dict['multi_modal_data'] = np.array(multi_modal_data_list)
                            new_batch_dict['raw_prompt_ids'] = []
                            for new_prompt in new_prompts:
                                raw_prompt_ids = new_prompt.tolist()
                                if self.tokenizer.pad_token_id in raw_prompt_ids:
                                    last_index = len(raw_prompt_ids) - raw_prompt_ids[::-1].index(self.tokenizer.pad_token_id)
                                    raw_prompt_ids = raw_prompt_ids[last_index:] # remove the padding tokens
                                assert self.tokenizer.encode('<|image_pad|>')[0] == 151655, "Check if base model is from Qwen-Series"
                                raw_prompt_ids = reduce_consecutive_repeats(raw_prompt_ids, self.tokenizer.encode('<|image_pad|>')[0])
                                new_batch_dict['raw_prompt_ids'].append(raw_prompt_ids)
                            new_batch_dict['raw_prompt_ids'] = np.array(new_batch_dict['raw_prompt_ids'], dtype=object)
                        new_batch_dict['input_ids'] = new_prompts 
                        new_batch_dict['attention_mask'] = all_attn_mask 
                        new_batch_dict['position_ids'] = all_pos_ids 

                        # 4. vllm generation for the mocked batch
                        new_ase_batch, metrics_ = self.make_newbatch_from_batchdict(new_batch_dict, timing_raw, meta_info={'do_single':'True'}) # just a hack to keep sampling n=1
                        self.update_pass_at_k_tracking(new_ase_batch)
                        
                        # 5. get the explored new partial rollout
                        gen_ids = new_ase_batch.batch['input_ids']
                        allowed_rsp_len = new_batch.batch['responses'].size(1)
                        new_gens = []
                        
                        for i,(partial_rsp_n, prompt_n) in enumerate(zip(befores,initial_prompt_ntokens)):
                            # [pad][prompt]|[partial][new response]
                            num_left_pad = (new_ase_batch.batch['prompts'][i]==self.tokenizer.pad_token_id).sum()
                            num_new_response = new_ase_batch.batch['response_mask'][i].sum().item()
                            num_full_response = num_new_response + partial_rsp_n
                            response_start = prompt_n + num_left_pad
                            print(f"initial response {partial_rsp_n}, following response {num_new_response}, full response {num_full_response}")
                            this_response = gen_ids[i, response_start:response_start+allowed_rsp_len]
                            # this_text = self.tokenizer.decode(this_response, skip_special_tokens=True)
                            new_gens.append(pad_sequence_to_length(this_response, allowed_rsp_len, self.tokenizer.pad_token_id, left_pad=False)) 
                        
                        # 6. make new_ase_batch from the explored rollout
                        new_gens = torch.stack(new_gens, dim=0)
                        prompts = new_batch.batch['prompts']
                        all_ids = torch.cat([prompts, new_gens], dim=-1)
                        all_attn_mask = get_attention_mask(all_ids, self.tokenizer.pad_token_id, new_batch.batch['prompts'].dtype)
                        all_pos_ids = compute_position_id_with_mask(all_attn_mask)
                        new_ase_batch.batch['input_ids'] = all_ids
                        new_ase_batch.batch['attention_mask'] = all_attn_mask
                        new_ase_batch.batch['position_ids'] = all_pos_ids
                        new_ase_batch.batch['prompts'] = prompts
                        new_ase_batch.batch['responses'] = new_gens
                        new_ase_batch.non_tensor_batch['index'] = np.array(["ase"+xx for xx in new_ase_batch.non_tensor_batch['index']])
                        # new_ase_batch.batch['vllm_log_probs'] = new_vllm_logps
                        new_ase_batch.batch['response_mask'] = compute_response_mask(new_ase_batch)
                        # new_ase_batch.batch['sequence_level_ppl'] = get_ppl(new_ase_batch.batch['response_mask'].bool(), new_ase_batch.batch['vllm_log_probs'])
                        # TODO: since some new rollouts will be truncated, directly copying the outcome somes seems to induce incorrect reward?
                        # might need to check whether such truncated rollouts are with eos. 
                        # scores = new_ase_batch.batch["token_level_scores"].sum(dim=-1)
                        scores = new_ase_batch.non_tensor_batch['acc'] # new_ase_batch.batch["token_level_scores"].sum(dim=-1)
                        new_ase_batch.batch["token_level_scores"][:] = 0. 
                        for iii, sc in enumerate(scores):
                            new_ase_batch.batch["token_level_scores"][iii,0] = float(sc)
                        new_ase_batch.batch["token_level_rewards"] = new_ase_batch.batch["token_level_scores"]
                        print(f'prev batch avg score: {new_batch.batch["token_level_scores"].sum(-1).mean().item()}, new batch avg score: {new_ase_batch.batch["token_level_scores"].sum(-1).mean().item()}')

                        new_ase_batch.pop(batch_keys=["vllm_log_probs", "sequence_level_ppl"])
                        ase_keys = new_ase_batch.batch.keys() 
                        drop_keys = [k for k in new_batch.batch.keys() if k not in ase_keys]
                        new_batch.pop(batch_keys=drop_keys)
                        ase_keys = new_ase_batch.non_tensor_batch.keys()
                        drop_keys = [k for k in new_batch.non_tensor_batch.keys() if k not in ase_keys]
                        [new_batch.non_tensor_batch.pop(k) for k in drop_keys]
                        batch = DataProto.concat([new_batch, new_ase_batch]) 
                    

                    frac_in_gts = np.mean(["frac" in x['ground_truth'] for x in batch.non_tensor_batch['reward_model']])

                    metrics__ = self.report_pass_at_k()  
                    metrics__['data/frac_in_gts'] = frac_in_gts
                    metrics.update(metrics__)
                    # print(batch.non_tensor_batch.keys())
                    difficulties = calculate_statistics(batch)
                    # breakpoint()
                    metrics.update({f"exploration/{k}":v for k,v in difficulties.items()})
                    ngramstats = ngram_stats(batch, self.tokenizer)
                    metrics.update({f"exploration/{k}":v for k,v in ngramstats.items()})
                    self.uid2multi_modal_data.clear()

                    if accompany_sft:
                        sft_batch_dict = next(sft_iterator)
                        sfft_batch = self.make_sftbatch_from_batchdict(sft_batch_dict)
                        # TODO: handle sft batch
                    # === Updating ===
                    if "vllm_log_probs" in batch.batch:
                        batch.pop(batch_keys=['vllm_log_probs'])
                    if "sequence_level_ppl" in batch.batch and is_explore:
                        print(f"===> Warning: if you use ppl_reg, explorer not compatible with sse")
                        batch.pop(batch_keys=['sequence_level_ppl'])
                    if "response_mask" not in batch.batch:
                        batch.batch["response_mask"] = compute_response_mask(batch)
           
                    # self.maybe_explore()

                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)
                    
                    print(f"===> [rollout] done filtering. Compute entropy")  
                    
                    # todo: compute train entropy
                    with Timer(name='compute_all_entropy', text="{name}: {seconds:.1f} seconds") as timer:
                        batch.meta_info['is_filtered'] = False
                        batch.meta_info['train_mode'] = False
                        batch.meta_info['val_set'] = False
                        # data_source_lst = []
                        # data_source_reward = {}
                        # data_source_entropy = {}
                      
                        # actor_output_entropy = self.actor_rollout_wg.compute_entropy_for_every_source(data=batch)
                        # actor_output_entropy_final = actor_output_entropy.batch['output_entropy_loss_val'] 
                        
                        # batch.batch['entropy'] = batch.batch['entropys'] # actor_output_entropy.batch['output_entropy_val']
                        # batch.batch['entropy_loss'] = actor_output_entropy.batch['output_entropy_loss_val']

                        # responses = batch.batch['responses']
                        # response_length = responses.size(1)
                        # attention_mask = batch.batch['attention_mask']
                        # response_mask = attention_mask[:, -response_length:]
                        

                    #     # 新增代码：过滤 entropy 并统计不同区间的比例
                        # entropy = batch.batch['entropy']
                        # masked_entropy = entropy[response_mask.bool()]
                        # breakpoint()

                    #     # 定义区间
                    #     # bins = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
                    #     # hist, _ = torch.histogram(masked_entropy, bins=torch.tensor(bins, dtype=torch.float32, device=masked_entropy.device))
                    #     # total = masked_entropy.numel()
                    #     # ratios = hist / total if total > 0 else torch.zeros_like(hist)

                    #     # # 打印结果
                    #     # print("Entropy ratios in different intervals:")
                    #     # for i in range(len(bins) - 1):
                    #     #     metrics[f"train_entropy_ratio/{bins[i]:.2f}-{bins[i + 1]:.2f}"].append(ratios[i].item())

                    #     #     print(f"{bins[i]:.2f}-{bins[i + 1]:.2f}: {ratios[i].item():.4f}")
                    #     # print(f"> {bins[-1]:.2f}: {1 - ratios.sum().item():.4f}")

                    #     # ... existing code ...

        
                    #     data_source_lst.append(batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))

                    #     data_sources = np.concatenate(data_source_lst, axis=0)
                        
        
                    #     for i in range(actor_output_entropy_final.shape[0]):
                    #         data_source = data_sources[i]
                    #         if data_source not in data_source_entropy:
                    #             data_source_entropy[data_source] = []
                                
                    #         data_source_entropy[data_source].append( actor_output_entropy_final[i].item())
                
                            
                    #     for data_source, entropy in data_source_entropy.items():
                    #         metrics[f'train_entropy/{data_source}'] = np.mean(entropy)
                            
                    #     metrics[f'train_entropy/all'] = actor_output_entropy_final.mean().item()
                
                    #     # metrics.update(actor_output_metrics)
                    # metrics['timing/compute_all_entropy'] = timer.last

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    print(f"====> Compute log probs. ")
                    # recompute old_log_probs
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        batch = batch.union(old_log_prob)
                    
                    # if (self.global_steps%4==0):
                    batch_dump = extract_batch_info(batch, self.tokenizer)
                    ##### dump logs
                    os.makedirs(self.config.trainer.default_local_dir, exist_ok=True)
                    dump_path = os.path.join(self.config.trainer.default_local_dir, f"logs_{self.global_steps}.jsonl")
                    with open(dump_path, 'a') as f:
                        for info in batch_dump:
                            f.write(json.dumps(info)+'\n')
                    print(f"====> samples dumped to {dump_path}")

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)
                            
                    # compute values
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)
                    use_entropy = self.config.trainer.entropy_minimization
                    print(f"==> entropy {use_entropy}")
                    if use_entropy == "entropy_min":
                        # with neg-token-entropy
                        batch.batch["token_level_rewards"] = - 1.0*batch.batch["entropys"] # batch.batch["token_level_scores"] - 0.1*batch.batch["entropys"]
                    elif use_entropy == "entropy_regularize":
                        # with neg-token-entropy
                        response_mask = batch.batch["response_mask"]
                        ratio = getattr(self, "bonus_ratio", self.config.algorithm.get("bonus_ratio", 0.1))
                        ratio = ratio * torch.ones_like(batch.batch["entropys"], device=batch.batch["entropys"].device)
                        selector = ['explore' not in x['index'] for x in batch.non_tensor_batch["extra_info"]]
                        ratio[selector] = 0.0
                        bonus = ratio * torch.clamp(batch.batch["entropys"], 0.0, 2.5)
                        batch.batch["token_level_rewards"] = (batch.batch["token_level_scores"].sum(-1, keepdims=True) + torch.clamp(bonus,0.0, 0.4) )*response_mask
                    # elif use_entropy == "ppl_reg":
                    response_mask = batch.batch["response_mask"].bool()

                    batch.batch["sequence_level_ppl"] = get_ppl(response_mask, batch.batch["old_log_probs"])
                    if "response_mask" not in batch.batch:
                        response_mask = compute_response_mask(batch)
                    else:
                        response_mask = batch.batch['response_mask']
                    # padded_offsets = new_batch.non_tensor_batch['offset_mappings']
                    response = batch.batch['responses'].detach().numpy()
                    batch_texts = self.tokenizer.batch_decode(response, skip_special_tokens=True)
                    offsets = self.tokenizer(batch_texts, return_offsets_mapping=True)['offset_mapping']
                    segments, boxed_token = identify_segments(batch.batch['responses'], response_mask, offsets, self.tokenizer)
                    batch.batch["segments"] = segments
                    if self.config.algorithm.adv_estimator=="long":
                        print('====> finding planning tokens')
                        indices = get_planning_token_text_indices(batch_texts)
                        planning_token_mask = torch.zeros_like(response_mask)
                        for iii, (text, text_ind, offset) in enumerate(zip(batch_texts, indices, offsets)):
                            planning_token_positions = get_highlight_token_positions(text, text_ind, offset)
                            tok_indices = []
                            for tok_idx, (text_st, text_ed) in planning_token_positions: 
                                # print(f"token {tok_idx}, text: {text[text_st:text_ed]}")
                                if tok_idx<planning_token_mask.shape[1]: 
                                    tok_indices.append(tok_idx) # in rare cases, the offsets are mis-aligned
                            planning_token_mask[iii, tok_indices] = 1
                        batch.batch['planning_token_mask'] = planning_token_mask
                    
                    print(f"====> done log probs. Compute Adv")  
                    with _timer("adv", timing_raw):
                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", False)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=False, # norm_adv_by_std_in_grpo,
                            generalized=use_entropy.startswith('entropy')
                        )
                        # handle overlong
                        
                        responses = batch.batch['responses']
                        cnt = 0
                        for row,tok in enumerate(responses[:, -1]): 
                            if tok!=self.tokenizer.pad_token_id and tok!=self.tokenizer.eos_token_id: 
                                batch.batch['advantages'][row] = 0.0 # unfinished 
                                cnt += 1
                        print(f"{cnt}/{len(responses)} endless are masked out.")

                    # update critic
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    print(f"====> done adv. Perform Gradient Update.")  
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with _timer("update_actor", timing_raw):
                            # breakpoint()
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    is_last_step = self.global_steps >= self.total_training_steps
                    # validate
                    if self.global_steps<100:
                        test_freq = 10
                    else:
                        test_freq = self.config.trainer.test_freq
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and (is_last_step or self.global_steps % test_freq == 0):
                        with _timer("testing", timing_raw):
                            print(f"====>  Perform VAL @Step{self.global_steps}.")  
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)
                        # modified by xuqixin, previous code will result in bug if test_freq != 1
                        # keys = [k for k in val_metrics if 'acc/mean' in k]
                        # values = [val_metrics[k] for k in keys]
                        # current_score = sum(values)/len(values)
                        current_score = val_metrics['val/score-all']
                        best = getattr(self, 'best_acc', 0.0)
                        should_save = False 
                        if best<current_score or self.config.actor_rollout_ref.actor.entropy_coeff>0:
                            self.best_acc = current_score 
                            should_save = True
                        if (should_save and self.global_steps>10) or is_last_step: # or (self.config.trainer.save_freq > 0 and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0)):
                            with _timer("save_checkpoint", timing_raw):
                                print(f"====> done Gradient. Saving Checkpoint")  
                                self._save_checkpoint()

                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic, dense_reward=use_entropy!='none'))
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
