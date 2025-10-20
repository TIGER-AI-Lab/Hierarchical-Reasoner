#!/usr/bin/env python3
"""
Script to create SFT training dataset for Qwen2.5-VL by combining:
1. Existing parquet file with questions, answers, images, and qids
2. JSONL file with reasoning traces (solutions)

Output: Parquet file ready for SFT training with proper format
"""

import json
import pandas as pd
import numpy as np
from typing import Dict, List, Any
import os
from pathlib import Path

def load_reasoning_traces(jsonl_path: str) -> Dict[str, str]:
    """Load reasoning traces from JSONL file and create qid -> solution mapping"""
    qid_to_solution = {}
    
    print(f"Loading reasoning traces from: {jsonl_path}")
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                qid = data.get('qids', '').replace('_reasoning_trace', '')  # Remove suffix if present
                solution = data.get('solutions', '')
                
                if qid and solution:
                    qid_to_solution[qid] = solution
                    
            except json.JSONDecodeError as e:
                print(f"Warning: Failed to parse line {line_num}: {e}")
                continue
    
    print(f"Loaded {len(qid_to_solution)} reasoning traces")
    return qid_to_solution

def create_sft_dataset(
    parquet_path: str,
    jsonl_path: str,
    output_path: str,
    data_source: str = "mmlong_reasoning"
) -> None:
    """
    Create SFT training dataset by combining parquet and JSONL data
    
    Args:
        parquet_path: Path to existing parquet file with questions/images/qids
        jsonl_path: Path to JSONL file with reasoning traces
        output_path: Path for output parquet file
        data_source: Data source identifier
    """
    
    # Load existing parquet data
    print(f"Loading existing parquet from: {parquet_path}")
    df_existing = pd.read_parquet(parquet_path)
    print(f"Loaded {len(df_existing)} examples from parquet")
    
    # Load reasoning traces
    qid_to_solution = load_reasoning_traces(jsonl_path)
    
    # Create SFT training data
    sft_data = []
    matched_count = 0
    
    for idx, row in df_existing.iterrows():
        qid = row['qid']
        question = row['question']
        answer = row['answer']  # Ground truth answer
        image_paths = row['image']  # Could be numpy array or list
        
        # Debug: print first few examples
        if idx < 3:
            print(f"Processing example {idx}:")
            print(f"  QID: {qid}")
            print(f"  Image paths: {image_paths}")
            print(f"  Image paths type: {type(image_paths)}")
        
        # Check if we have reasoning trace for this qid
        if qid in qid_to_solution:
            solution = qid_to_solution[qid]
            matched_count += 1
        else:
            print(f"Warning: No reasoning trace found for qid: {qid}")
            # Use a simple format without detailed reasoning
            solution = f"Looking at the provided images, I need to answer: {question}\n\nBased on my analysis of the visual information, the answer is {answer}"
        
        # Format images for VL training (absolute paths without file:// prefix)
        formatted_images = []
        
        # Handle different image path formats including numpy arrays
        if image_paths is not None:
            # Convert numpy array to list if needed
            if isinstance(image_paths, np.ndarray):
                image_paths = image_paths.tolist()
            
            if isinstance(image_paths, str):
                # Single image path as string
                if os.path.exists(image_paths):
                    formatted_images.append({"image": os.path.abspath(image_paths)})
                else:
                    print(f"Warning: Image file not found: {image_paths}")
            elif isinstance(image_paths, list):
                # Multiple image paths as list
                for img_path in image_paths:
                    if isinstance(img_path, str) and img_path.strip():
                        abs_path = os.path.abspath(img_path) if not os.path.isabs(img_path) else img_path
                        if os.path.exists(abs_path):
                            formatted_images.append({"image": abs_path})
                        else:
                            print(f"Warning: Image file not found: {abs_path}")
        
        # Debug: print image formatting for first few examples
        if idx < 3:
            print(f"  Formatted images: {formatted_images}")
            print(f"  Number of images: {len(formatted_images)}")
        
        # Create SFT training example
        sft_example = {
            "prompt": [{"role": "user", "content": question}],
            "solution": solution,
            "images": formatted_images,
            "data_source": data_source,
            "ability": "multimodal_reasoning",
            "reward_model": {
                "ground_truth": answer,
                "style": "rule"
            },
            "extra_info": {
                "index": qid,
                "original_answer": answer,
                "num_images": len(formatted_images)
            }
        }
        
        sft_data.append(sft_example)
    
    # Create DataFrame and save
    print(f"\nCreating SFT dataset...")
    print(f"- Total examples: {len(sft_data)}")
    print(f"- Examples with reasoning traces: {matched_count}")
    print(f"- Examples without reasoning traces: {len(sft_data) - matched_count}")
    
    sft_df = pd.DataFrame(sft_data)
    
    # Check image statistics
    total_images = sft_df['images'].apply(len).sum()
    examples_with_images = (sft_df['images'].apply(len) > 0).sum()
    
    print(f"- Total images across all examples: {total_images}")
    print(f"- Examples with at least one image: {examples_with_images}")
    print(f"- Examples with no images: {len(sft_df) - examples_with_images}")
    
    # Save to parquet
    print(f"Saving to: {output_path}")
    sft_df.to_parquet(output_path, index=False)
    
    # Print summary statistics
    print(f"\nDataset Summary:")
    print(f"- Shape: {sft_df.shape}")
    print(f"- Columns: {list(sft_df.columns)}")
    
    # Sample statistics
    avg_solution_length = sft_df['solution'].str.len().mean()
    avg_images_per_example = sft_df['images'].apply(len).mean()
    
    print(f"- Average solution length: {avg_solution_length:.0f} characters")
    print(f"- Average images per example: {avg_images_per_example:.1f}")
    
    # Show a sample example
    print(f"\nSample example:")
    sample = sft_df.iloc[0]
    print(f"- QID: {sample['extra_info']['index']}")
    print(f"- Question: {sample['prompt'][0]['content'][:100]}...")
    print(f"- Solution length: {len(sample['solution'])} chars")
    print(f"- Number of images: {len(sample['images'])}")
    if sample['images']:
        print(f"- First image: {sample['images'][0]}")
    
    print(f"\nSFT dataset created successfully: {output_path}")

def main():
    """Main function to create SFT dataset"""
    
    # Paths
    parquet_path = "/home/ma-user/work/haozhe/workspace/lmm-r1/MMLongBench-Doc/data/mmlong_exact_new.parquet"
    jsonl_path = "/home/ma-user/work/haozhe/workspace/lmm-r1/doceval/mmlong_reasoning_traces/logs/sample.eval_iter0_0.jsonl"
    output_path = "/home/ma-user/work/haozhe/workspace/Entropy-Mechanism-of-RL/data/mmlong_reasoning_sft.parquet"
    
    # Verify input files exist
    if not os.path.exists(parquet_path):
        print(f"Error: Parquet file not found: {parquet_path}")
        return
    
    if not os.path.exists(jsonl_path):
        print(f"Error: JSONL file not found: {jsonl_path}")
        return
    
    # Create output directory if needed
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Create SFT dataset
    create_sft_dataset(
        parquet_path=parquet_path,
        jsonl_path=jsonl_path,
        output_path=output_path,
        data_source="mmlong_reasoning"
    )

if __name__ == "__main__":
    main()