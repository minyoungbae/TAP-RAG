import random
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from openai import OpenAI
import json

import re
import os
import datasets
import numpy as np
from verl.utils.hdfs_io import copy, makedirs
import argparse


def make_prefix(dp):
    question = dp['question']

    prefix = f"""## Background\nYou are a deep AI research assistant. I will give you a single-hop or multi-hop question. \
You don't have to answer the question now, but you should first think about your research plan or what to search for next. \
You can use search to fill in knowledge gaps. \n## Response format: Your output format should be one of the following two formats: \n<think>your thinking process</think>\n\
<answer>your answer (in a word, short phrase, or digit) after getting enough information</answer>\nor\n<think>your thinking process</think>\nuse <search>search keywords</search> to search for information. For example, <think> plan to search: (Q1) (Q2) (Q3) ... </think> <search> (Q1) question </search> <think> reasoning ... </think> <answer> Beijing </answer>.\nThe search engine will return the results contained in <information> and </information>. \
\nPlease follow the loop of think, search, information, think, search, information, and answer until the original question is finally solved. \nNote: The retrieval results may not contain the answer or contain noise. \
You need to tell whether there is a golden answer. If not, you need to correct the search query and search again. Question:{question}\n"""
    return prefix



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='./dataset/hotpotqa')
    parser.add_argument('--hdfs_dir', default=None)
    parser.add_argument('--save_name', type=str, default='test')
    parser.add_argument('--answer_name', type=str, default='answer')

    args = parser.parse_args()

    data_source = 'hotpot'
    file_path = "./dataset/hotpotqa/dev.jsonl"
    with open(file_path, 'r', encoding='utf-8') as f:
        data = [json.loads(line) for line in f]
    rng = np.random.default_rng(42)
    data = [data[i] for i in rng.choice(len(data), 1000, replace=False)]
    
    for i in range(len(data)):
        data[i] = {
            'id': f"dev_{i}",
            'question': data[i]['question'].strip(),
            'answer': data[i]['golden_answers'],
        }
    
    dataset = {
        'train': datasets.Dataset.from_list(data),
    }

    train_dataset = dataset['train']

    # add a row to each data item that represents a unique id
    def make_map_fn(split):

        def process_fn(example, idx):
            example['question'] = example['question'].strip()
            example['id'] = f"dev_{idx}"
            if example['question'][-1] != '?':
                example['question'] += '?'
            # question = make_prefix(example, template_type=args.template_type)
            question = make_prefix(example)
            solution = {
                "target": example['answer'],
                "search_keys": []
            }

            data = {
                "data_source": data_source,
                "prompt": [{
                    "role": "user",
                    "content": question,
                }],
                "ability": "fact-reasoning",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": solution,
                },
                "extra_info": {
                    'split': split,
                    'index': idx,
                    "support_docs": []
                }
            }
            return data

        return process_fn

    train_dataset = train_dataset.map(function=make_map_fn('train'), with_indices=True)

    local_dir = args.local_dir
    hdfs_dir = args.hdfs_dir

    train_dataset.to_parquet(os.path.join(local_dir, f'{args.save_name}.parquet'))
    print(len(train_dataset))

    if hdfs_dir is not None:
        makedirs(hdfs_dir)

        copy(src=local_dir, dst=hdfs_dir)
