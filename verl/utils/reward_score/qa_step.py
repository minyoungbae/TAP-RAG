from collections import Counter
import re
import string
import random
from typing import List, Optional, Any
import numpy as np

import torch
import torch.nn.functional as F

from verl.utils.reward_score.extract_tags import extract_prompt_tags
from verl.utils.reward_score.submodule import subm_tfidf_cosine

def extract_question_from_prompt(prompt: str) -> str:
    pattern = r'Question:\s*(.+?)(?:\n<\|im_end\|>|\n<\|im_start\|>|$)'
    match = re.search(pattern, prompt, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""

def extract_search_information_pairs(solution_str: str) -> List[tuple]:
    pattern = r'<search>(.*?)</search>\s*<information>(.*?)</information>'
    matches = re.findall(pattern, solution_str, re.DOTALL)
    return [(query.strip(), info.strip()) for query, info in matches]


def extract_search_information_pairs_with_positions(solution_str: str) -> List[tuple]:
    """
    Extract <search>...</search><information>...</information> pairs with their end positions.
    Returns list of tuples: (query, info, end_char_idx)
    where end_char_idx is the position where </information> ends.
    """
    pattern = r'<search>(.*?)</search>\s*<information>(.*?)</information>'
    results = []
    for m in re.finditer(pattern, solution_str, re.DOTALL):
        query = m.group(1).strip()
        info = m.group(2).strip()
        end_pos = m.end()  # Position where </information> ends
        results.append((query, info, end_pos))
    return results


def build_qa_context(question: str, history: List[tuple], include_answer_prompt: bool = True) -> str:
    context = f"## Original Question\n{question}\n\n## Information-Seeking History\n"
    
    for query, info in history:
        context += f"Query: {query}\nInformation: {info}\n\n"
    
    if include_answer_prompt:
        context += "## Answer for the original question\n"
    
    return context

def compute_score_f1_steps_delta_AL(config, solution_str, ground_truth, method='strict', support_docs=None, format_score=0.0, search_keys_score=0.618, compute_nll_fn=None):
    """
    Formula: delta_AL = 1 - (next_nll / curr_nll)
    - Positive delta_AL: answer becomes more likely after adding the step's information
    - Negative delta_AL: answer becomes less likely (irrelevant/misleading information)       
    """
    do_print = random.randint(1, 32) == 1
    eps = 1e-8
    final_score = 0.0
    answer = extract_solution(solution_str=solution_str)
    
    answer_correct = query_f1_score(prediction=answer, golden_answers=ground_truth['target'])
    
    # Check if answer is at the end of the solution
    if answer_last_check(solution_str):
        final_score += answer_correct
    else:
        return {
            'score': -1,
            'answer_correct': answer_correct,
            'step_scores': [],
            'search_key_score': 0.0,
            'delta_ALs': [],
            'final_nll': 0.0,
        }
    
    # Extract search/information pairs from solution
    search_info_pairs = extract_search_information_pairs(solution_str)
    
    # Calculate delta AL for each step
    delta_ALs = []
    delta_ALs_raw = []
    curr_nlls = []
    if len(search_info_pairs) > 0 and config.trainer.delta_AL and config.trainer.search_steps_reward:
        # Check if we have a way to compute NLL (either via function or model/tokenizer)
        if compute_nll_fn is None:
            print("[Warning] No NLL computation method provided for delta AL computation, using zeros")
            delta_ALs = [0.0] * len(search_info_pairs)
            delta_ALs_raw = [0.0] * len(search_info_pairs)
            curr_nlls = [0.0] * len(search_info_pairs)
        else:
            question = extract_question_from_prompt(ground_truth['prompt'])
            
            # Build contexts for each step (before and after adding step's information)
            context_before_list = []
            context_after_list = []
            for step_idx in range(len(search_info_pairs)):
                # Context before this step (history up to step_idx-1)
                history_before = search_info_pairs[:step_idx]
                ctx_before = build_qa_context(question, history_before, include_answer_prompt=True)
                
                # Context after this step (history up to step_idx)
                history_after = search_info_pairs[:step_idx + 1]
                ctx_after = build_qa_context(question, history_after, include_answer_prompt=True)
                
                context_before_list.append(ctx_before)
                context_after_list.append(ctx_after)
                if do_print:
                    print(f"Step {step_idx}:")
                    print(f"Context before: {ctx_before}")
                    print(f"Context after: {ctx_after}")
            
            # Compute NLLs for all ground truth answers
            num_steps = len(search_info_pairs)
            num_gt = len(ground_truth['target'])
            
            # Expand contexts for all gt answers
            all_contexts_before = context_before_list * num_gt
            all_contexts_after = context_after_list * num_gt
            all_targets = []
            for gt_ans in ground_truth['target']:
                all_targets.extend([gt_ans] * num_steps)
            
            # Compute NLLs in batch
            try:
                nlls_before = compute_nll_fn(all_contexts_before, all_targets)
                nlls_after = compute_nll_fn(all_contexts_after, all_targets)

                # Reshape to [num_gt, num_steps]
                nlls_before_mat = torch.tensor(nlls_before).reshape(num_gt, num_steps)
                nlls_after_mat = torch.tensor(nlls_after).reshape(num_gt, num_steps)
                
                # For each step, compute delta AL as average across all gt answers
                # delta_AL = 1 - (next_nll / curr_nll)
                # Positive means answer is more likely after adding information
                for step_idx in range(num_steps):
                    step_delta_als = []
                    step_delta_als_raw = []
                    step_curr_nlls = []
                    for gt_idx in range(num_gt):
                        curr_nll = nlls_before_mat[gt_idx, step_idx].item()
                        next_nll = nlls_after_mat[gt_idx, step_idx].item()
                        if curr_nll > eps:
                            delta_al = 1.0 - (next_nll / (curr_nll + eps))
                        else:
                            delta_al = 0.0
                        delta_al_raw = curr_nll - next_nll
                        step_curr_nlls.append(curr_nll)
                        # delta_al = np.clip(delta_al, -1, 1)
                        step_delta_als.append(delta_al)
                        step_delta_als_raw.append(delta_al_raw)
                    # Average delta AL across all ground truth answers
                    avg_delta_al = sum(step_delta_als) / len(step_delta_als)
                    avg_delta_al_raw = sum(step_delta_als_raw) / len(step_delta_als_raw)
                    avg_curr_nll = sum(step_curr_nlls) / len(step_curr_nlls)
                    delta_ALs.append(avg_delta_al)
                    delta_ALs_raw.append(avg_delta_al_raw)
                    curr_nlls.append(avg_curr_nll)
            except Exception as e:
                print(f"[Warning] Error computing delta AL: {e}")
                delta_ALs = [0.0] * len(search_info_pairs)
                delta_ALs_raw = [0.0] * len(search_info_pairs)
                curr_nlls = [0.0] * len(search_info_pairs)
    else:
        delta_ALs = [0.0] * len(search_info_pairs)
        delta_ALs_raw = [0.0] * len(search_info_pairs)
        curr_nlls = [0.0] * len(search_info_pairs)
    
    # Apply step scores based on config
    step_scores = [
        delta_al if config.trainer.delta_AL and config.trainer.search_steps_reward else 0.0 
        for delta_al in delta_ALs
    ]
    
    # Search key matching score
    search_key_score = 0.0
    if 'search_keys' in ground_truth:
        searches = [query for query, _ in search_info_pairs]
        search_key_score = step_search_keys_match(searches=searches, keys=ground_truth['search_keys'])
    
    if config.trainer.search_key_reward:
        final_score += search_key_score * search_keys_score
    
    # Compute final NLL: P(ground_truth | context before <answer>)
    final_nll = 0.0
    # if compute_nll_fn is not None:
    #     solution_str_before_answer = [solution_str.split('<answer>')[0]]
    #     try:
    #         final_nll = compute_nll_fn(solution_str_before_answer, ground_truth['target'])[0]
    #     except Exception as e:
    #         print(f"[Warning] Error computing final NLL: {e}")
    #         final_nll = 0.0    
    
    if do_print:
        print(f"----------------rm_f1_steps_delta_AL----------------")
        print(f"Solution string: {solution_str[:500]}..." if len(solution_str) > 500 else f"Solution string: {solution_str}")
        print(f"Golden answers: {ground_truth['target']}")
        print(f"Extracted answer: {answer}")
        print(f"Answer correct (F1): {answer_correct}")
        print(f"Number of search steps: {len(search_info_pairs)}")
        print(f"Delta ALs: {delta_ALs}")
        print(f"Step scores: {step_scores}")
        print(f"Search key score: {search_key_score}")
        print(f"Final NLL: {final_nll}")
        print(f"Final score: {final_score}")
    
    return {
        'score': final_score,
        'answer_correct': answer_correct,
        'step_scores': step_scores,
        'search_key_score': search_key_score,
        'delta_ALs': delta_ALs,
        'final_nll': final_nll,
        'delta_ALs_raw': delta_ALs_raw,
        'curr_nlls': curr_nlls,
    }


# ============================================================================
# Factual Support Scoring for <think> blocks after </information>
# ============================================================================
def extract_post_info_think_blocks(solution_str: str) -> List[tuple]:
    segments = []
    
    # Find the position of the first </information> tag
    first_info_end = solution_str.find('</information>')
    if first_info_end == -1:
        # No information retrieved yet - nothing to evaluate
        return segments
    
    first_info_end_pos = first_info_end + len('</information>')
    
    # Find all <think>...</think> blocks
    think_pattern = r'<think>(.*?)</think>'
    
    for match in re.finditer(think_pattern, solution_str, re.DOTALL):
        think_start = match.start()
        think_end = match.end()
        think_content = match.group(1).strip()
        
        # Only include <think> blocks that START AFTER the first </information>
        # This skips the initial planning <think> block
        if think_start >= first_info_end_pos:
            # Filter out warning messages and other noise
            if '<warning>' in think_content or '</warning>' in think_content:
                continue
            # Filter out hallucinated document patterns
            # if 'Doc ' in think_content and '<## Title:' in think_content:
            #     continue
            # if 'Doc ' in think_content and '<## Meta Description:' in think_content:
            #     continue
            
            # Only include if there's substantial reasoning content
            if len(think_content) > 5:
                segments.append((think_content, think_end))
    
    return segments

FACTUALITY_USER_TEMPLATE = '''## Classification Task:
Evaluate how well the follow-up reasoning extracts information from the retrieved evidence to answer the original question, with the following criteria:
A - The reasoning correctly identifies and extracts specific facts from the retrieved evidence that directly help answer the question
B - The reasoning is exploratory or planning-focused
C - The reasoning contradicts the retrieved evidence or makes claims not found in any retrieved information (hallucination)

## Answer (A, B, or C):
'''
def build_factuality_prompt(reasoning_content: str, question: str, history_before: List[tuple], answer: str) -> str:
    context = ""
    if history_before:
        context += "### Retrieved Evidence\n"
        for query, info in history_before:
            context += f"Search Query: {query}\nRetrieved Information: {info}\n\n"
    context += f"### Original Question\n{question}\n\n"
    context += f"### Answer for the original question\n{answer}\n\n"
    action = f"## Context:\n{context}## Follow-up Reasoning:\n{reasoning_content}\n\n"
    prompt = action + FACTUALITY_USER_TEMPLATE
    do_print = random.randint(1, 32) == 1
    # if do_print:
    #     print(f"\t[Factual Support] Prompt example: {prompt}")
    return prompt


def compute_score_factual_support(config, solution_str: str, ground_truth: dict, answer_correct: float, compute_think_step_fn=None) -> dict:
    question = extract_question_from_prompt(ground_truth['prompt'])
    if isinstance(ground_truth['target'], list) or isinstance(ground_truth['target'], np.ndarray):
        gt_answer = ', '.join([s for s in ground_truth['target']])
    else:
        gt_answer = ground_truth['target']
    # Extract <think> blocks that appear AFTER </information> tags
    # This skips the first <think> block (initial planning without evidence)
    think_segments = extract_post_info_think_blocks(solution_str)
    
    if len(think_segments) == 0:
        return {
            'think_scores': [],
            'think_blocks': [],
        }
    
    # Extract search/information pairs with their end positions
    search_info_pairs = extract_search_information_pairs_with_positions(solution_str)
    
    # For each <think> block, determine what information was available before it
    prompts = []
    segment_contents = []
    
    for think_content, think_end_pos in think_segments:
        # Find search/info pairs that END BEFORE this <think> block ends
        # (The <think> block comes after </information>, so all prior info is available)
        history_before = []
        for query, info, pair_end_pos in search_info_pairs:
            # Include pair if it ends before this <think> block's end position
            if pair_end_pos <= think_end_pos:
                history_before.append((query, info))
        
        # All <think> blocks after </information> should have prior history
        if len(history_before) > 0:
            prompt = build_factuality_prompt(think_content, question, history_before, gt_answer)
            prompts.append(prompt)
            segment_contents.append(think_content)
            print(f"[Factual Support] think block: {think_content}")
    
    # Compute factual support via model
    # Returns NLI scores: +1 (supported), +0.5 (neutral), -1 (contradicts)
    computed_scores = []
    raw_probs = []
    if compute_think_step_fn is not None and len(prompts) > 0:
        try:
            raw_probs = compute_think_step_fn(prompts)
            #scores = [p_extracts * 0.8 + p_exploratory * 0.5 + p_contradict * (-1.0) for [p_extracts, p_exploratory, p_contradict] in raw_probs]
            # computed_scores = list(scores)
            for raw_prob in raw_probs:
                fs_score = raw_prob[2] * (-0.4)
                answer_gate = 1 if answer_correct > 0.5 else 0
                fs_score += (raw_prob[0] * 0.3 + raw_prob[1] * 0.2)*answer_gate
                computed_scores.append(fs_score)
            
        except Exception as e:
            print(f"[Factual Support] Error computing factual support: {e}")
            computed_scores = [0.0] * len(prompts)  # Default to neutral
    
    # Log computed scores (only if prompts exist)
    if len(prompts) > 0 and len(computed_scores) > 0:
        # print(f"\t[Factual Support] Prompt: {prompts[-1]}")
        print(f"\t[Factual Support] Computed score: {computed_scores[-1]}")
        # print(f"[Factual Support] Final scores: {computed_scores}")
    else:
        print(f"[Factual Support] No valid think blocks found after </information>")
    
    return {
        'think_scores': computed_scores,
        'think_blocks': segment_contents,
        'raw_probs': raw_probs,
    }


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def extract_solution(solution_str):
    """Extract the equation from the solution string."""

    answer_pattern = r'<answer>(.*?)</answer>'
    match = re.finditer(answer_pattern, solution_str, re.DOTALL)
    matches = list(match)
    
    # If there are 0 or exactly 1 matches, return None
    if len(matches) < 1:
        return None
    
    # If there are 2 or more matches, return the last one
    return matches[-1].group(1).strip()
    
def extract_titles_from_information(information):
    """
    Extract all text between <## and ##> tags from the information string.
    
    Args:
        information: String containing text with <## text ##> tags
        
    Returns:
        List of extracted texts between tags
    """
    pattern = r'<##(.*?)##>'
    matches = re.findall(pattern, information)
    return [match.replace('Title:', '').strip() for match in matches]

def extract_content_from_information(information):
    """
    Extract the content after each <## text ##> tag from the information string.
    
    Args:
        information: String containing text with <## text ##> tags
        
    Returns:
        List of String after each <## text ##> tag
    """
    information = information.split('##>')[1:]
    information = [item.split('<##')[0].strip() for item in information]
    return information


def query_f1_score(prediction, golden_answers):
    def _tokenize(text):
        return text.split()

    if prediction is None:
        return 0.0
    prediction = normalize_answer(prediction)
    pred_tokens = prediction.split()
    pred_counter = Counter(pred_tokens)

    if type(golden_answers) == str:
        golden_answers = [golden_answers]
    golden_answers = [normalize_answer(answer) for answer in golden_answers]

    max_f1 = 0.0
    for answer in golden_answers:
        ans_tokens = answer.split()
        ans_counter = Counter(ans_tokens)

        common = pred_counter & ans_counter
        overlap = sum(common.values())

        if overlap == 0:
            continue

        precision = overlap / len(pred_tokens) if pred_tokens else 0.0
        recall = overlap / len(ans_tokens) if ans_tokens else 0.0

        if (precision + recall) == 0:
            current_f1 = 0.0
        else:
            current_f1 = 2 * (precision * recall) / (precision + recall)
        
        max_f1 = max(max_f1, current_f1)

    return round(max_f1, 4) 

def step_information_gain(informations:list[list[str]], golden_info:list[dict])->list[float]:
    """
    Calculate the information gain for each information in the list.
    
    Args:
        informations: List of list of String
        golden_info: List of dicts with keys 'title' and 'paragraph_text'

    Returns:
        List of information gain scores
    """

    if len(golden_info) == 0:
        return [], []
    # Normalize golden info
    golden_infos = [normalize_answer(info['paragraph_text']) for info in golden_info]
    previous_match_degree = [0.0 for _ in golden_infos]

    # Calculate information gain for each information
    information_gains = []
    for information in informations:
        current_match_degree = [0.0 for _ in golden_infos]
        # Normalize information
        for info in information:
            info = normalize_answer(info)

            # Calculate information gain
            for i, score in enumerate(subm_tfidf_cosine(input_str=info, concept_units=golden_infos)):
                current_match_degree[i] = max(current_match_degree[i], score)

        information_gains.append(
            sum(max(current_match_degree[i] - previous_match_degree[i], 0) for i in range(len(current_match_degree)))
            / len(current_match_degree)
            )

        previous_match_degree = [max(current_match_degree[i], previous_match_degree[i]) for i in range(len(current_match_degree))]
    
    redundancy_penalty = [0.0 for _ in information_gains]
    info_gotten = set()
    for i, information in enumerate(informations):
        for info in information:
            if info in info_gotten:
                redundancy_penalty[i] += 1/len(information)
            else:
                info_gotten.add(info)
    
    
    return information_gains, redundancy_penalty

def answer_last_check(text: str):
    # 匹配 answer 区块，非贪婪模式，支持跨行
    pattern = re.compile(r'<answer>.*?</answer>', re.DOTALL)
    matches = list(pattern.finditer(text))
    
    if not matches:
        # 未找到任何 <answer>...</answer>
        return False
    
    # 取最后一个 match
    last_match = matches[-1]
    start, end = last_match.span()
    
    # 区块之后的文本
    trailing_text = text[end:]
    # 判断去除所有空白字符后是否还有内容
    if len(trailing_text.strip()) > 0: return False
    
    return True


def step_search_keys_match(searches, keys):
    """Check if the search keys match the golden keys."""
    """
    Args:
        searches: List of search queries
        keys: List of lists where each sublist contains different expressions for a search key
        
    Returns:
        float: Score between 0 and 1 indicating match quality
    """
    
    keys = [list(arr) for arr in keys]
    if not searches or not keys:
        return 0.0
        
    # Track which key groups have been matched
    matched_key_groups = {i:0 for i in range(len(keys))}
    total_matches = 0
    
    # Process each search query
    for search in searches:
        best_match_score = 0
        best_match_group = -1
        
        # Compare against each key group
        for group_idx, key_group in enumerate(keys):
            match_score = query_f1_score(prediction=search, golden_answers=key_group)

            # print(f"search: {search},  match_score: {match_score}")

            if match_score > best_match_score:
                best_match_score = match_score
                best_match_group = group_idx
        
        # Update the matched key groups
        matched_key_groups[best_match_group] = best_match_score

    total_matches = sum(matched_key_groups.values())
                
    # Return proportion of key groups that were matched
    return total_matches / len(keys)

def compute_score_f1_steps_plan_with_support_docs(config, solution_str, ground_truth, method='strict', support_docs=None, format_score=0.0, search_keys_score=0.618):
    # Find <information> content that follows each <search> tag
    do_print = random.randint(1, 64) == 1
    final_score = 0.0
    answer = extract_solution(solution_str=solution_str)

    answer_correct = query_f1_score(prediction=answer, golden_answers=ground_truth['target'])

    if answer_last_check(solution_str):
        final_score += answer_correct
    else:
        return {
            'score': -1,
            'answer_correct': answer_correct,
            'step_scores': [],
            'search_key_score': 0.0,
        }
    if not config.trainer.search_steps_reward:
        if do_print:
            print(f"----------------rm_f1----------------")
            print(f"Golden answers: {ground_truth['target']}")
            print(f"Extracted answer: {answer}")
            print(f"Answer correct(f1): {answer_correct}")
            print(f"Final score: {final_score}")
        return {
            'score': final_score,
            'answer_correct': answer_correct,
        }

    information_matches = re.finditer(r'<search>.*?</search>\s*<information>(.*?)</information>', solution_str, re.DOTALL)
    information_matches = [
        # extract_titles_from_information(match.group(1).strip())
        extract_content_from_information(match.group(1).strip())
        for match in information_matches
    ]

    information_gains, redundancy_penalty = step_information_gain(informations=information_matches, golden_info=support_docs)
    step_scores = [(gain if config.trainer.information_gain and config.trainer.search_steps_reward else 0.0) - (penalty if config.trainer.redundancy_penalty and config.trainer.search_steps_reward else 0.0) for gain, penalty in zip(information_gains, redundancy_penalty)]


    searches = [re.sub(r'</?search>', '', match).strip() for match in re.findall(r'<search>.*?</search>', solution_str, re.DOTALL)]

    search_key_score = 0.0
    if 'search_keys' in ground_truth:
        search_key_score = step_search_keys_match(searches=searches, keys=ground_truth['search_keys'])

    

    if config.trainer.search_key_reward:
        final_score += search_key_score * search_keys_score

    if do_print:
        print(f"----------------rm_f1_steps_plan_with_support_docs----------------")
        print(f"Solution string: {solution_str}")
        print(f"Golden answers: {ground_truth['target']}")
        print(f"Extracted answer: {answer}")
        print(f"Answer correct(f1): {answer_correct}")
        print(f"Information gains: {information_gains}")
        print(f"Redundancy penalty: {redundancy_penalty}")
        print(f"Step scores: {step_scores}")
        print(f"Search key score: {search_key_score}")

    return {
        'score': final_score,
        'answer_correct': answer_correct,
        'step_scores': step_scores,
        'search_key_score': search_key_score,
    }