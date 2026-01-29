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
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

from verl import DataProto
import torch
from verl.utils.reward_score import qa_em, qa_step
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
import re
import numpy as np
import os
import json
from datetime import datetime
os.environ["TOKENIZERS_PARALLELISM"] = "true"

def _select_rm_score_fn(data_source, use_delta_AL=False):
    if use_delta_AL:
        return qa_step.compute_score_f1_steps_delta_AL
    return qa_step.compute_score_f1_steps_plan_with_support_docs

def _extract_qwen_solution(sequences_str):
    # Extract the solution from the sequences string
    
    # The solution is the string after the first occurrence of "Assistant"
    return sequences_str.split("<|im_start|>assistant")[-1].strip() 



class RewardManager():
    """The reward manager.
    """

    def __init__(self, tokenizer, num_examine, config, format_score=0., step_reward_scale=1.6, 
                 think_reward_scale=1.0, trainer=None) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.format_score = format_score
        self.config = config
        self.step_reward_scale = step_reward_scale
        self.think_reward_scale = think_reward_scale
        self.trainer = trainer  # Trainer instance to access actor model
        self.use_delta_AL = getattr(config.trainer, 'delta_AL', False) and getattr(config.trainer, 'search_steps_reward', False)
        self.use_factual_support = getattr(config.trainer, 'factual_support', False)
        
    def __call__(self, data: DataProto):
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        answer_correct = [0] * len(data)
        search_key_score = [0] * len(data)
        step_scores = [0] * len(data)
        scores_log = []  # Collect detailed scores for each data_item

        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem
            reward_tensor_think = None  # Initialize for factual support

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']
            ground_truth['prompt'] = self.tokenizer.decode(valid_prompt_ids)
            # select rm_score
            data_source = data_item.non_tensor_batch['data_source']
            compute_score_fn = _select_rm_score_fn(data_source, use_delta_AL=self.use_delta_AL)

            if "<|im_start|>assistant" in sequences_str:
                sequences_str = _extract_qwen_solution(sequences_str)
            if self.config.trainer.answer_check_method == 'em':
                score = compute_score_fn(config=self.config, solution_str=sequences_str, ground_truth=ground_truth, format_score=self.format_score)
            elif self.config.trainer.answer_check_method == 'step':
                if self.use_delta_AL:
                    # Use delta AL scoring with the training actor model via remote worker call
                    score = compute_score_fn(
                        self.config, 
                        solution_str=sequences_str, 
                        ground_truth=ground_truth, 
                        support_docs=data_item.non_tensor_batch['extra_info']['support_docs'], 
                        format_score=self.format_score,
                        compute_nll_fn=self._compute_nll_via_worker,
                    )
                    if self.use_factual_support:
                        score_think_step = qa_step.compute_score_factual_support(
                            self.config, 
                            solution_str=sequences_str, 
                            ground_truth=ground_truth, 
                            answer_correct=score['answer_correct'],
                            compute_think_step_fn=self._compute_factual_support_via_worker,
                        )
                        if 'think_scores' in score_think_step and len(score_think_step['think_scores']) > 0:
                            reward_tensor_think = self._compute_think_reward_tensor(
                                reward_tensor[i], valid_response_ids, score_think_step['think_scores']
                            )
                else:
                    score = compute_score_fn(self.config, solution_str=sequences_str, ground_truth=ground_truth, support_docs=data_item.non_tensor_batch['extra_info']['support_docs'], format_score=self.format_score)
                
            if 'step_scores' in score:
                reward_tensor[i] += self.step_reward_scale * self._compute_step_reward_tensor(reward_tensor[i], valid_response_ids, score['step_scores'])
                step_scores[i] = sum(score['step_scores']) if len(score['step_scores']) > 0 else 0.0
                if self.use_factual_support and reward_tensor_think is not None:
                    # NLI-style scoring: +1=supported, +0.5=exploratory, -1=contradiction
                    # Rewards both factual and exploratory reasoning, only penalizes hallucination
                    reward_tensor[i] += self.think_reward_scale * reward_tensor_think
            reward_tensor[i, valid_response_length - 1] = score['score']
            answer_correct[i] = score['answer_correct']
            search_key_score[i] = score['search_key_score'] if 'search_key_score' in score else 0.0
            
            # Log detailed score for this data_item
            score_entry = {
                'index': data_item.non_tensor_batch['extra_info']['index'],
                'score': score['score'],
                'answer_correct': score['answer_correct'],
                'step_scores': score.get('step_scores', []),
                'delta_ALs': score.get('delta_ALs', []),
                'final_nll': score.get('final_nll', 0.0),
                'ground_truth': ground_truth.get('target', []),
                'delta_ALs_raw': score.get('delta_ALs_raw', []),
                'curr_nlls': score.get('curr_nlls', []),
                
            }
            if self.use_factual_support and reward_tensor_think is not None:
                score_entry['think_scores'] = score_think_step['think_scores']
                score_entry['raw_probs'] = score_think_step['raw_probs']
            scores_log.append(score_entry)

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)
        
        return reward_tensor, answer_correct, search_key_score, step_scores, scores_log
    
    def _compute_step_reward_tensor(self, reward_tensor, valid_response_ids, step_scores: list[float]):
        """
        Apply step scores at </search> positions (modifies reward_tensor in-place).
        
        Note: This function modifies reward_tensor in-place AND returns it.
        When used with `+=`, the effective scaling is (1 + step_reward_scale).
        This behavior is preserved for backward compatibility.
        
        Args:
            reward_tensor: Tensor to modify (MODIFIED IN-PLACE)
            valid_response_ids: Token IDs of the valid response
            step_scores: List of step scores (delta AL scores for each search step)
            
        Returns:
            The modified reward_tensor
        """
        score_tensor = torch.zeros_like(reward_tensor)

        response = self.tokenizer.decode(valid_response_ids)

        search_end_indices = [m.start() + m.group().find('</search>') + len('</search>') for m in re.finditer(r'<search>.*?</search>\s*<information>.*?</information>', response, re.DOTALL)]
        search_end_positions = [len(self.tokenizer.encode(response[:search_end_index])) for search_end_index in search_end_indices]
        
        # Apply step scores at </search> token positions (in-place)
        for i in range(min(len(step_scores), len(search_end_positions))):
            score_tensor[search_end_positions[i]-1] = step_scores[i]
        return score_tensor
    
    def _compute_think_reward_tensor(self, reward_tensor, valid_response_ids, think_scores: list[float]):
        """
        Create a tensor with factual support scores at <think> block end positions.
        
        This matches the segment extraction in compute_score_factual_support which evaluates
        ONLY <think>...</think> blocks that appear AFTER </information> tags.
        
        The first <think> block (before any evidence) is SKIPPED.
        
        Uses NLI-style three-way classification:
        - Supported (A): Reasoning follows from evidence → Strong reward (+1)
        - Neutral (B): Exploratory reasoning → Moderate reward (+0.5)
        - Contradicts (C): Hallucination or contradiction → Penalty (-1)
        
        Args:
            reward_tensor: Reference tensor (used for shape/device, NOT modified)
            valid_response_ids: Token IDs of the valid response
            think_scores: List of NLI-style scores in range [-1, +1] for each <think> block
                         - High positive = supported by evidence (strong reward)
                         - Moderate positive = exploratory reasoning (encouraged)
                         - Negative = contradicts/hallucinates (penalty)
            
        Returns:
            New tensor with think scores at </think> positions (zeros elsewhere)
        """
        response = self.tokenizer.decode(valid_response_ids)
        
        # Create a new tensor of zeros (same shape as reward_tensor)
        score_tensor = torch.zeros_like(reward_tensor)
        
        # Find the position of the first </information> tag
        first_info_end = response.find('</information>')
        if first_info_end == -1:
            # No information retrieved yet - no rewards to apply
            return score_tensor
        
        first_info_end_pos = first_info_end + len('</information>')
        
        # Find all <think>...</think> blocks that START AFTER the first </information>
        think_pattern = r'<think>(.*?)</think>'
        think_end_positions = []
        
        for match in re.finditer(think_pattern, response, re.DOTALL):
            think_start = match.start()
            think_end = match.end()
            think_content = match.group(1).strip()
            
            # Only include <think> blocks that START AFTER the first </information>
            if think_start >= first_info_end_pos:
                # Filter out warning messages and noise (matching qa_step.py logic)
                if '<warning>' in think_content or '</warning>' in think_content:
                    continue
                # if 'Doc ' in think_content and '<## Title:' in think_content:
                #     continue
                # if 'Doc ' in think_content and '<## Meta Description:' in think_content:
                #     continue
                
                # Only include if there's substantial reasoning content
                if len(think_content) > 5:
                    think_end_positions.append(think_end)
                    print(f"\tReward-applied to <think>: {think_content[:100]}...")
        
        # Convert character positions to token positions
        token_positions = [len(self.tokenizer.encode(response[:end_idx])) for end_idx in think_end_positions]
        
        # Apply scores at </think> token positions
        for i in range(min(len(think_scores), len(token_positions))):
            # Apply at the last token of </think>
            pos = token_positions[i] - 1
            if 0 <= pos < len(score_tensor):
                score_tensor[pos] = think_scores[i]
        
        return score_tensor
    
    def _compute_nll_via_worker(self, context_texts: list, target_texts: list) -> list:
        """
        Compute conditional NLL using the actor model via remote worker call.
        This is used for delta AL computation.
        
        Args:
            context_texts: List of context strings
            target_texts: List of target strings
            
        Returns:
            List of NLL values
        """
        if self.trainer is None or not hasattr(self.trainer, 'actor_rollout_wg'):
            return [0.0] * len(context_texts)
        
        try:
            actor_wg = self.trainer.actor_rollout_wg
            # Call the remote method on the worker group
            # ONE_TO_ALL returns results from all workers, take only rank 0's result
            all_results = actor_wg.compute_conditional_nll(context_texts, target_texts)
            # all_results is a list of results from each worker, take first (rank 0)
            if isinstance(all_results, list) and len(all_results) > 0:
                nlls = all_results[0] if isinstance(all_results[0], list) else all_results
            else:
                nlls = all_results
            return nlls
        except Exception as e:
            print(f"[RewardManager] Error computing NLL via worker: {e}")
            import traceback
            traceback.print_exc()
            return [0.0] * len(context_texts)
    
    def _compute_factual_support_via_worker(self, prompts: list) -> list:
        """
        Compute factual support scores for think blocks using the actor model via remote worker call.
        
        Computes P(No)/(P(Yes)+P(No)) for each prompt.
        
        Args:
            prompts: List of factuality check prompts
            
        Returns:
            List of scores: P(No)/(P(Yes)+P(No)) 
            - Lower score (close to 0) = more factual
            - Higher score (close to 1) = less factual
        """
        if self.trainer is None or not hasattr(self.trainer, 'actor_rollout_wg'):
            return [0.5] * len(prompts)  # Default to uncertain
        
        try:
            actor_wg = self.trainer.actor_rollout_wg
            # Call the remote method on the worker group
            # ONE_TO_ALL returns results from all workers, take only rank 0's result
            all_results = actor_wg.compute_factual_support(prompts)
            # all_results is a list of results from each worker, take first (rank 0)
            if isinstance(all_results, list) and len(all_results) > 0:
                scores = all_results[0] if isinstance(all_results[0], list) else all_results
            else:
                scores = all_results
            return scores
        except Exception as e:
            print(f"[RewardManager] Error computing factual support via worker: {e}")
            import traceback
            traceback.print_exc()
            return [0.5] * len(prompts)  # Default to uncertain


import ray
import hydra


@hydra.main(config_path='config', config_name='ppo_trainer', version_base=None)
def main(config):

    if not ray.is_initialized():
        # this is for local ray cluster
        # Pass NCCL environment variables to Ray workers to disable NVLS
        env_vars = {
            'VLLM_ATTENTION_BACKEND': 'XFORMERS',
            'TOKENIZERS_PARALLELISM': 'true',
            'NCCL_DEBUG': 'WARN'
        }
        # Propagate NCCL env vars if set in shell
        for key in ['NCCL_ALGO', 'NCCL_NET', 'NCCL_NET_PLUGIN', 'NCCL_IB_DISABLE', 'NCCL_NVLS_ENABLE']:
            if key in os.environ:
                env_vars[key] = os.environ[key]
        
        ray.init(runtime_env={
            'env_vars': env_vars
        })
        # ray.init()

    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    from verl.utils.fs import copy_local_path_from_hdfs
    from transformers import AutoTokenizer

    # print initial config
    from pprint import pprint
    from omegaconf import OmegaConf
    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    # env_class = ENV_CLASS_MAPPING[config.env.name]

    # download the checkpoint from hdfs
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)

    # instantiate tokenizer
    from verl.utils import hf_tokenizer
    tokenizer = hf_tokenizer(local_path)

    # define worker classes
    if config.actor_rollout_ref.actor.strategy == 'fsdp':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray import RayWorkerGroup
        ray_worker_group_cls = RayWorkerGroup

    elif config.actor_rollout_ref.actor.strategy == 'megatron':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        ray_worker_group_cls = NVMegatronRayWorkerGroup

    else:
        raise NotImplementedError

    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.Critic: ray.remote(CriticWorker),
        Role.RefPolicy: ray.remote(ActorRolloutRefWorker),
    }

    global_pool_id = 'global_pool'
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

    # we should adopt a multi-source reward function here
    # - for rule-based rm, we directly call a reward score
    # - for model-based rm, we call a model
    # - for code related prompt, we send to a sandbox if there are test cases
    # - finally, we combine all the rewards together
    # - The reward type depends on the tag of the data
    if config.reward_model.enable:
        if config.reward_model.strategy == 'fsdp':
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == 'megatron':
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    # Create RewardManager without trainer (will be set after trainer initialization)
    reward_fn = RewardManager(
        tokenizer=tokenizer, 
        num_examine=0, 
        config=config,
        trainer=None,  # Will be set after trainer.init_workers()
    )

    # Note that we always use function-based RM for validation
    val_reward_fn = RewardManager(
        tokenizer=tokenizer, 
        num_examine=1, 
        config=config,
        trainer=None,  # Will be set after trainer.init_workers()
    )

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)
    trainer = RayPPOTrainer(config=config,
                            tokenizer=tokenizer,
                            role_worker_mapping=role_worker_mapping,
                            resource_pool_manager=resource_pool_manager,
                            ray_worker_group_cls=ray_worker_group_cls,
                            reward_fn=reward_fn,
                            val_reward_fn=val_reward_fn,
                            )
    trainer.init_workers()
    
    # Set trainer reference in RewardManager after workers are initialized
    # This allows RewardManager to access actor_model at runtime
    reward_fn.trainer = trainer
    val_reward_fn.trainer = trainer
    print(f"[main_task] RewardManager configured to use actor model from trainer")
    
    trainer.fit()


if __name__ == '__main__':
    main()
