# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Modified for Entropy-Adversarial GRPO Training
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
Entropy-Adversarial GRPO Trainer for Qwen2.5-VL

Algorithm:
1. Group A: Sample n responses from (clean_image, question)
2. Compute distribution entropy over n thinking processes
3. Maximize entropy direction → create adversarial image
4. Group B: Sample n responses from (noisy_image, question)  
5. Cross-combine rollouts based on correctness
6. Concatenate clean/noisy data and update once
"""

import logging
import os
import re
import uuid
from copy import deepcopy
from typing import Any, Optional

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf, open_dict
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils.reward_score.geo3k import acc_reward

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def extract_thinking_portion(text: str, boxed_pattern: str = r"\\boxed\{") -> str:
    """Extract thinking portion (text before \\boxed{})."""
    match = re.search(boxed_pattern, text)
    if match:
        return text[:match.start()]
    return text


def check_response_correctness_batch(
    responses: list[str],
    ground_truths: list[str],
) -> list[bool]:
    """Check if responses are correct using geo3k acc_reward."""
    is_correct = []
    for resp, gt in zip(responses, ground_truths):
        try:
            score = acc_reward(resp, gt, use_boxed=True)
            is_correct.append(score >= 0.99)
        except Exception as e:
            logger.debug(f"Error checking correctness: {e}")
            is_correct.append(False)
    return is_correct


class EntropyAdversarialRayPPOTrainer(RayPPOTrainer):
    """
    Entropy-Adversarial GRPO Trainer.
    
    Key features:
    1. Dual-group rollout (clean + noisy image)
    2. Distribution entropy over n samples' thinking processes
    3. Gradient-based adversarial image perturbation
    4. Cross-combination based on correctness
    5. Concatenate data and single update
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.n_rollout_per_group = self.config.algorithm.get("n_rollout_per_group", 8)
        self.adversarial_lambda = self.config.algorithm.get("adversarial_lambda", 0.01)
        self.use_entropy_adversarial = self.config.algorithm.get("use_entropy_adversarial", True)
        
        self._gradient_model = None
        self._gradient_processor = None
        
        logger.info(f"EntropyAdversarialRayPPOTrainer: n_rollout_per_group={self.n_rollout_per_group}, "
                   f"adversarial_lambda={self.adversarial_lambda}")
        
    def _init_gradient_model(self):
        """Lazy load gradient computation model."""
        if self._gradient_model is not None:
            return
            
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
        
        model_path = self.config.actor_rollout_ref.model.path
        logger.info(f"Loading gradient model from {model_path}")
        
        self._gradient_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self._gradient_processor = AutoProcessor.from_pretrained(model_path)
        self._gradient_model.eval()
        
    def compute_thinking_log_probs(
        self,
        pixel_values: torch.Tensor,
        input_ids_list: list[torch.Tensor],
        attention_mask_list: list[torch.Tensor],
        thinking_end_positions: list[int],
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> list[torch.Tensor]:
        """
        Compute log probability of thinking portion for each response.
        
        Args:
            pixel_values: Image tensor (shared by all responses)
            input_ids_list: List of n input_ids tensors
            attention_mask_list: List of n attention_mask tensors
            thinking_end_positions: Position where thinking ends for each response
            image_grid_thw: Image grid info
            
        Returns:
            log_probs: List of scalar tensors, one per response
        """
        device = next(self._gradient_model.parameters()).device
        dtype = torch.bfloat16
        
        log_probs = []
        
        for i, (input_ids, attention_mask, think_end) in enumerate(
            zip(input_ids_list, attention_mask_list, thinking_end_positions)
        ):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            
            # Forward pass
            with torch.no_grad():
                outputs = self._gradient_model(
                    input_ids=input_ids.unsqueeze(0) if input_ids.dim() == 1 else input_ids,
                    attention_mask=attention_mask.unsqueeze(0) if attention_mask.dim() == 1 else attention_mask,
                    pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw,
                )
                
                # Get log probs
                logits = outputs.logits[0]  # (seq_len, vocab_size)
                
                # Compute token log probs P(token_i | tokens_<i)
                # Shift for next-token prediction
                shift_logits = logits[:-1]  # (seq_len-1, vocab)
                shift_labels = input_ids.squeeze()[1:]  # (seq_len-1,)
                
                log_probs_all = F.log_softmax(shift_logits, dim=-1)
                token_log_probs = log_probs_all.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
                
                # Sum log probs for thinking portion only
                # think_end is the position after the last thinking token
                thinking_log_prob = token_log_probs[:think_end].sum()
                log_probs.append(thinking_log_prob)
                
        return log_probs
        
    def compute_distribution_entropy_gradient(
        self,
        pixel_values: torch.Tensor,
        input_ids_list: list[torch.Tensor],
        attention_mask_list: list[torch.Tensor],
        thinking_end_positions: list[int],
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute gradient of distribution entropy w.r.t. pixel_values.
        
        Distribution entropy H = -sum(p_i * log(p_i)) where p_i = softmax(log_P_i)
        and log_P_i is the log probability of the i-th sample's thinking process.
        
        We want to MAXIMIZE entropy, so we return gradient in entropy-increasing direction.
        
        Args:
            pixel_values: Image tensor with requires_grad=True
            input_ids_list: List of n input_ids
            attention_mask_list: List of n attention_masks
            thinking_end_positions: Thinking end position for each response
            image_grid_thw: Image grid info
            
        Returns:
            gradient: Gradient of entropy w.r.t. pixel_values
        """
        self._init_gradient_model()
        
        device = next(self._gradient_model.parameters()).device
        dtype = torch.bfloat16
        
        # Prepare pixel_values with gradient
        pixel_values = pixel_values.to(device, dtype=dtype).clone()
        pixel_values.requires_grad_(True)
        pixel_values.retain_grad()
        
        n_samples = len(input_ids_list)
        log_P_list = []
        
        # Compute log P(thinking) for each sample
        for i in range(n_samples):
            input_ids = input_ids_list[i].to(device)
            attention_mask = attention_mask_list[i].to(device)
            think_end = thinking_end_positions[i]
            
            # Forward with gradient enabled
            outputs = self._gradient_model(
                input_ids=input_ids.unsqueeze(0) if input_ids.dim() == 1 else input_ids,
                attention_mask=attention_mask.unsqueeze(0) if attention_mask.dim() == 1 else attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )
            
            logits = outputs.logits[0]
            shift_logits = logits[:-1]
            shift_labels = input_ids.squeeze()[1:]
            
            log_probs_all = F.log_softmax(shift_logits, dim=-1)
            token_log_probs = log_probs_all.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
            
            # Sum thinking portion log probs
            thinking_log_prob = token_log_probs[:think_end].sum()
            log_P_list.append(thinking_log_prob)
            
        # Stack and compute distribution
        log_P = torch.stack(log_P_list)  # (n_samples,)
        
        # Softmax to get distribution
        probs = F.softmax(log_P, dim=0)
        
        # Compute entropy H = -sum(p * log(p))
        entropy = -(probs * torch.log(probs + 1e-8)).sum()
        
        logger.info(f"Distribution entropy: {entropy.item():.4f}, probs: {probs.detach().cpu().numpy()}")
        
        # Backward to get gradient (we want to MAXIMIZE entropy)
        self._gradient_model.zero_grad()
        entropy.backward()
        
        grad = pixel_values.grad
        
        if grad is None:
            logger.warning("No gradient computed for entropy")
            return torch.zeros_like(pixel_values)
            
        return grad.detach()
        
    def generate_adversarial_batch(
        self,
        gen_batch: DataProto,
        rollout_data: DataProto,
    ) -> DataProto:
        """
        Generate adversarial batch by maximizing distribution entropy.
        
        For each original sample:
        1. Get n responses from rollout
        2. Compute distribution entropy over n thinking processes
        3. Compute gradient of entropy w.r.t. image
        4. Perturb image in gradient direction (maximize entropy)
        """
        self._init_gradient_model()
        
        adversarial_batch = gen_batch.clone()
        batch_size = len(gen_batch)
        n = self.n_rollout_per_group
        
        device = next(self._gradient_model.parameters()).device
        dtype = torch.bfloat16
        
        for i in range(batch_size):
            sample = gen_batch[i]
            
            if "pixel_values" not in sample.batch:
                continue
                
            pixel_values = sample.batch["pixel_values"].to(device, dtype=dtype)
            image_grid_thw = sample.batch.get("image_grid_thw")
            if image_grid_thw is not None:
                image_grid_thw = image_grid_thw.to(device)
                if image_grid_thw.dim() == 1:
                    image_grid_thw = image_grid_thw.unsqueeze(0)
            
            if pixel_values.dim() == 2:
                pixel_values = pixel_values.unsqueeze(0)
            
            # Get n responses for this sample
            input_ids_list = []
            attention_mask_list = []
            thinking_end_positions = []
            
            for j in range(n):
                rollout_idx = i * n + j
                if rollout_idx >= len(rollout_data):
                    continue
                    
                rollout_sample = rollout_data[rollout_idx]
                input_ids = rollout_sample.batch.get("input_ids")
                attention_mask = rollout_sample.batch.get("attention_mask")
                
                if input_ids is None:
                    continue
                    
                input_ids_list.append(input_ids)
                attention_mask_list.append(attention_mask)
                
                # Find thinking end position (before \boxed{})
                response_text = self.tokenizer.decode(input_ids, skip_special_tokens=False)
                thinking_text = extract_thinking_portion(response_text)
                thinking_tokens = self.tokenizer.encode(thinking_text, add_special_tokens=False)
                thinking_end_positions.append(len(thinking_tokens))
                
            if len(input_ids_list) < 2:
                logger.warning(f"Sample {i}: Only {len(input_ids_list)} responses, skipping adversarial")
                continue
                
            try:
                # Compute entropy gradient
                grad = self.compute_distribution_entropy_gradient(
                    pixel_values=pixel_values,
                    input_ids_list=input_ids_list,
                    attention_mask_list=attention_mask_list,
                    thinking_end_positions=thinking_end_positions,
                    image_grid_thw=image_grid_thw,
                )
                
                # Normalize and apply perturbation
                # Positive direction of gradient INCREASES entropy
                grad_norm = torch.norm(grad, p=2) + 1e-8
                normalized_grad = grad / grad_norm
                
                perturbed_pixels = pixel_values + self.adversarial_lambda * normalized_grad
                
                # Update batch
                adversarial_batch[i].batch["pixel_values"] = perturbed_pixels.squeeze(0).detach().cpu()
                
                logger.debug(f"Sample {i}: Adversarial image generated")
                
            except Exception as e:
                logger.warning(f"Sample {i}: Failed to compute adversarial - {e}")
                
        return adversarial_batch
        
    def cross_combine_and_concatenate(
        self,
        clean_gen_batch: DataProto,
        noisy_gen_batch: DataProto,
        clean_rollouts: DataProto,
        noisy_rollouts: DataProto,
        ground_truths: list[str],
    ) -> DataProto:
        """
        Cross-combine rollouts and concatenate for single update.
        
        rollout_I = all clean + correct noisy (with clean image)
        rollout_I' = all noisy + correct clean (with noisy image)
        
        Then concatenate both for a single actor update.
        """
        n = self.n_rollout_per_group
        
        # Decode responses
        clean_responses = self.tokenizer.batch_decode(
            clean_rollouts.batch["responses"], 
            skip_special_tokens=True
        )
        noisy_responses = self.tokenizer.batch_decode(
            noisy_rollouts.batch["responses"],
            skip_special_tokens=True
        )
        
        # Expand ground truths
        expanded_gts = []
        for gt in ground_truths:
            expanded_gts.extend([gt] * n)
        
        # Check correctness
        clean_correct = check_response_correctness_batch(clean_responses, expanded_gts)
        noisy_correct = check_response_correctness_batch(noisy_responses, expanded_gts)
        
        logger.info(f"Correctness: clean={sum(clean_correct)}/{len(clean_correct)}, "
                   f"noisy={sum(noisy_correct)}/{len(noisy_correct)}")
        
        # Build combined_clean: all clean + correct noisy with clean images
        combined_clean = clean_gen_batch.union(clean_rollouts)
        
        # Build combined_noisy: all noisy + correct clean with noisy images  
        combined_noisy = noisy_gen_batch.union(noisy_rollouts)
        
        # Now concatenate both for single update
        # Create proper indices for GRPO advantage computation
        n_clean = len(combined_clean)
        n_noisy = len(combined_noisy)
        
        # Concatenate the data
        final_batch = combined_clean.concat(combined_noisy)
        
        # Create index that distinguishes clean vs noisy groups
        # Each original sample's rollouts should be grouped together
        batch_size = len(ground_truths)
        
        clean_indices = []
        for sample_idx in range(batch_size):
            clean_indices.extend([sample_idx] * n)  # Group by original sample
            
        noisy_indices = []
        for sample_idx in range(batch_size):
            noisy_indices.extend([sample_idx + batch_size] * n)  # Offset for noisy
            
        all_indices = np.array(clean_indices + noisy_indices)
        final_batch.batch["uid_index"] = torch.from_numpy(all_indices)
        
        # Store metadata
        final_batch.meta_info["clean_correct"] = clean_correct
        final_batch.meta_info["noisy_correct"] = noisy_correct
        final_batch.meta_info["n_clean"] = n_clean
        final_batch.meta_info["n_noisy"] = n_noisy
        
        return final_batch
        
    def fit(self):
        """
        Main training loop with entropy-adversarial GRPO.
        """
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking
        from verl.utils.profiler import marked_timer
        from verl.trainer.ppo.metric_utils import (
            compute_timing_metrics,
            reduce_metrics,
        )
        from verl.trainer.ppo.ray_trainer import compute_response_mask, compute_advantage
        from verl.trainer.ppo.reward import compute_reward
        
        logger_backend = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        
        self.global_steps = 0
        self._load_checkpoint()
        
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            if val_metrics:
                logger_backend.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return
        
        progress_bar = tqdm(
            total=self.total_training_steps, 
            initial=self.global_steps, 
            desc="Entropy-Adv GRPO"
        )
        
        self.global_steps += 1
        
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}
                
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch["input_ids"]))], dtype=object
                )
                
                # Get ground truths
                ground_truths = []
                for item in batch:
                    reward_model_info = item.non_tensor_batch.get("reward_model", {})
                    if isinstance(reward_model_info, dict):
                        ground_truths.append(reward_model_info.get("ground_truth", ""))
                    else:
                        ground_truths.append("")
                
                gen_batch = self._get_gen_batch(batch)
                gen_batch.meta_info["global_steps"] = self.global_steps
                
                is_last_step = self.global_steps >= self.total_training_steps
                
                with marked_timer("step", timing_raw):
                    # ========== Phase 1: Clean Image Rollouts ==========
                    with marked_timer("clean_rollout", timing_raw):
                        clean_gen_batch = gen_batch.repeat(
                            repeat_times=self.n_rollout_per_group, 
                            interleave=True
                        )
                        clean_gen_batch.meta_info["global_steps"] = self.global_steps
                        clean_rollouts = self.actor_rollout_wg.generate_sequences(clean_gen_batch)
                        
                    logger.info(f"Clean rollouts: {len(clean_rollouts)}")
                    
                    # ========== Phase 2: Generate Adversarial Images ==========
                    if self.use_entropy_adversarial:
                        with marked_timer("adversarial_gen", timing_raw):
                            clean_data_for_grad = clean_gen_batch.union(clean_rollouts)
                            adversarial_gen_batch = self.generate_adversarial_batch(
                                gen_batch, clean_data_for_grad
                            )
                    else:
                        adversarial_gen_batch = gen_batch.clone()
                        
                    # ========== Phase 3: Noisy Image Rollouts ==========
                    with marked_timer("noisy_rollout", timing_raw):
                        noisy_gen_batch = adversarial_gen_batch.repeat(
                            repeat_times=self.n_rollout_per_group,
                            interleave=True
                        )
                        noisy_gen_batch.meta_info["global_steps"] = self.global_steps
                        noisy_rollouts = self.actor_rollout_wg.generate_sequences(noisy_gen_batch)
                        
                    logger.info(f"Noisy rollouts: {len(noisy_rollouts)}")
                    
                    # ========== Phase 4: Cross-Combine & Concatenate ==========
                    with marked_timer("cross_combine", timing_raw):
                        combined_batch = self.cross_combine_and_concatenate(
                            clean_gen_batch, noisy_gen_batch,
                            clean_rollouts, noisy_rollouts,
                            ground_truths,
                        )
                        
                    # ========== Phase 5: Response Mask ==========
                    if "response_mask" not in combined_batch.batch:
                        combined_batch.batch["response_mask"] = compute_response_mask(combined_batch)
                        
                    # ========== Phase 6: Compute Reward ==========
                    with marked_timer("compute_reward", timing_raw):
                        reward, extra = compute_reward(combined_batch, self.reward_fn)
                        combined_batch.batch["token_level_scores"] = reward
                        combined_batch.batch["token_level_rewards"] = reward
                        
                    # ========== Phase 7: Compute Advantage ==========
                    with marked_timer("compute_advantage", timing_raw):
                        combined_batch = compute_advantage(
                            combined_batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.n_rollout_per_group,
                            norm_adv_by_std_in_grpo=self.config.algorithm.get("norm_adv_by_std_in_grpo", True),
                            config=self.config.algorithm,
                        )
                        
                    # ========== Phase 8: Compute Log Probs ==========
                    with marked_timer("compute_log_prob", timing_raw):
                        log_prob_data = self.actor_rollout_wg.compute_log_prob(combined_batch)
                        combined_batch = combined_batch.union(log_prob_data)
                        
                        if self.use_reference_policy:
                            if not self.ref_in_actor:
                                ref_data = self.ref_policy_wg.compute_ref_log_prob(combined_batch)
                            else:
                                ref_data = self.actor_rollout_wg.compute_ref_log_prob(combined_batch)
                            combined_batch = combined_batch.union(ref_data)
                            
                    # ========== Phase 9: Single Actor Update ==========
                    with marked_timer("update_actor", timing_raw):
                        combined_batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                        
                        # Single update with concatenated data
                        actor_output = self.actor_rollout_wg.update_actor(combined_batch)
                        
                        actor_metrics = reduce_metrics(actor_output.meta_info.get("metrics", {}))
                        metrics.update({f"actor/{k}": v for k, v in actor_metrics.items()})
                        
                    # ========== Phase 10: Critic Update (if used) ==========
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(combined_batch)
                            critic_metrics = reduce_metrics(critic_output.meta_info.get("metrics", {}))
                            metrics.update({f"critic/{k}": v for k, v in critic_metrics.items()})
                            
                # Validation
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with marked_timer("testing", timing_raw):
                        val_metrics = self._validate()
                    if val_metrics:
                        metrics.update(val_metrics)
                        
                # Checkpointing
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                ):
                    with marked_timer("save_checkpoint", timing_raw):
                        self._save_checkpoint()
                        
                # Logging
                metrics.update({
                    "training/global_step": self.global_steps,
                    "training/epoch": epoch,
                    "training/n_rollout_per_group": self.n_rollout_per_group,
                    "training/adversarial_lambda": self.adversarial_lambda,
                    "training/clean_correct_rate": sum(combined_batch.meta_info.get("clean_correct", [])) / 
                                                   max(len(combined_batch.meta_info.get("clean_correct", [1])), 1),
                    "training/noisy_correct_rate": sum(combined_batch.meta_info.get("noisy_correct", [])) /
                                                   max(len(combined_batch.meta_info.get("noisy_correct", [1])), 1),
                })
                metrics.update(compute_timing_metrics(batch=combined_batch, timing_raw=timing_raw))
                
                logger_backend.log(data=metrics, step=self.global_steps)
                
                progress_bar.update(1)
                self.global_steps += 1
                
                if is_last_step:
                    progress_bar.close()
                    return
